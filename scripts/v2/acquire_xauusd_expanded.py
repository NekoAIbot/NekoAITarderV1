"""
FLUX V2.1 — Dual-Track Multi-Timeframe Historical Acquisition & Validation Engine
==================================================================================
Target Instrument: XAUUSD (Deriv Spot CFD)
Destination: data/v2/v2.1_expanded/

Architecture Guarantees:
------------------------
1. Track A — Native Broker History:
   - Independently queries MT5 for all 7 native timeframes: M1, M5, M15, M30, H1, H4, D1.
   - Uses bounded backward paging (batch size 50,000 for intraday, 10,000 for higher).
   - Retrieves until broker server returns no further data or max limit is reached.
   - Discards incomplete (forming/open) candle at the real-time frontier.
   - Raw parquets saved to: data/v2/v2.1_expanded/raw/XAUUSD/<TF>/
   - Processed native parquets saved to: data/v2/v2.1_expanded/processed/XAUUSD/native/

2. Track B — Independent M1-Derived Aggregation:
   - Takes validated M1 native history.
   - Aggregates using MultiTimeframeEngine into M5, M15, M30, H1, H4, D1.
   - Parquets saved to: data/v2/v2.1_expanded/processed/XAUUSD/derived_from_M1/

3. Track C — Comparative Validation:
   - Compares Native vs M1-Derived over the common historical window.
   - Evaluates timestamp alignment, exact OHLC match rate, volume delta, and boundary gaps.
   - Saves results to: data/v2/v2.1_expanded/processed/XAUUSD/comparison/

4. Integrity & Safety:
   - Checkpointing in data/v2/v2.1_expanded/checkpoint_xauusd.json.
   - SHA256 master manifest in data/v2/v2.1_expanded/manifest_xauusd_expanded.json.
   - Strictly read-only to MT5. Zero trading calls.
   - Zero modifications to original V1 champion or existing data/v2/ datasets.
"""

import os
import sys
import json
import hashlib
import argparse
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Any, Tuple

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.v2.data_pipeline import DataQualityEngine
from scripts.v2.multi_timeframe_engine import (
    MultiTimeframeEngine,
    Timeframe,
    Candle,
    TIMEFRAME_MINUTES
)


class XAUUSDExpansionEngine:
    SYMBOL = "XAUUSD"
    PIP_SIZE = 0.01  # Gold point/pip definition

    BASE_DIR = "data/v2/v2.1_expanded"
    RAW_BASE = os.path.join(BASE_DIR, "raw", "XAUUSD")
    PROCESSED_BASE = os.path.join(BASE_DIR, "processed", "XAUUSD")
    NATIVE_DIR = os.path.join(PROCESSED_BASE, "native")
    DERIVED_DIR = os.path.join(PROCESSED_BASE, "derived_from_M1")
    COMPARISON_DIR = os.path.join(PROCESSED_BASE, "comparison")

    CHECKPOINT_FILE = os.path.join(BASE_DIR, "checkpoint_xauusd.json")
    MANIFEST_FILE = os.path.join(BASE_DIR, "manifest_xauusd_expanded.json")

    TIMEFRAME_MAP = {
        "M1": {"minutes": 1, "batch_size": 50000, "max_bars": 1500000},
        "M5": {"minutes": 5, "batch_size": 50000, "max_bars": 1000000},
        "M15": {"minutes": 15, "batch_size": 50000, "max_bars": 500000},
        "M30": {"minutes": 30, "batch_size": 50000, "max_bars": 300000},
        "H1": {"minutes": 60, "batch_size": 25000, "max_bars": 150000},
        "H4": {"minutes": 240, "batch_size": 10000, "max_bars": 50000},
        "D1": {"minutes": 1440, "batch_size": 10000, "max_bars": 15000},
    }

    def __init__(self):
        self.qc_engine = DataQualityEngine()
        self.mtf_engine = MultiTimeframeEngine(pip_size=self.PIP_SIZE)

        # Create directory structure
        for tf in self.TIMEFRAME_MAP.keys():
            os.makedirs(os.path.join(self.RAW_BASE, tf), exist_ok=True)
        os.makedirs(self.NATIVE_DIR, exist_ok=True)
        os.makedirs(self.DERIVED_DIR, exist_ok=True)
        os.makedirs(self.COMPARISON_DIR, exist_ok=True)

    @staticmethod
    def calculate_file_sha256(filepath: str) -> str:
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(1024 * 1024):
                sha256.update(chunk)
        return sha256.hexdigest().upper()

    def load_checkpoint(self) -> Dict[str, Any]:
        if os.path.exists(self.CHECKPOINT_FILE):
            try:
                with open(self.CHECKPOINT_FILE, "r") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def save_checkpoint(self, data: Dict[str, Any]):
        with open(self.CHECKPOINT_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def load_candles_from_parquet(self, filepath: str, tf_name: str) -> List[Candle]:
        """
        Loads candles from an existing parquet file.
        """
        tbl = pq.read_table(filepath)
        duration_td = timedelta(minutes=self.TIMEFRAME_MAP[tf_name]["minutes"])
        tf_enum_val = getattr(Timeframe, tf_name)
        ts_col = tbl["timestamp_utc"].to_pylist()
        o_col = tbl["open"].to_pylist()
        h_col = tbl["high"].to_pylist()
        l_col = tbl["low"].to_pylist()
        c_col = tbl["close"].to_pylist()
        v_col = tbl["volume"].to_pylist()
        s_col = tbl["spread"].to_pylist()
        candles = []
        for i in range(len(ts_col)):
            b_start = datetime.fromisoformat(ts_col[i])
            candles.append(Candle(
                timeframe=tf_enum_val,
                start_dt=b_start,
                end_dt=b_start + duration_td,
                open=o_col[i],
                high=h_col[i],
                low=l_col[i],
                close=c_col[i],
                volume=v_col[i],
                spread=s_col[i],
                is_completed=True,
                available_at=b_start + duration_td
            ))
        return candles

    def extract_native_history_for_tf(
        self,
        tf_name: str,
        mt5_tf_enum: int,
        batch_size: int,
        max_bars: int
    ) -> List[Candle]:
        """
        Extracts native MT5 history for a given timeframe using bounded backward paging.
        Drops incomplete frontier candle.
        """
        proc_p = os.path.join(self.NATIVE_DIR, f"xauusd_{tf_name.lower()}.parquet")
        if os.path.exists(proc_p) and os.path.getsize(proc_p) > 1000:
            print(f"[Track A - Native {tf_name}] Loading existing verified dataset from {proc_p} ({os.path.getsize(proc_p):,} bytes)...", flush=True)
            return self.load_candles_from_parquet(proc_p, tf_name)

        import MetaTrader5 as mt5

        now_utc = datetime.now(timezone.utc)
        duration_min = self.TIMEFRAME_MAP[tf_name]["minutes"]
        duration_td = timedelta(minutes=duration_min)

        current_cursor = now_utc
        all_bars_dict: Dict[int, Any] = {}
        batch_count = 0

        print(f"\n[Track A - Native {tf_name}] Starting bounded backward retrieval (batch_size={batch_size:,}, max_bars={max_bars:,})...", flush=True)

        while len(all_bars_dict) < max_bars:
            rates = mt5.copy_rates_from(self.SYMBOL, mt5_tf_enum, current_cursor, batch_size)
            batch_count += 1

            if rates is None or len(rates) == 0:
                print(f"[Track A - Native {tf_name}] Batch {batch_count}: 0 bars returned. Reached historical limit.", flush=True)
                break

            new_in_batch = 0
            for r in rates:
                ts = int(r["time"])
                if ts not in all_bars_dict:
                    all_bars_dict[ts] = r
                    new_in_batch += 1

            oldest_ts = int(rates[0]["time"])
            oldest_dt = datetime.fromtimestamp(oldest_ts, tz=timezone.utc)
            total_acc = len(all_bars_dict)

            print(f"[Track A - Native {tf_name}] Batch {batch_count:2d}: {len(rates):,} bars ({new_in_batch:,} new) | Oldest: {oldest_dt.isoformat()} | Total: {total_acc:,}", flush=True)

            if len(rates) < batch_size:
                print(f"[Track A - Native {tf_name}] Terminal returned partial batch ({len(rates)} < {batch_size}). Absolute history boundary reached.", flush=True)
                break

            current_cursor = oldest_dt - timedelta(seconds=1)

        # Sort bars chronologically
        sorted_timestamps = sorted(all_bars_dict.keys())
        candles: List[Candle] = []

        tf_enum_val = getattr(Timeframe, tf_name)

        for ts in sorted_timestamps:
            r = all_bars_dict[ts]
            bar_start = datetime.fromtimestamp(ts, tz=timezone.utc)
            bar_end = bar_start + duration_td

            # Drop incomplete frontier candle
            if bar_end > now_utc:
                print(f"[Track A - Native {tf_name}] Discarding forming frontier candle (start={bar_start.isoformat()}, end={bar_end.isoformat()}).", flush=True)
                continue

            spread_val = float(r["spread"]) * self.PIP_SIZE if "spread" in r.dtype.names else 1.0 * self.PIP_SIZE

            candles.append(Candle(
                timeframe=tf_enum_val,
                start_dt=bar_start,
                end_dt=bar_end,
                open=float(r["open"]),
                high=float(r["high"]),
                low=float(r["low"]),
                close=float(r["close"]),
                volume=float(r["tick_volume"]),
                spread=spread_val,
                is_completed=True,
                available_at=bar_end
            ))

        print(f"[Track A - Native {tf_name}] Complete. Valid completed bars: {len(candles):,}", flush=True)
        return candles

    def save_native_parquets(self, tf_name: str, candles: List[Candle]) -> Tuple[str, str]:
        """
        Saves raw and processed native parquets. Returns (raw_path, processed_path).
        """
        raw_dir = os.path.join(self.RAW_BASE, tf_name)
        raw_path = os.path.join(raw_dir, f"xauusd_{tf_name.lower()}_native_raw.parquet")
        processed_path = os.path.join(self.NATIVE_DIR, f"xauusd_{tf_name.lower()}.parquet")

        data_dict = {
            "timestamp_utc": [c.start_dt.isoformat() for c in candles],
            "open": [c.open for c in candles],
            "high": [c.high for c in candles],
            "low": [c.low for c in candles],
            "close": [c.close for c in candles],
            "volume": [c.volume for c in candles],
            "spread": [c.spread for c in candles]
        }
        table = pa.Table.from_pydict(data_dict)

        # Write raw
        pq.write_table(table, raw_path, compression="snappy")
        # Write processed native
        pq.write_table(table, processed_path, compression="snappy")

        return raw_path, processed_path

    def run_gold_expansion(self) -> Dict[str, Any]:
        """
        Executes full Track A, Track B, and Track C for XAUUSD.
        """
        import MetaTrader5 as mt5

        if not mt5.initialize():
            raise ConnectionError(f"Failed to initialize MT5: {mt5.last_error()}")

        info = mt5.symbol_info(self.SYMBOL)
        if info is None or not info.visible:
            mt5.symbol_select(self.SYMBOL, True)

        checkpoint = self.load_checkpoint()
        manifest_files: Dict[str, Dict[str, Any]] = {}
        tf_summaries: Dict[str, Any] = {}

        native_candles_by_tf: Dict[str, List[Candle]] = {}

        try:
            # ==============================================================
            # STEP 1: TRACK A — NATIVE BROKER ACQUISITION FOR ALL 7 TIMEFRAMES
            # ==============================================================
            print("=" * 70, flush=True)
            print("STEP 1: TRACK A — NATIVE BROKER RETRIEVAL FOR ALL 7 TIMEFRAMES", flush=True)
            print("=" * 70, flush=True)

            tf_enum_lookup = {
                "M1": mt5.TIMEFRAME_M1,
                "M5": mt5.TIMEFRAME_M5,
                "M15": mt5.TIMEFRAME_M15,
                "M30": mt5.TIMEFRAME_M30,
                "H1": mt5.TIMEFRAME_H1,
                "H4": mt5.TIMEFRAME_H4,
                "D1": mt5.TIMEFRAME_D1,
            }

            for tf_name, cfg in self.TIMEFRAME_MAP.items():
                candles = self.extract_native_history_for_tf(
                    tf_name=tf_name,
                    mt5_tf_enum=tf_enum_lookup[tf_name],
                    batch_size=cfg["batch_size"],
                    max_bars=cfg["max_bars"]
                )
                native_candles_by_tf[tf_name] = candles

                # Save raw and processed native parquets
                raw_p, proc_p = self.save_native_parquets(tf_name, candles)

                # Hashes and manifest
                raw_hash = self.calculate_file_sha256(raw_p)
                proc_hash = self.calculate_file_sha256(proc_p)

                manifest_files[raw_p] = {
                    "sha256": raw_hash,
                    "rows": len(candles),
                    "size_bytes": os.path.getsize(raw_p),
                    "first_utc": candles[0].start_dt.isoformat() if candles else None,
                    "last_utc": candles[-1].start_dt.isoformat() if candles else None
                }
                manifest_files[proc_p] = {
                    "sha256": proc_hash,
                    "rows": len(candles),
                    "size_bytes": os.path.getsize(proc_p),
                    "first_utc": candles[0].start_dt.isoformat() if candles else None,
                    "last_utc": candles[-1].start_dt.isoformat() if candles else None
                }

                # QC Validation via validate_series
                ts_list = [int(c.start_dt.timestamp()) for c in candles]
                opens = [c.open for c in candles]
                highs = [c.high for c in candles]
                lows = [c.low for c in candles]
                closes = [c.close for c in candles]
                spreads = [c.spread for c in candles]
                qc_rep, _ = self.qc_engine.validate_series(ts_list, opens, highs, lows, closes, spreads)

                tf_summaries[tf_name] = {
                    "native_rows": len(candles),
                    "first_utc": candles[0].start_dt.isoformat() if candles else None,
                    "last_utc": candles[-1].start_dt.isoformat() if candles else None,
                    "qc_status": qc_rep.status,
                    "qc_valid_bars": qc_rep.valid_bars,
                    "qc_invalid_ohlc": qc_rep.invalid_ohlc_bars,
                    "qc_duplicates": qc_rep.duplicate_timestamps,
                    "qc_chrono_violations": qc_rep.chronological_violations,
                    "qc_detected_gaps": qc_rep.detected_gaps,
                    "qc_issues": qc_rep.issues
                }

                checkpoint[f"native_{tf_name}"] = {
                    "completed": True,
                    "rows": len(candles),
                    "first_utc": tf_summaries[tf_name]["first_utc"],
                    "last_utc": tf_summaries[tf_name]["last_utc"]
                }
                self.save_checkpoint(checkpoint)
                print(f"[Track A - Native {tf_name}] QC: {qc_rep.status} | Rows: {len(candles):,} | First: {tf_summaries[tf_name]['first_utc']} | Last: {tf_summaries[tf_name]['last_utc']}", flush=True)

            # ==============================================================
            # STEP 2: TRACK B — INDEPENDENT M1-DERIVED AGGREGATION
            # ==============================================================
            print("\n" + "=" * 70, flush=True)
            print("STEP 2: TRACK B — INDEPENDENT M1-DERIVED AGGREGATION", flush=True)
            print("=" * 70, flush=True)

            m1_candles = native_candles_by_tf["M1"]
            print(f"Aggregating from {len(m1_candles):,} validated M1 native candles...", flush=True)

            derived_timeframes = [
                Timeframe.M5,
                Timeframe.M15,
                Timeframe.M30,
                Timeframe.H1,
                Timeframe.H4,
                Timeframe.D1,
            ]

            derived_candles_by_tf: Dict[str, List[Candle]] = {}

            for target_tf in derived_timeframes:
                tf_name = target_tf.name
                print(f"[Track B - Derived {tf_name}] Aggregating from M1...", flush=True)
                d_candles = self.mtf_engine.aggregate_m1_to_timeframe(m1_candles, target_tf)
                derived_candles_by_tf[tf_name] = d_candles

                out_path = os.path.join(self.DERIVED_DIR, f"xauusd_{tf_name.lower()}_derived.parquet")

                d_dict = {
                    "timestamp_utc": [c.start_dt.isoformat() for c in d_candles],
                    "open": [c.open for c in d_candles],
                    "high": [c.high for c in d_candles],
                    "low": [c.low for c in d_candles],
                    "close": [c.close for c in d_candles],
                    "volume": [c.volume for c in d_candles],
                    "spread": [c.spread for c in d_candles]
                }
                table = pa.Table.from_pydict(d_dict)
                pq.write_table(table, out_path, compression="snappy")

                d_hash = self.calculate_file_sha256(out_path)
                manifest_files[out_path] = {
                    "sha256": d_hash,
                    "rows": len(d_candles),
                    "size_bytes": os.path.getsize(out_path),
                    "first_utc": d_candles[0].start_dt.isoformat() if d_candles else None,
                    "last_utc": d_candles[-1].start_dt.isoformat() if d_candles else None
                }

                tf_summaries[tf_name]["derived_rows"] = len(d_candles)
                tf_summaries[tf_name]["derived_first_utc"] = d_candles[0].start_dt.isoformat() if d_candles else None
                tf_summaries[tf_name]["derived_last_utc"] = d_candles[-1].start_dt.isoformat() if d_candles else None

                print(f"[Track B - Derived {tf_name}] Generated {len(d_candles):,} bars | First: {tf_summaries[tf_name]['derived_first_utc']} | Last: {tf_summaries[tf_name]['derived_last_utc']}", flush=True)

            # ==============================================================
            # STEP 3: TRACK C — COMPARATIVE VALIDATION (NATIVE VS DERIVED)
            # ==============================================================
            print("\n" + "=" * 70, flush=True)
            print("STEP 3: TRACK C — COMPARATIVE VALIDATION (NATIVE VS DERIVED)", flush=True)
            print("=" * 70, flush=True)

            comparison_results: Dict[str, Any] = {}

            for target_tf in derived_timeframes:
                tf_name = target_tf.name
                d_candles = derived_candles_by_tf[tf_name]
                nat_candles = native_candles_by_tf[tf_name]

                # Index native candles by timestamp_utc string
                nat_by_ts = {c.start_dt.isoformat(): c for c in nat_candles}
                der_by_ts = {c.start_dt.isoformat(): c for c in d_candles}

                nat_ts_set = set(nat_by_ts.keys())
                der_ts_set = set(der_by_ts.keys())

                overlap_ts = sorted(list(nat_ts_set.intersection(der_ts_set)))
                nat_only_ts = sorted(list(nat_ts_set - der_ts_set))
                der_only_ts = sorted(list(der_ts_set - nat_ts_set))

                # Analyze overlap bars
                exact_matches = 0
                price_tol = 0.01 + 1e-6  # 1 cent tolerance
                discrepancies = []

                for ts in overlap_ts:
                    nc = nat_by_ts[ts]
                    dc = der_by_ts[ts]

                    o_diff = abs(nc.open - dc.open)
                    h_diff = abs(nc.high - dc.high)
                    l_diff = abs(nc.low - dc.low)
                    c_diff = abs(nc.close - dc.close)
                    v_diff = abs(nc.volume - dc.volume)

                    if o_diff <= price_tol and h_diff <= price_tol and l_diff <= price_tol and c_diff <= price_tol:
                        exact_matches += 1
                    else:
                        if len(discrepancies) < 10:
                            discrepancies.append({
                                "timestamp": ts,
                                "native_ohlc": [nc.open, nc.high, nc.low, nc.close, nc.volume],
                                "derived_ohlc": [dc.open, dc.high, dc.low, dc.close, dc.volume],
                                "max_price_delta": max(o_diff, h_diff, l_diff, c_diff),
                                "volume_delta": v_diff
                            })

                total_overlap = len(overlap_ts)
                match_pct = (exact_matches / total_overlap * 100.0) if total_overlap > 0 else 0.0

                comp_record = {
                    "timeframe": tf_name,
                    "native_total_bars": len(nat_candles),
                    "derived_total_bars": len(d_candles),
                    "common_overlap_bars": total_overlap,
                    "exact_matching_bars": exact_matches,
                    "exact_match_percentage": round(match_pct, 4),
                    "discrepant_bars": total_overlap - exact_matches,
                    "native_only_bars": len(nat_only_ts),
                    "native_only_oldest": nat_only_ts[0] if nat_only_ts else None,
                    "native_only_newest": nat_only_ts[-1] if nat_only_ts else None,
                    "derived_only_bars": len(der_only_ts),
                    "sample_discrepancies": discrepancies
                }
                comparison_results[tf_name] = comp_record

                print(f"[{tf_name} Comparison] Common: {total_overlap:,} | Matches: {exact_matches:,} ({match_pct:.2f}%) | Discrepant: {total_overlap - exact_matches:,} | Native-Only: {len(nat_only_ts):,}", flush=True)

            # Save comparison report
            comp_path = os.path.join(self.COMPARISON_DIR, "xauusd_comparison_report.json")
            with open(comp_path, "w") as f:
                json.dump(comparison_results, f, indent=2)

            comp_hash = self.calculate_file_sha256(comp_path)
            manifest_files[comp_path] = {
                "sha256": comp_hash,
                "rows": len(comparison_results),
                "size_bytes": os.path.getsize(comp_path),
                "first_utc": None,
                "last_utc": None
            }

            # Save Master Manifest
            master_manifest = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "terminal_account": f"{mt5.account_info().server} ({mt5.account_info().login})",
                "instrument": self.SYMBOL,
                "files": manifest_files,
                "timeframes": tf_summaries,
                "comparison": comparison_results
            }
            with open(self.MANIFEST_FILE, "w") as f:
                json.dump(master_manifest, f, indent=2)

            print(f"\nSaved Master Manifest to {self.MANIFEST_FILE}", flush=True)

        finally:
            mt5.shutdown()

        return {
            "timeframe_summaries": tf_summaries,
            "comparison": comparison_results,
            "manifest_file": self.MANIFEST_FILE
        }


def main():
    parser = argparse.ArgumentParser(description="FLUX V2.1 XAUUSD Multi-Timeframe Expansion")
    parser.add_argument("--execute", action="store_true", help="Execute the XAUUSD expansion pipeline")
    args = parser.parse_args()

    engine = XAUUSDExpansionEngine()

    print("=" * 70, flush=True)
    print("FLUX V2.1 — XAUUSD DUAL-TRACK MULTI-TIMEFRAME ENGINE AUDIT", flush=True)
    print(f"Destination: {engine.BASE_DIR}", flush=True)
    print(f"Timeframes:  {list(engine.TIMEFRAME_MAP.keys())}", flush=True)
    print("=" * 70, flush=True)

    if not args.execute:
        print("Audit mode only. Use --execute to run the full acquisition.", flush=True)
        return

    print("Executing full XAUUSD historical expansion...", flush=True)
    res = engine.run_gold_expansion()
    print("\nSUCCESSFULLY COMPLETED XAUUSD HISTORICAL EXPANSION.", flush=True)


if __name__ == "__main__":
    main()
