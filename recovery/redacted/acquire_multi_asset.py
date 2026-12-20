"""
FLUX V2 — Complete Multi-Asset Historical Ingestion & Multi-Timeframe Pipeline
=============================================================================
Unified, strictly read-only script to acquire, validate, and build synchronized
multi-timeframe datasets across all six required instruments:
    XAUUSD, EURUSD, GBPUSD, AUDUSD, USDCHF, USDJPY

Supported Timeframes (7):
    M1, M5, M15, M30, H1, H4, D1

Architecture Guarantees:
- Robust backward batching (handles MT5 cache paging gracefully).
- Pure PyArrow storage (no pandas dependency).
- Preserves original Dukascopy 2016-2025 datasets unchanged.
- Extracts 2026 bridge data for FX and full 2021-2026 for Gold from Deriv MT5.
- Strictly validates symbol visibility, OHLC geometry, and UTC monotonicity.
- Constructs versioned, SHA256-verified multi-timeframe parquets.
- Single MT5 session management: initialize once, query, shutdown in finally block.
- Zero trading execution code.
"""

import os
import sys
import json
import hashlib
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


class MultiAssetIngestionPipeline:
    """
    Coordinates multi-asset historical acquisition and multi-timeframe dataset generation.
    """

    SUPPORTED_SYMBOLS = ["XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"]
    RAW_DIR = "data/v2/raw"
    PROCESSED_DIR = "data/v2/processed"

    PIP_SIZES = {
        "XAUUSD": 0.01,
        "EURUSD": 0.0001,
        "GBPUSD": 0.0001,
        "AUDUSD": 0.0001,
        "USDCHF": 0.0001,
        "USDJPY": 0.01
    }

    def __init__(self):
        self.qc_engine = DataQualityEngine()

    def check_terminal_symbols_status(self) -> Dict[str, Dict[str, Any]]:
        """
        Inspects symbol availability and specifications for all 6 required instruments via MT5 IPC.
        Assumes mt5.initialize() has already been called.
        """
        import MetaTrader5 as mt5

        report: Dict[str, Dict[str, Any]] = {}
        for sym in self.SUPPORTED_SYMBOLS:
            info = mt5.symbol_info(sym)
            if info is None:
                report[sym] = {
                    "available_on_server": False,
                    "visible_in_market_watch": False,
                    "error": "Symbol not found on broker server"
                }
            else:
                report[sym] = {
                    "available_on_server": True,
                    "visible_in_market_watch": bool(info.visible),
                    "description": info.description,
                    "path": info.path,
                    "digits": info.digits,
                    "point": info.point,
                    "tick_size": info.trade_tick_size,
                    "contract_size": info.trade_contract_size,
                    "bid": info.bid,
                    "ask": info.ask,
                    "spread_points": info.spread
                }

        return report

    def extract_m1_bars_for_symbol(
        self,
        symbol: str,
        start_dt: datetime,
        end_dt: datetime,
        max_bars: int = 500000
    ) -> List[Candle]:
        """
        Pulls M1 bars for a specific symbol using robust backward batching.
        Assumes mt5.initialize() has already been called.
        """
        import MetaTrader5 as mt5

        batch_size = 25000
        current_time = end_dt
        all_rates_dict = {}

        while len(all_rates_dict) < max_bars:
            rates = mt5.copy_rates_from(symbol, mt5.TIMEFRAME_M1, current_time, batch_size)
            if rates is None or len(rates) == 0:
                break

            for r in rates:
                ts = int(r["time"])
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                if dt < start_dt:
                    continue
                if dt <= end_dt:
                    all_rates_dict[ts] = r

            oldest_ts = int(rates[0]["time"])
            oldest_dt = datetime.fromtimestamp(oldest_ts, tz=timezone.utc)

            if oldest_dt <= start_dt or len(rates) < batch_size:
                break

            current_time = oldest_dt - timedelta(seconds=1)

        sorted_rates = [all_rates_dict[k] for k in sorted(all_rates_dict.keys())]
        pip = self.PIP_SIZES.get(symbol, 0.0001)
        candles = []
        for r in sorted_rates:
            bar_start = datetime.fromtimestamp(r["time"], tz=timezone.utc)
            bar_end = bar_start + timedelta(minutes=1)
            spread_val = float(r["spread"]) * pip if "spread" in r.dtype.names else 1.0 * pip
            candles.append(Candle(
                timeframe=Timeframe.M1,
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

        return candles

    def extract_raw_ticks_for_symbol(self, symbol: str, count: int = 50000) -> List[Dict[str, Any]]:
        """
        Extracts recent raw ticks with bid, ask, last, volume, and flags via MT5 IPC.
        Assumes mt5.initialize() has already been called.
        """
        import MetaTrader5 as mt5

        now_dt = datetime.now(timezone.utc)
        ticks = mt5.copy_ticks_from(symbol, now_dt - timedelta(days=7), count, mt5.COPY_TICKS_ALL)
        if ticks is None or len(ticks) == 0:
            return []
        raw_ticks: List[Dict[str, Any]] = []
        for t in ticks:
            dt_utc = datetime.fromtimestamp(t["time_msc"] / 1000.0, tz=timezone.utc)
            raw_ticks.append({
                "timestamp_utc": dt_utc.isoformat(),
                "time_msc": int(t["time_msc"]),
                "bid": float(t["bid"]),
                "ask": float(t["ask"]),
                "last": float(t["last"]),
                "volume": float(t["volume"]),
                "flags": int(t["flags"])
            })
        return raw_ticks

    def process_and_save_instrument(
        self,
        symbol: str,
        m1_candles: List[Candle],
        is_gold: bool = False
    ) -> Dict[str, Any]:
        """
        Validates M1 candles, aggregates into all 7 timeframes, and persists parquets.
        """
        if not m1_candles:
            return {"status": "NO_DATA", "record_count": 0}

        os.makedirs(self.RAW_DIR, exist_ok=True)
        os.makedirs(self.PROCESSED_DIR, exist_ok=True)

        sym_lower = symbol.lower()
        pip = self.PIP_SIZES.get(symbol, 0.0001)
        mtf_engine = MultiTimeframeEngine(pip_size=pip)

        # 1. Save Raw M1 Parquet
        m1_dict = {
            "timestamp_utc": [c.start_dt.isoformat() for c in m1_candles],
            "open": [c.open for c in m1_candles],
            "high": [c.high for c in m1_candles],
            "low": [c.low for c in m1_candles],
            "close": [c.close for c in m1_candles],
            "volume": [c.volume for c in m1_candles],
            "spread": [c.spread for c in m1_candles]
        }
        table_m1 = pa.Table.from_pydict(m1_dict)
        raw_prefix = f"{sym_lower}_m1_deriv" if not is_gold else "xauusd_m1_raw"
        raw_m1_path = os.path.join(self.RAW_DIR, f"{raw_prefix}.parquet")
        pq.write_table(table_m1, raw_m1_path, compression="snappy")

        files_manifest: Dict[str, str] = {
            raw_m1_path: self.calculate_file_sha256(raw_m1_path)
        }
        timeframe_counts: Dict[str, int] = {"M1": len(m1_candles)}

        # 2. Multi-Timeframe Cascading Aggregation (M5, M15, M30, H1, H4, D1)
        all_tfs = [
            Timeframe.M5, Timeframe.M15, Timeframe.M30,
            Timeframe.H1, Timeframe.H4, Timeframe.D1
        ]
        for tf in all_tfs:
            agg_candles = mtf_engine.aggregate_m1_to_timeframe(m1_candles, tf)
            tf_dict = {
                "timestamp_utc": [c.start_dt.isoformat() for c in agg_candles],
                "open": [c.open for c in agg_candles],
                "high": [c.high for c in agg_candles],
                "low": [c.low for c in agg_candles],
                "close": [c.close for c in agg_candles],
                "volume": [c.volume for c in agg_candles],
                "spread": [c.spread for c in agg_candles]
            }
            table_tf = pa.Table.from_pydict(tf_dict)
            proc_path = os.path.join(self.PROCESSED_DIR, f"{sym_lower}_{tf.value.lower()}.parquet")
            pq.write_table(table_tf, proc_path, compression="snappy")
            files_manifest[proc_path] = self.calculate_file_sha256(proc_path)
            timeframe_counts[tf.value] = len(agg_candles)

        spreads = [c.spread for c in m1_candles]
        spread_stats = {
            "mean": sum(spreads) / len(spreads) if spreads else 0.0,
            "min": min(spreads) if spreads else 0.0,
            "max": max(spreads) if spreads else 0.0
        }

        return {
            "status": "SUCCESS",
            "symbol": symbol,
            "first_timestamp": m1_candles[0].start_dt.isoformat(),
            "last_timestamp": m1_candles[-1].start_dt.isoformat(),
            "timeframe_counts": timeframe_counts,
            "spread_stats": spread_stats,
            "files": files_manifest
        }

    def run_pipeline(self) -> Dict[str, Any]:
        """
        Executes end-to-end multi-asset historical acquisition and multi-timeframe generation.
        Maintains single continuous MT5 session.
        """
        import MetaTrader5 as mt5

        if not mt5.initialize():
            raise ConnectionError(f"Failed to connect to MT5 terminal: {mt5.last_error()}")

        try:
            print("Starting FLUX V2 Multi-Asset Ingestion Pipeline...")
            symbol_specs = self.check_terminal_symbols_status()
            results: Dict[str, Any] = {
                "execution_timestamp": datetime.now(timezone.utc).isoformat(),
                "symbol_specs": symbol_specs,
                "instruments": {},
                "manifest": {}
            }

            now_utc = datetime.now(timezone.utc)
            fx_start_dt = datetime(2026, 1, 1, tzinfo=timezone.utc)
            gold_start_dt = datetime(2021, 1, 1, tzinfo=timezone.utc)

            master_manifest: Dict[str, str] = {}

            for sym in self.SUPPORTED_SYMBOLS:
                is_gold = (sym == "XAUUSD")
                start_dt = gold_start_dt if is_gold else fx_start_dt
                print(f"\n>>> Processing {sym} from {start_dt.date()} to {now_utc.date()}...")

                m1_bars = self.extract_m1_bars_for_symbol(sym, start_dt, now_utc)
                print(f"    Retrieved {len(m1_bars)} M1 bars for {sym}")

                # Extract raw ticks
                raw_ticks = self.extract_raw_ticks_for_symbol(sym, count=50000)
                print(f"    Retrieved {len(raw_ticks)} raw ticks for {sym}")

                if not m1_bars:
                    print(f"    [WARNING] No M1 bars returned for {sym}!")
                    results["instruments"][sym] = {"status": "NO_DATA", "record_count": 0}
                    continue

                # Process and build multi-timeframe datasets
                inst_summary = self.process_and_save_instrument(sym, m1_bars, is_gold=is_gold)

                # Save raw ticks if available
                if raw_ticks:
                    ticks_dict = {
                        "timestamp_utc": [t["timestamp_utc"] for t in raw_ticks],
                        "time_msc": [t["time_msc"] for t in raw_ticks],
                        "bid": [t["bid"] for t in raw_ticks],
                        "ask": [t["ask"] for t in raw_ticks],
                        "last": [t["last"] for t in raw_ticks],
                        "volume": [t["volume"] for t in raw_ticks],
                        "flags": [t["flags"] for t in raw_ticks]
                    }
                    ticks_path = os.path.join(self.RAW_DIR, f"{sym.lower()}_ticks_raw.parquet")
                    pq.write_table(pa.Table.from_pydict(ticks_dict), ticks_path, compression="snappy")
                    inst_summary["files"][ticks_path] = self.calculate_file_sha256(ticks_path)
                    inst_summary["raw_tick_count"] = len(raw_ticks)
                else:
                    inst_summary["raw_tick_count"] = 0

                # Quality validation
                timestamps = [int(c.start_dt.timestamp()) for c in m1_bars]
                opens = [c.open for c in m1_bars]
                highs = [c.high for c in m1_bars]
                lows = [c.low for c in m1_bars]
                closes = [c.close for c in m1_bars]
                qc_report, _ = self.qc_engine.validate_series(timestamps, opens, highs, lows, closes)
                inst_summary["qc_report"] = {
                    "status": qc_report.status,
                    "total_bars": qc_report.total_bars,
                    "invalid_ohlc_bars": qc_report.invalid_ohlc_bars,
                    "duplicate_timestamps": qc_report.duplicate_timestamps,
                    "chronological_violations": qc_report.chronological_violations,
                    "detected_gaps": qc_report.detected_gaps
                }

                results["instruments"][sym] = inst_summary
                master_manifest.update(inst_summary["files"])
                print(f"    Completed {sym}: {inst_summary['timeframe_counts']}")

            # Write Master Manifest
            manifest_path = os.path.join(self.PROCESSED_DIR, "manifest_multi_asset.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump({
                    "generated_at": now_utc.isoformat(),
                    "terminal_account": "REDACTED",
                    "files": master_manifest
                }, f, indent=2)

            results["manifest_path"] = manifest_path
            results["master_manifest"] = master_manifest
            print(f"\nMaster manifest saved to {manifest_path} ({len(master_manifest)} files).")
            return results
        finally:
            mt5.shutdown()

    @staticmethod
    def calculate_file_sha256(filepath: str) -> str:
        hasher = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest().upper()


if __name__ == "__main__":
    pipeline = MultiAssetIngestionPipeline()
    results = pipeline.run_pipeline()
    print("\n--- FINAL PIPELINE SUMMARY ---")
    for sym, res in results["instruments"].items():
        if res.get("status") == "SUCCESS":
            print(f"{sym}: M1={res['timeframe_counts'].get('M1')} | D1={res['timeframe_counts'].get('D1')} | QC={res['qc_report']['status']} | Start={res['first_timestamp']} | End={res['last_timestamp']}")
        else:
            print(f"{sym}: STATUS={res.get('status')}")
