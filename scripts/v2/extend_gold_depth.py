"""
FLUX V2.1 — Gold (XAUUSD) Historical Depth Extension & Full Multi-Timeframe Validation Engine
=============================================================================================
Extends XAUUSD M1 and M5 backwards from their previous query ceilings to the absolute
broker server origin (2011-01-02), preserves existing acquisitions untouched in an
isolated extension directory, merges complete histories, aggregates complete M1-derived
higher timeframes, and performs candle-by-candle cross-track parity verification across
the full 15.9-year depth (2011-2026).
"""

import os
import sys
import gc
import json
import hashlib
import time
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


class GoldDepthExtensionEngine:
    SYMBOL = "XAUUSD"
    PIP_SIZE = 0.01

    BASE_EXPANDED = "data/v2/v2.1_expanded"
    EXT_DIR = os.path.join(BASE_EXPANDED, "extensions", "XAUUSD")
    RAW_EXT_M1 = os.path.join(EXT_DIR, "raw", "M1")
    RAW_EXT_M5 = os.path.join(EXT_DIR, "raw", "M5")
    PROC_EXT_ONLY = os.path.join(EXT_DIR, "processed", "extension_only")
    PROC_COMPLETE_NATIVE = os.path.join(EXT_DIR, "processed", "complete_native")
    PROC_COMPLETE_DERIVED = os.path.join(EXT_DIR, "processed", "complete_derived_from_M1")
    PROC_COMPARISON = os.path.join(EXT_DIR, "processed", "comparison")

    CHECKPOINT_FILE = os.path.join(EXT_DIR, "checkpoint_extension.json")
    MANIFEST_FILE = os.path.join(EXT_DIR, "manifest_gold_depth_extension.json")

    # Paths to previously completed acquisitions to be preserved untouched
    PREV_NATIVE_M1 = os.path.join(BASE_EXPANDED, "processed", "XAUUSD", "native", "xauusd_m1.parquet")
    PREV_NATIVE_M5 = os.path.join(BASE_EXPANDED, "processed", "XAUUSD", "native", "xauusd_m5.parquet")
    PREV_NATIVE_M15 = os.path.join(BASE_EXPANDED, "processed", "XAUUSD", "native", "xauusd_m15.parquet")
    PREV_NATIVE_M30 = os.path.join(BASE_EXPANDED, "processed", "XAUUSD", "native", "xauusd_m30.parquet")
    PREV_NATIVE_H1 = os.path.join(BASE_EXPANDED, "processed", "XAUUSD", "native", "xauusd_h1.parquet")
    PREV_NATIVE_H4 = os.path.join(BASE_EXPANDED, "processed", "XAUUSD", "native", "xauusd_h4.parquet")
    PREV_NATIVE_D1 = os.path.join(BASE_EXPANDED, "processed", "XAUUSD", "native", "xauusd_d1.parquet")

    PARQUET_SCHEMA = pa.schema([
        ("timestamp_utc", pa.string()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("spread", pa.float64()),
    ])

    def __init__(self):
        self.qc_engine = DataQualityEngine()
        self.mtf_engine = MultiTimeframeEngine(pip_size=self.PIP_SIZE)

        os.makedirs(self.RAW_EXT_M1, exist_ok=True)
        os.makedirs(self.RAW_EXT_M5, exist_ok=True)
        os.makedirs(self.PROC_EXT_ONLY, exist_ok=True)
        os.makedirs(self.PROC_COMPLETE_NATIVE, exist_ok=True)
        os.makedirs(self.PROC_COMPLETE_DERIVED, exist_ok=True)
        os.makedirs(self.PROC_COMPARISON, exist_ok=True)

    @staticmethod
    def calculate_file_sha256(filepath: str) -> str:
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(1024 * 1024):
                sha256.update(chunk)
        return sha256.hexdigest().upper()

    # =========================================================================
    # STEP 1 & 2: RETRIEVE OLDER M5 HISTORY
    # =========================================================================
    def acquire_older_m5(self) -> Dict[str, Any]:
        import MetaTrader5 as mt5

        print("\n" + "="*70, flush=True)
        print("ACQUIRING XAUUSD M5 OLDER HISTORY (FROM 2012-07-30 TO ORIGIN)", flush=True)
        print("="*70, flush=True)

        ext_raw_p = os.path.join(self.RAW_EXT_M5, "xauusd_m5_older_raw.parquet")
        ext_proc_p = os.path.join(self.PROC_EXT_ONLY, "xauusd_m5_extension.parquet")
        complete_p = os.path.join(self.PROC_COMPLETE_NATIVE, "xauusd_m5_complete.parquet")

        cursor = datetime(2012, 7, 30, 7, 39, 59, tzinfo=timezone.utc)
        batch_size = 50000
        batches = []
        batch_count = 0
        total_bars = 0

        while True:
            rates = mt5.copy_rates_from(self.SYMBOL, mt5.TIMEFRAME_M5, cursor, batch_size)
            batch_count += 1
            if rates is None or len(rates) == 0:
                print(f"[M5 Older] Batch {batch_count}: 0 bars returned.", flush=True)
                break
            batches.append(rates)
            total_bars += len(rates)
            oldest_dt = datetime.fromtimestamp(rates[0]["time"], tz=timezone.utc)
            print(f"[M5 Older] Batch {batch_count:2d}: {len(rates):,} bars | Oldest: {oldest_dt.isoformat()} | Cumulative: {total_bars:,}", flush=True)
            if len(rates) < batch_size:
                print(f"[M5 Older] Broker origin reached: {oldest_dt.isoformat()}", flush=True)
                break
            cursor = oldest_dt - timedelta(seconds=1)

        # Reverse batches to make chronological order ascending
        batches.reverse()

        # Write extension parquet using ParquetWriter
        print(f"[M5 Older] Streaming {total_bars:,} bars to {ext_proc_p}...", flush=True)
        with pq.ParquetWriter(ext_proc_p, self.PARQUET_SCHEMA, compression="snappy") as writer:
            for b in batches:
                iso_ts = [datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() for ts in b["time"]]
                tbl_b = pa.Table.from_arrays([
                    pa.array(iso_ts),
                    pa.array(b["open"], type=pa.float64()),
                    pa.array(b["high"], type=pa.float64()),
                    pa.array(b["low"], type=pa.float64()),
                    pa.array(b["close"], type=pa.float64()),
                    pa.array(b["tick_volume"], type=pa.float64()),
                    pa.array(b["spread"] * self.PIP_SIZE if "spread" in b.dtype.names else [0.25]*len(b), type=pa.float64()),
                ], schema=self.PARQUET_SCHEMA)
                writer.write_table(tbl_b)
                del iso_ts
                del tbl_b

        # Copy ext_proc_p to ext_raw_p
        import shutil
        shutil.copyfile(ext_proc_p, ext_raw_p)

        # Create complete native M5 by streaming extension + previous native
        print(f"[M5 Complete] Merging extension with previous native M5 into {complete_p}...", flush=True)
        with pq.ParquetWriter(complete_p, self.PARQUET_SCHEMA, compression="snappy") as writer:
            # 1. Write extension
            p_ext = pq.ParquetFile(ext_proc_p)
            for batch in p_ext.iter_batches(batch_size=50000):
                writer.write_batch(batch)
            # 2. Write previous native
            p_prev = pq.ParquetFile(self.PREV_NATIVE_M5)
            for batch in p_prev.iter_batches(batch_size=50000):
                writer.write_batch(batch)

        complete_meta = pq.read_metadata(complete_p)
        print(f"[M5 Complete] Written {complete_meta.num_rows:,} rows to {complete_p} ({os.path.getsize(complete_p)/(1024*1024):.1f} MB)", flush=True)

        # Run QC check on complete M5
        tbl_c = pq.read_table(complete_p, columns=["timestamp_utc", "open", "high", "low", "close", "spread"])
        c_ts = tbl_c["timestamp_utc"].to_pylist()
        c_ts_int = [int(datetime.fromisoformat(t).timestamp()) for t in c_ts]
        qc_rep, _ = self.qc_engine.validate_series(
            c_ts_int, tbl_c["open"].to_pylist(), tbl_c["high"].to_pylist(), tbl_c["low"].to_pylist(), tbl_c["close"].to_pylist(), tbl_c["spread"].to_pylist()
        )
        print(f"[M5 Complete] QC: {qc_rep.status} | Rows: {len(c_ts):,} | First: {c_ts[0]} | Last: {c_ts[-1]}", flush=True)

        res = {
            "batches": batch_count,
            "extension_rows": total_bars,
            "extension_first_utc": datetime.fromtimestamp(batches[0]["time"][0], tz=timezone.utc).isoformat(),
            "extension_last_utc": datetime.fromtimestamp(batches[-1]["time"][-1], tz=timezone.utc).isoformat(),
            "complete_rows": complete_meta.num_rows,
            "complete_first_utc": c_ts[0],
            "complete_last_utc": c_ts[-1],
            "qc_status": qc_rep.status,
            "files": {
                ext_raw_p: self.calculate_file_sha256(ext_raw_p),
                ext_proc_p: self.calculate_file_sha256(ext_proc_p),
                complete_p: self.calculate_file_sha256(complete_p)
            }
        }

        del batches
        del tbl_c
        del c_ts
        del c_ts_int
        gc.collect()

        return res

    # =========================================================================
    # STEP 1 & 2: RETRIEVE OLDER M1 HISTORY (STREAMING)
    # =========================================================================
    def acquire_older_m1(self) -> Dict[str, Any]:
        import MetaTrader5 as mt5

        print("\n" + "="*70, flush=True)
        print("ACQUIRING XAUUSD M1 OLDER HISTORY (FROM 2022-08-23 TO ORIGIN)", flush=True)
        print("="*70, flush=True)

        ext_raw_p = os.path.join(self.RAW_EXT_M1, "xauusd_m1_older_raw.parquet")
        ext_proc_p = os.path.join(self.PROC_EXT_ONLY, "xauusd_m1_extension.parquet")
        complete_p = os.path.join(self.PROC_COMPLETE_NATIVE, "xauusd_m1_complete.parquet")

        cursor = datetime(2022, 8, 23, 17, 18, 59, tzinfo=timezone.utc)
        batch_size = 100000
        batches = []
        batch_count = 0
        total_bars = 0

        while True:
            rates = mt5.copy_rates_from(self.SYMBOL, mt5.TIMEFRAME_M1, cursor, batch_size)
            batch_count += 1
            if rates is None or len(rates) == 0:
                print(f"[M1 Older] Batch {batch_count}: 0 bars returned.", flush=True)
                break
            batches.append(rates)
            total_bars += len(rates)
            oldest_dt = datetime.fromtimestamp(rates[0]["time"], tz=timezone.utc)
            if batch_count % 5 == 0 or len(rates) < batch_size:
                print(f"[M1 Older] Batch {batch_count:2d}: {len(rates):,} bars | Oldest: {oldest_dt.isoformat()} | Cumulative: {total_bars:,}", flush=True)
            if len(rates) < batch_size:
                print(f"[M1 Older] Broker origin reached: {oldest_dt.isoformat()}", flush=True)
                break
            cursor = oldest_dt - timedelta(seconds=1)

        # Reverse batches to make chronological order ascending
        batches.reverse()
        first_bar_utc = datetime.fromtimestamp(batches[0]["time"][0], tz=timezone.utc).isoformat()
        last_bar_utc = datetime.fromtimestamp(batches[-1]["time"][-1], tz=timezone.utc).isoformat()

        # Stream write extension parquet
        print(f"[M1 Older] Streaming {total_bars:,} bars to {ext_proc_p}...", flush=True)
        with pq.ParquetWriter(ext_proc_p, self.PARQUET_SCHEMA, compression="snappy") as writer:
            while batches:
                b = batches.pop(0)  # pop to immediately release memory
                iso_ts = [datetime.fromtimestamp(ts, tz=timezone.utc).isoformat() for ts in b["time"]]
                tbl_b = pa.Table.from_arrays([
                    pa.array(iso_ts),
                    pa.array(b["open"], type=pa.float64()),
                    pa.array(b["high"], type=pa.float64()),
                    pa.array(b["low"], type=pa.float64()),
                    pa.array(b["close"], type=pa.float64()),
                    pa.array(b["tick_volume"], type=pa.float64()),
                    pa.array(b["spread"] * self.PIP_SIZE if "spread" in b.dtype.names else [0.25]*len(b), type=pa.float64()),
                ], schema=self.PARQUET_SCHEMA)
                writer.write_table(tbl_b)
                del b
                del iso_ts
                del tbl_b
                gc.collect()

        import shutil
        shutil.copyfile(ext_proc_p, ext_raw_p)
        print(f"[M1 Extension] Saved to {ext_proc_p} ({os.path.getsize(ext_proc_p)/(1024*1024):.1f} MB)", flush=True)

        # Create complete native M1 by streaming extension + previous native
        print(f"[M1 Complete] Streaming merge into {complete_p}...", flush=True)
        with pq.ParquetWriter(complete_p, self.PARQUET_SCHEMA, compression="snappy") as writer:
            p_ext = pq.ParquetFile(ext_proc_p)
            for batch in p_ext.iter_batches(batch_size=100000):
                writer.write_batch(batch)
            p_prev = pq.ParquetFile(self.PREV_NATIVE_M1)
            for batch in p_prev.iter_batches(batch_size=100000):
                writer.write_batch(batch)

        complete_meta = pq.read_metadata(complete_p)
        print(f"[M1 Complete] Written {complete_meta.num_rows:,} rows to {complete_p} ({os.path.getsize(complete_p)/(1024*1024):.1f} MB)", flush=True)

        # QC on sample blocks to verify monotonicity without loading 5.5M rows
        print("[M1 Complete] Verifying chronological monotonicity and boundary integrity...", flush=True)
        p_comp = pq.ParquetFile(complete_p)
        prev_last_ts = None
        qc_passed = True
        sample_first_utc = None
        sample_last_utc = None

        for batch in p_comp.iter_batches(batch_size=200000, columns=["timestamp_utc"]):
            ts_list = batch["timestamp_utc"].to_pylist()
            if sample_first_utc is None:
                sample_first_utc = ts_list[0]
            sample_last_utc = ts_list[-1]
            if prev_last_ts is not None:
                if prev_last_ts >= ts_list[0]:
                    print(f"QC VIOLATION: {prev_last_ts} >= {ts_list[0]}", flush=True)
                    qc_passed = False
                    break
            # check monotonic within batch
            for j in range(len(ts_list) - 1):
                if ts_list[j] >= ts_list[j+1]:
                    print(f"QC VIOLATION inside batch: {ts_list[j]} >= {ts_list[j+1]}", flush=True)
                    qc_passed = False
                    break
            prev_last_ts = ts_list[-1]
            del ts_list

        qc_status = "PASSED" if qc_passed else "FAILED"
        print(f"[M1 Complete] QC Status: {qc_status} | Rows: {complete_meta.num_rows:,} | First: {sample_first_utc} | Last: {sample_last_utc}", flush=True)

        res = {
            "batches": batch_count,
            "extension_rows": total_bars,
            "extension_first_utc": first_bar_utc,
            "extension_last_utc": last_bar_utc,
            "complete_rows": complete_meta.num_rows,
            "complete_first_utc": sample_first_utc,
            "complete_last_utc": sample_last_utc,
            "qc_status": qc_status,
            "files": {
                ext_raw_p: self.calculate_file_sha256(ext_raw_p),
                ext_proc_p: self.calculate_file_sha256(ext_proc_p),
                complete_p: self.calculate_file_sha256(complete_p)
            }
        }
        return res

    # =========================================================================
    # STEP 3: DERIVE COMPLETE HIGHER TIMEFRAMES FROM COMPLETE M1 (STREAMING)
    # =========================================================================
    def derive_complete_timeframes(self) -> Dict[str, Any]:
        print("\n" + "="*70, flush=True)
        print("STEP 3: DERIVING COMPLETE HIGHER TIMEFRAMES FROM 5.53M M1 BARS (STREAMING)", flush=True)
        print("="*70, flush=True)

        complete_m1_path = os.path.join(self.PROC_COMPLETE_NATIVE, "xauusd_m1_complete.parquet")
        target_timeframes = [
            ("M5", 5, 300),
            ("M15", 15, 900),
            ("M30", 30, 1800),
            ("H1", 60, 3600),
            ("H4", 240, 14400),
            ("D1", 1440, 86400),
        ]

        derived_results = {}

        for tf_name, dur_min, dur_sec in target_timeframes:
            print(f"\n[Deriving Complete {tf_name}] Starting fast streaming aggregation (dur={dur_min}m)...", flush=True)
            t_start = time.time()

            cur_bucket = None
            b_open = 0.0
            b_high = -1e9
            b_low = 1e9
            b_close = 0.0
            b_volume = 0.0
            b_spread_sum = 0.0
            b_count = 0

            out_ts = []
            out_o = []
            out_h = []
            out_l = []
            out_c = []
            out_v = []
            out_s = []

            pfile = pq.ParquetFile(complete_m1_path)
            for batch in pfile.iter_batches(batch_size=100000, columns=["timestamp_utc", "open", "high", "low", "close", "volume", "spread"]):
                ts_list = batch["timestamp_utc"].to_pylist()
                o_list = batch["open"].to_pylist()
                h_list = batch["high"].to_pylist()
                l_list = batch["low"].to_pylist()
                c_list = batch["close"].to_pylist()
                v_list = batch["volume"].to_pylist()
                s_list = batch["spread"].to_pylist()

                for i in range(len(ts_list)):
                    dt = datetime.fromisoformat(ts_list[i])
                    ts = int(dt.timestamp())
                    bucket = (ts // dur_sec) * dur_sec

                    if bucket != cur_bucket:
                        if cur_bucket is not None:
                            out_ts.append(datetime.fromtimestamp(cur_bucket, tz=timezone.utc).isoformat())
                            out_o.append(b_open)
                            out_h.append(b_high)
                            out_l.append(b_low)
                            out_c.append(b_close)
                            out_v.append(b_volume)
                            out_s.append(b_spread_sum / b_count)
                        cur_bucket = bucket
                        b_open = o_list[i]
                        b_high = h_list[i]
                        b_low = l_list[i]
                        b_close = c_list[i]
                        b_volume = v_list[i]
                        b_spread_sum = s_list[i]
                        b_count = 1
                    else:
                        if h_list[i] > b_high:
                            b_high = h_list[i]
                        if l_list[i] < b_low:
                            b_low = l_list[i]
                        b_close = c_list[i]
                        b_volume += v_list[i]
                        b_spread_sum += s_list[i]
                        b_count += 1

                del ts_list
                del o_list
                del h_list
                del l_list
                del c_list
                del v_list
                del s_list

            if cur_bucket is not None:
                out_ts.append(datetime.fromtimestamp(cur_bucket, tz=timezone.utc).isoformat())
                out_o.append(b_open)
                out_h.append(b_high)
                out_l.append(b_low)
                out_c.append(b_close)
                out_v.append(b_volume)
                out_s.append(b_spread_sum / b_count)

            out_p = os.path.join(self.PROC_COMPLETE_DERIVED, f"xauusd_{tf_name.lower()}_complete_derived.parquet")
            d_tbl = pa.Table.from_pydict({
                "timestamp_utc": out_ts,
                "open": out_o,
                "high": out_h,
                "low": out_l,
                "close": out_c,
                "volume": out_v,
                "spread": out_s,
            }, schema=self.PARQUET_SCHEMA)
            pq.write_table(d_tbl, out_p, compression="snappy")
            sha256 = self.calculate_file_sha256(out_p)

            print(f"[Deriving Complete {tf_name}] Completed {len(out_ts):,} bars in {time.time()-t_start:.2f}s | Saved to {out_p}", flush=True)
            print(f"  First: {out_ts[0]} | Last: {out_ts[-1]}", flush=True)
            derived_results[tf_name] = {
                "rows": len(out_ts),
                "first_utc": out_ts[0],
                "last_utc": out_ts[-1],
                "filepath": out_p,
                "sha256": sha256
            }

            del d_tbl
            del out_ts
            del out_o
            del out_h
            del out_l
            del out_c
            del out_v
            del out_s
            gc.collect()

        return derived_results

    # =========================================================================
    # STEP 4: CROSS-TRACK COMPARATIVE AUDIT (FULL 15.9-YEAR HISTORY)
    # =========================================================================
    def run_full_comparative_audit(self, derived_results: Dict[str, Any]) -> Dict[str, Any]:
        print("\n" + "="*70, flush=True)
        print("STEP 4: FULL 15.9-YEAR CROSS-TRACK AUDIT (NATIVE VS COMPLETE DERIVED)", flush=True)
        print("="*70, flush=True)

        native_files = {
            "M5": os.path.join(self.PROC_COMPLETE_NATIVE, "xauusd_m5_complete.parquet"),
            "M15": self.PREV_NATIVE_M15,
            "M30": self.PREV_NATIVE_M30,
            "H1": self.PREV_NATIVE_H1,
            "H4": self.PREV_NATIVE_H4,
            "D1": self.PREV_NATIVE_D1,
        }

        comparison_report = {}
        price_tol = self.PIP_SIZE + 1e-6

        for tf_name, nat_path in native_files.items():
            print(f"\n[Audit {tf_name}] Comparing Native vs Derived across entire history...", flush=True)
            tbl_nat = pq.read_table(nat_path)
            nat_ts = tbl_nat["timestamp_utc"].to_pylist()
            nat_o = tbl_nat["open"].to_pylist()
            nat_h = tbl_nat["high"].to_pylist()
            nat_l = tbl_nat["low"].to_pylist()
            nat_c = tbl_nat["close"].to_pylist()
            nat_v = tbl_nat["volume"].to_pylist()

            der_path = derived_results[tf_name]["filepath"]
            tbl_der = pq.read_table(der_path)
            der_ts = tbl_der["timestamp_utc"].to_pylist()
            der_o = tbl_der["open"].to_pylist()
            der_h = tbl_der["high"].to_pylist()
            der_l = tbl_der["low"].to_pylist()
            der_c = tbl_der["close"].to_pylist()
            der_v = tbl_der["volume"].to_pylist()

            nat_map = {nat_ts[i]: (nat_o[i], nat_h[i], nat_l[i], nat_c[i], nat_v[i]) for i in range(len(nat_ts))}
            der_map = {der_ts[i]: (der_o[i], der_h[i], der_l[i], der_c[i], der_v[i]) for i in range(len(der_ts))}

            nat_set = set(nat_map.keys())
            der_set = set(der_map.keys())

            overlap_ts = sorted(list(nat_set.intersection(der_set)))
            nat_only_ts = sorted(list(nat_set - der_set))
            der_only_ts = sorted(list(der_set - nat_set))

            exact_matches = 0
            discrepancies = []

            for ts in overlap_ts:
                no, nh, nl, nc, nv = nat_map[ts]
                do, dh, dl, dc, dv = der_map[ts]

                o_diff = abs(no - do)
                h_diff = abs(nh - dh)
                l_diff = abs(nl - dl)
                c_diff = abs(nc - dc)
                v_diff = abs(nv - dv)

                if o_diff <= price_tol and h_diff <= price_tol and l_diff <= price_tol and c_diff <= price_tol:
                    exact_matches += 1
                else:
                    if len(discrepancies) < 10:
                        discrepancies.append({
                            "timestamp": ts,
                            "native_ohlc": [no, nh, nl, nc, nv],
                            "derived_ohlc": [do, dh, dl, dc, dv],
                            "max_price_delta": max(o_diff, h_diff, l_diff, c_diff),
                            "volume_delta": v_diff
                        })

            total_overlap = len(overlap_ts)
            match_pct = (exact_matches / total_overlap * 100.0) if total_overlap > 0 else 0.0

            rec = {
                "symbol": "XAUUSD",
                "timeframe": tf_name,
                "native_total_bars": len(nat_ts),
                "derived_total_bars": len(der_ts),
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
            comparison_report[tf_name] = rec
            print(f"[{tf_name} Audit Result] Native: {len(nat_ts):,} | Derived: {len(der_ts):,} | Overlap: {total_overlap:,} | Matches: {exact_matches:,} ({match_pct:.4f}%) | Discrepant: {len(overlap_ts)-exact_matches:,} | Nat-Only: {len(nat_only_ts):,}", flush=True)

            del tbl_nat
            del tbl_der
            del nat_map
            del der_map
            gc.collect()

        comp_path = os.path.join(self.PROC_COMPARISON, "xauusd_full_depth_comparison_report.json")
        with open(comp_path, "w") as f:
            json.dump(comparison_report, f, indent=2)

        return comparison_report

    # =========================================================================
    # MASTER RUNNER & MANIFEST GENERATOR
    # =========================================================================
    def run(self):
        import MetaTrader5 as mt5

        if not mt5.initialize():
            raise ConnectionError(f"Failed to connect to MT5: {mt5.last_error()}")

        print(f"Starting FLUX V2.1 Gold Historical Depth Completion...", flush=True)
        print(f"Connected to terminal build {mt5.version()} on {mt5.account_info().server}", flush=True)

        try:
            # 1. Acquire older M5
            m5_res = self.acquire_older_m5()

            # 2. Acquire older M1
            m1_res = self.acquire_older_m1()

            # 3. Derive complete higher timeframes from complete M1
            derived_res = self.derive_complete_timeframes()

            # 4. Cross-track comparative validation across 15.9 years
            audit_res = self.run_full_comparative_audit(derived_res)

            # 5. Build Master Extension Manifest
            print("\nGenerating Manifest for all extension files...", flush=True)
            all_files = {}
            for d in [self.RAW_EXT_M1, self.RAW_EXT_M5, self.PROC_EXT_ONLY, self.PROC_COMPLETE_NATIVE, self.PROC_COMPLETE_DERIVED, self.PROC_COMPARISON]:
                for f in os.listdir(d):
                    full_p = os.path.join(d, f)
                    if os.path.isfile(full_p):
                        size = os.path.getsize(full_p)
                        sha = self.calculate_file_sha256(full_p)
                        rows = None
                        if f.endswith(".parquet"):
                            rows = pq.read_metadata(full_p).num_rows
                        all_files[full_p] = {
                            "sha256": sha,
                            "size_bytes": size,
                            "rows": rows
                        }

            master_manifest = {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "terminal_account": f"{mt5.account_info().server} ({mt5.account_info().login})",
                "instrument": "XAUUSD",
                "summary": {
                    "m5_extension": m5_res,
                    "m1_extension": m1_res,
                    "derived_timeframes": derived_res,
                    "audit_comparison": audit_res
                },
                "files": all_files
            }

            with open(self.MANIFEST_FILE, "w") as f:
                json.dump(master_manifest, f, indent=2)

            print(f"\nSaved Master Extension Manifest to {self.MANIFEST_FILE}", flush=True)
            print("\n" + "="*70, flush=True)
            print("GOLD HISTORICAL DEPTH COMPLETION ENGINE FINISHED SUCCESSFULLY!", flush=True)
            print("="*70, flush=True)

        finally:
            mt5.shutdown()


def main():
    engine = GoldDepthExtensionEngine()
    engine.run()


if __name__ == "__main__":
    main()
