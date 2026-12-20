"""
FLUX V2.1 — Pagination Defect Remediation Regression Test Suite
==============================================================
Validates:
1. Full batch where one forming candle is removed (Demonstrates B -> B-1 does NOT terminate).
2. Genuinely partial broker response (Terminates correctly).
3. Empty response with retry exhaustion (Terminates correctly).
4. Temporary empty response with successful retry (Does NOT terminate prematurely).
5. Duplicate boundary timestamps between batches (Deduplicates correctly).
6. Cursor that fails to move backward (Detects non-progressing cursor).
7. Response containing only a forming candle (Adjusts cursor and continues).
8. Final partial batch reaching the historical boundary.
"""

import os
import sys
import tempfile
import types
import unittest
from datetime import datetime, timezone, timedelta
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from scripts.v2.acquire_fx_expanded import FXExpansionEngine, paginate_rates_backwards


class MockMT5Rates:
    @staticmethod
    def make_rates(timestamps, o=1.0, h=1.1, l=0.9, c=1.0, vol=100.0, spread=1.0):
        # Structured numpy array mimicking MT5 rates
        dtype = [
            ("time", "<i8"),
            ("open", "<f8"),
            ("high", "<f8"),
            ("low", "<f8"),
            ("close", "<f8"),
            ("tick_volume", "<f8"),
            ("spread", "<i4"),
            ("real_volume", "<i8"),
        ]
        arr = np.zeros(len(timestamps), dtype=dtype)
        for i, ts in enumerate(timestamps):
            arr[i]["time"] = int(ts)
            arr[i]["open"] = o
            arr[i]["high"] = h
            arr[i]["low"] = l
            arr[i]["close"] = c
            arr[i]["tick_volume"] = vol
            arr[i]["spread"] = spread
        return arr


def run_pagination_simulation(
    mock_responses,
    batch_size,
    timeframe_minutes=1,
    now_utc=None,
    max_retries=3,
    copy_rates_range_fn=None,
    initial_oldest_ts=None,
    drop_forming=True,
):
    """Run production paginate_rates_backwards against deterministic mock MT5 responses."""
    if now_utc is None:
        now_utc = datetime(2026, 11, 23, 12, 0, 0, tzinfo=timezone.utc)

    state = {"idx": 0}

    def mock_copy_rates_from(symbol, tf_enum, cursor_dt, count):
        if state["idx"] < len(mock_responses):
            resp = mock_responses[state["idx"]]
            state["idx"] += 1
            return resp
        return None

    return paginate_rates_backwards(
        copy_rates_from_fn=mock_copy_rates_from,
        copy_rates_range_fn=copy_rates_range_fn,
        symbol="EURUSD",
        tf_name=f"M{timeframe_minutes}",
        mt5_tf_enum=1,
        cursor_dt=now_utc,
        batch_size=batch_size,
        dur_td=timedelta(minutes=timeframe_minutes),
        now_utc=now_utc,
        drop_forming=drop_forming,
        initial_oldest_ts=initial_oldest_ts,
        max_retries=max_retries,
        retry_delay_sec=0.0,
    )


class TestPaginationRemediation(unittest.TestCase):

    def test_01_full_batch_trimmed_does_not_terminate(self):
        """
        Critical regression: When batch 1 has batch_size bars and 1 forming candle is dropped,
        pagination MUST continue to batch 2.
        """
        B = 100
        now_ts = 1000000
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        
        # Batch 1: 100 bars, ending with forming bar at now_ts
        b1_ts = [now_ts - (B - 1 - i) * 60 for i in range(B)]
        r1 = MockMT5Rates.make_rates(b1_ts)

        # Batch 2: 100 older bars
        oldest_b1 = b1_ts[0]
        b2_ts = [oldest_b1 - (B - i) * 60 for i in range(B)]
        r2 = MockMT5Rates.make_rates(b2_ts)

        # Batch 3: 50 bars (partial batch -> real origin)
        oldest_b2 = b2_ts[0]
        b3_ts = [oldest_b2 - (50 - i) * 60 for i in range(50)]
        r3 = MockMT5Rates.make_rates(b3_ts)

        res = run_pagination_simulation([r1, r2, r3], batch_size=B, now_utc=now_dt)

        self.assertEqual(res["reason"], "PARTIAL_BATCH_ORIGIN_REACHED")
        self.assertEqual(res["batch_count"], 3)
        # Expected bars: (100 - 1) + 100 + 50 = 249 bars
        self.assertEqual(res["total_bars"], 249)

    def test_02_genuinely_partial_broker_response(self):
        """
        When broker returns fewer than batch_size on batch 1, it terminates cleanly.
        """
        B = 100
        now_ts = 1000000
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        # 40 completed bars (not forming)
        b1_ts = [now_ts - 3600 - (40 - i) * 60 for i in range(40)]
        r1 = MockMT5Rates.make_rates(b1_ts)

        res = run_pagination_simulation([r1], batch_size=B, now_utc=now_dt)
        self.assertEqual(res["reason"], "PARTIAL_BATCH_ORIGIN_REACHED")
        self.assertEqual(res["batch_count"], 1)
        self.assertEqual(res["total_bars"], 40)

    def test_03_empty_response_exhausts_retries(self):
        """
        When broker returns 0 bars across all retries, terminates with BROKER_ORIGIN_EXHAUSTED.
        """
        res = run_pagination_simulation([None, None, None, None], batch_size=100, max_retries=3)
        self.assertEqual(res["reason"], "BROKER_ORIGIN_EXHAUSTED")
        self.assertEqual(res["total_bars"], 0)

    def test_04_temporary_empty_response_with_retry_recovery(self):
        """
        When broker returns 0 bars initially, but recovers on retry 2.
        """
        B = 50
        now_ts = 1000000
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        b_ts = [now_ts - 3600 - (30 - i) * 60 for i in range(30)]
        r_valid = MockMT5Rates.make_rates(b_ts)

        # Call 1: None, Call 2 (retry 1): None, Call 3 (retry 2): r_valid
        res = run_pagination_simulation([None, None, r_valid], batch_size=B, now_utc=now_dt, max_retries=3)
        self.assertEqual(res["reason"], "PARTIAL_BATCH_ORIGIN_REACHED")
        self.assertEqual(res["total_bars"], 30)

    def test_05_duplicate_boundary_timestamps_deduplicated(self):
        """
        When adjacent batches return overlapping timestamps at the seam,
        duplicates are filtered out seamlessly.
        """
        B = 10
        now_ts = 1000000
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        b1_ts = [now_ts - 3600 - (B - i) * 60 for i in range(B)]  # 10 bars
        r1 = MockMT5Rates.make_rates(b1_ts)

        # Batch 2 overlaps by 2 bars with batch 1
        oldest_b1 = b1_ts[0]
        # Include oldest_b1 and oldest_b1 + 60 in batch 2
        b2_ts = [oldest_b1 - 4 * 60, oldest_b1 - 3 * 60, oldest_b1 - 2 * 60, oldest_b1 - 60, oldest_b1]
        r2 = MockMT5Rates.make_rates(b2_ts)

        res = run_pagination_simulation([r1, r2], batch_size=B, now_utc=now_dt)
        self.assertEqual(res["reason"], "PARTIAL_BATCH_ORIGIN_REACHED")
        # 10 bars from b1 + 4 non-overlapping bars from b2 (the bar at oldest_b1 was dropped)
        self.assertEqual(res["total_bars"], 14)

    def test_06_non_progressing_cursor_detected(self):
        """
        If broker repeatedly returns the same batch, cursor stagnates and terminates safely.
        """
        B = 10
        now_ts = 1000000
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        b1_ts = [now_ts - 3600 - (B - i) * 60 for i in range(B)]
        r1 = MockMT5Rates.make_rates(b1_ts)

        # Pass same batch twice
        res = run_pagination_simulation([r1, r1], batch_size=B, now_utc=now_dt)
        self.assertIn(res["reason"], ["STAGNANT_CURSOR_DUPLICATES", "CURSOR_FAILED_TO_PROGRESS"])

    def test_07_response_containing_only_forming_candle(self):
        """
        When batch 1 contains exactly 1 bar and it is forming,
        cursor backs up and continues to batch 2 without failing.
        """
        B = 1
        now_ts = 1000000
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        # Forming bar
        r_forming = MockMT5Rates.make_rates([now_ts])
        # Completed older bar
        r_older = MockMT5Rates.make_rates([now_ts - 60])

        res = run_pagination_simulation([r_forming, r_older], batch_size=B, now_utc=now_dt)
        self.assertEqual(res["total_bars"], 1)

    def test_08_partial_batch_with_only_forming_candle_terminates_cleanly(self):
        """
        When batch 1 has raw_batch_len < batch_size and only 1 forming candle,
        termination happens immediately without spurious empty retries.
        """
        B = 100
        now_ts = 1000000
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        r_forming = MockMT5Rates.make_rates([now_ts])

        res = run_pagination_simulation([r_forming], batch_size=B, now_utc=now_dt)
        self.assertEqual(res["reason"], "PARTIAL_BATCH_ORIGIN_REACHED")
        self.assertEqual(res["total_bars"], 0)
        self.assertEqual(res["batch_count"], 1)

    def test_09_initial_oldest_ts_filters_batch1_seam_overlap(self):
        """
        Extension mode sets initial_oldest_ts so Batch 1 filters bars >= existing_first_ts,
        preventing seam duplicates and chronological regressions (AUDUSD M1 bug fix).
        """
        B = 10
        existing_first_ts = 1000000
        now_dt = datetime.fromtimestamp(existing_first_ts, tz=timezone.utc)
        # Mock MT5 returns 5 older bars + 3 overlapping bars (>= existing_first_ts)
        r1 = MockMT5Rates.make_rates([
            existing_first_ts - 300,
            existing_first_ts - 240,
            existing_first_ts - 180,
            existing_first_ts - 120,
            existing_first_ts - 60,
            existing_first_ts,
            existing_first_ts + 60,
            existing_first_ts + 120,
        ])
        res = run_pagination_simulation(
            [r1],
            batch_size=B,
            now_utc=now_dt,
            drop_forming=False,
            initial_oldest_ts=existing_first_ts,
        )
        self.assertEqual(res["reason"], "PARTIAL_BATCH_ORIGIN_REACHED")
        self.assertEqual(res["total_bars"], 5)
        self.assertEqual(int(res["batches"][0][-1]["time"]), existing_first_ts - 60)

    def test_10_sync_warmup_via_copy_rates_range_recovers_empty_from(self):
        """
        When copy_rates_from returns 0 until copy_rates_range warms the MT5 cache,
        pagination recovers seamlessly without premature termination.
        """
        B = 50
        now_ts = 1000000
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        r_valid = MockMT5Rates.make_rates([now_ts - 3600 - (20 - i) * 60 for i in range(20)])
        warmed = {"done": False}
        responses = [None, None]  # Initial empty responses before warm-up

        def mock_from(sym, tf, cursor, count):
            if warmed["done"]:
                return r_valid
            if responses:
                return responses.pop(0)
            return None

        def mock_range(sym, tf, dt_from, dt_to):
            warmed["done"] = True
            return r_valid

        res = paginate_rates_backwards(
            copy_rates_from_fn=mock_from,
            copy_rates_range_fn=mock_range,
            symbol="USDCHF",
            tf_name="H4",
            mt5_tf_enum=16388,
            cursor_dt=now_dt,
            batch_size=B,
            dur_td=timedelta(hours=4),
            now_utc=now_dt,
            drop_forming=False,
            max_retries=4,
            retry_delay_sec=0.0,
        )
        self.assertEqual(res["reason"], "PARTIAL_BATCH_ORIGIN_REACHED")
        self.assertEqual(res["total_bars"], 20)

    def test_11_fx_expansion_engine_acquire_native_timeframe_end_to_end(self):
        """
        Exercises FXExpansionEngine.acquire_native_timeframe end-to-end with mocked MetaTrader5.
        """
        B = 50
        now_ts = int(datetime.now(timezone.utc).timestamp())
        # Batch 1: 50 bars including 1 forming candle (now_ts) -> 49 completed
        b1_ts = [now_ts - (B - 1 - i) * 60 for i in range(B)]
        # Batch 2: 20 older bars -> genuine partial origin
        b2_ts = [b1_ts[0] - (20 - i) * 60 for i in range(20)]
        mock_batches = [MockMT5Rates.make_rates(b1_ts), MockMT5Rates.make_rates(b2_ts)]

        fake_mt5 = types.SimpleNamespace(
            copy_rates_from=lambda sym, tf, cur, count: mock_batches.pop(0) if mock_batches else None,
            copy_rates_range=lambda sym, tf, d1, d2: None,
        )
        orig_mt5 = sys.modules.get("MetaTrader5")
        sys.modules["MetaTrader5"] = fake_mt5
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                engine = FXExpansionEngine()
                engine.BASE_DIR = tmpdir
                engine.RAW_BASE = os.path.join(tmpdir, "raw")
                engine.PROCESSED_BASE = os.path.join(tmpdir, "processed")
                engine.CHECKPOINT_FILE = os.path.join(tmpdir, "checkpoint_fx.json")

                raw_p, proc_p, info = engine.acquire_native_timeframe("EURUSD", "M1", 1, B)
                self.assertEqual(info["rows"], 69)
                self.assertEqual(info["qc_status"], "PASSED")
                self.assertEqual(pq.read_metadata(proc_p).num_rows, 69)
                self.assertEqual(pq.read_metadata(raw_p).num_rows, 69)
        finally:
            if orig_mt5 is not None:
                sys.modules["MetaTrader5"] = orig_mt5
            else:
                sys.modules.pop("MetaTrader5", None)


if __name__ == "__main__":
    unittest.main()
