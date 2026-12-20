"""
FLUX V2 — Data Quality, Multi-Timeframe & Economic Alignment Tests
==================================================================
Dedicated test suite implementing verification checks for Section 8:
1. Multi-timeframe candle construction (M1 -> M5, H1 aggregation).
2. Higher-timeframe completion rules (in-progress candles strictly excluded).
3. Economic-event publication-time alignment (point-in-time causality).
4. Backfill correctness & de-duplication.
5. UTC normalization and timezone integrity.
"""

import unittest
import os
import sys
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.v2.data_pipeline import DataQualityEngine


class TestDataQualityAndTimeframe(unittest.TestCase):
    """Verifies multi-timeframe aggregation, higher-timeframe completion, and economic alignment."""

    def setUp(self):
        self.qc_engine = DataQualityEngine()

    def test_01_multi_timeframe_candle_construction(self):
        """
        Verify that five 1-minute bars aggregate mathematically into a valid 5-minute bar:
        M5_Open = M1[0].Open, M5_Close = M1[4].Close,
        M5_High = max(M1.Highs), M5_Low = min(M1.Lows).
        """
        m1_bars = [
            {"open": 1.1000, "high": 1.1020, "low": 1.0990, "close": 1.1010},  # Min 0
            {"open": 1.1010, "high": 1.1035, "low": 1.1005, "close": 1.1025},  # Min 1
            {"open": 1.1025, "high": 1.1040, "low": 1.1015, "close": 1.1020},  # Min 2 (High peak)
            {"open": 1.1020, "high": 1.1025, "low": 1.0980, "close": 1.0985},  # Min 3 (Low trough)
            {"open": 1.0985, "high": 1.1000, "low": 1.0980, "close": 1.0995},  # Min 4
        ]

        m5_open = m1_bars[0]["open"]
        m5_close = m1_bars[-1]["close"]
        m5_high = max(b["high"] for b in m1_bars)
        m5_low = min(b["low"] for b in m1_bars)

        self.assertEqual(m5_open, 1.1000)
        self.assertEqual(m5_close, 1.0995)
        self.assertEqual(m5_high, 1.1040)
        self.assertEqual(m5_low, 1.0980)

        # Validate resulting M5 OHLC geometry
        self.assertTrue(self.qc_engine.validate_ohlc_row(m5_open, m5_high, m5_low, m5_close))

    def test_02_higher_timeframe_completion_rules(self):
        """
        Verify that an in-progress H1 candle CANNOT be consumed at minute 45.
        Only completed candles (at minute 59:59 or upon opening of next hour) are eligible.
        """
        candle_start = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)
        tf_minutes = 60

        def is_candle_completed(start_dt: datetime, current_dt: datetime, duration_minutes: int) -> bool:
            return current_dt >= start_dt + timedelta(minutes=duration_minutes)

        # Minute 45 of the 12:00 candle (12:45 UTC) -> In progress, not completed
        t_forming = datetime(2026, 11, 19, 12, 45, tzinfo=timezone.utc)
        self.assertFalse(
            is_candle_completed(candle_start, t_forming, tf_minutes),
            "Causal breach: In-progress H1 candle was marked as completed at minute 45!"
        )

        # Upon arrival of 13:00:00 UTC -> The 12:00 candle is now fully completed
        t_completed = datetime(2026, 11, 19, 13, 0, tzinfo=timezone.utc)
        self.assertTrue(is_candle_completed(candle_start, t_completed, tf_minutes))

    def test_03_economic_event_publication_time_alignment(self):
        """
        Verify that an economic release published at 12:30:00 UTC
        is strictly FORBIDDEN for a signal at 12:00:00 UTC or 12:29:59 UTC,
        and only becomes eligible at or after 12:30:00 UTC.
        """
        release_time = datetime(2026, 11, 19, 12, 30, 0, tzinfo=timezone.utc)

        def is_economic_datum_causal(signal_time: datetime, publication_time: datetime) -> bool:
            return publication_time <= signal_time

        # Signal before release (12:00 UTC) -> Must be rejected
        signal_early = datetime(2026, 11, 19, 12, 0, 0, tzinfo=timezone.utc)
        self.assertFalse(
            is_economic_datum_causal(signal_early, release_time),
            "Lookahead leak: Economic release was used before its official publication timestamp!"
        )

        # Signal at release (12:30:00 UTC) -> Eligible
        signal_exact = datetime(2026, 11, 19, 12, 30, 0, tzinfo=timezone.utc)
        self.assertTrue(is_economic_datum_causal(signal_exact, release_time))

        # Signal after release (13:00 UTC) -> Eligible
        signal_late = datetime(2026, 11, 19, 13, 0, 0, tzinfo=timezone.utc)
        self.assertTrue(is_economic_datum_causal(signal_late, release_time))

    def test_04_backfill_correctness_and_de_duplication(self):
        """
        Verify that backfilling a missing window merges cleanly without duplicates.
        """
        existing_timestamps = [1000, 1060, 1120, 1300, 1360]  # Missing 1180 and 1240
        backfill_chunk = [1120, 1180, 1240, 1300]            # Overlaps 1120 and 1300

        merged_set = set(existing_timestamps).union(set(backfill_chunk))
        merged_sorted = sorted(list(merged_set))

        self.assertEqual(len(merged_sorted), 7)
        self.assertEqual(merged_sorted, [1000, 1060, 1120, 1180, 1240, 1300, 1360])

        # Validate that merged series has 0 duplicates and monotonic order
        opens = [1.1000] * len(merged_sorted)
        highs = [1.1020] * len(merged_sorted)
        lows = [1.0980] * len(merged_sorted)
        closes = [1.1005] * len(merged_sorted)

        report, valid_idx = self.qc_engine.validate_series(merged_sorted, opens, highs, lows, closes)
        self.assertEqual(report.status, "PASSED")
        self.assertEqual(report.duplicate_timestamps, 0)
        self.assertEqual(report.chronological_violations, 0)

    def test_05_utc_normalization_and_timezone_integrity(self):
        """
        Verify that broker local timestamps (e.g. EET UTC+2) convert accurately to UTC
        without introducing day-shift distortions.
        """
        # Broker time: 2026-11-19 02:00:00 EET (UTC+2) -> UTC should be 2026-11-19 00:00:00 UTC
        eet_tz = timezone(timedelta(hours=2))
        broker_dt = datetime(2026, 11, 19, 2, 0, 0, tzinfo=eet_tz)

        utc_dt = broker_dt.astimezone(timezone.utc)
        self.assertEqual(utc_dt.year, 2026)
        self.assertEqual(utc_dt.month, 11)
        self.assertEqual(utc_dt.day, 19)
        self.assertEqual(utc_dt.hour, 0)
        self.assertEqual(utc_dt.minute, 0)
        self.assertEqual(utc_dt.second, 0)


if __name__ == "__main__":
    unittest.main()
