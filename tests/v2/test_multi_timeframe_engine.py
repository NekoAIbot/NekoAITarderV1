"""
FLUX V2 — Multi-Timeframe Architecture & Intelligence Engine Tests
==================================================================
Comprehensive test suite verifying:
1. Exact M1 aggregation into all 7 mandatory timeframes: M1, M5, M15, M30, H1, H4, D1.
2. Strict point-in-time candle completion gates and UTC availability timestamping.
3. Forming / in-progress candle observation without lookahead or future extrema leakage.
4. Independent intelligence derivation across timeframes (momentum, trend, volatility, key levels).
5. Explicit cross-timeframe alignment and conflict detection (counter-trend pullbacks, divergence).
6. Multi-timeframe feature generation with documented `available_at` timestamps.
"""

import unittest
from datetime import datetime, timezone, timedelta
from typing import List

from scripts.v2.multi_timeframe_engine import (
    MultiTimeframeEngine,
    Timeframe,
    Candle,
    TIMEFRAME_MINUTES
)
from scripts.v2.short_horizon_intelligence import (
    ShortHorizonIntelligenceEngine,
    Retrospective5MinContext,
    ShortHorizonAction
)


class TestMultiTimeframeEngine(unittest.TestCase):
    """Verifies multi-timeframe synchronization, causal integrity, and intelligence derivation."""

    def setUp(self):
        self.engine = MultiTimeframeEngine(pip_size=0.01)

    def _generate_synthetic_m1_bars(
        self,
        start_dt: datetime,
        num_minutes: int,
        base_price: float = 2650.0,
        trend_step: float = 0.05
    ) -> List[Candle]:
        """Generates consecutive 1-minute candles with valid geometry."""
        bars = []
        curr_price = base_price
        for i in range(num_minutes):
            bar_start = start_dt + timedelta(minutes=i)
            bar_end = bar_start + timedelta(minutes=1)
            o = curr_price
            c = curr_price + trend_step
            h = max(o, c) + 0.10
            l = min(o, c) - 0.10
            bars.append(Candle(
                timeframe=Timeframe.M1,
                start_dt=bar_start,
                end_dt=bar_end,
                open=round(o, 2),
                high=round(h, 2),
                low=round(l, 2),
                close=round(c, 2),
                volume=100.0,
                spread=0.30,
                is_completed=True,
                available_at=bar_end
            ))
            curr_price = c
        return bars

    def test_01_all_seven_timeframes_aggregation_geometry(self):
        """
        Verify that 1440 M1 bars (1 full day) aggregate accurately into:
        M5 (288 bars), M15 (96 bars), M30 (48 bars), H1 (24 bars), H4 (6 bars), D1 (1 bar).
        All OHLC geometry must be mathematically preserved.
        """
        start_day = datetime(2026, 11, 19, 0, 0, tzinfo=timezone.utc)
        m1_bars = self._generate_synthetic_m1_bars(start_day, 1440, base_price=2650.0, trend_step=0.02)
        self.assertEqual(len(m1_bars), 1440)

        expected_counts = {
            Timeframe.M1: 1440,
            Timeframe.M5: 288,
            Timeframe.M15: 96,
            Timeframe.M30: 48,
            Timeframe.H1: 24,
            Timeframe.H4: 6,
            Timeframe.D1: 1
        }

        for tf, expected_count in expected_counts.items():
            agg_candles = self.engine.aggregate_m1_to_timeframe(m1_bars, tf)
            self.assertEqual(
                len(agg_candles), expected_count,
                f"Timeframe {tf.value} bar count mismatch! Expected {expected_count}, got {len(agg_candles)}"
            )
            # Verify OHLC geometry on every aggregated candle
            for c in agg_candles:
                self.assertTrue(c.validate_geometry(), f"Geometry invalid for {tf.value} bar at {c.start_dt}")
                self.assertTrue(c.is_completed)

        # Detailed check on the 1-day candle (D1)
        d1_bars = self.engine.aggregate_m1_to_timeframe(m1_bars, Timeframe.D1)
        self.assertEqual(len(d1_bars), 1)
        d1 = d1_bars[0]
        self.assertEqual(d1.open, m1_bars[0].open)
        self.assertEqual(d1.close, m1_bars[-1].close)
        self.assertEqual(d1.high, max(b.high for b in m1_bars))
        self.assertEqual(d1.low, min(b.low for b in m1_bars))
        self.assertEqual(d1.start_dt, start_day)
        self.assertEqual(d1.end_dt, start_day + timedelta(days=1))
        self.assertEqual(d1.available_at, start_day + timedelta(days=1))

    def test_02_strict_higher_timeframe_completion_rules(self):
        """
        Verify that an H4 candle spanning 08:00 to 12:00 UTC:
        - Cannot be accessed as a completed candle at 11:30 UTC or 11:59 UTC.
        - Becomes strictly available only at 12:00:00 UTC.
        """
        start_dt = datetime(2026, 11, 19, 8, 0, tzinfo=timezone.utc)
        m1_bars = self._generate_synthetic_m1_bars(start_dt, 240)  # 4 hours of M1 bars

        # Query at 11:30 UTC (during the candle) -> 0 completed H4 candles
        t_forming = datetime(2026, 11, 19, 11, 30, tzinfo=timezone.utc)
        h4_early = self.engine.aggregate_m1_to_timeframe(m1_bars, Timeframe.H4, eval_dt=t_forming)
        self.assertEqual(len(h4_early), 0, "Causal violation: H4 candle accessed before completion!")

        # Query at exactly 12:00:00 UTC -> exactly 1 completed H4 candle
        t_completed = datetime(2026, 11, 19, 12, 0, tzinfo=timezone.utc)
        h4_ready = self.engine.aggregate_m1_to_timeframe(m1_bars, Timeframe.H4, eval_dt=t_completed)
        self.assertEqual(len(h4_ready), 1)
        self.assertTrue(h4_ready[0].is_completed)
        self.assertEqual(h4_ready[0].available_at, t_completed)

    def test_03_forming_candle_snapshot_point_in_time_integrity(self):
        """
        Verify that at 10:15 UTC into an 08:00-12:00 H4 candle:
        - The forming candle snapshot only reflects price up to 10:15 UTC.
        - Extrema from 10:16 to 12:00 are completely unknown.
        """
        start_dt = datetime(2026, 11, 19, 8, 0, tzinfo=timezone.utc)
        m1_bars = self._generate_synthetic_m1_bars(start_dt, 240, base_price=2650.0, trend_step=0.10)
        
        eval_dt = datetime(2026, 11, 19, 10, 15, tzinfo=timezone.utc)
        forming = self.engine.get_forming_candle_snapshot(m1_bars, Timeframe.H4, eval_dt=eval_dt)
        self.assertIsNotNone(forming)
        self.assertEqual(forming.elapsed_minutes, 135.0)  # 8:00 to 10:15 = 135 mins
        self.assertEqual(forming.completion_fraction, 135.0 / 240.0)
        
        # Latest price in forming snapshot must equal the M1 bar ending at 10:15
        expected_latest = [b for b in m1_bars if b.end_dt == eval_dt][0].close
        self.assertEqual(forming.latest_price, expected_latest)
        
        # Future extrema must not be leaked
        future_high = max(b.high for b in m1_bars if b.start_dt >= eval_dt)
        self.assertLess(forming.current_high, future_high)

    def test_04_cross_timeframe_conflict_and_divergence_detection(self):
        """
        Verify that counter-trend pullbacks and timeframe conflicts are detected explicitly
        rather than forced into false consensus.
        Setup:
        - Higher timeframes (H1, H4, D1) are in a strong bullish uptrend.
        - Lower timeframe (M5) experiences a sharp short-term sell-off.
        Result:
        - `has_conflict` must be True.
        - `conflict_type` must be "COUNTER_TREND_PULLBACK".
        """
        start_day = datetime(2026, 11, 19, 0, 0, tzinfo=timezone.utc)
        # 1. 23 hours of rising prices (Uptrend for H1, H4, D1)
        bullish_bars = self._generate_synthetic_m1_bars(start_day, 1380, base_price=2600.0, trend_step=0.08)
        
        # 2. Last 60 minutes: sharp selloff (Bearish for M5 / M15)
        last_price = bullish_bars[-1].close
        selloff_start = start_day + timedelta(minutes=1380)
        bearish_bars = self._generate_synthetic_m1_bars(selloff_start, 60, base_price=last_price, trend_step=-0.35)
        
        all_bars = bullish_bars + bearish_bars
        eval_dt = selloff_start + timedelta(minutes=60)  # 24:00 (end of day)

        snapshot = self.engine.extract_multi_timeframe_intelligence(all_bars, eval_dt)

        # M5 should be bearish (-1), while H4 is bullish (+1)
        self.assertEqual(snapshot.states[Timeframe.M5].trend_bias, -1)
        self.assertEqual(snapshot.states[Timeframe.H4].trend_bias, 1)

        # Engine must flag counter-trend pullback without masking conflict
        self.assertTrue(snapshot.has_conflict)
        self.assertEqual(snapshot.conflict_type, "COUNTER_TREND_PULLBACK")
        self.assertFalse(snapshot.is_aligned)

    def test_05_causal_multi_timeframe_feature_generation_and_timestamps(self):
        """
        Verify that `generate_causal_multi_timeframe_features` produces a rich feature vector
        across all 7 timeframes, and every single feature has a documented `available_at` timestamp
        that is strictly <= eval_dt.
        """
        start_day = datetime(2026, 11, 19, 0, 0, tzinfo=timezone.utc)
        m1_bars = self._generate_synthetic_m1_bars(start_day, 600, base_price=2650.0, trend_step=0.03)
        eval_dt = datetime(2026, 11, 19, 10, 0, tzinfo=timezone.utc)

        features, avail_times = self.engine.generate_causal_multi_timeframe_features(m1_bars, eval_dt)

        self.assertGreater(len(features), 30)
        self.assertEqual(len(features), len(avail_times))

        # Check required prefix features
        for tf_str in ["m1", "m5", "m15", "m30", "h1", "h4", "d1"]:
            self.assertIn(f"{tf_str}_trend_bias", features)
            self.assertIn(f"{tf_str}_momentum_score", features)
            self.assertIn(f"{tf_str}_volatility_ratio", features)
            self.assertIn(f"{tf_str}_dist_resistance_pct", features)
            self.assertIn(f"{tf_str}_dist_support_pct", features)

        # Check cross-timeframe features
        self.assertIn("mtf_alignment_score", features)
        self.assertIn("mtf_has_conflict", features)
        self.assertIn("mtf_is_counter_trend_pullback", features)

        # Check strict temporal availability: NO timestamp may exceed eval_dt
        for feat_name, ts in avail_times.items():
            self.assertLessEqual(
                ts, eval_dt,
                f"Lookahead leak: Feature {feat_name} has availability timestamp {ts} > eval_dt {eval_dt}"
            )

    def test_06_short_horizon_forecast_with_mtf_context_integration(self):
        """
        Verify that 10-minute probabilistic forecast integrates multi-timeframe context
        without suppressing conflict signals.
        """
        sh_engine = ShortHorizonIntelligenceEngine(pip_size=0.01)
        
        # Microstructure context with strong upward drift
        context = Retrospective5MinContext(
            price_change_pips=25.0,
            abs_velocity_pips_per_min=5.0,
            current_spread_pips=0.35,
            spread_expansion_ratio=1.1,
            realized_volatility_pips=3.5,
            momentum_acceleration=1.5,
            is_spread_abnormal=False,
            instability_score=0.15
        )

        # 1. Base forecast without MTF
        base_forecast = sh_engine.evaluate_10min_forecast(context, feed_is_healthy=True)
        self.assertEqual(base_forecast.action, ShortHorizonAction.PREDICT_UP)

        # 2. MTF snapshot with full alignment (bullish concordance across timeframes)
        start_day = datetime(2026, 11, 19, 0, 0, tzinfo=timezone.utc)
        m1_bars = self._generate_synthetic_m1_bars(start_day, 600, base_price=2650.0, trend_step=0.05)
        eval_dt = datetime(2026, 11, 19, 10, 0, tzinfo=timezone.utc)
        mtf_snapshot = self.engine.extract_multi_timeframe_intelligence(m1_bars, eval_dt)

        mtf_forecast = sh_engine.evaluate_10min_forecast(context, feed_is_healthy=True, mtf_intelligence=mtf_snapshot)
        self.assertEqual(mtf_forecast.action, ShortHorizonAction.PREDICT_UP)
        self.assertIn("MTF Concordance", mtf_forecast.gating_reason)


if __name__ == "__main__":
    unittest.main()
