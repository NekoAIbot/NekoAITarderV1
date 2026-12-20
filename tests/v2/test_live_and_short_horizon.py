"""
FLUX V2 — Automated Verification Suite for Live Ingestion & Short-Horizon Intelligence
=====================================================================================
Tests for:
1. Live tick ingestion, dual timestamp validation, and latency calculation.
2. Out-of-order tick rejection.
3. Feed staleness detection and automated predictive lockout.
4. Storage quota monitoring and daily buffer flush.
5. Retrospective 5-minute microstructure context metrics.
6. Forward 10-minute probabilistic target generation.
7. Automated 'NO_PREDICTION' gating under spread expansion or degraded feed.
"""

import unittest
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.v2.live_feed_engine import LiveDataIngestionEngine, FeedHealthStatus
from scripts.v2.short_horizon_intelligence import (
    ShortHorizonIntelligenceEngine,
    ShortHorizonAction,
    Retrospective5MinContext
)


class TestLiveAndShortHorizon(unittest.TestCase):
    """Verifies live ingestion and short-horizon intelligence modules."""

    def setUp(self):
        self.live_engine = LiveDataIngestionEngine(
            symbol="XAUUSD",
            pip_size=0.01,
            max_staleness_seconds=2.0,
            base_storage_dir="data/v2/test_live"
        )
        self.short_engine = ShortHorizonIntelligenceEngine(pip_size=0.0001)

    def tearDown(self):
        # Cleanup test storage dir if created
        test_dir = "data/v2/test_live"
        if os.path.exists(test_dir):
            import shutil
            shutil.rmtree(test_dir, ignore_errors=True)

    def test_01_live_tick_processing_and_latency(self):
        """Verify tick ingestion, mid calculation, and latency calculation."""
        src_ts = 1700000000.0
        rec_ts = 1700000000.045  # 45ms network latency

        tick, metrics = self.live_engine.process_incoming_tick(
            bid=2000.10,
            ask=2000.30,
            source_ts=src_ts,
            receive_ts=rec_ts,
            feed_source="MT5_TERMINAL"
        )

        self.assertIsNotNone(tick)
        self.assertEqual(tick.symbol, "XAUUSD")
        self.assertEqual(tick.mid, 2000.20)
        self.assertEqual(tick.spread_pips, 20.0)  # (2000.30 - 2000.10) / 0.01 = 20 pips
        self.assertAlmostEqual(tick.latency_ms, 45.0, places=1)
        self.assertTrue(metrics.predictions_eligible)

    def test_02_out_of_order_tick_rejected(self):
        """Verify ticks with timestamps older than previous tick are rejected."""
        self.live_engine.process_incoming_tick(bid=2000.0, ask=2000.2, source_ts=100.0, receive_ts=100.1)
        # Inverted tick arriving late
        tick, metrics = self.live_engine.process_incoming_tick(bid=2000.1, ask=2000.3, source_ts=99.0, receive_ts=100.2)
        self.assertIsNone(tick)
        self.assertIn("Out-of-order", metrics.status_reason)

    def test_03_stale_feed_detection_and_prediction_lockout(self):
        """Verify that staleness > max_staleness_seconds locks out predictions."""
        now = 200.0
        # Ingest tick at time 190.0 (10s stale relative to now)
        self.live_engine.process_incoming_tick(bid=2000.0, ask=2000.2, source_ts=190.0, receive_ts=190.0)

        # Check health at time 200.0 (10s later, threshold is 2.0s)
        metrics = self.live_engine.get_health_metrics(current_time=now)
        self.assertEqual(metrics.status, FeedHealthStatus.STALE)
        self.assertFalse(metrics.predictions_eligible, "Safety breach: Stale feed was marked eligible for predictions!")

    def test_04_storage_quota_and_daily_flush(self):
        """Verify tick buffer persistence and quota check."""
        for i in range(10):
            self.live_engine.process_incoming_tick(
                bid=2000.0 + i,
                ask=2000.2 + i,
                source_ts=1000.0 + i,
                receive_ts=1000.0 + i
            )
        self.assertEqual(len(self.live_engine.tick_buffer), 10)

        out_file = self.live_engine.flush_daily_buffer("2026-11-19")
        self.assertTrue(os.path.exists(out_file))
        self.assertEqual(len(self.live_engine.tick_buffer), 0)

        exceeded, size_mb = self.live_engine.check_storage_quota()
        self.assertFalse(exceeded)

    def test_05_retrospective_5min_context_metrics(self):
        """Verify calculation of 5-minute velocity, spread ratio, and realized vol."""
        m1_opens =  [1.1000, 1.1005, 1.1010, 1.1015, 1.1020]
        m1_highs =  [1.1008, 1.1012, 1.1018, 1.1022, 1.1025]
        m1_lows =   [1.0998, 1.1002, 1.1008, 1.1012, 1.1018]
        m1_closes = [1.1005, 1.1010, 1.1015, 1.1020, 1.1025]  # +20 pips over 5m
        m1_spreads = [0.5, 0.5, 0.5, 0.5, 1.5]  # Last bar has 3x spread expansion

        ctx = self.short_engine.compute_5min_retrospective_context(
            m1_opens, m1_highs, m1_lows, m1_closes, m1_spreads
        )

        self.assertEqual(ctx.price_change_pips, 20.0)
        self.assertEqual(ctx.abs_velocity_pips_per_min, 4.0)
        self.assertEqual(ctx.spread_expansion_ratio, 3.0)
        self.assertTrue(ctx.is_spread_abnormal)

    def test_06_forward_10min_target_generation(self):
        """Verify ground-truth 10-minute outcome generation."""
        current_close = 1.1000
        # Forward 10 bars move steadily upward to 1.1020
        forward_highs = [1.1005 + (i * 0.0002) for i in range(10)]
        forward_lows =  [1.0995 + (i * 0.0002) for i in range(10)]
        final_close = 1.1020
        baseline_atr = 0.0010  # 10 pips

        tgt = self.short_engine.generate_10min_forward_target(
            current_close=current_close,
            forward_highs_10m=forward_highs,
            forward_lows_10m=forward_lows,
            forward_final_close=final_close,
            baseline_atr_10m=baseline_atr,
            spread_pips=0.5
        )

        self.assertEqual(tgt["net_move_10m_pips"], 20.0)
        self.assertEqual(tgt["target_upward"], 1)
        self.assertEqual(tgt["target_downward"], 0)
        self.assertGreater(tgt["favourable_excursion_pips"], 0.0)

    def test_07_automated_no_prediction_gating(self):
        """Verify that abnormal spread or stale feed forces NO_PREDICTION, and strong drift triggers prediction."""
        strong_drift_ctx = Retrospective5MinContext(
            price_change_pips=25.0,
            abs_velocity_pips_per_min=5.0,
            current_spread_pips=0.5,
            spread_expansion_ratio=1.0,
            realized_volatility_pips=4.0,
            momentum_acceleration=2.0,
            is_spread_abnormal=False,
            instability_score=0.2
        )

        # 1. Healthy feed with strong drift -> Eligible for PREDICT_UP
        fc_healthy = self.short_engine.evaluate_10min_forecast(strong_drift_ctx, feed_is_healthy=True)
        self.assertEqual(fc_healthy.action, ShortHorizonAction.PREDICT_UP)
        self.assertGreaterEqual(fc_healthy.prob_upward, 0.60)

        # 2. Stale feed -> Strictly NO_PREDICTION despite strong drift
        fc_stale = self.short_engine.evaluate_10min_forecast(strong_drift_ctx, feed_is_healthy=False)
        self.assertEqual(fc_stale.action, ShortHorizonAction.NO_PREDICTION)
        self.assertIn("STALE", fc_stale.gating_reason)

        # 3. Abnormal spread expansion -> Strictly NO_PREDICTION despite strong drift
        abnormal_spread_ctx = Retrospective5MinContext(
            price_change_pips=25.0,
            abs_velocity_pips_per_min=5.0,
            current_spread_pips=2.5,
            spread_expansion_ratio=3.5,
            realized_volatility_pips=4.0,
            momentum_acceleration=2.0,
            is_spread_abnormal=True,
            instability_score=0.6
        )
        fc_spread = self.short_engine.evaluate_10min_forecast(abnormal_spread_ctx, feed_is_healthy=True)
        self.assertEqual(fc_spread.action, ShortHorizonAction.NO_PREDICTION)
        self.assertIn("Spread expansion", fc_spread.gating_reason)


if __name__ == "__main__":
    unittest.main()
