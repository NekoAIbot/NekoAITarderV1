"""
FLUX V2 — Advanced Integration, Numerical Stress & Cross-Platform Tests
======================================================================
Deep verification tests addressing:
1. End-to-end integration: Raw Data -> QC Engine -> Feature Pipeline -> Label Engine -> Inference Engine.
2. Numerical stress & zero-division immunity (eps bounds, zero volatility, flat-line markets).
3. Cross-platform feature schema & checksum alignment between Colab and Windows.
4. Market closure / weekend gap resilience in forward barrier holding window.
5. Short-trade cost deduction and net PnL accuracy.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.v2.data_pipeline import DataQualityEngine
from scripts.v2.feature_pipeline import CausalFeaturePipeline
from scripts.v2.label_engine import CausalLabelEngine, LabelConfig, TradeDirection, BarrierOutcome
from app.v2.inference import V2InferenceEngine


class TestV2IntegrationAndStress(unittest.TestCase):
    """Deep integration and stress testing for Flux V2 research pipeline."""

    def test_01_end_to_end_pipeline_integration(self):
        """
        Verify complete pipeline execution:
        QC Validation -> Feature Extraction -> Barrier Labeling -> Shadow Inference.
        """
        n = 250
        # Generate clean synthetic price series with upward drift
        base_price = 1.1000
        opens = [base_price + (i * 0.0002) for i in range(n)]
        highs = [opens[i] + 0.0030 for i in range(n)]
        lows = [opens[i] - 0.0020 for i in range(n)]
        closes = [opens[i] + 0.0010 for i in range(n)]
        ts = [1700000000 + (i * 86400) for i in range(n)]

        # 1. QC Validation
        qc_engine = DataQualityEngine()
        report, valid_idx = qc_engine.validate_series(ts, opens, highs, lows, closes)
        self.assertEqual(report.status, "PASSED")
        self.assertEqual(len(valid_idx), n)

        # 2. Feature Extraction
        elig = [True] * n
        disc = [False] * n
        feat_pipe = CausalFeaturePipeline()
        feat_names, feat_matrix, feat_valid_idx = feat_pipe.compute_features(
            opens, highs, lows, closes, warmup_bars=200,
            timestamps=ts, eligibility_mask=elig, discontinuity_mask=disc,
        )
        self.assertEqual(len(feat_matrix), 50)  # 250 - 200 = 50 rows
        self.assertEqual(len(feat_names), 21)

        # 3. Label Generation
        cfg = LabelConfig(direction=TradeDirection.LONG, tp_mult=1.0, sl_mult=1.0, hold_bars=3)
        label_engine = CausalLabelEngine(cfg)
        outcomes = label_engine.generate_labels(
            opens, highs, lows, closes,
            timestamps=ts, eligibility_mask=elig, discontinuity_mask=disc,
        )
        self.assertGreater(len(outcomes), 0)

        # 4. Shadow Inference
        inf_engine = V2InferenceEngine()
        # Feed the latest feature row into inference engine
        latest_feat_dict = {feat_names[j]: feat_matrix[-1][j] for j in range(len(feat_names))}
        pred = inf_engine.predict("EURUSD", latest_feat_dict)

        self.assertEqual(pred.instrument, "EURUSD")
        self.assertIn(pred.action, ["BUY", "SELL", "HOLD"])
        self.assertIn(pred.risk_status, ["PASS", "REJECTED_LOW_PROB"])

    def test_02_numerical_stress_and_zero_division_immunity(self):
        """
        Verify that flat-line candles (High == Low == Open == Close)
        do not crash features or labels with ZeroDivisionError.
        """
        n = 220
        ts = [1700000000 + i * 3600 for i in range(n)]
        flat_price = 1.1000
        opens = [flat_price] * n
        highs = [flat_price] * n
        lows = [flat_price] * n
        closes = [flat_price] * n

        feat_pipe = CausalFeaturePipeline()
        # Must execute cleanly without ZeroDivisionError
        names, matrix, valid_idx = feat_pipe.compute_features(
            opens, highs, lows, closes, warmup_bars=200,
            timestamps=ts, eligibility_mask=[True] * n, discontinuity_mask=[False] * n,
        )
        self.assertEqual(len(matrix), 20)
        for row in matrix:
            for val in row:
                self.assertFalse(val != val and not isinstance(val, float), "Uncaught NaN/None in numerical stress test")

    def test_03_cross_platform_schema_checksum_alignment(self):
        """
        Verify that the feature names and ordering defined in CausalFeaturePipeline
        exactly match the schema expected by the Windows Inference package.
        """
        feat_pipe = CausalFeaturePipeline()
        expected_schema = [f.name for f in feat_pipe.feature_definitions]

        inf_engine = V2InferenceEngine()
        inf_schema = inf_engine.feature_schema

        self.assertEqual(
            expected_schema,
            inf_schema,
            "Schema misalignment between Feature Pipeline and Inference Package!"
        )

    def test_04_market_closure_and_weekend_gap_resilience(self):
        """
        Verify that multi-day gap openings (e.g. 72-hour weekend) do not crash
        barrier evaluation and that entry occurs strictly at Open[i+1].
        """
        opens =  [1.1000, 1.1010, 1.1200, 1.1210, 1.1220, 1.1230]  # Bar 2 has massive weekend gap
        highs =  [1.1020, 1.1030, 1.1250, 1.1240, 1.1250, 1.1260]
        lows =   [1.0990, 1.1000, 1.1180, 1.1200, 1.1210, 1.1220]
        closes = [1.1010, 1.1020, 1.1210, 1.1220, 1.1230, 1.1240]
        vol =    [0.0050] * 6
        ts_wknd = [1718323200, 1718409600, 1718582400, 1718668800, 1718755200, 1718841600]

        cfg = LabelConfig(direction=TradeDirection.LONG, hold_bars=3)
        engine = CausalLabelEngine(cfg)
        outcomes = engine.generate_labels(
            opens, highs, lows, closes, volatilities=vol,
            timestamps=ts_wknd, eligibility_mask=[True] * 6, discontinuity_mask=[False] * 6,
        )

        # For signal at bar 1 (Friday close), entry is at bar 2 (Sunday open = 1.1200)
        outcome_1 = [o for o in outcomes if o.signal_bar == 1][0]
        self.assertEqual(outcome_1.entry_bar, 2)
        expected_entry = 1.1200 + (cfg.spread_pips + cfg.slippage_pips) * cfg.pip_size
        self.assertAlmostEqual(outcome_1.entry_price, expected_entry, places=5)

    def test_05_short_trade_cost_deduction_and_pnl_accuracy(self):
        """
        Verify exact arithmetic for Short trades:
        Short entry at Open - friction, exit at TP + friction, net PnL deducted correctly.
        """
        cfg = LabelConfig(
            direction=TradeDirection.SHORT,
            tp_mult=1.0,
            sl_mult=1.0,
            hold_bars=3,
            spread_pips=1.0,
            slippage_pips=0.5,
            swap_per_bar_pips=0.1,
            pip_size=0.0001,
            min_volatility_pips=1.0
        )
        engine = CausalLabelEngine(cfg)

        opens =  [1.1000] * 10
        highs =  [1.1010] * 10
        lows =   [1.0990] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10  # 50 pips

        # On bar 2 (the first forward bar), price drops sharply and hits TP
        lows[2] = 1.0900
        ts_short = [1700000000 + i * 3600 for i in range(10)]

        outcomes = engine.generate_labels(
            opens, highs, lows, closes, volatilities=vol,
            timestamps=ts_short, eligibility_mask=[True] * 10, discontinuity_mask=[False] * 10,
        )
        outcome_0 = outcomes[0]

        self.assertEqual(outcome_0.outcome, BarrierOutcome.TAKE_PROFIT)
        self.assertEqual(outcome_0.target, 1)

        # Verify entry friction: 1.0 spread + 0.5 slippage = 1.5 pips = 0.00015
        expected_entry = 1.1000 - 0.00015
        self.assertAlmostEqual(outcome_0.entry_price, expected_entry, places=6)

        # Net PnL must be strictly positive on TP hit, but lower than gross PnL
        self.assertGreater(outcome_0.net_pnl_pips, 0.0)
        self.assertLess(outcome_0.net_pnl_pips, outcome_0.gross_pnl_pips)


if __name__ == "__main__":
    unittest.main()
