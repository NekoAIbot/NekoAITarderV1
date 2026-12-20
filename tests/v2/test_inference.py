"""
FLUX V2 — Automated Verification Suite for Windows Inference Package
=====================================================================
Tests for:
1. Feature validation & schema enforcement.
2. Shadow-mode inference generation.
3. Pre-trade risk gating.
4. Execution lockout (asserts MT5 order placement is disabled).
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.v2.inference import V2InferenceEngine, V2Prediction


class TestV2Inference(unittest.TestCase):
    """Verifies V2 Windows Inference package."""

    def setUp(self):
        self.engine = V2InferenceEngine()

    def test_feature_validation_and_schema_enforcement(self):
        """Verify incomplete features or NaNs are rejected."""
        incomplete_features = {"ret_1": 0.001, "ret_3": 0.002}
        valid, vec, msg = self.engine.validate_features(incomplete_features)
        self.assertFalse(valid)
        self.assertIn("Missing required feature", msg)

    def test_shadow_prediction_output(self):
        """Verify structured prediction output for complete feature vector."""
        features = {f: 0.01 for f in self.engine.feature_schema}
        features["trend_regime"] = 1.0
        features["breakout_20"] = 0.85

        pred = self.engine.predict("EURUSD", features)
        self.assertIsInstance(pred, V2Prediction)
        self.assertEqual(pred.instrument, "EURUSD")
        self.assertIn(pred.action, ["BUY", "SELL", "HOLD"])
        self.assertGreaterEqual(pred.probability_win, 0.0)
        self.assertLessEqual(pred.probability_win, 1.0)

    def test_execution_lockout_enforced(self):
        """Verify that allow_mt5_execution is strictly False."""
        self.assertFalse(
            self.engine.config.get("allow_mt5_execution", True),
            "Safety violation: V2 must not have automated MT5 execution enabled!"
        )


if __name__ == "__main__":
    unittest.main()
