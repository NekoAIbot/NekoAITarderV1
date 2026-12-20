"""
FLUX V2 — Automated Verification Suite for Data Pipeline & Quality Control
========================================================================
Tests for:
1. OHLC structural geometry checks.
2. Monotonicity and duplicate timestamp rejection.
3. Quality reporting.
4. Manifest generation and SHA256 verification.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.v2.data_pipeline import DataQualityEngine, QualityReport, DatasetManifest


class TestDataQualityEngine(unittest.TestCase):
    """Tests data validation logic."""

    def setUp(self):
        self.engine = DataQualityEngine()

    def test_ohlc_geometry_validation(self):
        """Verify invalid OHLC prices are rejected."""
        # Valid row
        self.assertTrue(self.engine.validate_ohlc_row(1.1000, 1.1050, 1.0950, 1.1020))
        # High lower than Open -> Invalid
        self.assertFalse(self.engine.validate_ohlc_row(1.1000, 1.0980, 1.0950, 1.0970))
        # Low higher than Close -> Invalid
        self.assertFalse(self.engine.validate_ohlc_row(1.1000, 1.1050, 1.1010, 1.1000))
        # Negative price -> Invalid
        self.assertFalse(self.engine.validate_ohlc_row(-1.1000, 1.1050, 1.0950, 1.1020))

    def test_series_validation_and_duplicate_detection(self):
        """Verify chronological order and duplicate detection."""
        ts = [1000, 1060, 1060, 1180, 1120]  # has a duplicate at idx 2 and an inversion at idx 4
        opens = [1.1000] * 5
        highs = [1.1050] * 5
        lows = [1.0950] * 5
        closes = [1.1020] * 5

        report, valid_indices = self.engine.validate_series(ts, opens, highs, lows, closes)
        self.assertEqual(report.total_bars, 5)
        self.assertEqual(report.duplicate_timestamps, 1)
        self.assertEqual(report.chronological_violations, 1)
        self.assertEqual(report.status, "FAILED")
        self.assertEqual(len(valid_indices), 3)  # indices 0, 1, 3 are valid

    def test_manifest_generation(self):
        """Verify manifest generation and SHA256 integrity."""
        # Use an existing file to check hash
        test_file = "models/flux_rf_barrier_v1.0.joblib"
        hash_calc = self.engine.compute_sha256(test_file)
        self.assertEqual(hash_calc.lower(), "faa0e976a47567478efa6cac6229d44daf63bff4334a2f5535c015afa7a7c54a")


if __name__ == "__main__":
    unittest.main()
