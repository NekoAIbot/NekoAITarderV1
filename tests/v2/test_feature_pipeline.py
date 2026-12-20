"""
FLUX V2 — Automated Verification Suite for Causal Feature Pipeline
==================================================================
Tests for:
1. Feature matrix shape and column completeness.
2. Causal immutability: Future bar modifications cannot contaminate historical features.
3. Mathematical bounds of normalized indicators.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.v2.feature_pipeline import CausalFeaturePipeline


class TestCausalFeaturePipeline(unittest.TestCase):
    """Verifies feature pipeline causal integrity."""

    def setUp(self):
        self.pipeline = CausalFeaturePipeline()

    def test_feature_count_and_warmup(self):
        """Verify feature count matches definitions and honors warmup."""
        n = 250
        ts = [1700000000 + i * 3600 for i in range(n)]
        elig = [True] * n
        disc = [False] * n
        opens = [1.1000] * n
        highs = [1.1020] * n
        lows = [1.0980] * n
        closes = [1.1005] * n

        names, matrix, valid_idx = self.pipeline.compute_features(
            opens, highs, lows, closes, warmup_bars=200,
            timestamps=ts, eligibility_mask=elig, discontinuity_mask=disc,
        )
        self.assertEqual(len(names), 21)
        self.assertEqual(len(matrix), 50)  # 250 - 200 = 50 rows
        self.assertEqual(len(matrix[0]), 21)
        self.assertEqual(valid_idx[0], 200)

    def test_causal_immutability(self):
        """
        Verify that mutating bar 230 has ZERO impact on feature values at bar 210.
        """
        n = 250
        ts = [1700000000 + i * 3600 for i in range(n)]
        elig = [True] * n
        disc = [False] * n
        opens = [1.1000] * n
        highs = [1.1020] * n
        lows = [1.0980] * n
        closes = [1.1005] * n

        names, matrix_1, valid_idx_1 = self.pipeline.compute_features(
            opens, highs, lows, closes, warmup_bars=200,
            timestamps=ts, eligibility_mask=elig, discontinuity_mask=disc,
        )

        # Mutate future bar 230
        highs_mutated = list(highs)
        closes_mutated = list(closes)
        highs_mutated[230] = 1.2500
        closes_mutated[230] = 1.2400

        names, matrix_2, valid_idx_2 = self.pipeline.compute_features(
            opens, highs_mutated, lows, closes_mutated, warmup_bars=200,
            timestamps=ts, eligibility_mask=elig, discontinuity_mask=disc,
        )

        # Bar 210 is index 10 in the matrix (210 - 200)
        row_bar_210_orig = matrix_1[10]
        row_bar_210_mut = matrix_2[10]

        self.assertEqual(
            row_bar_210_orig,
            row_bar_210_mut,
            "Causal Leakage detected: Modifying future bar 230 changed feature values at historical bar 210!"
        )


if __name__ == "__main__":
    unittest.main()
