"""
FLUX V2 — Automated Verification Suite for Causal Label Engine
============================================================
Mandatory test suite executing 10 strict verification checks to prevent:
1. Signal-candle lookahead leakage.
2. Incorrect loop boundaries.
3. Missing final holding-period bar.
4. Entry-price leakage.
5. ATR / volatility leakage.
6. Future feature contamination.
7. Alignment / timestamp integrity.
8. Same-candle TP/SL ambiguity handling.
9. Short-side barrier logic correctness.
10. Trading cost and slippage deductions.
"""

import unittest
import math
import sys
import os

# Add repo root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from scripts.v2.label_engine import (
    CausalLabelEngine,
    LabelConfig,
    TradeDirection,
    BarrierOutcome,
    TradeOutcome
)


class TestCausalLabelEngine(unittest.TestCase):
    """Rigorous verification tests for Flux V2 Causal Label Engine."""

    def setUp(self):
        self.config = LabelConfig(
            direction=TradeDirection.LONG,
            tp_mult=1.0,
            sl_mult=1.0,
            hold_bars=3,
            spread_pips=0.5,
            slippage_pips=0.2,
            pip_size=0.0001,
            swap_per_bar_pips=0.05,
            conservative_tie_breaker=True,
            min_volatility_pips=1.0
        )
        self.engine = CausalLabelEngine(self.config)

    @staticmethod
    def _strict_masks(n: int):
        return (
            [1700000000 + i * 3600 for i in range(n)],
            [True] * n,
            [False] * n,
        )

    def test_01_signal_candle_lookahead_prevented(self):
        """
        TEST 1: Verify that high/low on signal bar i CANNOT trigger a barrier.
        Even if bar i has a massive spike that reaches what TP would be,
        it must be completely ignored because trade has not opened yet.
        """
        # 10 bars
        opens =  [1.1000] * 10
        highs =  [1.1000] * 10
        lows =   [1.0990] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10  # 50 pips volatility

        # Put an extreme spike on signal bar 2
        highs[2] = 1.1500  # Extreme spike on signal bar
        # Forward bars 3, 4, 5 are completely flat
        highs[3] = 1.1010
        highs[4] = 1.1010
        highs[5] = 1.1010

        ts, el, di = self._strict_masks(len(opens))
        outcomes = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        outcome_bar_2 = [o for o in outcomes if o.signal_bar == 2][0]

        # In V1, this was falsely labeled as TP (1) on bar 2!
        # In V2, bar 2 MUST be ignored, resulting in TIME_STOP
        self.assertNotEqual(
            outcome_bar_2.outcome,
            BarrierOutcome.TAKE_PROFIT,
            "Lookahead defect detected: Signal bar i triggered Take-Profit!"
        )
        self.assertEqual(outcome_bar_2.entry_bar, 3)
        self.assertEqual(outcome_bar_2.outcome, BarrierOutcome.TIME_STOP)

    def test_02_correct_loop_boundaries(self):
        """
        TEST 2: Verify that forward evaluation spans exactly bars [i+1, ..., i+hold_bars].
        For hold_bars=3 and signal at i=0, forward bars evaluated must be 1, 2, 3.
        """
        opens =  [1.1000] * 10
        highs =  [1.1000] * 10
        lows =   [1.0990] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10

        # TP is entry + 50 pips ~ 1.1057
        # Put TP hit exactly on bar 3 (the 3rd forward bar)
        highs[3] = 1.1060

        ts, el, di = self._strict_masks(len(opens))
        outcomes = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        outcome_0 = outcomes[0]

        self.assertEqual(outcome_0.signal_bar, 0)
        self.assertEqual(outcome_0.entry_bar, 1)
        self.assertEqual(outcome_0.exit_bar, 3, "Failed to evaluate the final holding period bar (i+hold_bars)!")
        self.assertEqual(outcome_0.outcome, BarrierOutcome.TAKE_PROFIT)

    def test_03_missing_final_holding_period_bar_evaluated(self):
        """
        TEST 3: V1 omitted bar i+3 in hold_bars=3. Verify V2 evaluates bar i+3.
        """
        opens =  [1.1000] * 10
        highs =  [1.1000] * 10
        lows =   [1.0990] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10

        # Bar 1 and 2 do NOT hit TP
        highs[1] = 1.1020
        highs[2] = 1.1020
        # Only bar 3 (i + 3) hits TP
        highs[3] = 1.1060

        ts, el, di = self._strict_masks(len(opens))
        outcomes = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        outcome_0 = outcomes[0]
        self.assertEqual(
            outcome_0.outcome,
            BarrierOutcome.TAKE_PROFIT,
            "Bar i+3 was omitted from forward evaluation window!"
        )

    def test_04_entry_price_leakage_prevented(self):
        """
        TEST 4: Verify barriers anchor to Open[i+1] + spread/slippage, NEVER to Close[i].
        """
        opens =  [1.1000] * 10
        highs =  [1.1000] * 10
        lows =   [1.0950] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10

        # Gap between Close[0] and Open[1]
        closes[0] = 1.1000
        opens[1] = 1.1080  # 80 pip gap open

        ts, el, di = self._strict_masks(len(opens))
        outcomes = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        outcome_0 = outcomes[0]

        expected_friction = (0.5 + 0.2) * 0.0001
        expected_entry = 1.1080 + expected_friction
        expected_tp = expected_entry + 0.0050

        self.assertAlmostEqual(outcome_0.entry_price, expected_entry, places=5)
        self.assertAlmostEqual(outcome_0.tp_price, expected_tp, places=5)
        # Must NOT be anchored to closes[0]
        self.assertNotAlmostEqual(outcome_0.tp_price, 1.1000 + 0.0050, places=3)

    def test_05_atr_causal_leakage_prevented(self):
        """
        TEST 5: Verify ATR at index i uses ONLY bars 0..i-1.
        Bar i's range must not influence ATR[i].
        """
        n = 30
        highs = [1.1010] * n
        lows = [1.1000] * n
        closes = [1.1005] * n

        ts, el, di = self._strict_masks(n)
        atr_before = self.engine.calculate_atr(
            highs, lows, closes, period=14, eligibility_mask=el, discontinuity_mask=di
        )

        # Now introduce a massive outlier volatility candle exactly on bar 20
        highs_shock = list(highs)
        highs_shock[20] = 1.2000  # 1000 pip shock on bar 20
        atr_after = self.engine.calculate_atr(
            highs_shock, lows, closes, period=14, eligibility_mask=el, discontinuity_mask=di
        )

        # ATR on bar 20 must be IDENTICAL between both runs!
        self.assertEqual(
            atr_before[20],
            atr_after[20],
            "ATR Leakage detected: Shock on bar i altered ATR[i]!"
        )
        # But bar 21 must show the shock
        self.assertGreater(atr_after[21], atr_before[21])

    def test_06_future_feature_contamination_prevented(self):
        """
        TEST 6: Modifying data at bar 10 must not alter signal/entry parameters at bar 2.
        """
        opens =  [1.1000] * 15
        highs =  [1.1010] * 15
        lows =   [1.0990] * 15
        closes = [1.1000] * 15
        vol =    [0.0050] * 15

        ts, el, di = self._strict_masks(len(opens))
        outcomes_1 = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)

        # Mutate future bar 10
        opens[10] = 1.2500
        highs[10] = 1.3000
        outcomes_2 = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)

        self.assertEqual(outcomes_1[2].entry_price, outcomes_2[2].entry_price)
        self.assertEqual(outcomes_1[2].tp_price, outcomes_2[2].tp_price)
        self.assertEqual(outcomes_1[2].sl_price, outcomes_2[2].sl_price)

    def test_07_timestamp_and_bar_alignment_integrity(self):
        """
        TEST 7: Verify strict bar sequence: entry_bar == signal_bar + 1 and exit_bar >= entry_bar.
        """
        opens =  [1.1000] * 10
        highs =  [1.1020] * 10
        lows =   [1.0980] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10

        ts, el, di = self._strict_masks(len(opens))
        outcomes = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        for o in outcomes:
            self.assertEqual(o.entry_bar, o.signal_bar + 1)
            self.assertGreaterEqual(o.exit_bar, o.entry_bar)
            self.assertLessEqual(o.exit_bar, o.signal_bar + self.config.hold_bars)

    def test_08_same_candle_ambiguity_conservative_resolution(self):
        """
        TEST 8: If high >= TP and low <= SL inside the SAME forward candle,
        verify that conservative tie-breaker marks it as STOP-LOSS (class 0).
        """
        opens =  [1.1000] * 10
        highs =  [1.1000] * 10
        lows =   [1.0990] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10  # 50 pips -> TP ~ 1.1057, SL ~ 1.0957

        # Forward bar 2 touches BOTH TP and SL
        highs[2] = 1.1100  # Touches TP
        lows[2] = 1.0900   # Touches SL

        ts, el, di = self._strict_masks(len(opens))
        outcomes = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        outcome_0 = outcomes[0]

        self.assertEqual(outcome_0.outcome, BarrierOutcome.STOP_LOSS)
        self.assertEqual(outcome_0.target, 0, "Failed conservative tie-breaking: Ambiguous candle was awarded a Win!")

    def test_09_short_side_barrier_logic_correctness(self):
        """
        TEST 9: For Short trades, verify TP is BELOW entry and SL is ABOVE entry.
        """
        short_config = LabelConfig(
            direction=TradeDirection.SHORT,
            tp_mult=1.0,
            sl_mult=1.0,
            hold_bars=3,
            pip_size=0.0001,
            spread_pips=0.5,
            slippage_pips=0.2,
            min_volatility_pips=1.0
        )
        short_engine = CausalLabelEngine(short_config)

        opens =  [1.1000] * 10
        highs =  [1.1010] * 10
        lows =   [1.0990] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10

        ts, el, di = self._strict_masks(len(opens))
        outcomes = short_engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        outcome_0 = outcomes[0]

        # For Short: TP must be below entry, SL must be above entry
        self.assertLess(outcome_0.tp_price, outcome_0.entry_price)
        self.assertGreater(outcome_0.sl_price, outcome_0.entry_price)

        # Test Short TP hit
        lows[2] = 1.0900  # Falls below TP
        outcomes = short_engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        self.assertEqual(outcomes[0].outcome, BarrierOutcome.TAKE_PROFIT)
        self.assertEqual(outcomes[0].target, 1)

    def test_10_trading_costs_and_slippage_deduction(self):
        """
        TEST 10: Verify spread, slippage and swap costs are deducted from Net PnL.
        Net PnL must be strictly less than Gross PnL.
        """
        opens =  [1.1000] * 10
        highs =  [1.1000] * 10
        lows =   [1.0990] * 10
        closes = [1.1000] * 10
        vol =    [0.0050] * 10

        # Bar 2 hits TP
        highs[2] = 1.1080

        ts, el, di = self._strict_masks(len(opens))
        outcomes = self.engine.generate_labels(opens, highs, lows, closes, volatilities=vol, timestamps=ts, eligibility_mask=el, discontinuity_mask=di)
        outcome_0 = outcomes[0]

        self.assertGreater(outcome_0.total_costs_pips, 0.0)
        self.assertLess(outcome_0.net_pnl_pips, outcome_0.gross_pnl_pips)
        expected_costs = (self.config.spread_pips + 2 * self.config.slippage_pips + outcome_0.hold_duration * self.config.swap_per_bar_pips)
        self.assertAlmostEqual(outcome_0.total_costs_pips, expected_costs, places=4)


if __name__ == "__main__":
    unittest.main()
