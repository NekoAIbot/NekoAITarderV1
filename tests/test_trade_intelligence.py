# tests/test_trade_intelligence.py
"""Tests for Flux V1 trade intelligence: Opportunity, Strategy, Qualification, EV, Risk.

These tests use duck-typed prediction fakes (no pandas import) so they run
on Android/Termux where pandas is unavailable. The real pipeline uses
ai_model.Prediction which satisfies the same interface.
"""

from __future__ import annotations

import unittest

from app.models.opportunity import (
    Opportunity,
    OpportunityThesis,
    Direction,
    PredictionLike,
    direction_from_prediction,
    build_opportunity,
    build_opportunities,
)
from app.models.strategy import (
    StrategyType,
    StrategyConfig,
    StrategySelection,
    select_strategy,
)
from app.models.qualification import (
    QualificationStatus,
    QualificationResult,
    qualify_opportunity,
)
from app.models.expected_value import (
    CostModel,
    ExpectedValueResult,
    compute_expected_value,
)
from app.models.risk_decision import (
    RiskDecisionStatus,
    RiskDecision,
    RiskDecisionEngine,
    make_risk_decision,
    run_trade_pipeline,
)



# ---------------------------------------------------------------------------
# Duck-typed prediction fake (no pandas)
# ---------------------------------------------------------------------------

class FakePrediction:
    """A duck-typed prediction that satisfies PredictionLike.

    This stands in for app.models.ai_model.Prediction in tests that run
    on Android/Termux (where importing ai_model triggers the pandas-stubs
    namespace clash).
    """

    def __init__(
        self,
        *,
        symbol: str = "EURUSD",
        predicted_return: float = 0.0025,
        regime: int = 1,
        timestamp: str = "2026-01-01T12:00:00",
        model_id: str = "fx_regime_models.joblib",
        model_version: str = "1.0.0",
        feature_schema: str = "19-feature v1",
        feature_valid: bool = True,
        sufficient_history: bool = True,
        prediction_id: str = "pred-eurusd-2026-01-01T12:00:00",
    ):
        from datetime import datetime

        self.symbol = symbol
        self.predicted_return = predicted_return
        self.regime = regime
        self.timestamp = datetime.fromisoformat(timestamp)
        self.model_id = model_id
        self.model_version = model_version
        self.feature_schema = feature_schema
        self.feature_valid = feature_valid
        self.sufficient_history = sufficient_history
        self.prediction_id = prediction_id
        self.magnitude = abs(predicted_return)


def _make_prediction(**kwargs) -> FakePrediction:
    return FakePrediction(**kwargs)


def _make_opportunity(
    symbol: str = "EURUSD",
    predicted_return: float = 0.0025,
    regime: int = 1,
    timestamp: str = "2026-01-01T12:00:00",
    feature_valid: bool = True,
    sufficient_history: bool = True,
) -> Opportunity:
    """Build an Opportunity from a FakePrediction."""
    pred = _make_prediction(
        symbol=symbol,
        predicted_return=predicted_return,
        regime=regime,
        timestamp=timestamp,
        feature_valid=feature_valid,
        sufficient_history=sufficient_history,
    )
    return build_opportunity(pred, trade_id=f"opp-{symbol}-{timestamp}")


# ---------------------------------------------------------------------------
# Dummy RiskManager for tests
# ---------------------------------------------------------------------------

class _DummyRiskManager:
    """Fake RiskManager that always approves at the suggested lot."""

    def __init__(self, lot: float = 0.05):
        self.lot = lot
        self.approved_this_session = False

    def risk_approve_intent(self, symbol, signal, volume):
        self.approved_this_session = True
        return True

    def get_lot(self):
        return self.lot


# =========================================================================
# Direction tests
# =========================================================================

class TestDirectionClassification(unittest.TestCase):
    """Direction classification from predicted_return."""

    def test_positive_return_is_long(self):
        self.assertEqual(direction_from_prediction(_make_prediction(predicted_return=0.0025)), Direction.LONG)

    def test_negative_return_is_short(self):
        self.assertEqual(direction_from_prediction(_make_prediction(predicted_return=-0.0025)), Direction.SHORT)

    def test_near_zero_is_flat(self):
        self.assertEqual(direction_from_prediction(_make_prediction(predicted_return=0.0)), Direction.FLAT)
        self.assertEqual(direction_from_prediction(_make_prediction(predicted_return=1e-10)), Direction.FLAT)
        self.assertEqual(direction_from_prediction(_make_prediction(predicted_return=-1e-10)), Direction.FLAT)

    def test_boundary_just_above_threshold_is_long(self):
        # Threshold is 1e-9: > 1e-9 → LONG, <= 1e-9 → FLAT
        self.assertEqual(direction_from_prediction(_make_prediction(predicted_return=2e-9)), Direction.LONG)

    def test_boundary_just_below_threshold_is_short(self):
        # Threshold is 1e-9: < -1e-9 → SHORT, >= -1e-9 → FLAT
        self.assertEqual(direction_from_prediction(_make_prediction(predicted_return=-2e-9)), Direction.SHORT)


# =========================================================================
# Opportunity tests
# =========================================================================

class TestOpportunityFromPrediction(unittest.TestCase):
    """Opportunity creation from a Prediction."""

    def test_valid_opportunity_long(self):
        opp = _make_opportunity(predicted_return=0.003)
        self.assertEqual(opp.symbol, "EURUSD")
        self.assertEqual(opp.direction, Direction.LONG)
        self.assertTrue(opp.is_valid())
        self.assertAlmostEqual(opp.predicted_return, 0.003)
        self.assertAlmostEqual(opp.magnitude, 0.003)
        self.assertIn("upside", opp.thesis)

    def test_valid_opportunity_short(self):
        opp = _make_opportunity(predicted_return=-0.002)
        self.assertEqual(opp.direction, Direction.SHORT)
        self.assertTrue(opp.is_valid())
        self.assertIn("downside", opp.thesis)

    def test_invalid_feature_flag(self):
        opp = _make_opportunity(feature_valid=False)
        self.assertFalse(opp.is_valid())
        self.assertFalse(opp.feature_valid)

    def test_insufficient_history_flag(self):
        opp = _make_opportunity(sufficient_history=False)
        self.assertFalse(opp.is_valid())
        self.assertFalse(opp.sufficient_history)

    def test_opportunity_id_format(self):
        opp = _make_opportunity()
        self.assertIn("opp-EURUSD", opp.id)

    def test_opportunity_roundtrip_values(self):
        opp = _make_opportunity(
            symbol="GBPJPY",
            predicted_return=0.005,
            regime=2,
        )
        self.assertEqual(opp.symbol, "GBPJPY")
        self.assertEqual(opp.direction, Direction.LONG)
        self.assertEqual(opp.regime, 2)
        self.assertIn("GBPJPY", opp.id)

    def test_flat_opportunity_has_neutral_thesis(self):
        opp = _make_opportunity(predicted_return=0.0)
        self.assertEqual(opp.direction, Direction.FLAT)
        self.assertIn("neutral", opp.thesis)

    def test_opportunity_thesis_components(self):
        opp = _make_opportunity(predicted_return=0.003, regime=1)
        self.assertIn("predicted_return", opp.thesis_components)
        self.assertIn("regime", opp.thesis_components)
        self.assertEqual(opp.thesis_components["regime"], 1)
        self.assertAlmostEqual(opp.thesis_components["predicted_return"], 0.003)


# =========================================================================
# Strategy tests
# =========================================================================

class TestStrategySelection(unittest.TestCase):
    """Deterministic strategy selection."""

    def test_long_strong_signal(self):
        opp = _make_opportunity(predicted_return=0.003, regime=1)
        sel = select_strategy(opp)
        self.assertEqual(sel.strategy, StrategyType.LONG_BIAS)
        self.assertTrue(sel.is_actionable())
        self.assertIn("LONG_BIAS", sel.reason)

    def test_short_strong_signal(self):
        opp = _make_opportunity(predicted_return=-0.003, regime=2)
        sel = select_strategy(opp)
        self.assertEqual(sel.strategy, StrategyType.SHORT_BIAS)
        self.assertTrue(sel.is_actionable())
        self.assertIn("SHORT_BIAS", sel.reason)

    def test_near_zero_signal_no_trade(self):
        opp = _make_opportunity(predicted_return=1e-10)
        sel = select_strategy(opp)
        self.assertEqual(sel.strategy, StrategyType.NO_TRADE)
        self.assertFalse(sel.is_actionable())

    def test_below_trade_threshold_no_trade(self):
        opp = _make_opportunity(predicted_return=0.00003)
        sel = select_strategy(opp)
        self.assertEqual(sel.strategy, StrategyType.NO_TRADE)

    def test_custom_trade_threshold(self):
        config = StrategyConfig(trade_threshold=0.001)
        opp = _make_opportunity(predicted_return=0.0005)
        sel = select_strategy(opp, config=config)
        self.assertEqual(sel.strategy, StrategyType.NO_TRADE)

        opp2 = _make_opportunity(predicted_return=0.005)
        sel2 = select_strategy(opp2, config=config)
        self.assertEqual(sel2.strategy, StrategyType.LONG_BIAS)

    def test_invalid_opportunity_no_trade(self):
        opp = _make_opportunity(feature_valid=False)
        sel = select_strategy(opp)
        self.assertEqual(sel.strategy, StrategyType.NO_TRADE)
        self.assertIn("invalid", sel.reason.lower())

    def test_insufficient_history_no_trade(self):
        opp = _make_opportunity(sufficient_history=False)
        sel = select_strategy(opp)
        self.assertEqual(sel.strategy, StrategyType.NO_TRADE)

    def test_strategy_selection_preserves_opportunity_id(self):
        opp = _make_opportunity(predicted_return=0.002)
        sel = select_strategy(opp)
        self.assertEqual(sel.opportunity_id, opp.id)

    def test_strategy_selection_preserves_regime(self):
        opp = _make_opportunity(regime=2, predicted_return=-0.002)
        sel = select_strategy(opp)
        self.assertEqual(sel.regime, 2)

    def test_strategy_selection_preserves_direction(self):
        opp = _make_opportunity(predicted_return=-0.002)
        sel = select_strategy(opp)
        self.assertEqual(sel.direction, Direction.SHORT)


# =========================================================================
# Qualification tests
# =========================================================================

class TestQualification(unittest.TestCase):
    """Explicit qualification gating."""

    def test_valid_trade_passes(self):
        opp = _make_opportunity(predicted_return=0.003)
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy, min_signal_magnitude=0.0001)
        self.assertTrue(result.is_pass())
        self.assertEqual(result.status, QualificationStatus.PASS)
        self.assertEqual(len(result.failed_checks), 0)

    def test_no_trade_strategy_fails(self):
        opp = _make_opportunity(predicted_return=1e-10)
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy)
        self.assertFalse(result.is_pass())
        self.assertEqual(result.status, QualificationStatus.FAIL_NO_SIGNAL)

    def test_invalid_features_fails(self):
        opp = _make_opportunity(feature_valid=False)
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy)
        self.assertFalse(result.is_pass())
        self.assertEqual(result.status, QualificationStatus.FAIL_INVALID_FEATURES)

    def test_insufficient_history_fails(self):
        opp = _make_opportunity(sufficient_history=False)
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy)
        self.assertFalse(result.is_pass())
        self.assertEqual(result.status, QualificationStatus.FAIL_INSUFFICIENT_HISTORY)

    def test_banned_symbol_fails(self):
        opp = _make_opportunity()
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy, banned_symbols={"EURUSD"})
        self.assertFalse(result.is_pass())
        self.assertEqual(result.status, QualificationStatus.FAIL_SYMBOL_BLOCKED)

    def test_unallowed_symbol_fails(self):
        opp = _make_opportunity(symbol="GBPJPY")
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy, allowed_symbols={"EURUSD"})
        self.assertFalse(result.is_pass())
        self.assertEqual(result.status, QualificationStatus.FAIL_SYMBOL_BLOCKED)

    def test_allowed_symbol_passes(self):
        opp = _make_opportunity()
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy, allowed_symbols={"EURUSD"})
        self.assertTrue(result.is_pass())

    def test_signal_too_weak_fails(self):
        opp = _make_opportunity(predicted_return=0.00003)
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy, min_signal_magnitude=0.0001)
        self.assertFalse(result.is_pass())
        self.assertEqual(result.status, QualificationStatus.FAIL_NO_SIGNAL)

    def test_qualification_reason_includes_details(self):
        opp = _make_opportunity(predicted_return=0.005, regime=2)
        sel = select_strategy(opp)
        result = qualify_opportunity(opp, sel.strategy)
        self.assertIn("Qualified", result.reason)
        self.assertIn("EURUSD", result.reason)
        self.assertIn("LONG_BIAS", result.reason)


# =========================================================================
# Expected value tests
# =========================================================================

class TestExpectedValue(unittest.TestCase):
    """EV computation with explicit cost model."""

    def test_positive_ev_above_costs(self):
        opp = _make_opportunity(predicted_return=0.003)
        cost = CostModel(fee_per_trade=0.0001, slippage_per_trade=0.00005, spread_bps=10)
        ev = compute_expected_value(opp, cost_model=cost)
        expected = 0.003 - cost.total_cost
        self.assertAlmostEqual(ev.expected_value, expected)
        self.assertTrue(ev.is_positive_ev)
        self.assertAlmostEqual(ev.predicted_return, 0.003)
        self.assertAlmostEqual(ev.total_costs, cost.total_cost)

    def test_negative_ev_below_costs(self):
        opp = _make_opportunity(predicted_return=0.0001)
        ev = compute_expected_value(opp)
        self.assertFalse(ev.is_positive_ev)
        self.assertLess(ev.expected_value, 0)

    def test_default_cost_model(self):
        cost = CostModel()
        expected_total = 0.0001 + 0.00005 + 10.0 / 10000.0
        self.assertAlmostEqual(cost.total_cost, expected_total)

    def test_ev_short_direction(self):
        opp = _make_opportunity(predicted_return=-0.003)
        ev = compute_expected_value(opp)
        # Short: EV = abs(-0.003) - costs = 0.003 - ~0.00115 = positive
        self.assertTrue(ev.is_positive_ev)
        self.assertAlmostEqual(ev.expected_value, 0.003 - CostModel().total_cost)

    def test_zero_predicted_return_ev(self):
        opp = _make_opportunity(predicted_return=0.0)
        ev = compute_expected_value(opp)
        self.assertEqual(ev.expected_value, -ev.total_costs)
        self.assertFalse(ev.is_positive_ev)

    def test_invalid_opportunity_raises(self):
        opp = _make_opportunity(feature_valid=False)
        with self.assertRaises(ValueError):
            compute_expected_value(opp)

    def test_ev_result_is_consistent(self):
        opp = _make_opportunity(predicted_return=0.004)
        ev = compute_expected_value(opp)
        self.assertAlmostEqual(ev.expected_value, ev.predicted_return - ev.total_costs)

    def test_confidence_note_explicit(self):
        opp = _make_opportunity(predicted_return=0.001)
        ev = compute_expected_value(opp)
        note = ev.confidence_note
        self.assertIn("regressor", note.lower())
        self.assertIn("not a classifier", note.lower())
        self.assertIn("No legitimate", note)


# =========================================================================
# Risk decision tests
# =========================================================================

class TestRiskDecision(unittest.TestCase):
    """Risk decision pipeline."""

    def setUp(self):
        self.rm = _DummyRiskManager(lot=0.05)

    def test_no_trade_strategy_rejected(self):
        opp = _make_opportunity(predicted_return=0.00001)
        sel = select_strategy(opp)
        ev = compute_expected_value(opp)
        decision = make_risk_decision(opp, sel, ev, risk_manager_factory=lambda: self.rm)
        self.assertEqual(decision.status, RiskDecisionStatus.REJECTED_STRATEGY_NO_TRADE)
        self.assertFalse(decision.is_approved())
        self.assertEqual(decision.lot_size, 0.0)

    def test_low_ev_rejected(self):
        opp = _make_opportunity(predicted_return=0.0001)
        sel = select_strategy(opp)
        ev = compute_expected_value(opp)
        decision = make_risk_decision(opp, sel, ev, risk_manager_factory=lambda: self.rm)
        self.assertEqual(decision.status, RiskDecisionStatus.REJECTED_LOW_EV)
        self.assertFalse(decision.is_approved())

    def test_positive_ev_approved_by_riskmanager(self):
        opp = _make_opportunity(predicted_return=0.003)
        sel = select_strategy(opp)
        ev = compute_expected_value(opp)
        decision = make_risk_decision(opp, sel, ev, risk_manager_factory=lambda: self.rm)
        self.assertEqual(decision.status, RiskDecisionStatus.APPROVED)
        self.assertTrue(decision.is_approved())
        self.assertEqual(decision.lot_size, 0.05)
        self.assertTrue(decision.approved_by_riskmanager)
        self.assertTrue(self.rm.approved_this_session)

    def test_approved_decision_preserves_traceability(self):
        opp = _make_opportunity(predicted_return=0.003)
        sel = select_strategy(opp)
        ev = compute_expected_value(opp)
        decision = make_risk_decision(opp, sel, ev, risk_manager_factory=lambda: self.rm)
        self.assertEqual(decision.opportunity_id, opp.id)
        self.assertEqual(decision.symbol, "EURUSD")
        self.assertAlmostEqual(decision.predicted_return, 0.003)
        self.assertAlmostEqual(decision.expected_value, ev.expected_value)

    def test_riskmanager_rejection_propagates(self):
        rm = _DummyRiskManager(lot=0.05)
        rm.risk_approve_intent = lambda *a, **kw: False
        opp = _make_opportunity(predicted_return=0.003)
        sel = select_strategy(opp)
        ev = compute_expected_value(opp)
        decision = make_risk_decision(opp, sel, ev, risk_manager_factory=lambda: rm)
        self.assertEqual(decision.status, RiskDecisionStatus.REJECTED_RISK_MANAGER)
        self.assertFalse(decision.is_approved())

    def test_run_trade_pipeline_full(self):
        pred = _make_prediction(predicted_return=0.003, symbol="EURUSD")
        decision = run_trade_pipeline(
            prediction=pred,
            trade_id="trade-001",
            risk_manager_factory=lambda: self.rm,
        )
        self.assertEqual(decision.status, RiskDecisionStatus.APPROVED)
        self.assertEqual(decision.lot_size, 0.05)
        self.assertTrue(decision.approved_by_riskmanager)

    def test_run_trade_pipeline_short_signal(self):
        pred = _make_prediction(predicted_return=-0.003, symbol="GBPJPY")
        decision = run_trade_pipeline(
            prediction=pred,
            trade_id="trade-002",
            risk_manager_factory=lambda: self.rm,
        )
        self.assertEqual(decision.status, RiskDecisionStatus.APPROVED)
        self.assertEqual(decision.lot_size, 0.05)

    def test_run_trade_pipeline_no_signal(self):
        pred = _make_prediction(predicted_return=0.00001, symbol="EURUSD")
        decision = run_trade_pipeline(
            prediction=pred,
            trade_id="trade-003",
            risk_manager_factory=lambda: self.rm,
        )
        self.assertEqual(decision.status, RiskDecisionStatus.REJECTED_STRATEGY_NO_TRADE)

    def test_run_trade_pipeline_banned_symbol(self):
        pred = _make_prediction(predicted_return=0.003, symbol="BADSYM")
        decision = run_trade_pipeline(
            prediction=pred,
            trade_id="trade-004",
            banned_symbols={"BADSYM"},
            risk_manager_factory=lambda: self.rm,
        )
        self.assertEqual(decision.status, RiskDecisionStatus.REJECTED_INVALID)


# =========================================================================
# OpportunityThesis value object
# =========================================================================

class TestOpportunityThesis(unittest.TestCase):
    """OpportunityThesis value object."""

    def test_thesis_roundtrip(self):
        thesis = OpportunityThesis(name="upside_bias", detail="Positive predicted return", driver="predicted_return")
        self.assertEqual(thesis.name, "upside_bias")
        self.assertIn("Positive", thesis.detail)
        self.assertEqual(thesis.driver, "predicted_return")

    def test_thesis_defaults(self):
        thesis = OpportunityThesis(name="default")
        self.assertEqual(thesis.name, "default")
        self.assertEqual(thesis.detail, "")
        self.assertEqual(thesis.driver, "")


# =========================================================================
# Batched opportunities
# =========================================================================

class TestBatchedOpportunities(unittest.TestCase):
    """build_opportunities for multiple symbols."""

    def test_batch_builds_several(self):
        preds = {
            "EURUSD": _make_prediction(symbol="EURUSD", predicted_return=0.001),
            "GBPJPY": _make_prediction(symbol="GBPJPY", predicted_return=-0.002),
            "USDCHF": _make_prediction(symbol="USDCHF", predicted_return=0.0),
        }
        ops = build_opportunities(preds, trade_id_prefix="BATCH")
        self.assertEqual(len(ops), 3)
        self.assertIn("EURUSD", ops)
        self.assertIn("GBPJPY", ops)
        self.assertIn("USDCHF", ops)
        self.assertEqual(ops["EURUSD"].direction, Direction.LONG)
        self.assertEqual(ops["GBPJPY"].direction, Direction.SHORT)
        self.assertEqual(ops["USDCHF"].direction, Direction.FLAT)

    def test_batch_sorted_by_symbol(self):
        preds = {
            "ZZZ": _make_prediction(symbol="ZZZ", predicted_return=0.001),
            "AAA": _make_prediction(symbol="AAA", predicted_return=0.001),
        }
        ops = build_opportunities(preds, trade_id_prefix="SORT")
        # Should be sorted: AAA first
        symbols = list(ops.keys())
        self.assertEqual(symbols[0], "AAA")
        self.assertEqual(symbols[1], "ZZZ")


# =========================================================================
# Pipeline composability
# =========================================================================

class TestPipelineComposability(unittest.TestCase):
    """End-to-end composability of the pipeline stages."""

    def test_long_signal_full_pipeline(self):
        pred = _make_prediction(predicted_return=0.003, symbol="EURUSD")
        decision = run_trade_pipeline(pred, trade_id="pipe-001",
                                      risk_manager_factory=lambda: _DummyRiskManager(0.10))
        self.assertTrue(decision.is_approved())
        self.assertEqual(decision.lot_size, 0.10)
        self.assertAlmostEqual(decision.expected_value, 0.003 - CostModel().total_cost)

    def test_short_signal_full_pipeline(self):
        pred = _make_prediction(predicted_return=-0.004, symbol="GBPJPY")
        decision = run_trade_pipeline(pred, trade_id="pipe-002",
                                      risk_manager_factory=lambda: _DummyRiskManager(0.08))
        self.assertTrue(decision.is_approved())
        self.assertEqual(decision.lot_size, 0.08)
        self.assertEqual(decision.strategy, StrategyType.SHORT_BIAS)
        # Short: EV = abs(-0.004) - costs = 0.004 - ~0.00115 > 0
        self.assertAlmostEqual(decision.expected_value, 0.004 - CostModel().total_cost)

    def test_weak_signal_rejected_all_stages(self):
        pred = _make_prediction(predicted_return=1e-10, symbol="EURUSD")
        decision = run_trade_pipeline(pred, trade_id="pipe-003",
                                      risk_manager_factory=lambda: _DummyRiskManager(0.05))
        self.assertFalse(decision.is_approved())
        self.assertEqual(decision.status, RiskDecisionStatus.REJECTED_STRATEGY_NO_TRADE)

    def test_empty_prediction_rejected(self):
        pred = _make_prediction(predicted_return=0.0, feature_valid=False)
        decision = run_trade_pipeline(pred, trade_id="pipe-004",
                                      risk_manager_factory=lambda: _DummyRiskManager(0.05))
        self.assertFalse(decision.is_approved())


# =========================================================================
# Run all tests
# =========================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
