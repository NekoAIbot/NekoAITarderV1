"""Risk decision module for Flux.

RiskManager is the ultimate authority. This module wraps the existing
RiskManager from app.risk_manager and adds trade-intelligence-aware
decision logic on top.

Scope (V1):
- Accept a qualified Opportunity + StrategySelection + EV result.
- Submit the intent to RiskManager.
- Receive the risk decision (approved / rejected / modified).
- Return a RiskDecision with the outcome and reason.

Scope (NOT in V1):
- No automatic position sizing beyond what RiskManager provides.
- No pyramiding.
- No martingale.
- No live order submission.
- No broker connection.
- No MT5 startup.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.models.opportunity import Opportunity
from app.models.strategy import StrategySelection, StrategyType, StrategyConfig, select_strategy
from app.models.expected_value import ExpectedValueResult, CostModel, compute_expected_value
from app.models.qualification import qualify_opportunity, QualificationStatus
from app.models.opportunity import build_opportunity, build_opportunities


# ---------------------------------------------------------------------------
# Risk decision outcome
# ---------------------------------------------------------------------------

class RiskDecisionStatus(str, Enum):
    """Explicit risk decision outcomes."""

    APPROVED = "APPROVED"
    REJECTED_LOW_EV = "REJECTED_LOW_EV"          # EV <= 0
    REJECTED_RISK_MANAGER = "REJECTED_RISK_MANAGER"  # RiskManager said no
    REJECTED_INVALID = "REJECTED_INVALID"          # opportunity/strategy invalid
    REJECTED_STRATEGY_NO_TRADE = "REJECTED_STRATEGY_NO_TRADE"
    PENDING_MANUAL = "PENDING_MANUAL"              # reserved for future


@dataclass
class RiskDecision:
    """Final risk decision for a strategy-selected opportunity.

    This is the output of the risk stage. It is the gate before any
    execution would happen (execution is NOT in V1).

    Attributes:
        status: APPROVED or REJECTED_*.
        opportunity_id: The opportunity this decision applies to.
        symbol: Trading symbol.
        strategy: The selected strategy.
        predicted_return: The model's predicted return.
        expected_value: The computed EV.
        ev_positive: Whether EV is positive.
        lot_size: The lot size approved by RiskManager (0.0 if rejected).
        risk_reason: Human-readable reason for the decision.
        riskmanger_reason: Raw reason from RiskManager, if available.
        approved_by_riskmanager: Whether RiskManager explicitly approved.
    """

    status: RiskDecisionStatus
    opportunity_id: str
    symbol: str
    strategy: StrategyType
    predicted_return: float
    expected_value: float
    ev_positive: bool
    lot_size: float = 0.0
    risk_reason: str = ""
    riskmanger_reason: str | None = None
    approved_by_riskmanager: bool = False

    # Traceability
    opportunity: Opportunity | None = None
    strategy_selection: StrategySelection | None = None
    ev_result: ExpectedValueResult | None = None

    def is_approved(self) -> bool:
        return self.status == RiskDecisionStatus.APPROVED


# ---------------------------------------------------------------------------
# Risk decision engine
# ---------------------------------------------------------------------------

class RiskDecisionEngine:
    """Deterministic risk decision engine.

    Flow:
        1. Reject if strategy is NO_TRADE
        2. Reject if EV <= 0
        3. Submit to RiskManager for lot-size approval
        4. Return APPROVED or REJECTED_RISK_MANAGER

    RiskManager is the ultimate authority. If RiskManager rejects or
    modifies the lot, that decision is preserved in the RiskDecision.
    """

    def __init__(
        self,
        risk_manager_factory=None,
        default_lot: float = 0.01,
    ):
        """Initialize the risk decision engine.

        Args:
            risk_manager_factory: Callable that returns a RiskManager instance.
                If None, uses app.risk_manager.RiskManager.
            default_lot: Default lot size if RiskManager cannot be used.
        """
        self._risk_manager_factory = risk_manager_factory
        self._default_lot = default_lot

    def decide(
        self,
        opportunity: Opportunity,
        strategy_selection: StrategySelection,
        ev_result: ExpectedValueResult,
    ) -> RiskDecision:
        """Run the risk decision pipeline.

        Args:
            opportunity: The qualified Opportunity.
            strategy_selection: The selected StrategySelection.
            ev_result: The computed ExpectedValueResult.

        Returns:
            RiskDecision with the final outcome.
        """
        # Step 1: Reject NO_TRADE strategies
        if strategy_selection.strategy == StrategyType.NO_TRADE:
            return RiskDecision(
                status=RiskDecisionStatus.REJECTED_STRATEGY_NO_TRADE,
                opportunity_id=opportunity.id,
                symbol=opportunity.symbol,
                strategy=strategy_selection.strategy,
                predicted_return=opportunity.predicted_return,
                expected_value=ev_result.expected_value,
                ev_positive=ev_result.is_positive_ev,
                risk_reason=strategy_selection.reason,
            )

        # Step 2: Reject non-positive EV
        if not ev_result.is_positive_ev:
            return RiskDecision(
                status=RiskDecisionStatus.REJECTED_LOW_EV,
                opportunity_id=opportunity.id,
                symbol=opportunity.symbol,
                strategy=strategy_selection.strategy,
                predicted_return=opportunity.predicted_return,
                expected_value=ev_result.expected_value,
                ev_positive=False,
                risk_reason=(
                    f"EV={ev_result.expected_value:+.6f} <= 0. "
                    f"predicted_return={opportunity.predicted_return:+.6f}, "
                    f"costs={ev_result.total_costs:.6f}"
                ),
            )

        # Step 3: Submit to RiskManager
        try:
            rm = self._get_risk_manager()
            approved, lot, rm_reason = self._ask_risk_manager(
                rm, opportunity, strategy_selection, ev_result
            )
        except Exception as e:
            # If RiskManager is unavailable, fail closed — no trade
            return RiskDecision(
                status=RiskDecisionStatus.REJECTED_RISK_MANAGER,
                opportunity_id=opportunity.id,
                symbol=opportunity.symbol,
                strategy=strategy_selection.strategy,
                predicted_return=opportunity.predicted_return,
                expected_value=ev_result.expected_value,
                ev_positive=True,
                lot_size=0.0,
                risk_reason=f"RiskManager unavailable: {e}",
                riskmanger_reason=str(e),
            )

        if approved:
            return RiskDecision(
                status=RiskDecisionStatus.APPROVED,
                opportunity_id=opportunity.id,
                symbol=opportunity.symbol,
                strategy=strategy_selection.strategy,
                predicted_return=opportunity.predicted_return,
                expected_value=ev_result.expected_value,
                ev_positive=True,
                lot_size=lot,
                risk_reason=f"RiskManager approved: {rm_reason}",
                riskmanger_reason=rm_reason,
                approved_by_riskmanager=True,
            )
        else:
            return RiskDecision(
                status=RiskDecisionStatus.REJECTED_RISK_MANAGER,
                opportunity_id=opportunity.id,
                symbol=opportunity.symbol,
                strategy=strategy_selection.strategy,
                predicted_return=opportunity.predicted_return,
                expected_value=ev_result.expected_value,
                ev_positive=True,
                lot_size=0.0,
                risk_reason=f"RiskManager rejected: {rm_reason}",
                riskmanger_reason=rm_reason,
            )

    def _get_risk_manager(self):
        if self._risk_manager_factory is not None:
            return self._risk_manager_factory()
        # Default: import and instantiate RiskManager
        from app.risk_manager import RiskManager
        return RiskManager()

    def _ask_risk_manager(
        self,
        rm,
        opportunity: Opportunity,
        strategy_selection: StrategySelection,
        ev_result: ExpectedValueResult,
    ) -> tuple[bool, float, str]:
        """Submit to RiskManager and interpret the result.

        The RiskManager's risk_approve_intent is the gate. We pass
        the opportunity's symbol, direction, and a suggested lot.
        RiskManager returns (approved, lot) or equivalent.

        Args:
            rm: RiskManager instance.
            opportunity: The Opportunity.
            strategy_selection: The StrategySelection.
            ev_result: The ExpectedValueResult.

        Returns:
            (approved: bool, lot: float, reason: str)
        """
        # Determine direction string for RiskManager
        direction = "BUY" if opportunity.direction.value == "LONG" else "SELL"

        # Use a conservative default lot as the suggestion
        suggested_lot = self._default_lot

        # Ask RiskManager
        approved = rm.risk_approve_intent(
            symbol=opportunity.symbol,
            signal=direction,
            volume=suggested_lot,
        )

        if approved:
            lot = rm.get_lot()
            return (True, lot, f"approved at lot={lot:.5f}")
        else:
            return (False, 0.0, "RiskManager rejected the trade intent")


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def make_risk_decision(
    opportunity: Opportunity,
    strategy_selection: StrategySelection,
    ev_result: ExpectedValueResult,
    risk_manager_factory=None,
    default_lot: float = 0.01,
) -> RiskDecision:
    """Convenience function: run the full risk decision pipeline.

    Args:
        opportunity: Qualified Opportunity.
        strategy_selection: Selected StrategySelection.
        ev_result: Computed ExpectedValueResult.
        risk_manager_factory: Optional custom RiskManager factory.
        default_lot: Default lot if RiskManager unavailable.

    Returns:
        RiskDecision.
    """
    engine = RiskDecisionEngine(
        risk_manager_factory=risk_manager_factory,
        default_lot=default_lot,
    )
    return engine.decide(opportunity, strategy_selection, ev_result)


# ---------------------------------------------------------------------------
# Pipeline: opportunity → strategy → qualification → EV → risk
# ---------------------------------------------------------------------------

def run_trade_pipeline(
    prediction: Any,  # Prediction from ai_model
    trade_id: str,
    cost_model: CostModel | None = None,
    strategy_config: StrategyConfig | None = None,
    allowed_symbols: set[str] | None = None,
    banned_symbols: set[str] | None = None,
    min_signal_magnitude: float = 0.0001,
    risk_manager_factory=None,
    default_lot: float = 0.01,
) -> RiskDecision:
    """Run the full V1 trade intelligence pipeline.

    This is the canonical pipeline:

        PREDICTION
        → OPPORTUNITY
        → STRATEGY
        → QUALIFICATION
        → EXPECTED VALUE
        → RISK DECISION

    Each step is explicit and testable. No step is hidden.

    Args:
        prediction: Prediction from ai_model.predict_symbol().
        trade_id: Unique trade/opportunity ID.
        cost_model: Optional CostModel. Uses defaults if None.
        strategy_config: Optional StrategyConfig. Uses defaults if None.
        allowed_symbols: Optional symbol allowlist.
        banned_symbols: Optional symbol blocklist.
        min_signal_magnitude: Minimum signal magnitude for qualification.
        risk_manager_factory: Optional custom RiskManager factory.
        default_lot: Default lot if RiskManager unavailable.

    Returns:
        RiskDecision — the final output of the V1 pipeline.
    """
    # Step 1: Build Opportunity
    opportunity = build_opportunity(prediction, trade_id)

    # Step 2: Select Strategy
    strategy = select_strategy(opportunity, config=strategy_config)

    # Step 3: Qualify
    qualification = qualify_opportunity(
        opportunity=opportunity,
        strategy_type=strategy.strategy,
        allowed_symbols=allowed_symbols,
        banned_symbols=banned_symbols,
        min_signal_magnitude=min_signal_magnitude,
    )

    # If qualification fails, short-circuit to rejection.
    # Distinguish between "no actionable signal" (weak/flat prediction)
    # and other failures (invalid features, banned symbol, etc.).
    if not qualification.is_pass():
        if qualification.status == QualificationStatus.FAIL_NO_SIGNAL:
            return RiskDecision(
                status=RiskDecisionStatus.REJECTED_STRATEGY_NO_TRADE,
                opportunity_id=opportunity.id,
                symbol=opportunity.symbol,
                strategy=strategy.strategy,
                predicted_return=opportunity.predicted_return,
                expected_value=0.0,
                ev_positive=False,
                risk_reason=qualification.reason,
            )
        return RiskDecision(
            status=RiskDecisionStatus.REJECTED_INVALID,
            opportunity_id=opportunity.id,
            symbol=opportunity.symbol,
            strategy=strategy.strategy,
            predicted_return=opportunity.predicted_return,
            expected_value=0.0,
            ev_positive=False,
            risk_reason=qualification.reason,
        )

    # Step 4: Compute Expected Value.
    # EV uses the magnitude of predicted return (profit potential),
    # minus deterministic costs. For LONG: predicted_return > 0 → profit.
    # For SHORT: predicted_return < 0 → we profit from the decline,
    # so the profit magnitude is abs(predicted_return).
    if cost_model is None:
        cost_model = CostModel()
    ev_result = compute_expected_value(opportunity, cost_model=cost_model)

    # Step 5: Risk Decision
    return make_risk_decision(
        opportunity=opportunity,
        strategy_selection=strategy,
        ev_result=ev_result,
        risk_manager_factory=risk_manager_factory,
        default_lot=default_lot,
    )
