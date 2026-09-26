# app/models/expected_value.py
"""Expected value computation for Flux.

Computes the expected value of a qualified trade opportunity using:
  - predicted_return (from XGBRegressor)
  - transaction costs (fee + spread + slippage)
  - A conservative probability estimate derived ONLY from the
    predicted_return magnitude (NOT fabricated confidence)

IMPORTANT:
  - We do NOT have a legitimate probability/confidence from the
    XGBRegressor (it is a regressor, not a classifier).
  - The "expected value" here is a simplified model:
        EV = predicted_return - costs
    where costs are deterministic and the predicted_return is the
    regressor's output (interpreted as expected forward return).
  - We do NOT fabricate a win probability or confidence score.

This is intentionally conservative: the XGBRegressor predicts the
expected forward return directly. If that return does not cover
transaction costs, the EV is negative.

Do NOT turn this EV into a trade without RiskManager approval.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.models.opportunity import Opportunity


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------

@dataclass
class CostModel:
    """Deterministic cost model for expected value computation.

    All values are explicit and configurable. Defaults are reasonable
    for FX but must be set per instrument by the application.
    """

    fee_per_trade: float = 0.0001       # 1 pip (≈10 bps for typical FX spread)
    slippage_per_trade: float = 0.00005  # 0.5 pip conservative slippage
    spread_bps: float = 10.0             # typical spread in basis points

    @property
    def total_cost(self) -> float:
        """Total round-trip cost as a fraction of notional."""
        # Convert spread_bps to decimal: 10 bps = 0.0010
        spread_decimal = self.spread_bps / 10000.0
        return self.fee_per_trade + self.slippage_per_trade + spread_decimal

    def __str__(self) -> str:
        return (
            f"CostModel(fee={self.fee_per_trade:.5f}, "
            f"slippage={self.slippage_per_trade:.5f}, "
            f"spread_bps={self.spread_bps:.1f}, "
            f"total={self.total_cost:.5f})"
        )


# ---------------------------------------------------------------------------
# Expected value result
# ---------------------------------------------------------------------------

@dataclass
class ExpectedValueResult:
    """Deterministic expected value for a qualified opportunity.

    Attributes:
        expected_value: The computed EV (abs(predicted_return) - costs).
        predicted_return: The absolute value of the raw model prediction
            (profit magnitude, not signed return).
        total_costs: Deterministic transaction costs.
        is_positive_ev: True if EV > 0.
        confidence_note: Explicit statement about what we know/don't know
            about probability.
    """

    expected_value: float
    predicted_return: float
    total_costs: float
    is_positive_ev: bool
    confidence_note: str = (
        "XGBRegressor is a regressor, not a classifier. "
        "No legitimate win probability or confidence is available. "
        "EV = abs(predicted_return) - costs, where predicted_return is the "
        "model's direct regression output (expected forward return). "
    )

    def __post_init__(self):
        if self.expected_value != self.predicted_return - self.total_costs:
            raise ValueError(
                f"EV inconsistency: {self.expected_value} != "
                f"{self.predicted_return} - {self.total_costs}"
            )


# ---------------------------------------------------------------------------
# EV computation
# ---------------------------------------------------------------------------

def compute_expected_value(
    opportunity: Opportunity,
    cost_model: CostModel | None = None,
) -> ExpectedValueResult:
    """Compute expected value for a qualified opportunity.

    Formula:
        EV = abs(predicted_return) - total_costs

    Where:
        - predicted_return: from XGBRegressor (signed expected forward return)
        - abs(predicted_return): profit magnitude (same for LONG and SHORT)
        - total_costs: fee + slippage + spread (deterministic)

    A trade has positive EV when the predicted return magnitude exceeds
    transaction costs. Negative EV → rejected by later stages.

    Args:
        opportunity: The qualified Opportunity.
        cost_model: Optional CostModel. Uses defaults if None.

    Returns:
        ExpectedValueResult with EV and explicit cost breakdown.

    Raises:
        ValueError: if opportunity is invalid or has no predicted_return.
    """
    if cost_model is None:
        cost_model = CostModel()

    if not opportunity.is_valid():
        raise ValueError(
            f"Cannot compute EV for invalid opportunity: "
            f"feature_valid={opportunity.feature_valid}, "
            f"sufficient_history={opportunity.sufficient_history}"
        )

    predicted = abs(opportunity.predicted_return)
    costs = cost_model.total_cost
    ev = predicted - costs

    return ExpectedValueResult(
        expected_value=ev,
        predicted_return=predicted,
        total_costs=costs,
        is_positive_ev=ev > 0,
    )


__all__ = [
    "CostModel",
    "ExpectedValueResult",
    "compute_expected_value",
]
