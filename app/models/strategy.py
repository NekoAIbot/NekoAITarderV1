# app/models/strategy.py
"""Deterministic strategy selection for Flux.

Takes an Opportunity and selects a strategy based on:
  - regime (volatility regime from the production model)
  - direction (LONG/SHORT/FLAT from predicted return sign)
  - predicted_return magnitude

Strategy selection is deterministic and explainable. There is no ML
involved in strategy selection — the ML already produced the Prediction.
Strategy is rule-based on top of that prediction.

No strategy may bypass RiskManager. RiskManager is the ultimate authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from app.models.opportunity import Direction, Opportunity


# ---------------------------------------------------------------------------
# Strategy types
# ---------------------------------------------------------------------------

class StrategyType(str, Enum):
    """Deterministic strategy types for Flux V1."""

    # Predict upside → bias LONG, use standard single-entry execution
    LONG_BIAS = "LONG_BIAS"

    # Predict downside → bias SHORT, use standard single-entry execution
    SHORT_BIAS = "SHORT_BIAS"

    # Prediction too weak / near-zero → no actionable strategy
    NO_TRADE = "NO_TRADE"


# ---------------------------------------------------------------------------
# Strategy configuration
# ---------------------------------------------------------------------------

@dataclass
class StrategyConfig:
    """Configuration for deterministic strategy selection.

    These thresholds are application-level knobs, NOT model parameters.
    They determine when a prediction is strong enough to warrant a strategy.
    """

    # Minimum absolute predicted_return to consider a trade
    min_predicted_return_magnitude: float = 0.0001  # 10 bps

    # Strategy is only selectable if prediction magnitude exceeds this
    # (below this → NO_TRADE)
    trade_threshold: float = 0.00005  # 5 bps


# ---------------------------------------------------------------------------
# Strategy selection result
# ---------------------------------------------------------------------------

@dataclass
class StrategySelection:
    """Result of deterministic strategy selection."""

    opportunity_id: str
    symbol: str
    strategy: StrategyType
    reason: str
    config_used: StrategyConfig

    # If a trade strategy was selected, these explain WHY:
    predicted_return: float
    regime: int
    direction: Direction
    magnitude: float

    def is_actionable(self) -> bool:
        """True if a real strategy (LONG_BIAS/SHORT_BIAS) was selected."""
        return self.strategy != StrategyType.NO_TRADE


# ---------------------------------------------------------------------------
# Deterministic strategy selector
# ---------------------------------------------------------------------------

def select_strategy(
    opp: Opportunity,
    config: StrategyConfig | None = None,
) -> StrategySelection:
    """Deterministically select a strategy for an Opportunity.

    Rules (in priority order):

    1. If !opp.is_valid() → NO_TRADE (invalid features or insufficient history)
    2. If opp.direction == FLAT → NO_TRADE (no directional bias)
    3. If opp.magnitude < config.trade_threshold → NO_TRADE (too weak)
    4. If opp.direction == LONG and magnitude >= min_predicted_return_magnitude
       → LONG_BIAS
    5. If opp.direction == SHORT and magnitude >= min_predicted_return_magnitude
       → SHORT_BIAS
    6. Otherwise → NO_TRADE

    Args:
        opp: The Opportunity to evaluate.
        config: Optional StrategyConfig. Uses defaults if None.

    Returns:
        StrategySelection with the selected strategy and reasoning.
    """
    if config is None:
        config = StrategyConfig()

    # Rule 1: invalid opportunity
    if not opp.is_valid():
        return StrategySelection(
            opportunity_id=opp.id,
            symbol=opp.symbol,
            strategy=StrategyType.NO_TRADE,
            reason="Opportunity invalid: feature_valid=False or sufficient_history=False",
            config_used=config,
            predicted_return=opp.predicted_return,
            regime=opp.regime,
            direction=opp.direction,
            magnitude=opp.magnitude,
        )

    # Rule 2: no directional bias
    if opp.direction == Direction.FLAT:
        return StrategySelection(
            opportunity_id=opp.id,
            symbol=opp.symbol,
            strategy=StrategyType.NO_TRADE,
            reason=f"Direction FLAT: predicted_return={opp.predicted_return:.6f} (near zero)",
            config_used=config,
            predicted_return=opp.predicted_return,
            regime=opp.regime,
            direction=opp.direction,
            magnitude=opp.magnitude,
        )

    # Rule 3: magnitude below trade threshold
    if opp.magnitude < config.trade_threshold:
        return StrategySelection(
            opportunity_id=opp.id,
            symbol=opp.symbol,
            strategy=StrategyType.NO_TRADE,
            reason=(
                f"Magnitude {opp.magnitude:.6f} below trade threshold "
                f"{config.trade_threshold:.6f}"
            ),
            config_used=config,
            predicted_return=opp.predicted_return,
            regime=opp.regime,
            direction=opp.direction,
            magnitude=opp.magnitude,
        )

    # Rule 4-5: select directional strategy
    if opp.direction == Direction.LONG:
        strategy = StrategyType.LONG_BIAS
        reason = (
            f"LONG_BIAS: regime={opp.regime}, "
            f"predicted_return={opp.predicted_return:+.6f}, "
            f"magnitude={opp.magnitude:.6f} >= {config.min_predicted_return_magnitude:.6f}"
        )
    elif opp.direction == Direction.SHORT:
        strategy = StrategyType.SHORT_BIAS
        reason = (
            f"SHORT_BIAS: regime={opp.regime}, "
            f"predicted_return={opp.predicted_return:+.6f}, "
            f"magnitude={opp.magnitude:.6f} >= {config.min_predicted_return_magnitude:.6f}"
        )
    else:
        strategy = StrategyType.NO_TRADE
        reason = f"No strategy for direction {opp.direction}"

    return StrategySelection(
        opportunity_id=opp.id,
        symbol=opp.symbol,
        strategy=strategy,
        reason=reason,
        config_used=config,
        predicted_return=opp.predicted_return,
        regime=opp.regime,
        direction=opp.direction,
        magnitude=opp.magnitude,
    )


__all__ = [
    "StrategyType",
    "StrategyConfig",
    "StrategySelection",
    "select_strategy",
]
