# app/models/opportunity.py
"""Opportunity and trade-intelligence layer for Flux.

Takes a Prediction-like object (raw model output) and builds a traceable
Opportunity thesis. This layer does NOT submit orders — it produces
structured trade intelligence for the Strategy → Qualification → EV
→ Risk pipeline.

Prediction remains a prediction. Opportunity is a structured thesis
about what the prediction implies in market context.

NOTE: This module uses duck typing for predictions. Any object with the
right attributes works — the real ai_model.Prediction, test fakes, and
future implementations. We do NOT import ai_model here to avoid the
pandas/pandas-stubs namespace clash on Android/Termux.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Protocol


# ---------------------------------------------------------------------------
# Prediction protocol (duck-typed, no import of ai_model needed)
# ---------------------------------------------------------------------------

class PredictionLike(Protocol):
    """Duck-type protocol for a model Prediction.

    Real ai_model.Prediction satisfies this. Test fakes can too.
    We do NOT import Prediction here — that would pull in pandas/pandas-stubs
    and trigger the Android namespace clash.
    """

    symbol: str
    predicted_return: float
    regime: int
    timestamp: datetime
    model_id: str
    model_version: str
    feature_schema: str
    feature_valid: bool
    sufficient_history: bool
    prediction_id: str | None = ""
    magnitude: float = 0.0


# ---------------------------------------------------------------------------
# Direction
# ---------------------------------------------------------------------------

class Direction(str, Enum):
    """Trade direction derived from predicted return sign."""

    LONG = "LONG"       # predicted_return > 0 → buy/bias long
    SHORT = "SHORT"     # predicted_return < 0 → sell/bias short
    FLAT = "FLAT"       # predicted_return ≈ 0 or uncertain → no bias


def direction_from_prediction(pred: PredictionLike) -> Direction:
    """Convert a Prediction into a trade Direction.

    Upside predicted return → LONG bias.
    Downside predicted return → SHORT bias.
    Near-zero (abs < 1e-9) → FLAT.
    """
    if pred.predicted_return > 1e-9:
        return Direction.LONG
    if pred.predicted_return < -1e-9:
        return Direction.SHORT
    return Direction.FLAT


# ---------------------------------------------------------------------------
# Opportunity thesis
# ---------------------------------------------------------------------------

@dataclass
class Opportunity:
    """Structured trade intelligence from a model prediction.

    This is NOT a filled order, NOT an execution request. It is a
    deterministic thesis built from:

        MARKET DATA → FEATURES → REGIME → XGBREGRESSOR
        → PREDICTED RETURN → OPPORTUNITY THESIS

    The Opportunity carries a unique ID, a traceable thesis string,
    the raw prediction it was built from, and the direction implied
    by that prediction.

    Strategy selection, qualification, expected value, and risk
    decisions happen in later stages.
    """

    id: str
    symbol: str
    timestamp: datetime
    direction: Direction
    regime: int
    predicted_return: float
    model_id: str
    model_version: str
    feature_schema: str
    feature_valid: bool
    sufficient_history: bool

    # Thesis trace
    thesis: str = ""
    thesis_components: dict[str, Any] = field(default_factory=dict)

    # These fields are populated by later stages (Strategy/EV/Risk),
    # NOT by the opportunity layer itself.
    entry_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    expected_value: float | None = None
    risk_approved: bool = False
    risk_rejection_reason: str | None = None

    def __post_init__(self):
        if not self.thesis:
            self.thesis = _build_default_thesis(self)

    def is_valid(self) -> bool:
        """An Opportunity is valid only if the underlying prediction was valid."""
        return self.feature_valid and self.sufficient_history

    @property
    def magnitude(self) -> float:
        return abs(self.predicted_return)


# ---------------------------------------------------------------------------
# Opportunity builder
# ---------------------------------------------------------------------------

def build_opportunity(
    prediction: PredictionLike,
    trade_id: str,
) -> Opportunity:
    """Build an Opportunity from a Prediction-like object.

    This is the ONLY authorized way to convert a Prediction into an
    Opportunity. It does NOT place orders, does NOT call RiskManager,
    does NOT determine entry/SL/TP.

    Args:
        prediction: Any object satisfying PredictionLike (duck-typed).
            The real ai_model.Prediction satisfies this.
        trade_id: Unique identifier for this opportunity (generated upstream).

    Returns:
        Opportunity with thesis, direction, and traceable metadata.
    """
    direction = direction_from_prediction(prediction)
    opp = Opportunity(
        id=trade_id,
        symbol=prediction.symbol,
        timestamp=prediction.timestamp,
        direction=direction,
        regime=prediction.regime,
        predicted_return=prediction.predicted_return,
        model_id=prediction.model_id,
        model_version=prediction.model_version,
        feature_schema=prediction.feature_schema,
        feature_valid=prediction.feature_valid,
        sufficient_history=prediction.sufficient_history,
        thesis_components={
            "predicted_return": prediction.predicted_return,
            "regime": prediction.regime,
            "model_id": prediction.model_id,
            "direction": direction.value,
            "feature_valid": prediction.feature_valid,
            "magnitude": prediction.magnitude if hasattr(prediction, "magnitude") else abs(prediction.predicted_return),
        },
    )
    return opp


# ---------------------------------------------------------------------------
# Batch opportunity builder
# ---------------------------------------------------------------------------

def build_opportunities(
    predictions: dict[str, PredictionLike],
    trade_id_prefix: str = "OPP",
) -> dict[str, Opportunity]:
    """Build Opportunities from multiple Predictions.

    Args:
        predictions: dict mapping symbol → Prediction-like object.
        trade_id_prefix: Prefix for generated opportunity IDs.

    Returns:
        dict mapping symbol → Opportunity.
    """
    opportunities = {}
    for i, (symbol, pred) in enumerate(sorted(predictions.items())):
        trade_id = f"{trade_id_prefix}-{i:04d}"
        opportunities[symbol] = build_opportunity(pred, trade_id)
    return opportunities


# ---------------------------------------------------------------------------
# Default thesis builder (used by __post_init__ and as reference)
# ---------------------------------------------------------------------------

def _build_default_thesis(opp: Opportunity) -> str:
    """Build a minimal deterministic thesis string from the opportunity fields."""
    direction_word = {
        Direction.LONG: "upside",
        Direction.SHORT: "downside",
        Direction.FLAT: "neutral",
    }[opp.direction]

    if opp.direction == Direction.FLAT:
        return (
            f"[{opp.symbol}] {opp.timestamp.isoformat()} "
            f"regime={opp.regime} model={opp.model_id} "
            f"predicted_return={opp.predicted_return:.6f} "
            f"→ {direction_word} (no actionable bias)"
        )

    return (
        f"[{opp.symbol}] {opp.timestamp.isoformat()} "
        f"regime={opp.regime} model={opp.model_id} "
        f"predicted_return={opp.predicted_return:+.6f} "
        f"→ {direction_word} opportunity "
        f"(magnitude={opp.magnitude:.6f}, "
        f"feat_valid={opp.feature_valid}, "
        f"history_ok={opp.sufficient_history})"
    )


# ---------------------------------------------------------------------------
# Value object: OpportunityThesis (for tests and traceability)
# ---------------------------------------------------------------------------

@dataclass
class OpportunityThesis:
    """A named thesis component for an Opportunity.

    Used for traceability: every Opportunity should have a thesis
    that explains WHY this is an opportunity.
    """

    name: str
    detail: str = ""
    driver: str = ""


__all__ = [
    "PredictionLike",
    "Direction",
    "Opportunity",
    "OpportunityThesis",
    "direction_from_prediction",
    "build_opportunity",
    "build_opportunities",
]
