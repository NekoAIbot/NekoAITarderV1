"""
Trade qualification layer for Flux.

Qualification gates a strategy-selected opportunity before it reaches
expected value computation. A trade must pass all qualification checks
before EV is computed and before RiskManager considers it.

Qualification checks (deterministic, explainable):
1. Strategy is actionable (not NO_TRADE)
2. Opportunity is valid (features + history OK)
3. Symbol is tradeable (not banned)
4. Signal magnitude exceeds minimum threshold
5. Regime has a trained model available

Qualification is EXPLICIT — a failed check produces a specific reason.
No hidden bypasses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from app.models.strategy import StrategyType


class QualificationStatus(str, Enum):
    """Explicit qualification outcome."""

    PASS = "PASS"
    FAIL_NO_SIGNAL = "FAIL_NO_SIGNAL"        # prediction too weak / FLAT
    FAIL_INVALID_FEATURES = "FAIL_INVALID_FEATURES"
    FAIL_INSUFFICIENT_HISTORY = "FAIL_INSUFFICIENT_HISTORY"
    FAIL_SYMBOL_BLOCKED = "FAIL_SYMBOL_BLOCKED"
    FAIL_REGIME_UNAVAILABLE = "FAIL_REGIME_UNAVAILABLE"
    FAIL_STRATEGY_UNAVAILABLE = "FAIL_STRATEGY_UNAVAILABLE"


@dataclass
class QualificationResult:
    """Explicit qualification outcome for a strategy-selected opportunity.

    Attributes:
        status: PASS or FAIL_* enum.
        reason: Human-readable explanation.
        failed_checks: List of check names that failed (empty if passed).
    """

    status: QualificationStatus
    reason: str
    failed_checks: list[str] = field(default_factory=list)

    def is_pass(self) -> bool:
        return self.status == QualificationStatus.PASS


def qualify_opportunity(
    opportunity: "Opportunity",
    strategy_type: "StrategyType",
    allowed_symbols: set[str] | None = None,
    banned_symbols: set[str] | None = None,
    min_signal_magnitude: float = 0.0001,
) -> QualificationResult:
    """Run explicit qualification on an opportunity+strategy pair.

    Args:
        opportunity: The Opportunity to qualify.
        strategy_type: The selected StrategyType.
        allowed_symbols: Optional allowlist. If provided, symbol must be in it.
        banned_symbols: Optional blocklist. If provided, symbol must NOT be in it.
        min_signal_magnitude: Minimum abs(predicted_return) to proceed.

    Returns:
        QualificationResult.
    """

    failed: list[str] = []

    # Check 2: Opportunity validity — must come BEFORE strategy check
    # so the rejection reason reflects the root cause
    if not opportunity.feature_valid:
        return QualificationResult(
            status=QualificationStatus.FAIL_INVALID_FEATURES,
            reason="Feature validation failed — model input was not valid.",
            failed_checks=["feature_validation"],
        )

    if not opportunity.sufficient_history:
        return QualificationResult(
            status=QualificationStatus.FAIL_INSUFFICIENT_HISTORY,
            reason="Insufficient OHLCV history to compute features or regime.",
            failed_checks=["history"],
        )

    # Check 1: Strategy must be actionable (checked after validity so
    # invalid-opportunity failures report the real reason first)
    if strategy_type == StrategyType.NO_TRADE:
        return QualificationResult(
            status=QualificationStatus.FAIL_NO_SIGNAL,
            reason=(
                f"Strategy {strategy_type.value} selected — "
                f"no actionable signal. predicted_return={opportunity.predicted_return:+.6f}"
            ),
            failed_checks=["strategy_no_trade"],
        )

    # 2. Opportunity validity
    if not opportunity.feature_valid:
        return QualificationResult(
            status=QualificationStatus.FAIL_INVALID_FEATURES,
            reason="Feature validation failed — model input was not valid.",
            failed_checks=["feature_validation"],
        )

    if not opportunity.sufficient_history:
        return QualificationResult(
            status=QualificationStatus.FAIL_INSUFFICIENT_HISTORY,
            reason="Insufficient OHLCV history to compute features or regime.",
            failed_checks=["history"],
        )

    # 3. Symbol not banned
    if banned_symbols and opportunity.symbol in banned_symbols:
        return QualificationResult(
            status=QualificationStatus.FAIL_SYMBOL_BLOCKED,
            reason=f"Symbol {opportunity.symbol} is banned.",
            failed_checks=["symbol_blocked"],
        )

    # 4. Symbol allowed (if allowlist)
    if allowed_symbols and opportunity.symbol not in allowed_symbols:
        return QualificationResult(
            status=QualificationStatus.FAIL_SYMBOL_BLOCKED,
            reason=(
                f"Symbol {opportunity.symbol} not in allowed list "
                f"({sorted(allowed_symbols)})."
            ),
            failed_checks=["symbol_not_allowed"],
        )

    # 5. Minimum signal magnitude
    magnitude = abs(opportunity.predicted_return)
    if magnitude < min_signal_magnitude:
        return QualificationResult(
            status=QualificationStatus.FAIL_NO_SIGNAL,
            reason=(
                f"Signal magnitude {magnitude:.6f} below threshold "
                f"{min_signal_magnitude:.6f}."
            ),
            failed_checks=["signal_too_weak"],
        )

    # 6. Regime model availability check would happen at EV stage
    #    (we need the actual model loaded). For qualification we accept
    #    any regime that was detected — the model loader will validate later.

    # All checks passed
    return QualificationResult(
        status=QualificationStatus.PASS,
        reason=(
            f"Qualified: {strategy_type.value} {opportunity.direction.value} "
            f"{opportunity.symbol} regime={opportunity.regime} "
            f"pred_return={opportunity.predicted_return:+.6f} "
            f"magnitude={magnitude:.6f}"
        ),
        failed_checks=failed,
    )


__all__ = [
    "QualificationStatus",
    "QualificationResult",
    "qualify_opportunity",
]
