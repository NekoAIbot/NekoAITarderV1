# app/champion_challenger.py
"""Champion/challenger framework for Flux model promotion.

A challenger may only be promoted after passing predefined acceptance criteria.
"""
import time
from typing import Optional
from app.model_registry import ModelRegistry, ModelRecord


# Default promotion criteria
DEFAULT_CRITERIA = {
    "min_sharpe": 0.5,
    "max_drawdown_pct": -0.15,  # -15% max drawdown
    "min_win_rate": 0.45,
    "min_trades": 50,
    "min_oos_score": 0.0,
    "min_walk_forward_score": 0.0,
    "sharpe_improvement_threshold": 0.1,  # Must beat champion by at least 0.1
}


class ChampionChallenger:
    """Manages model promotion with objective criteria."""

    def __init__(self, criteria=None, registry=None):
        self.registry = registry or ModelRegistry()
        self.criteria = criteria or DEFAULT_CRITERIA

    def evaluate_candidate(self, record: ModelRecord) -> tuple:
        """Evaluate a candidate against promotion criteria.

        Returns: (passed: bool, reasons: list of str)
        """
        reasons = []

        # Check each criterion
        if record.sharpe < self.criteria["min_sharpe"]:
            reasons.append(
                f"Sharpe {record.sharpe:.3f} < {self.criteria['min_sharpe']}"
            )

        if record.max_drawdown < self.criteria["max_drawdown_pct"]:
            reasons.append(
                f"Max drawdown {record.max_drawdown:.3f} < {self.criteria['max_drawdown_pct']}"
            )

        if record.win_rate < self.criteria["min_win_rate"]:
            reasons.append(
                f"Win rate {record.win_rate:.3f} < {self.criteria['min_win_rate']}"
            )

        if record.n_trades < self.criteria["min_trades"]:
            reasons.append(
                f"Trades {record.n_trades} < {self.criteria['min_trades']}"
            )

        if record.oos_score < self.criteria["min_oos_score"]:
            reasons.append(
                f"OOS score {record.oos_score:.4f} < {self.criteria['min_oos_score']}"
            )

        if record.walk_forward_score < self.criteria["min_walk_forward_score"]:
            reasons.append(
                f"WF score {record.walk_forward_score:.4f} < {self.criteria['min_walk_forward_score']}"
            )

        return (len(reasons) == 0, reasons)

    def compare_with_champion(self, record: ModelRecord) -> tuple:
        """Compare a candidate with the current champion.

        Returns: (should_promote: bool, reason: str)
        """
        champion = self.registry.get_champion()

        if champion is None:
            # No champion exists — promote if passes criteria
            passed, reasons = self.evaluate_candidate(record)
            if passed:
                return (True, "No existing champion; candidate passed all criteria")
            else:
                return (False, f"Failed criteria: {'; '.join(reasons)}")

        # Must beat champion by improvement threshold
        sharpe_improvement = record.sharpe - champion.sharpe
        if sharpe_improvement < self.criteria["sharpe_improvement_threshold"]:
            return (
                False,
                f"Sharpe improvement {sharpe_improvement:.3f} < threshold "
                f"{self.criteria['sharpe_improvement_threshold']}"
            )

        # Also pass basic criteria
        passed, reasons = self.evaluate_candidate(record)
        if not passed:
            return (False, f"Failed criteria: {'; '.join(reasons)}")

        return (True, f"Beats champion by Sharpe improvement of {sharpe_improvement:.3f}")

    def process_candidate(self, record: ModelRecord) -> tuple:
        """Process a candidate through the full pipeline.

        Returns: (action: str, reason: str)
        """
        # First check basic criteria
        passed, reasons = self.evaluate_candidate(record)
        if not passed:
            self.registry.reject(
                record.model_id,
                f"Failed basic criteria: {'; '.join(reasons)}"
            )
            return ("rejected", f"Failed basic criteria: {'; '.join(reasons)}")

        # Mark as challenger
        self.registry.update_status(record.model_id, "challenger")

        # Compare with champion
        should_promote, reason = self.compare_with_champion(record)

        if should_promote:
            self.registry.promote_to_champion(record.model_id, reason)
            return ("promoted", reason)
        else:
            # Keep as challenger but don't promote
            return ("challenger", reason)

    def status_report(self) -> dict:
        """Get full status report."""
        champion = self.registry.get_champion()
        challengers = self.registry.get_challengers()

        return {
            "champion": champion.model_id if champion else None,
            "champion_sharpe": champion.sharpe if champion else None,
            "n_challengers": len(challengers),
            "challenger_ids": [c.model_id for c in challengers],
            "criteria": self.criteria,
        }
