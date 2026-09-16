"""Multi-target research framework for Flux.

Evaluates different prediction targets across multiple horizons:
- 1-bar, 5-bar, 10-bar, 20-bar, 50-bar forward
- Threshold targets: move exceeds cost threshold
- Directional targets: sign of forward return
- Meta-labeling: probability of reaching TP before SL
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from enum import Enum

ROOT = Path(__file__).parent.parent


class TargetType(Enum):
    DIRECTION_1BAR = "direction_1bar"
    DIRECTION_5BAR = "direction_5bar"
    DIRECTION_10BAR = "direction_10bar"
    DIRECTION_20BAR = "direction_20bar"
    DIRECTION_50BAR = "direction_50bar"
    DIRECTION_100BAR = "direction_100bar"
    RETURN_5BAR = "return_5bar"
    RETURN_20BAR = "return_20bar"
    REGIME_TREND = "regime_trend"
    ABOVE_COST = "above_cost"


class TargetBuilder:
    """Build prediction targets from price data."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def build(self, target_type: TargetType, **kwargs) -> pd.Series:
        """Build target series."""
        if target_type == TargetType.DIRECTION_1BAR:
            return self._direction(1)
        elif target_type == TargetType.DIRECTION_5BAR:
            return self._direction(5)
        elif target_type == TargetType.DIRECTION_10BAR:
            return self._direction(10)
        elif target_type == TargetType.DIRECTION_20BAR:
            return self._direction(20)
        elif target_type == TargetType.DIRECTION_50BAR:
            return self._direction(50)
        elif target_type == TargetType.DIRECTION_100BAR:
            return self._direction(100)
        elif target_type == TargetType.RETURN_5BAR:
            return self._return(5)
        elif target_type == TargetType.RETURN_20BAR:
            return self._return(20)
        elif target_type == TargetType.REGIME_TREND:
            return self._regime(**kwargs)
        elif target_type == TargetType.ABOVE_COST:
            return self._above_cost(**kwargs)
        else:
            raise ValueError(f"Unknown target type: {target_type}")

    def _direction(self, horizon: int) -> pd.Series:
        """Binary: 1 if price goes up in next `horizon` bars, 0 otherwise."""
        future = self.df["close"].shift(-horizon)
        return (future > self.df["close"]).astype(int)

    def _return(self, horizon: int) -> pd.Series:
        """Forward return over `horizon` bars."""
        future = self.df["close"].shift(-horizon)
        return (future / self.df["close"] - 1)

    def _regime(self, lookback: int = 50, threshold: float = 0.001) -> pd.Series:
        """Regime classification: 1=trend up, 0=trend down.

        Based on price position relative to moving average.
        """
        ma = self.df["close"].rolling(lookback).mean()
        regime = (self.df["close"] > ma * (1 + threshold)).astype(int)
        return regime

    def _above_cost(self, horizon: int = 5, cost_threshold: float = 0.00015) -> pd.Series:
        """Binary: 1 if forward move exceeds cost threshold.

        More economically meaningful than pure direction.
        """
        future = self.df["close"].shift(-horizon)
        move = (future - self.df["close"]).abs() / self.df["close"]
        return (move > cost_threshold).astype(int)


def analyze_target_distribution(df: pd.DataFrame, target_type: TargetType, **kwargs) -> dict:
    """Analyze the distribution and predictability of a target."""
    builder = TargetBuilder(df)
    target = builder.build(target_type, **kwargs)

    # Drop NaN
    target = target.dropna()

    # Basic stats
    n = len(target)
    if target.nunique() == 2:
        # Binary target
        p_up = target.mean()
        balance = min(p_up, 1 - p_up)
        return {
            "type": target_type.value,
            "n_samples": n,
            "class_balance": balance,
            "up_fraction": p_up,
            "predictability": "low" if 0.45 <= p_up <= 0.55 else "medium" if 0.35 <= p_up <= 0.65 else "high",
        }
    else:
        # Continuous target
        return {
            "type": target_type.value,
            "n_samples": n,
            "mean": float(target.mean()),
            "std": float(target.std()),
            "min": float(target.min()),
            "max": float(target.max()),
        }


def analyze_all_targets(df: pd.DataFrame) -> list[dict]:
    """Analyze all target types and return summary."""
    results = []

    targets = [
        TargetType.DIRECTION_1BAR,
        TargetType.DIRECTION_5BAR,
        TargetType.DIRECTION_10BAR,
        TargetType.DIRECTION_20BAR,
        TargetType.DIRECTION_50BAR,
        TargetType.DIRECTION_100BAR,
        TargetType.RETURN_5BAR,
        TargetType.RETURN_20BAR,
    ]

    for tt in targets:
        try:
            info = analyze_target_distribution(df, tt)
            results.append(info)
        except Exception as e:
            results.append({"type": tt.value, "error": str(e)})

    return results


def target_suitability_score(info: dict) -> float:
    """Score how suitable a target is for trading research.

    Higher = more suitable. Based on:
    - Balance (closer to 0.5 = more data for both classes)
    - Non-trivial predictability
    """
    if "error" in info:
        return 0.0

    if "class_balance" in info:
        # Binary: prefer balanced but not perfectly random
        balance = info["class_balance"]
        predictability = info.get("predictability", "low")

        if predictability == "low":
            return 0.3  # Random-like
        elif predictability == "medium":
            return balance * 0.7
        else:
            return balance  # High predictability
    else:
        # Continuous: prefer non-zero mean/std
        if info["std"] > 0:
            return min(1.0, abs(info["mean"]) / info["std"] + 0.3)
        return 0.0


if __name__ == "__main__":
    from app.data_pipeline import DataManager

    manager = DataManager()
    df = manager.load("EURUSD")

    # Use recent data for analysis
    df = df[df.index >= "2024-01-01"]

    print("="*70)
    print("TARGET ANALYSIS - EURUSD 2024")
    print("="*70)

    results = analyze_all_targets(df)
    for r in results:
        score = target_suitability_score(r)
        print(f"\n{r['type']}:")
        for k, v in r.items():
            if k != "type":
                print(f"  {k}: {v}")
        print(f"  suitability_score: {score:.3f}")
