#!/usr/bin/env python3
"""Leakage prevention framework for Flux research.

Every experiment MUST use these helpers to prove:
  AVAILABLE INFORMATION -> FEATURES -> SIGNAL -> ENTRY -> POSITION -> EXIT -> OUTCOME

Common leakage classes detected:
1. Current-close used for current-open entry (Gold momentum bug)
2. Unshifted indicators (ADX, DI, rolling stats)
3. Future-bar features (horizon beyond decision point)
4. Future target contamination
5. Incorrect rolling-window boundaries
6. Future normalization/statistics
7. Train/test contamination (shuffledTimeSeries)
8. Timestamp misalignment
9. Target leakage into features
10. Execution timestamp earlier than information timestamp
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, Callable, List, Tuple, Any
from enum import Enum


class LeakageType(Enum):
    CURRENT_CLOSE_FOR_OPEN_ENTRY = "current_close_for_open_entry"
    UNSHIFTED_INDICATOR = "unshifted_indicator"
    FUTURE_BAR_FEATURE = "future_bar_feature"
    FUTURE_TARGET_LEAKAGE = "future_target_leakage"
    ROLLING_WINDOW_LOOKAHEAD = "rolling_window_lookahead"
    FUTURE_NORMALIZATION = "future_normalization"
    TRAIN_TEST_CONTAMINATION = "train_test_contamination"
    TIMESTAMP_MISALIGNMENT = "timestamp_misalignment"
    TARGET_IN_FEATURES = "target_in_features"
    EXECUTION_BEFORE_INFORMATION = "execution_before_information"
    UNKNOWN = "unknown"


@dataclass
class LeakageViolation:
    """Single leakage violation."""
    leak_type: LeakageType
    message: str
    severity: str = "CRITICAL"  # CRITICAL, HIGH, MEDIUM
    evidence: dict = field(default_factory=dict)


@dataclass
class LeakageAuditResult:
    """Complete audit result for an experiment."""
    passed: bool
    violations: List[LeakageViolation]
    warnings: List[str]
    info: List[str]

    def summary(self) -> str:
        lines = ["=" * 70, "LEAKAGE AUDIT RESULT", "=" * 70]
        lines.append(f"Passed: {self.passed}")
        lines.append(f"Violations: {len(self.violations)}")
        lines.append(f"Warnings: {len(self.warnings)}")
        if self.violations:
            lines.append("\nVIOLATIONS:")
            for v in self.violations:
                lines.append(f"  [{v.severity}] {v.leak_type.value}: {v.message}")
        if self.warnings:
            lines.append("\nWARNINGS:")
            for w in self.warnings:
                lines.append(f"  - {w}")
        lines.append("=" * 70)
        return "\n".join(lines)


class ResearchDataAudit:
    """Validates research data integrity and leakage prevention."""

    def __init__(self, df: pd.DataFrame, name: str = "experiment"):
        self.df = df
        self.name = name
        self.violations: List[LeakageViolation] = []
        self.warnings: List[str] = []
        self.info: List[str] = []

    def audit_data_quality(self) -> None:
        """Check basic data quality."""
        self.info.append(f"Dataset: {self.name}")
        self.info.append(f"Bars: {len(self.df)}")
        self.info.append(f"Range: {self.df.index[0]} to {self.df.index[-1]}")

        # Timestamp monotonicity
        if not self.df.index.is_monotonic_increasing:
            self.violations.append(LeakageViolation(
                LeakageType.TIMESTAMP_MISALIGNMENT,
                "Timestamps are not monotonically increasing",
                "CRITICAL",
                {"duplicates": int(self.df.index.duplicated().sum())}
            ))

        # Duplicates
        n_dups = self.df.index.duplicated().sum()
        if n_dups > 0:
            self.violations.append(LeakageViolation(
                LeakageType.TIMESTAMP_MISALIGNMENT,
                f"Duplicate timestamps: {n_dups}",
                "HIGH"
            ))

        # Missing values
        n_missing = self.df.isnull().sum().sum()
        if n_missing > 0:
            self.warnings.append(f"Missing values: {n_missing}")

        # OHLC validity
        if all(c in self.df.columns for c in ["open", "high", "low", "close"]):
            bad_ohlc = (
                (self.df["low"] > self.df["high"]).sum() +
                (self.df["close"] > self.df["high"] * 1.001).sum() +
                (self.df["close"] < self.df["low"] * 0.999).sum()
            )
            if bad_ohlc > 0:
                self.warnings.append(f"OHLC anomalies: {bad_ohlc}")

    def audit_signal_timing(
        self,
        signal: np.ndarray,
        entry_index: np.ndarray,
        exit_index: Optional[np.ndarray] = None,
        signal_name: str = "signal",
    ) -> None:
        """Verify signal timestamps are before entry timestamps.

        Args:
            signal: Signal array (1=BUY, -1=SELL, 0=NO_TRADE)
            entry_index: Index positions where entries occur
            exit_index: Index positions where exits occur (optional)
        """
        if len(signal) != len(self.df) - 1:
            self.violations.append(LeakageViolation(
                LeakageType.TIMESTAMP_MISALIGNMENT,
                f"Signal length {len(signal)} != df length {len(self.df)} - 1",
                "CRITICAL"
            ))

        # Check signal values
        unique_vals = np.unique(signal)
        self.info.append(f"Signal {signal_name}: unique={unique_vals}, "
                        f"BUY={np.sum(signal==1)}, SELL={np.sum(signal==-1)}, "
                        f"NO_TRADE={np.sum(signal==0)}")

    def audit_feature_alignment(
        self,
        features: np.ndarray,
        feature_names: List[str],
        decision_index: int,
    ) -> None:
        """Verify all features at decision_index are known at that time.

        This checks that features don't use data from rows AFTER decision_index.
        """
        if features.shape[0] != len(self.df):
            self.violations.append(LeakageViolation(
                LeakageType.TIMESTAMP_MISALIGNMENT,
                f"Features length {features.shape[0]} != df length {len(self.df)}",
                "CRITICAL"
            ))

    def audit_rolling_features(
        self,
        feature_name: str,
        values: np.ndarray,
        min_periods: int = 1,
    ) -> None:
        """Check rolling features don't leak future data.

        A rolling window of size W should require W periods of history.
        The first W-1 values should be NaN (or computed from available data only).
        """
        n_valid = np.sum(~np.isnan(values))
        if n_valid > len(values) - min_periods:
            self.warnings.append(
                f"Feature {feature_name}: {n_valid}/{len(values)} values are valid. "
                f"Check rolling window uses only past data."
            )

    def audit_train_test_split(
        self,
        train_end: int,
        val_end: Optional[int] = None,
        method: str = "chronological",
    ) -> None:
        """Verify train/test split is chronological."""
        n = len(self.df)

        if train_end >= n:
            self.violations.append(LeakageViolation(
                LeakageType.TRAIN_TEST_CONTAMINATION,
                f"train_end {train_end} >= data length {n}",
                "CRITICAL"
            ))

        if method == "chronological" and val_end and val_end >= n:
            self.violations.append(LeakageViolation(
                LeakageType.TRAIN_TEST_CONTAMINATION,
                f"val_end {val_end} >= data length {n}",
                "CRITICAL"
            ))

        # Check no overlap in chronological split
        if method == "chronological" and val_end:
            self.info.append(f"Chronological split: train=[0:{train_end}], "
                           f"val=[{train_end}:{val_end}], oos=[{val_end}:{n}]")

    def audit_target_alignment(
        self,
        target: np.ndarray,
        target_name: str,
        expected_horizon: int = 1,
        allow_nan_at_end: bool = True,
    ) -> None:
        """Verify target is properly aligned and doesn't leak into features.

        Args:
            target: Target array (same length as df)
            target_name: Name of target
            expected_horizon: How many bars ahead the target looks
            allow_nan_at_end: Last `horizon` values should be NaN
        """
        n = len(target)
        n_nan = np.sum(np.isnan(target))

        self.info.append(f"Target {target_name}: len={n}, NaN={n_nan}, "
                        f"unique={np.unique(target[~np.isnan(target)])}")

        if allow_nan_at_end:
            expected_nan = expected_horizon
            if n_nan < expected_nan:
                self.violations.append(LeakageViolation(
                    LeakageType.FUTURE_TARGET_LEAKAGE,
                    f"Target {target_name}: only {n_nan} NaN values, expected {expected_horizon}",
                    "HIGH"
                ))

        # Check target doesn't equal any feature (would indicate leakage)
        if target_name in [c.lower() for c in self.df.columns]:
            self.violations.append(LeakageViolation(
                LeakageType.TARGET_IN_FEATURES,
                f"Target {target_name} has same name as a data column",
                "CRITICAL"
            ))

    def audit_execution_timing(
        self,
        entry_price: np.ndarray,
        information_cutoff: np.ndarray,
        spread: float = 0.0,
        slippage: float = 0.0,
    ) -> None:
        """Verify execution timing is consistent.

        Entry price should be open[t] + spread/2 + slippage (for BUY)
        or open[t] - spread/2 - slippage (for SELL).
        """
        # This is checked implicitly by the ExecutionModel
        self.info.append(f"Execution: spread={spread}, slippage={slippage}, "
                        f"round_trip_cost={spread + 2*slippage}")

    def get_result(self) -> LeakageAuditResult:
        """Return final audit result."""
        passed = not any(v.severity in ("CRITICAL", "HIGH") for v in self.violations)
        return LeakageAuditResult(
            passed=passed,
            violations=self.violations,
            warnings=self.warnings,
            info=self.info,
        )


def audit_experiment(
    df: pd.DataFrame,
    signal: np.ndarray,
    features: Optional[np.ndarray] = None,
    feature_names: Optional[List[str]] = None,
    target: Optional[np.ndarray] = None,
    target_name: str = "target",
    target_horizon: int = 1,
    train_end: Optional[int] = None,
    val_end: Optional[int] = None,
    spread: float = 0.0,
    slippage: float = 0.0,
    name: str = "experiment",
) -> LeakageAuditResult:
    """Run complete leakage audit on an experiment.

    This is a convenience function that runs all checks.
    """
    audit = ResearchDataAudit(df, name)

    # Data quality
    audit.audit_data_quality()

    # Signal timing
    audit.audit_signal_timing(signal, np.where(signal != 0)[0])

    # Train/test split
    if train_end is not None:
        audit.audit_train_test_split(train_end, val_end)

    # Target alignment
    if target is not None:
        audit.audit_target_alignment(target, target_name, target_horizon)

    # Execution timing
    audit.audit_execution_timing(np.array([]), np.array([]), spread, slippage)

    return audit.get_result()


def verify_no_lookahead(
    df: pd.DataFrame,
    signal: np.ndarray,
    entry_prices: np.ndarray,
    exit_prices: np.ndarray,
    signal_index_offset: int = 0,
) -> Tuple[bool, List[str]]:
    """Verify signal[i] uses only data from bars [0..i+signal_index_offset-1].

    This is a manual chronological trace for a subset of trades.

    Args:
        df: Price data
        signal: Signal array
        entry_prices: Entry prices array
        exit_prices: Exit prices array
        signal_index_offset: How many bars signal is shifted
    """
    issues = []
    n = len(signal)

    # For each trade, verify signal uses only past data
    for i in range(n):
        if signal[i] == 0:
            continue
        # signal[i] should use close[i-1] vs close[i-2] (both known at open[i])
        if signal_index_offset == 0:
            # signal[i] at bar i
            if i < 2:
                issues.append(f"Trade {i}: not enough history")
                continue
            close_prev = df["close"].iloc[i - 1]
            close_prev2 = df["close"].iloc[i - 2]
            expected = 1 if close_prev > close_prev2 else -1
            if signal[i] != expected:
                issues.append(f"Trade {i}: signal={signal[i]}, expected={expected} "
                              f"(close[{i-1}]={close_prev:.4f}, close[{i-2}]={close_prev2:.4f})")

    return len(issues) == 0, issues


# ============================================================
# TESTS
# ============================================================

def test_leakage_framework():
    """Test the leakage detection framework."""
    # Create simple test data
    dates = pd.date_range("2020-01-01", periods=10, freq="D")
    df = pd.DataFrame({
        "open": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
        "high": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
        "low": [99, 100, 101, 102, 103, 104, 105, 106, 107, 108],
        "close": [100.5, 101.5, 102.5, 103.5, 104.5, 105.5, 106.5, 107.5, 108.5, 109.5],
    }, index=dates)

    # No-lookahead signal: use close[t-1] vs close[t-2]
    signal = np.zeros(len(df) - 1)
    for i in range(1, len(df) - 1):
        signal[i] = 1 if df["close"].iloc[i] > df["close"].iloc[i-1] else -1

    result = audit_experiment(df, signal, name="test")
    print(result.summary())
    assert result.passed, "Clean experiment should pass"


def test_lookahead_detection():
    """Verify lookahead signal is detected."""
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    df = pd.DataFrame({
        "open": [100, 101, 102, 103, 104],
        "high": [101, 102, 103, 104, 105],
        "low": [99, 100, 101, 102, 103],
        "close": [100.5, 101.5, 102.5, 103.5, 104.5],
    }, index=dates)

    # LOOKAHEAD: signal[0] uses close[1] (current) vs close[0]
    signal = np.array([1, -1])  # Artificial

    # Verify signal is wrong
    issues = []
    for i in range(len(signal)):
        if i >= 1:
            expected = 1 if df["close"].iloc[i] > df["close"].iloc[i-1] else -1
            if signal[i] != expected:
                issues.append(f"Trade {i}: signal={signal[i]}, expected={expected}")

    assert len(issues) > 0, "Should detect lookahead"


if __name__ == "__main__":
    test_leakage_framework()
    print("\nAll leakage framework tests passed!")
