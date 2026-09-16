#!/usr/bin/env python3
"""PHASE 2: Audit historical experiments for lookahead bugs.

Checks all experiments that used close/open relationships for the
same bug class as the Gold daily momentum experiment.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from app.execution_model import ExecutionModel, Side


def audit_signal_alignment(df, signal, name, entry_offset=1):
    """Audit signal alignment to detect lookahead.

    For a momentum signal at bar t:
    - CORRECT: signal[t] uses close[t-1] vs close[t-2] (both known at open[t])
    - LOOKAHEAD: signal[t] uses close[t] vs close[t-1] (close[t] not known at open[t])

    The key test: signal[i] should NOT depend on close[i] when entry is at open[i].
    """
    issues = []
    close_vals = df["close"].values
    n = min(len(signal), len(close_vals) - entry_offset)

    for i in range(1, n):
        sig = signal[i]
        if sig == 0:
            continue

        # Check if signal uses close[i] (lookahead) vs close[i-1] (correct)
        # For momentum: signal[i] = 1 if close[?] > close[?]
        # We can't know exactly what the signal does from values alone,
        # but we can check if signal[i] == 1 when close[i] > close[i-1]
        # AND signal[i] == -1 when close[i] < close[i-1]
        # If so, it's likely using close[i] (lookahead)

        # Check: does signal[i] match close[i] > close[i-1]?
        expected_if_uses_current_close = 1 if close_vals[i] > close_vals[i-1] else -1
        expected_if_uses_past_close = (1 if close_vals[i-1] > close_vals[i-2] else -1) if i >= 2 else 0

        if i >= 2 and sig == expected_if_uses_current_close and sig != expected_if_uses_past_close:
            issues.append(f"Bar {i}: signal={sig} matches close[{i}] > close[{i-1}] "
                          f"(LOOKAHEAD) instead of close[{i-1}] > close[{i-2}]")

    return issues


def audit_experiment_file(script_path: Path) -> dict:
    """Audit a single experiment script for lookahead patterns."""
    issues = []
    name = script_path.stem

    content = script_path.read_text()

    # Check for common lookahead patterns
    # Pattern 1: close[i+1] vs close[i] for open[i+1] entry
    if "close'].iloc[1:-1]" in content and "close'].iloc[:-2]" in content:
        issues.append("Uses close.iloc[1:-1] vs close.iloc[:-2] - potential lookahead")

    # Pattern 2: close[i] > close[i-1] without shift for open[i] entry
    if "close'].shift(1)" not in content and "close'].iloc[" in content:
        if "open" in content:
            issues.append("May use unshifted close for open entry - verify alignment")

    # Pattern 3: high/low rolling max/min without shift
    if "rolling(20).max()" in content and "shift(1)" not in content:
        issues.append("Rolling max/min without shift - potential lookahead")

    return {"name": name, "issues": issues, "path": str(script_path)}


def main():
    print("=" * 70)
    print("PHASE 2: HISTORICAL EXPERIMENT LOOKAHEAD AUDIT")
    print("=" * 70)

    scripts_dir = Path("scripts")
    research_scripts = [
        "gold_audit_full.py",
        "gold_short_term.py",
        "gold_forensic_fixed.py",
        "forex_rescue.py",
        "forex_rescue2.py",
        "multi_formulation.py",
        "walk_forward.py",
        "validate_exp017.py",
        "expanded_research.py",
    ]

    print("\nAuditing research scripts for lookahead patterns...")
    for script_name in research_scripts:
        script_path = scripts_dir / script_name
        if script_path.exists():
            result = audit_experiment_file(script_path)
            if result["issues"]:
                print(f"\n  {result['name']}:")
                for issue in result["issues"]:
                    print(f"    WARNING: {issue}")
            else:
                print(f"  {result['name']}: OK")

    # Gold data audit
    print(f"\n{'='*70}")
    print("Gold data audit")
    print(f"{'='*70}")

    out_dir = Path("data/raw/xauusd")
    df_daily = pd.read_parquet(out_dir / "GC_F_daily.parquet")

    print(f"GC=F daily: {len(df_daily)} bars")
    print(f"  Range: {df_daily.index[0]} to {df_daily.index[-1]}")

    # Check for contract roll artifacts
    df_daily["close_to_open"] = df_daily["close"] / df_daily["open"] - 1
    df_daily["next_open_to_close"] = df_daily["close"].shift(-1) / df_daily["open"] - 1

    # Check for large jumps (potential roll artifacts)
    large_jumps = df_daily[abs(df_daily["close_to_open"]) > 0.05]
    print(f"  Large close-to-open moves (>5%): {len(large_jumps)}")

    # Check for zero-volume bars
    zero_vol = (df_daily["volume"] == 0).sum()
    print(f"  Zero-volume bars: {zero_vol}")

    # 1H data
    df_1h = pd.read_parquet(out_dir / "GC_F_1h.parquet")
    try:
        df_1h.index = pd.to_datetime(df_1h.index, utc=True)
    except (ValueError, TypeError):
        # Mixed timezones or already datetime
        df_1h.index = pd.DatetimeIndex(df_1h.index).tz_localize(None)
    print(f"\nGC=F 1H: {len(df_1h)} bars")
    print(f"  Range: {df_1h.index[0]} to {df_1h.index[-1]}")

    # Check timezone consistency
    try:
        tz = df_1h.index.tz
    except AttributeError:
        tz = None
    print(f"  Timezone: {tz}")

    # Check for gaps > 4 hours in 1H data
    gaps = df_1h.index.to_series().diff().dt.total_seconds() / 3600
    large_gaps = gaps[gaps > 4]
    print(f"  Gaps > 4 hours: {len(large_gaps)}")
    if len(large_gaps) > 0:
        print(f"    Max gap: {gaps.max():.1f} hours")

    # Macro context files
    print(f"\nMacro context files:")
    for f in sorted(out_dir.glob("*.csv")):
        if f.name.startswith(("DXY", "SILVER", "CRUDE", "SPX")):
            mdf = pd.read_csv(f, index_col=0)
            print(f"  {f.name}: {len(mdf)} rows, {mdf.index[0][:10]} to {mdf.index[-1][:10]}")

    print(f"\n{'='*70}")
    print("AUDIT COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
