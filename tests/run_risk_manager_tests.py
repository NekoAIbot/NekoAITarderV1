#!/usr/bin/env python3
"""Standalone test runner that sets up the path."""
import sys
import os
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Set env to ensure we don't accidentally read production state
os.environ["FLUX_RISK_STATE_FILE"] = str(Path(tempfile.mkdtemp()) / "unused.json")

from tests.test_risk_manager import TestRiskManager
import pytest


def run_tests():
    """Run all risk manager tests with isolation."""
    # Create a tmp_path fixture manually
    import tempfile
    tmp_path = Path(tempfile.mkdtemp())

    suite = TestRiskManager()

    tests = [
        ("test_default_lot_isolated", lambda: suite.test_default_lot_isolated(tmp_path)),
        ("test_risk_approve_valid_trade", lambda: suite.test_risk_approve_valid_trade(tmp_path)),
        ("test_risk_reject_volume_too_small", lambda: suite.test_risk_reject_volume_too_small(tmp_path)),
        ("test_risk_reject_volume_too_large", lambda: suite.test_risk_reject_volume_too_large(tmp_path)),
        ("test_risk_reject_empty_symbol", lambda: suite.test_risk_reject_empty_symbol(tmp_path)),
        ("test_risk_reject_empty_signal", lambda: suite.test_risk_reject_empty_signal(tmp_path)),
        ("test_adjust_win", lambda: suite.test_adjust_win(tmp_path)),
        ("test_adjust_loss", lambda: suite.test_adjust_loss(tmp_path)),
        ("test_lot_never_exceeds_max", lambda: suite.test_lot_never_exceeds_max(tmp_path)),
        ("test_lot_never_below_min", lambda: suite.test_lot_never_below_min(tmp_path)),
        ("test_state_persistence_isolated", lambda: suite.test_state_persistence_isolated(tmp_path)),
    ]

    passed = 0
    failed = 0
    for name, test_fn in tests:
        try:
            test_fn()
            print(f"PASS: {name}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {name}: {e}")
            failed += 1

    print(f"\n{'='*60}")
    print(f"Risk Manager Isolation Tests: {passed} passed, {failed} failed, {len(tests)} total")
    print(f"{'='*60}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import tempfile
    sys.exit(run_tests())
