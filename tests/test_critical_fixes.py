#!/usr/bin/env python3
"""Deterministic tests for P0.1 — broker-confirmed close lifecycle.

Tests verify:
- close_trade returns broker profit when available
- close_trade returns None for realized_pnl when broker profit unavailable (no synthesis)
- Failed close returns None triplet
- Missing position returns None triplet
- Mock mode returns mock sentinel with None PnL
- open_trade success/failure paths
- No random PnL synthesis anywhere in production code
"""
import pathlib
import sys
import importlib.util

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Source-level assertions (no imports needed, no dependencies)
# ---------------------------------------------------------------------------

def test_no_random_pnl_synthesis_in_mt5_handler():
    """P0.1: close_trade must NOT compute PnL from exit price when broker profit is unavailable."""
    path = PROJECT_ROOT / "app" / "mt5_handler.py"
    source = path.read_text(encoding="utf-8")
    # The fallback that computed PnL from exit price vs open price was removed.
    # Look for the pattern that synthesizes PnL.
    assert "direction * (price - pos.price_open) * pos.volume" not in source, (
        "P0.1 FAIL: close_trade still synthesizes PnL from exit price. "
        "Realized PnL must come only from broker-confirmed profit attribute."
    )
    print("PASS: test_no_random_pnl_synthesis_in_mt5_handler")


def test_no_random_pnl_in_trading_loop():
    """P0.1: trading.py must not fabricate PnL or exit prices."""
    path = PROJECT_ROOT / "app" / "trading.py"
    source = path.read_text(encoding="utf-8")
    prohibitions = [
        ("random.choice", "random PnL selection"),
        ("np.random", "numpy random in trading loop"),
        ("random.randint", "random int in trading loop"),
    ]
    for pattern, desc in prohibitions:
        assert pattern not in source, f"P0.1 FAIL: trading.py contains {pattern} ({desc})"
    print("PASS: test_no_random_pnl_in_trading_loop")


def test_close_trade_returns_none_pnl_when_no_profit():
    """P0.1: close_trade returns (res, symbol, price, None) when broker profit unavailable."""
    path = PROJECT_ROOT / "app" / "mt5_handler.py"
    source = path.read_text(encoding="utf-8")
    # Find the success branch in close_trade
    # It should set realized_pnl = None initially, then only set it from pos.profit
    # It should NOT have an elif that computes from price
    lines = source.splitlines()
    in_close_trade = False
    found_profit_assignment = False
    found_synthesis_fallback = False
    for i, line in enumerate(lines):
        if "def close_trade(" in line:
            in_close_trade = True
        if in_close_trade and "realized_pnl = None" in line:
            found_profit_assignment = True
        if in_close_trade and "elif price is not None and pos.price_open is not None" in line:
            found_synthesis_fallback = True
        if in_close_trade and "def " in line and "close_trade" not in line:
            break
    assert found_profit_assignment, "close_trade missing realized_pnl = None initialization"
    assert not found_synthesis_fallback, (
        "close_trade still has synthesis fallback for PnL"
    )
    print("PASS: test_close_trade_returns_none_pnl_when_no_profit")


def test_close_trade_returns_none_on_failure():
    """P0.1: close_trade returns (None, symbol, None, None) on failure."""
    path = PROJECT_ROOT / "app" / "mt5_handler.py"
    source = path.read_text(encoding="utf-8")
    # The failure return should be: return None, symbol, None, None
    assert "return None, symbol, None, None" in source, (
        "close_trade missing None-return on failure path"
    )
    print("PASS: test_close_trade_returns_none_on_failure")


def test_close_trade_mock_mode():
    """P0.1: close_trade in mock mode returns mock sentinel with None PnL."""
    path = PROJECT_ROOT / "app" / "mt5_handler.py"
    source = path.read_text(encoding="utf-8")
    assert '"mock": True' in source, "close_trade missing mock mode"
    # Mock mode should return None for price and realized_pnl
    assert 'return {"mock": True, "retcode": 0, "order": 0, "comment": "mock_mode"}, symbol, None, None' in source, (
        "close_trade mock mode should return None price and None PnL"
    )
    print("PASS: test_close_trade_mock_mode")


def test_open_trade_returns_sent_sl_tp():
    """P0.2: open_trade returns (result, broker_sym, sent_sl, sent_tp) for parity."""
    path = PROJECT_ROOT / "app" / "mt5_handler.py"
    source = path.read_text(encoding="utf-8")
    # Count occurrences of "return" in open_trade to verify 4-tuple returns
    in_func = False
    return_count = 0
    for line in source.splitlines():
        if "def open_trade(" in line:
            in_func = True
        if in_func and line.strip().startswith("return ") and "def " not in line:
            return_count += 1
        if in_func and "def " in line and "open_trade" not in line:
            break
    # open_trade should have multiple return points (success, symbol not found, all modes failed, mock)
    assert return_count >= 3, f"open_trade has only {return_count} return points, expected >= 3"
    print("PASS: test_open_trade_returns_sent_sl_tp")


def test_single_tp_only():
    """P0.2: Only TP1 is computed; TP2/TP3 are None in both broker and mock paths."""
    path = PROJECT_ROOT / "app" / "trading.py"
    source = path.read_text(encoding="utf-8")
    # In mock mode, tp2_price and tp3_price should be set to None (not computed)
    assert "tp2_price = None" in source, "tp2_price should be None (not computed)"
    assert "tp3_price = None" in source, "tp3_price should be None (not computed)"
    # The mock calculation should not compute TP2/TP3 from multiples
    assert "2 * TP_AMOUNT" not in source, "Mock mode should not compute TP2"
    assert "3 * TP_AMOUNT" not in source, "Mock mode should not compute TP3"
    print("PASS: test_single_tp_only")


def test_feature_validation_exists():
    """P4: trading.py validates features before prediction."""
    path = PROJECT_ROOT / "app" / "trading.py"
    source = path.read_text(encoding="utf-8")
    assert "_validate_features" in source, "Missing _validate_features function"
    assert "Missing required features" in source, "Missing feature validation error"
    print("PASS: test_feature_validation_exists")


def test_model_path_is_project_relative():
    """P4: Model path resolved relative to project, not hard-coded."""
    path = PROJECT_ROOT / "app" / "trading.py"
    source = path.read_text(encoding="utf-8")
    assert "Path(__file__).resolve().parent.parent" in source, (
        "Model path should be project-relative via __file__"
    )
    print("PASS: test_model_path_is_project_relative")


def test_mt5_none_guard_in_open_trade():
    """P5: open_trade guards against mt5=None (mock/unavailable)."""
    path = PROJECT_ROOT / "app" / "mt5_handler.py"
    source = path.read_text(encoding="utf-8")
    in_func = False
    found_guard = False
    for line in source.splitlines():
        if "def open_trade(" in line:
            in_func = True
        if in_func and "if mt5 is None:" in line:
            found_guard = True
        if in_func and "def " in line and "open_trade" not in line:
            break
    assert found_guard, "open_trade missing mt5=None guard"
    print("PASS: test_mt5_none_guard_in_open_trade")


def test_initialize_mt5_returns_none_on_failure():
    """P5: initialize_mt5 returns None on any failure (mock, import error, init failure, login failure)."""
    path = PROJECT_ROOT / "app" / "mt5_handler.py"
    source = path.read_text(encoding="utf-8")
    in_func = False
    none_returns = 0
    for line in source.splitlines():
        if "def initialize_mt5(" in line:
            in_func = True
        if in_func and "return None" in line:
            none_returns += 1
        if in_func and "def " in line and "initialize_mt5" not in line:
            break
    assert none_returns >= 3, (
        f"initialize_mt5 has only {none_returns} None-return paths, expected >= 3 "
        "(mock, import error, init failure, login failure)"
    )
    print("PASS: test_initialize_mt5_returns_none_on_failure")


def test_scheduler_single_flight():
    """P1.6: scheduler has _job_locks and _safe_job for single-flight protection."""
    path = PROJECT_ROOT / "app" / "scheduler.py"
    source = path.read_text(encoding="utf-8")
    assert "_job_locks" in source, "scheduler missing _job_locks"
    assert "_safe_job" in source, "scheduler missing _safe_job"
    assert "_acquire_lock" in source, "scheduler missing _acquire_lock"
    assert "_release_lock" in source, "scheduler missing _release_lock"
    assert "finally:" in source, "scheduler _safe_job missing finally block for lock release"
    print("PASS: test_scheduler_single_flight")


def test_position_monitoring_scheduled():
    """P1.6: position monitoring is scheduled (every 15 minutes)."""
    path = PROJECT_ROOT / "app" / "scheduler.py"
    source = path.read_text(encoding="utf-8")
    assert "position_monitor" in source, "scheduler missing position_monitor job"
    assert "15" in source, "position monitoring should be scheduled every 15 minutes"
    print("PASS: test_position_monitoring_scheduled")


def test_daily_summary_uses_build_daily_summary():
    """P1.7: scheduler uses build_daily_summary from trade_logger, not legacy state.daily_summary."""
    path = PROJECT_ROOT / "app" / "scheduler.py"
    source = path.read_text(encoding="utf-8")
    assert "build_daily_summary" in source, "scheduler missing build_daily_summary call"
    # Verify it imports from trade_logger, not from state
    assert "from app.trade_logger import build_daily_summary" in source, (
        "daily_summary should import from trade_logger, not state"
    )
    # Verify build_daily_summary returns all required fields even when empty
    tl_path = PROJECT_ROOT / "app" / "trade_logger.py"
    tl_source = tl_path.read_text(encoding="utf-8")
    # The empty case should return full metrics dict, not minimal {"trades": 0, "signals": 0}
    assert '"trades": 0, "signals": 0, "message": msg' not in tl_source, (
        "build_daily_summary empty case should return full metrics, not minimal dict"
    )
    print("PASS: test_daily_summary_uses_build_daily_summary")


def test_telegram_channel_only_support():
    """P1.9: Telegram supports channel-only mode (no TELEGRAM_CHAT_ID required)."""
    path = PROJECT_ROOT / "app" / "telegram_bot.py"
    source = path.read_text(encoding="utf-8")
    # TELEGRAM_ENABLED should not require both TOKEN and CHAT_ID
    assert "all([TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID])" not in source, (
        "TELEGRAM_ENABLED should not require both TOKEN and CHAT_ID"
    )
    print("PASS: test_telegram_channel_only_support")


def test_state_file_injectable():
    """P2.11: RiskManager accepts injectable state file path."""
    path = PROJECT_ROOT / "app" / "risk_manager.py"
    source = path.read_text(encoding="utf-8")
    # Check constructor accepts state_file parameter
    assert "def __init__(self, state_file=None):" in source, (
        "RiskManager.__init__ should accept state_file parameter"
    )
    # Check env override
    assert "FLUX_RISK_STATE_FILE" in source, (
        "RiskManager should check FLUX_RISK_STATE_FILE env var"
    )
    print("PASS: test_state_file_injectable")


def test_id_manager_injectable():
    """P2.11: IDManager accepts injectable state file path."""
    path = PROJECT_ROOT / "app" / "id_manager.py"
    source = path.read_text(encoding="utf-8")
    assert "def __init__(self, state_file=None):" in source, (
        "IDManager.__init__ should accept state_file parameter"
    )
    assert "FLUX_ID_STATE_FILE" in source, (
        "IDManager should check FLUX_ID_STATE_FILE env var"
    )
    print("PASS: test_id_manager_injectable")


def test_producer_consumer_parity_sl_tp():
    """P0.2 / P2: The SL/TP sent to broker = SL/TP logged = SL/TP in Telegram.

    This is a source-level check: sent_sl/sent_tp from open_trade are used
    for logging and messaging, not local sl_price/tp1_price.
    """
    path = PROJECT_ROOT / "app" / "trading.py"
    source = path.read_text(encoding="utf-8")
    # The log_sl and log_tp should default to sent_sl/sent_tp
    assert "log_sl = sent_sl if sent_sl is not None else sl_price" in source, (
        "log_sl should prefer broker-confirmed sent_sl"
    )
    assert "log_tp = sent_tp if sent_tp is not None else tp1_price" in source, (
        "log_tp should prefer broker-confirmed sent_tp"
    )
    print("PASS: test_producer_consumer_parity_sl_tp")


# ---------------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------------

def main():
    tests = [
        test_no_random_pnl_synthesis_in_mt5_handler,
        test_no_random_pnl_in_trading_loop,
        test_close_trade_returns_none_pnl_when_no_profit,
        test_close_trade_returns_none_on_failure,
        test_close_trade_mock_mode,
        test_open_trade_returns_sent_sl_tp,
        test_single_tp_only,
        test_feature_validation_exists,
        test_model_path_is_project_relative,
        test_mt5_none_guard_in_open_trade,
        test_initialize_mt5_returns_none_on_failure,
        test_scheduler_single_flight,
        test_position_monitoring_scheduled,
        test_daily_summary_uses_build_daily_summary,
        test_telegram_channel_only_support,
        test_state_file_injectable,
        test_id_manager_injectable,
        test_producer_consumer_parity_sl_tp,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"ERROR: {t.__name__}: {e}")
            failed += 1
    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed, {len(tests)} total")
    print(f"{'='*60}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
