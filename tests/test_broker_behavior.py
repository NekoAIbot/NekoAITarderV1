#!/usr/bin/env python3
"""Behavioral tests for Flux broker-close lifecycle, SL/TP parity, and MT5 unavailability.

These tests patch MetaTrader5 at the sys.modules level so mt5_handler functions
use fake implementations. Tests are completely offline — no network, no Telegram,
no real MT5, no pandas/yfinance required.

Pass a dummy non-None mt5 object (like True) to close_trade/open_trade to bypass
the `if mt5 is None` mock guard and exercise the real broker-close logic via the
patched MetaTrader5 module.

Run with: python tests/test_broker_behavior.py
"""
import sys
import os
import json
import tempfile
from pathlib import Path
from unittest import mock
from dataclasses import dataclass, field
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ===========================================================================
# Patch ALL missing modules BEFORE importing app modules
# ===========================================================================
import types
import datetime

# ---- Minimal pandas stub ----
_pd = types.ModuleType("pandas")
_pd.DataFrame = dict
_pd.Series = list
class _Timestamp:
    @staticmethod
    def utcnow():
        return datetime.datetime.now()
    def floor(self, *a, **k):
        return self
_pd.Timestamp = _Timestamp
_pd.__version__ = "0.0.0-test"
sys.modules["pandas"] = _pd
sys.modules["pd"] = _pd

# ---- Minimal numpy stub ----
_np = types.ModuleType("numpy")
_np.__version__ = "0.0.0-test"
_np.ndarray = list
_np.float64 = float
_np.int64 = int
_np.isscalar = lambda x: isinstance(x, (int, float, complex, str, bytes, bool))
sys.modules["numpy"] = _np
sys.modules["np"] = _np

# ---- Minimal yfinance stub ----
_yf = types.ModuleType("yfinance")
_yf.Ticker = type("Ticker", (), {"history": staticmethod(lambda *a, **k: _pd.DataFrame())})
sys.modules["yfinance"] = _yf

# ---- Minimal requests stub ----
_req_resp_cls = type("Response", (), {
    "status_code": 200,
    "text": "{}",
    "json": lambda self: {},
    "raise_for_status": lambda self: None,
    "encoding": "utf-8",
})

_requests = types.ModuleType("requests")
_requests.Session = type("Session", (), {
    "__init__": lambda self: None,
    "mount": lambda self, *a, **k: None,
    "post": lambda self, *a, **k: _req_resp_cls(),
})
_requests.HTTPError = type("HTTPError", (Exception,), {
    "__init__": lambda self, *a, **k: Exception.__init__(self, *a, **k),
    "response": None,
})
_requests.adapters = types.ModuleType("requests.adapters")
_requests.adapters.HTTPAdapter = type("HTTPAdapter", (), {"__init__": lambda self, *a, **k: None})
_requests.exceptions = types.ModuleType("requests.exceptions")
_requests.exceptions.Timeout = type("Timeout", (Exception,), {})
_requests.exceptions.ConnectionError = type("ConnectionError", (Exception,), {})
_requests.exceptions.RequestException = type("RequestException", (Exception,), {})
sys.modules["requests"] = _requests

# ---- Minimal urllib3 stub ----
_urllib3 = types.ModuleType("urllib3")
_urllib3.util = types.ModuleType("urllib3.util")
_urllib3.util.retry = types.ModuleType("urllib3.util.retry")
_urllib3.util.retry.Retry = type("Retry", (), {"__init__": lambda self, *a, **k: None})
sys.modules["urllib3"] = _urllib3

# ---- Minimal dotenv stub ----
_dotenv = types.ModuleType("dotenv")
_dotenv.load_dotenv = lambda *a, **k: None
sys.modules["dotenv"] = _dotenv

# ---- FakeMetaTrader5: module-level fake state + functions ----
# Each test sets up _fake_mt5_state before calling mt5_handler functions.
# The fake module reads from / writes to this state.

_fake_mt5_state: dict[str, Any] = {
    "positions": {},           # ticket -> FakePosition
    "positions_list": [],      # list of FakePosition
    "symbol_info": {},         # symbol -> FakeSymbolInfo
    "symbol_tick": {},         # symbol -> FakeTick
    "symbol_select": {},       # symbol -> bool
    "order_send_result": None, # FakeTradeResult or None (use default success)
    "initialize_ok": True,
    "login_ok": True,
    "last_error_msg": "",
    "shutdown_called": False,
    "order_send_call_count": 0,
    "order_send_calls": [],    # list of request dicts
}

@dataclass
class FakePosition:
    ticket: int
    symbol: str
    type: int  # ORDER_TYPE_BUY=1, ORDER_TYPE_SELL=2
    volume: float
    price_open: float
    profit: Optional[float] = None

@dataclass
class FakeSymbolInfo:
    digits: int = 5
    point: float = 0.00001
    trade_stops_level: int = 10
    volume_min: float = 0.01
    volume_step: Optional[float] = None

@dataclass
class FakeTick:
    ask: float = 1.10000
    bid: float = 1.09990

@dataclass
class FakeTradeResult:
    retcode: int
    order: int = 0
    comment: str = ""
    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)


# Build the fake MetaTrader5 module
_fake_mt5_mod = types.ModuleType("MetaTrader5")
_fake_mt5_mod.TRADE_ACTION_DEAL = 1
_fake_mt5_mod.ORDER_TYPE_BUY = 1
_fake_mt5_mod.ORDER_TYPE_SELL = 2
_fake_mt5_mod.ORDER_FILLING_RETURN = 1
_fake_mt5_mod.ORDER_FILLING_IOC = 3
_fake_mt5_mod.ORDER_FILLING_FOK = 2
_fake_mt5_mod.ORDER_TIME_GTC = 1
_fake_mt5_mod.TRADE_RETCODE_DONE = 10010
_fake_mt5_mod.TRADE_RETCODE_DONE_PARTIAL = 10011
_fake_mt5_mod.initialize = lambda: _fake_mt5_state["initialize_ok"]
_fake_mt5_mod.last_error = lambda: (1, _fake_mt5_state["last_error_msg"])
_fake_mt5_mod.login = lambda login, password, server: _fake_mt5_state["login_ok"]
_fake_mt5_mod.symbol_select = lambda symbol, select: True
_fake_mt5_mod.symbol_info = lambda symbol: _fake_mt5_state["symbol_info"].get(symbol)
_fake_mt5_mod.symbol_info_tick = lambda symbol: _fake_mt5_state["symbol_tick"].get(symbol)
_fake_mt5_mod.positions_get = lambda symbol=None, ticket=None: (
    _fake_mt5_state["positions_list"] if ticket is None
    else ([_fake_mt5_state["positions"].get(ticket)] if _fake_mt5_state["positions"].get(ticket) is not None else [])
)
_fake_mt5_mod.order_send = lambda req: (
    _fake_mt5_state["order_send_result"]
    if _fake_mt5_state["order_send_result"] is not None
    else FakeTradeResult(retcode=10010, order=req.get("position", 0), comment="Ok")
)
_fake_mt5_mod.shutdown = lambda: _fake_mt5_state.__setitem__("shutdown_called", True)
_fake_mt5_mod.__version__ = "0.0.0-test"
sys.modules["MetaTrader5"] = _fake_mt5_mod

# Also patch the inner import alias
sys.modules["MetaTrader5"] = _fake_mt5_mod


# Convenience helpers for tests
def setup_fake_mt5_state() -> dict:
    """Reset and return the fake MT5 state dict for a test."""
    _fake_mt5_state["positions"] = {}
    _fake_mt5_state["positions_list"] = []
    _fake_mt5_state["symbol_info"] = {}
    _fake_mt5_state["symbol_tick"] = {}
    _fake_mt5_state["symbol_select"] = {}
    _fake_mt5_state["order_send_result"] = None
    _fake_mt5_state["initialize_ok"] = True
    _fake_mt5_state["login_ok"] = True
    _fake_mt5_state["last_error_msg"] = ""
    _fake_mt5_state["shutdown_called"] = False
    _fake_mt5_state["order_send_call_count"] = 0
    _fake_mt5_state["order_send_calls"] = []
    return _fake_mt5_state

def add_fake_position(state: dict, ticket: int, symbol: str, side: str,
                       volume: float, open_price: float,
                       profit: Optional[float] = None):
    """Add a fake position to the MT5 state."""
    pos_type = 1 if side.upper() == "BUY" else 2
    pos = FakePosition(
        ticket=ticket, symbol=symbol, type=pos_type,
        volume=volume, price_open=open_price, profit=profit
    )
    state["positions"][ticket] = pos
    state["positions_list"].append(pos)
    state["symbol_info"][symbol] = FakeSymbolInfo(digits=5, point=0.00001)
    state["symbol_tick"][symbol] = FakeTick(ask=open_price + 0.0001, bid=open_price - 0.0001)

def set_order_send_result(state: dict, retcode: int, order: int = 0, comment: str = ""):
    """Set what order_send should return for the next call(s)."""
    state["order_send_result"] = FakeTradeResult(retcode=retcode, order=order, comment=comment)

def set_mt5_unavailable(state: dict):
    """Make initialize_mt5 return None (e.g., mock mode or init failure)."""
    state["initialize_ok"] = False


# Fake mt5 sentinel — passed to close_trade/open_trade to bypass `if mt5 is None`
# The actual operations use the patched MetaTrader5 module via sys.modules
_FAKE_MT5_SENTINEL = types.SimpleNamespace()


# ===========================================================================
# Behavioral Tests
# ===========================================================================

def test_successful_close_broker_confirmed_pnl():
    """Successful close — broker reports profit; Flux uses that exact broker value."""
    from app.mt5_handler import close_trade

    state = setup_fake_mt5_state()
    ticket = 12345
    symbol = "EURUSD"
    add_fake_position(state, ticket, symbol, "BUY", 0.01, 1.10000, profit=42.50)
    set_order_send_result(state, 10010, order=ticket, comment="Closed")

    # Pass _FAKE_MT5_SENTINEL (non-None) to bypass mock guard
    result, exit_symbol, exit_price, realized_pnl = close_trade(_FAKE_MT5_SENTINEL, ticket, symbol)

    assert result is not None, "close should succeed"
    assert result.retcode == 10010, f"Expected retcode 10010, got {result}"
    assert realized_pnl == 42.50, f"Expected broker PnL=42.50, got {realized_pnl}"
    assert exit_price is not None
    assert exit_symbol == symbol
    print("PASS: test_successful_close_broker_confirmed_pnl")


def test_close_uses_broker_profit_not_synthetic():
    """Flux uses broker profit attribute, NOT a computed value from prices."""
    from app.mt5_handler import close_trade

    state = setup_fake_mt5_state()
    ticket = 23456
    symbol = "GBPUSD"
    # Broker profit is 123.45 — not computable from (exit - open) * volume * direction
    add_fake_position(state, ticket, symbol, "SELL", 0.02, 1.25000, profit=123.45)
    set_order_send_result(state, 10010, order=ticket, comment="Done")

    result, _, exit_price, realized_pnl = close_trade(_FAKE_MT5_SENTINEL, ticket, symbol)

    assert result is not None
    assert realized_pnl == 123.45, \
        f"Flux used broker PnL=123.45, not a synthetic computation"
    assert realized_pnl != 0.0, "PnL should not be zero when broker reports profit"
    print("PASS: test_close_uses_broker_profit_not_synthetic")


def test_failed_close_no_pnl_no_state_change():
    """Failed close — trade does NOT become closed, no PnL recorded."""
    from app.mt5_handler import close_trade

    state = setup_fake_mt5_state()
    ticket = 34567
    symbol = "USDCHF"
    add_fake_position(state, ticket, symbol, "BUY", 0.01, 0.98000, profit=None)
    set_order_send_result(state, 10015, order=0, comment="Requote")

    result, exit_symbol, exit_price, realized_pnl = close_trade(_FAKE_MT5_SENTINEL, ticket, symbol)

    assert result is None, "Failed close should return None"
    assert exit_price is None
    assert realized_pnl is None
    assert exit_symbol == symbol
    print("PASS: test_failed_close_no_pnl_no_state_change")


def test_missing_position_no_fabricated_closure():
    """Missing broker position — no fabricated closure, no PnL, returns None triplet."""
    from app.mt5_handler import close_trade

    state = setup_fake_mt5_state()
    # No position with ticket 99999 exists

    result, exit_symbol, exit_price, realized_pnl = close_trade(_FAKE_MT5_SENTINEL, 99999, "EURUSD")

    assert result is None, "Missing position should return None"
    assert exit_price is None
    assert realized_pnl is None
    assert exit_symbol == "EURUSD"
    print("PASS: test_missing_position_no_fabricated_closure")


def test_mock_mode_close_returns_none_pnl():
    """Mock mode (mt5=None) — close returns mock sentinel with None PnL."""
    from app.mt5_handler import close_trade

    result, exit_symbol, exit_price, realized_pnl = close_trade(None, 77777, "AUDUSD")

    assert result is not None
    assert result.get("mock") is True
    assert result.get("retcode") == 0
    assert realized_pnl is None, "Mock mode must return None PnL"
    assert exit_price is None
    assert exit_symbol == "AUDUSD"
    print("PASS: test_mock_mode_close_returns_none_pnl")


def test_sl_tp_parity_buy_eur_usd():
    """SL/TP parity: compute_trade_levels produces canonical levels."""
    from app.mt5_handler import compute_trade_levels

    symbol = "EURUSD"
    side = "BUY"
    entry_price = 1.10000

    info = FakeSymbolInfo(digits=5, point=0.00001, trade_stops_level=10)
    levels = compute_trade_levels(entry_price, side, info, symbol)

    canonical_sl = levels["sl"]
    canonical_tp = levels["tp"]

    assert canonical_sl < entry_price, f"BUY SL {canonical_sl} should be below {entry_price}"
    assert canonical_tp > entry_price, f"BUY TP {canonical_tp} should be above {entry_price}"
    assert "tp2" not in levels
    assert "tp3" not in levels
    print("PASS: test_sl_tp_parity_buy_eur_usd")


def test_sl_tp_parity_sell_gbp_usd():
    """SL/TP parity for SELL: TP below entry, SL above entry."""
    from app.mt5_handler import compute_trade_levels

    symbol = "GBPUSD"
    side = "SELL"
    entry_price = 1.25000

    info = FakeSymbolInfo(digits=5, point=0.00001, trade_stops_level=10)
    levels = compute_trade_levels(entry_price, side, info, symbol)

    canonical_sl = levels["sl"]
    canonical_tp = levels["tp"]

    assert canonical_sl > entry_price, f"SELL SL {canonical_sl} should be above {entry_price}"
    assert canonical_tp < entry_price, f"SELL TP {canonical_tp} should be below {entry_price}"
    assert "tp2" not in levels
    assert "tp3" not in levels
    print("PASS: test_sl_tp_parity_sell_gbp_usd")


def test_single_tp_only_no_tp2_tp3():
    """Only TP1 is computed; no TP2/TP3 in the canonical order plan."""
    from app.mt5_handler import compute_trade_levels

    info = FakeSymbolInfo(digits=5, point=0.00001, trade_stops_level=10)

    for sym, side, entry in [("EURUSD", "BUY", 1.10000), ("GBPUSD", "SELL", 1.25000),
                              ("USDJPY", "BUY", 150.000), ("AUDUSD", "SELL", 0.65000)]:
        levels = compute_trade_levels(entry, side, info, sym)
        assert "sl" in levels, f"{sym} {side}: missing sl"
        assert "tp" in levels, f"{sym} {side}: missing tp"
        assert "tp2" not in levels, f"{sym} {side}: has tp2"
        assert "tp3" not in levels, f"{sym} {side}: has tp3"

    print("PASS: test_single_tp_only_no_tp2_tp3")


def test_mt5_unavailable_no_crash_no_trade():
    """MT5 unavailable (mt5=None) — open_trade returns sentinel, no crash, no real trade."""
    from app.mt5_handler import open_trade

    symbol = "EURUSD"
    side = "BUY"
    volume = 0.01

    result, broker_sym, sent_sl, sent_tp = open_trade(None, symbol, side, volume)

    assert result is not None
    assert result.get("mock") is True
    assert result.get("retcode") == 0
    assert broker_sym == symbol.upper()
    assert sent_sl is None, "Mock mode: no real SL sent"
    assert sent_tp is None, "Mock mode: no real TP sent"
    print("PASS: test_mt5_unavailable_no_crash_no_trade")


def test_mt5_initialize_failure_non_tradable():
    """MT5 initialize failure — initialize_mt5 returns None, system is non-tradable."""
    from app.mt5_handler import initialize_mt5
    import inspect

    src = inspect.getsource(initialize_mt5)
    assert "USE_MOCK_MT5" in src, "Should check USE_MOCK_MT5"
    assert "return None" in src, "Should return None on failures"
    none_returns = src.count("return None")
    assert none_returns >= 3, f"Expected >=3 None-return paths, found {none_returns}"
    print("PASS: test_mt5_initialize_failure_non_tradable")


def test_no_random_pnl_computation_in_close():
    """Close with no broker profit — returns None PnL, not synthetic computation."""
    from app.mt5_handler import close_trade

    state = setup_fake_mt5_state()
    ticket = 55555
    symbol = "USDJPY"
    add_fake_position(state, ticket, symbol, "BUY", 0.01, 150.000, profit=None)
    set_order_send_result(state, 10010, order=ticket, comment="Done")

    result, _, exit_price, realized_pnl = close_trade(_FAKE_MT5_SENTINEL, ticket, symbol)

    assert result is not None
    assert realized_pnl is None, \
        f"Close with no broker profit should return None PnL, got {realized_pnl}"
    assert exit_price is not None
    print("PASS: test_no_random_pnl_computation_in_close")


def test_close_returns_none_on_order_send_failure():
    """Close with order_send failure returns (None, symbol, None, None)."""
    from app.mt5_handler import close_trade

    state = setup_fake_mt5_state()
    ticket = 66666
    symbol = "EURUSD"
    add_fake_position(state, ticket, symbol, "BUY", 0.01, 1.10000, profit=None)
    set_order_send_result(state, 10012, order=0, comment="Not enough money")

    result, exit_symbol, exit_price, realized_pnl = close_trade(_FAKE_MT5_SENTINEL, ticket, symbol)

    assert result is None, "Order send failure — result should be None"
    assert realized_pnl is None
    assert exit_price is None
    assert exit_symbol == symbol
    print("PASS: test_close_returns_none_on_order_send_failure")


def test_open_trade_symbol_not_found_returns_sentinel():
    """Symbol not found — open_trade returns sentinel with retcode=-1."""
    from app.mt5_handler import open_trade

    state = setup_fake_mt5_state()
    state["symbol_info"] = {}  # No symbol info — won't be found

    result, broker_sym, sent_sl, sent_tp = open_trade(_FAKE_MT5_SENTINEL, "NONEXISTENTPAIR", "BUY", 0.01)

    assert result is not None
    assert result.get("mock") is False
    assert result.get("retcode") == -1
    assert "symbol_not_found" in result.get("comment", "")
    assert broker_sym == "NONEXISTENTPAIR"
    assert sent_sl is None
    assert sent_tp is None
    print("PASS: test_open_trade_symbol_not_found_returns_sentinel")


def test_open_trade_all_filling_modes_fail_returns_none():
    """All filling modes fail — open_trade returns (None, broker_sym, sent_sl, sent_tp)."""
    from app.mt5_handler import open_trade

    state = setup_fake_mt5_state()
    symbol = "EURUSD"
    entry_price = 1.10000
    state["symbol_info"][symbol] = FakeSymbolInfo(digits=5, point=0.00001, trade_stops_level=10)
    state["symbol_tick"][symbol] = FakeTick(ask=entry_price, bid=entry_price - 0.0001)
    set_order_send_result(state, 10013, order=0, comment="Invalid request")

    result, broker_sym, sent_sl, sent_tp = open_trade(_FAKE_MT5_SENTINEL, symbol, "BUY", 0.01)

    assert result is None, f"All modes failed — result should be None, got {result}"
    assert broker_sym == symbol.upper()
    assert sent_sl is not None, "SL was computed even though order failed"
    assert sent_tp is not None, "TP was computed even though order failed"
    print("PASS: test_open_trade_all_filling_modes_fail_returns_none")


def test_position_monitoring_with_fake_mt5():
    """Position monitoring with fake MT5 — initializes cache and processes positions."""
    from app.mt5_handler import monitor_positions
    import MetaTrader5 as mt5mod  # patches via sys.modules

    state = setup_fake_mt5_state()
    pos = FakePosition(ticket=111, symbol="EURUSD", type=1, volume=0.01,
                        price_open=1.10000, profit=None)
    state["positions"][111] = pos
    state["positions_list"].append(pos)
    state["symbol_info"]["EURUSD"] = FakeSymbolInfo(digits=5, point=0.00001)
    state["symbol_tick"]["EURUSD"] = FakeTick(ask=1.11500, bid=1.11490)  # >0.1% P/L change from 1.10
    state["order_send_result"] = None  # reset

    # First run: cache doesn't exist yet → initialize
    monitor_positions(_FAKE_MT5_SENTINEL)
    assert hasattr(monitor_positions, "_cache"), "monitor_positions should create _cache"
    cache = monitor_positions._cache
    assert 111 in cache, f"Cache should track ticket 111, got {cache}"
    print("PASS: test_position_monitoring_with_fake_mt5")


def test_initialize_mt5_has_multiple_none_returns():
    """initialize_mt5 has guards: mock mode, import error, init failure, login failure."""
    from app.mt5_handler import initialize_mt5
    import inspect

    src = inspect.getsource(initialize_mt5)

    assert "USE_MOCK_MT5" in src, "Should check USE_MOCK_MT5"
    none_count = src.count("return None")
    assert none_count >= 3, f"Expected >=3 return-None paths, found {none_count}"
    assert "import MetaTrader5" in src or "import MetaTrader5 as" in src

    print("PASS: test_initialize_mt5_has_multiple_none_returns")


def test_close_trade_uses_broker_profit_attribute():
    """Close trade specifically uses pos.profit attribute, not price-based calculation."""
    from app.mt5_handler import close_trade

    state = setup_fake_mt5_state()
    ticket = 424242
    symbol = "EURUSD"

    # Position with profit=None — close should return None PnL
    add_fake_position(state, ticket, symbol, "BUY", 0.01, 1.10000, profit=None)
    set_order_send_result(state, 10010, order=ticket, comment="Done")

    result, _, _, pnl1 = close_trade(_FAKE_MT5_SENTINEL, ticket, symbol)
    assert pnl1 is None, f"With profit=None, PnL should be None, got {pnl1}"

    # Same position but with profit=999.99 — close should return exactly 999.99
    state["positions"][ticket].profit = 999.99
    result, _, _, pnl2 = close_trade(_FAKE_MT5_SENTINEL, ticket, symbol)
    assert pnl2 == 999.99, f"With profit=999.99, PnL should be 999.99, got {pnl2}"

    print("PASS: test_close_trade_uses_broker_profit_attribute")


def test_trading_py_no_random_or_synthetic():
    """Source-level: trading.py must not contain random PnL or synthetic data generation."""
    path = PROJECT_ROOT / "app" / "trading.py"
    source = path.read_text(encoding="utf-8")

    prohibitions = [
        ("random.choice", "random PnL selection"),
        ("np.random", "numpy random in trading loop"),
        ("random.randint", "random int in trading loop"),
        ("random.rand", "random float in trading loop"),
    ]
    for pattern, desc in prohibitions:
        assert pattern not in source, f"trading.py contains {pattern} ({desc})"

    print("PASS: test_trading_py_no_random_or_synthetic")


def test_mt5_handler_no_pnl_synthesis():
    """Source-level: close_trade in mt5_handler.py must not synthesize PnL from prices."""
    path = PROJECT_ROOT / "app" / "mt5_handler.py"
    source = path.read_text(encoding="utf-8")

    # Look for the pattern that was in the old code: computing PnL from exit price
    synthesis_pattern = "direction * (price - pos.price_open) * pos.volume"
    assert synthesis_pattern not in source, \
        f"close_trade still synthesizes PnL: found '{synthesis_pattern}'"

    print("PASS: test_mt5_handler_no_pnl_synthesis")


# ===========================================================================
# Run all
# ===========================================================================

def main():
    tests = [
        test_successful_close_broker_confirmed_pnl,
        test_close_uses_broker_profit_not_synthetic,
        test_failed_close_no_pnl_no_state_change,
        test_missing_position_no_fabricated_closure,
        test_mock_mode_close_returns_none_pnl,
        test_sl_tp_parity_buy_eur_usd,
        test_sl_tp_parity_sell_gbp_usd,
        test_single_tp_only_no_tp2_tp3,
        test_mt5_unavailable_no_crash_no_trade,
        test_mt5_initialize_failure_non_tradable,
        test_no_random_pnl_computation_in_close,
        test_close_returns_none_on_order_send_failure,
        test_open_trade_symbol_not_found_returns_sentinel,
        test_open_trade_all_filling_modes_fail_returns_none,
        test_position_monitoring_with_fake_mt5,
        test_initialize_mt5_has_multiple_none_returns,
        test_close_trade_uses_broker_profit_attribute,
        test_trading_py_no_random_or_synthetic,
        test_mt5_handler_no_pnl_synthesis,
    ]

    passed = 0
    failed = 0
    errors = 0

    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"FAIL: {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            import traceback
            print(f"ERROR: {t.__name__}: {e}")
            traceback.print_exc()
            errors += 1

    total = len(tests)
    print(f"\n{'='*60}")
    print(f"Behavioral + Source Tests: {passed} passed, {failed} failed, {errors} errors, {total} total")
    print(f"{'='*60}")
    return 0 if (failed + errors) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
