# app/state.py
"""Persistent state management for Flux.

State is persisted to JSON on every mutation and loaded on restart.
All counters survive process restarts.

State file path can be overridden via FLUX_STATE_FILE env var (for tests).
"""
import json
import os
import time
from pathlib import Path
from collections import defaultdict as _defaultdict


def _get_state_file():
    """Get state file path, respecting env override."""
    env_path = os.getenv("FLUX_STATE_FILE")
    if env_path:
        return Path(env_path)
    return Path(__file__).parent / "bot_state.json"


def _make_defaultdict():
    """Create a new defaultdict(int) for symbol counters."""
    return _defaultdict(int)


def _load_state():
    """Load persisted state from JSON."""
    state_file = _get_state_file()
    if state_file.exists():
        try:
            return json.loads(state_file.read_text())
        except (json.JSONDecodeError, OSError) as e:
            print(f"Warning: could not load state from {state_file}: {e}")
            return {}
    return {}


def _save_state():
    """Atomically persist state to JSON."""
    state_file = STATE_FILE
    payload = {
        "start_time": start_time,
        "trades_today": trades_today,
        "wins_today": wins_today,
        "losses_today": losses_today,
        "symbol_trade_counter": dict(symbol_trade_counter),
    }
    try:
        tmp = state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(state_file)
    except IOError as e:
        print(f"Warning: could not persist state: {e}")


# Load persisted state at module import
_state = _load_state()

start_time = _state.get("start_time", time.time())
trades_today = _state.get("trades_today", 0)
wins_today = _state.get("wins_today", 0)
losses_today = _state.get("losses_today", 0)
symbol_trade_counter = _make_defaultdict()
for k, v in _state.get("symbol_trade_counter", {}).items():
    symbol_trade_counter[k] = v

# Expose STATE_FILE for tests
STATE_FILE = _get_state_file()


def increment_trade_count(symbol=None, win=None):
    """Increment counters and persist."""
    global trades_today, wins_today, losses_today, symbol_trade_counter
    trades_today += 1
    if symbol:
        symbol_trade_counter[symbol] += 1
    if win is True:
        wins_today += 1
    elif win is False:
        losses_today += 1
    _save_state()


def get_bot_status():
    """Get current bot status."""
    uptime = time.time() - start_time
    h, rem = divmod(int(uptime), 3600)
    m, s = divmod(rem, 60)
    up_str = f"{h}h {m}m {s}s"
    top = sorted(symbol_trade_counter.items(), key=lambda x: -x[1])[:3]
    top_symbols = [f"{sym}({cnt})" for sym, cnt in top]
    return up_str, trades_today, top_symbols, wins_today, losses_today


def daily_summary():
    """Generate daily summary message."""
    up, tr, tops, w, l = get_bot_status()
    wr = (w / tr * 100) if tr else 0.0
    msg = (
        "📋 Daily Trading Summary\n\n"
        f"🕒 Uptime: {up}\n"
        f"📊 Trades: {tr}  ✅ {w}  ❌ {l}\n"
        f"🎯 Win Rate: {wr:.2f}%\n"
    )
    if tops:
        msg += f"🏆 Top: {', '.join(tops)}\n"
    msg += "\n📅 Tomorrow awaits!"
    return msg


def reset_daily_trades():
    """Reset daily counters and persist."""
    global trades_today, wins_today, losses_today, symbol_trade_counter
    trades_today = wins_today = losses_today = 0
    symbol_trade_counter = _make_defaultdict()
    _save_state()
    print("✅ Daily stats reset")
