#!/usr/bin/env python3
# File: app/models/rf_runner.py
"""
RF Barrier Champion Paper Signal Runner

Replaces the old XGB-based paper_signal_job from run_paper_signal.py.
Uses the recovered RF Barrier champion (FLUX-RF-BARRIER-v1.0) for inference.

Pipeline:
    DATA → RF FEATURES (ret1, ret5) → RF INFERENCE → PROBABILITY
    → SMA50 QUALIFICATION → TRADE LEVELS (ATR-based) → QUALITY GATES
    → DEDUPLICATION → PAPER/MANUAL SIGNAL → TELEGRAM

PAPER/MANUAL ONLY. No broker execution. No MT5. No Deriv orders.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger("flux.rf_runner")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SUPPORTED_SYMBOLS = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]

PROB_THRESHOLD = 0.55
TP_MULT = 0.5
SL_MULT = 1.0
ATR_PERIOD = 14
SMA_PERIOD = 50
MODEL_ID = "FLUX-RF-BARRIER-v1.0"
MODEL_VERSION = "v1.0"
TIMEFRAME = "1D"

SCAN_INTERVAL_SECONDS = int(os.getenv("SCAN_INTERVAL_SECONDS", "300"))
DAILY_SUMMARY_HOUR = int(os.getenv("DAILY_SUMMARY_HOUR", "23"))
DATA_STALE_SECONDS = int(os.getenv("DATA_STALE_SECONDS", "86400"))
DEDUP_WINDOW_SECONDS = int(os.getenv("DEDUP_WINDOW_SECONDS", "3600"))

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID", "")
TELEGRAM_ENABLED = bool(TELEGRAM_BOT_TOKEN) and (bool(TELEGRAM_CHAT_ID) or bool(TELEGRAM_CHANNEL_ID))

# ---------------------------------------------------------------------------
# Lazy imports
# ---------------------------------------------------------------------------

def _import_rf_barrier():
    from app.models.rf_barrier import (
        predict_symbol,
        compute_trade_levels,
        build_features_and_context,
        RFBarrierPrediction,
        RBasedTradeLevels,
        get_model_id,
        get_model_version,
        get_supported_symbols,
        is_champion,
    )
    return (
        predict_symbol, compute_trade_levels, build_features_and_context,
        RFBarrierPrediction, RBasedTradeLevels,
        get_model_id, get_model_version, get_supported_symbols, is_champion,
    )


def _import_telegram():
    from app.telegram_bot import send_message, send_message_channel, telegram_health_check
    return send_message, send_message_channel, telegram_health_check


def _import_yfinance():
    import yfinance as yf
    return yf


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

class DataFetchError(Exception):
    pass


def fetch_daily_ohlcv(symbol: str) -> Optional[Any]:
    """
    Fetch daily OHLC data for a symbol using yfinance.

    Returns a pandas DataFrame with columns: open, high, low, close
    indexed by datetime. Must have >= 55 rows for the RF model.
    Returns None if data is unavailable or invalid.
    """
    yf = _import_yfinance()

    yf_ticker_map = {
        "EURUSD": "EURUSD=X",
        "GBPUSD": "GBPUSD=X",
        "AUDUSD": "AUDUSD=X",
        "USDCHF": "USDCHF=X",
        "XAUUSD": "GC=F",
    }

    ticker = yf_ticker_map.get(symbol)
    if ticker is None:
        raise DataFetchError(f"No yfinance ticker mapping for {symbol}")

    try:
        hist = yf.Ticker(ticker).history(period="120d", interval="1d", actions=False)
        if hist.empty:
            logger.warning(f"No data from yfinance for {symbol}")
            return None

        df = hist[["Open", "High", "Low", "Close"]].copy()
        df.columns = ["open", "high", "low", "close"]
        df.index.name = "timestamp"

        if len(df) < 55:
            logger.warning(f"Insufficient data for {symbol}: {len(df)} bars (need >= 55)")
            return None

        if df[["open", "high", "low", "close"]].isna().any().any():
            logger.warning(f"NaN values in data for {symbol}")
            return None

        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        if df.index.duplicated().any():
            df = df[~df.index.duplicated(keep="last")]

        if (df["close"] <= 0).any():
            logger.warning(f"Non-positive close prices for {symbol}")
            return None

        # Check OHLC validity
        invalid_ohlcv = (df["high"] < df[["open", "close"]].max(axis=1)) | \
                        (df["low"] > df[["open", "close"]].min(axis=1))
        if invalid_ohlcv.any():
            logger.warning(f"Invalid OHLC for {symbol}: {invalid_ohlcv.sum()} bars filtered")
            df = df[~invalid_ohlcv]

        if len(df) < 55:
            logger.warning(f"Insufficient valid data for {symbol} after filtering: {len(df)} bars")
            return None

        # Check staleness
        last_bar = df.index[-1]
        if last_bar.tzinfo is None:
            last_bar = last_bar.tz_localize("UTC")
        age_seconds = (datetime.now(timezone.utc) - last_bar).total_seconds()
        if age_seconds > DATA_STALE_SECONDS:
            logger.warning(f"Stale data for {symbol}: last bar {age_seconds:.0f}s old (limit {DATA_STALE_SECONDS}s)")
            return None

        logger.info(f"Data OK for {symbol}: {len(df)} bars, last={df['close'].iloc[-1]:.5f}, age={age_seconds:.0f}s")
        return df

    except Exception as e:
        logger.error(f"Data fetch failed for {symbol}: {e}")
        return None


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def generate_rf_signal(symbol: str, df: Any) -> Optional[Dict[str, Any]]:
    """
    Generate a paper signal for a single symbol using the RF champion.

    Returns a signal dict or None if no signal.
    """
    rf = _import_rf_barrier()
    predict_symbol_fn = rf[0]
    compute_trade_levels_fn = rf[2]
    build_features_fn = rf[3]
    RFBarrierPrediction = rf[4]
    RBasedTradeLevels = rf[5]

    # Step 1: Build RF features (ret1, ret5) and context
    ctx = build_features_fn(df)
    if not ctx.get("valid", False):
        logger.info(f"{symbol}: features rejected — {ctx.get('reason', 'unknown')}")
        return None

    # Step 2: RF prediction
    try:
        probe = predict_symbol_fn(symbol, df)
    except Exception as e:
        logger.error(f"{symbol}: RF prediction failed — {e}")
        return None

    if probe is None:
        logger.info(f"{symbol}: no RF prediction returned")
        return None

    if not probe.eligible:
        logger.info(f"{symbol}: not eligible — {probe.eligible_reason}")
        return None

    # Step 3: Trade levels from ATR
    try:
        levels = compute_trade_levels_fn(probe.current_price, probe.atr)
    except Exception as e:
        logger.error(f"{symbol}: trade level computation failed — {e}")
        return None

    # Step 4: Quality gate
    quality_issues = []

    # Data quality
    if df is None or len(df) < 55:
        quality_issues.append("insufficient_data")
    elif df[["open", "high", "low", "close"]].isna().any().any():
        quality_issues.append("NaN_in_OHLC")
    elif not df.index.is_monotonic_increasing:
        quality_issues.append("non_monotonic_timestamps")
    elif df.index.duplicated().any():
        quality_issues.append("duplicate_timestamps")
    elif (df["close"] <= 0).any():
        quality_issues.append("non_positive_prices")

    # Model quality
    if not probe.model_id:
        quality_issues.append("missing_model_id")
    if not probe.model_version:
        quality_issues.append("missing_model_version")
    if not np.isfinite(probe.probability_barrier):
        quality_issues.append("non_finite_probability")
    if probe.probability_barrier < 0 or probe.probability_barrier > 1:
        quality_issues.append("probability_out_of_range")

    # Trade quality
    if levels.entry <= 0:
        quality_issues.append("invalid_entry")
    if levels.sl <= 0:
        quality_issues.append("invalid_sl")
    if levels.tp <= 0:
        quality_issues.append("invalid_tp")
    if levels.sl >= levels.entry:
        quality_issues.append("sl_not_below_entry")
    if levels.tp <= levels.entry:
        quality_issues.append("tp_not_above_entry")
    if levels.r_value <= 0:
        quality_issues.append("invalid_atr")

    if quality_issues:
        logger.info(f"{symbol}: quality gate failed — {', '.join(quality_issues)}")
        return None

    # Step 5: Build signal dict
    risk_dist = abs(levels.sl - levels.entry)
    reward_dist = abs(levels.tp - levels.entry)
    rr_ratio = reward_dist / risk_dist if risk_dist > 0 else 0.0

    bar_ts = df.index[-1]
    if bar_ts.tzinfo is None:
        bar_ts = bar_ts.tz_localize("UTC")

    signal_dict = {
        "signal_id": str(uuid.uuid4())[:8].upper(),
        "symbol": symbol,
        "direction": "LONG",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "entry": levels.entry,
        "sl_price": levels.sl,
        "tp_price": levels.tp,
        "r_value": levels.r_value,
        "risk_distance": risk_dist,
        "reward_distance": reward_dist,
        "reward_risk_ratio": rr_ratio,
        "probability_barrier": probe.probability_barrier,
        "probability_fail": probe.probability_fail,
        "sma50": probe.sma50,
        "atr": probe.atr,
        "trend_pass": probe.trend_pass,
        "threshold": probe.threshold,
        "model_id": probe.model_id,
        "model_version": probe.model_version,
        "timeframe": TIMEFRAME,
        "data_source": "yfinance",
        "status": "GENERATED",
        "bar_timestamp": bar_ts.isoformat(),
        "thesis": f"{symbol} daily close above SMA{SMA_PERIOD} with RF P(+0.5R)={probe.probability_barrier:.1%} > {PROB_THRESHOLD:.0%}",
        "paper_warning": "PAPER/MANUAL ONLY — NO BROKER ORDER PLACED",
    }

    logger.info(
        f"{symbol}: SIGNAL GENERATED — P={probe.probability_barrier:.1%}, "
        f"entry={levels.entry:.5f}, SL={levels.sl:.5f}, TP={levels.tp:.5f}"
    )
    return signal_dict


def scan_all_symbols_rf() -> List[Dict[str, Any]]:
    """Scan all supported symbols using the RF champion. Returns list of signal dicts."""
    signals = []
    rf = _import_rf_barrier()

    if not rf[8]():  # is_champion
        logger.error("RF champion not available")
        return signals

    for symbol in SUPPORTED_SYMBOLS:
        try:
            df = fetch_daily_ohlcv(symbol)
            if df is None:
                logger.info(f"{symbol}: no data — skipped")
                continue
            sig = generate_rf_signal(symbol, df)
            if sig is not None:
                signals.append(sig)
        except Exception as e:
            logger.error(f"{symbol}: scan error — {e}")

    return signals


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

class SignalDedupStore:
    """In-memory deduplication store."""

    def __init__(self):
        self._seen: Dict[str, Dict[str, Any]] = {}

    def is_duplicate(self, signal: Dict[str, Any]) -> bool:
        """Check if signal is a duplicate. Returns True if duplicate."""
        key = f"{signal['symbol']}:{signal['bar_timestamp']}:{signal['direction']}:{signal['model_version']}"
        if key in self._seen:
            return True
        self._seen[key] = signal
        return False

    def get_count_today(self, symbol: Optional[str] = None) -> int:
        """Count unique signals today (approximate)."""
        today = datetime.now(timezone.utc).date().isoformat()
        count = 0
        for sig in self._seen.values():
            bar_date = sig.get("bar_timestamp", "")[:10]
            if bar_date == today:
                if symbol is None or sig.get("symbol") == symbol:
                    count += 1
        return count


# ---------------------------------------------------------------------------
# Signal card formatting
# ---------------------------------------------------------------------------

def format_rf_signal_card(signal: Dict[str, Any]) -> str:
    """Format an RF signal as a Telegram card."""
    sym = signal["symbol"]
    dir_emoji = "🟢"

    if sym == "XAUUSD":
        entry_fmt = f"{signal['entry']:.2f}"
        sl_fmt = f"{signal['sl_price']:.2f}"
        tp_fmt = f"{signal['tp_price']:.2f}"
        sma_fmt = f"{signal['sma50']:.2f}"
        atr_fmt = f"{signal['atr']:.2f}"
        risk_fmt = f"${signal['risk_distance']:.2f}"
        reward_fmt = f"${signal['reward_distance']:.2f}"
    else:
        entry_fmt = f"{signal['entry']:.5f}"
        sl_fmt = f"{signal['sl_price']:.5f}"
        tp_fmt = f"{signal['tp_price']:.5f}"
        sma_fmt = f"{signal['sma50']:.5f}"
        atr_fmt = f"{signal['atr']:.5f}"
        risk_fmt = f"{signal['risk_distance']:.5f}"
        reward_fmt = f"{signal['reward_distance']:.5f}"

    lines = [
        "━━━━━━━━━━━━━━━━━━━━",
        "⚡ FLUX — PAPER SIGNAL",
        "━━━━━━━━━━━━━━━━━━━━",
        "",
        f"{dir_emoji} {sym} LONG",
        "",
        f"Entry:  `{entry_fmt}`",
        f"SL:     `{sl_fmt}`",
        f"TP:     `{tp_fmt}`",
        "",
        f"RF Probability: {signal['probability_barrier']:.1%}",
        f"Threshold:      >{signal['threshold']:.1%}",
        "",
        f"SMA50:    {sma_fmt}",
        f"ATR(14):  {atr_fmt}",
        "",
        f"Risk:  {risk_fmt}",
        f"Reward: {reward_fmt}",
        f"R:R:   {signal['reward_risk_ratio']:.2f}:1",
        "",
        f"Timeframe: {signal['timeframe']}",
        f"Model:     {signal['model_id']} ({signal['model_version']})",
        f"Source:    {signal['data_source']}",
        f"Bar:       {signal['bar_timestamp']}",
        "",
        "⚠️ PAPER / MANUAL ONLY",
        "   No broker order was placed.",
        "   Verify before manual execution.",
        "",
        f"Signal ID: {signal['signal_id']}",
        f"Generated: {signal['timestamp']}",
        "━━━━━━━━━━━━━━━━━━━━",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Telegram broadcast
# ---------------------------------------------------------------------------

def broadcast_startup_message() -> bool:
    """Send startup message to Telegram."""
    if not TELEGRAM_ENABLED:
        logger.info("Telegram disabled — no startup message")
        return False

    try:
        _, send_message_channel, _ = _import_telegram()
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        symbols_str = ", ".join(SUPPORTED_SYMBOLS)

        msg = (
            f"⚡ FLUX PAPER ENGINE ONLINE\n\n"
            f"🕒 {now}\n\n"
            f"Mode: PAPER / MANUAL\n"
            f"Champion: {MODEL_ID} ({MODEL_VERSION})\n"
            f"Timeframe: {TIMEFRAME}\n"
            f"Markets: {symbols_str}\n"
            f"Scan: every {SCAN_INTERVAL_SECONDS // 60}m health cycle\n\n"
            f"Broker execution: DISABLED\n"
            f"Signals are paper/manual only — no automated orders."
        )
        send_message_channel(msg)
        logger.info("Startup message sent")
        return True
    except Exception as e:
        logger.error(f"Startup message failed — {e}")
        return False


def broadcast_signal(signal: Dict[str, Any]) -> bool:
    """Broadcast a signal to Telegram."""
    if not TELEGRAM_ENABLED:
        return False
    try:
        _, send_message_channel, _ = _import_telegram()
        send_message_channel(format_rf_signal_card(signal))
        logger.info(f"{signal['symbol']}: signal broadcast")
        return True
    except Exception as e:
        logger.error(f"{signal['symbol']}: broadcast failed — {e}")
        return False


def broadcast_heartbeat(stats: Dict[str, Any]) -> bool:
    """Send hourly heartbeat."""
    if not TELEGRAM_ENABLED:
        return False
    try:
        _, send_message_channel, _ = _import_telegram()
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        msg = (
            f"💓 FLUX PAPER ENGINE HEARTBEAT\n\n"
            f"🕒 {now}\n"
            f"Engine: alive\n"
            f"Last scan: {stats.get('last_scan', 'unknown')}\n"
            f"Symbols evaluated: {stats.get('symbols_evaluated', 0)}\n"
            f"Signals today: {stats.get('signals_today', 0)}\n"
            f"Data health: {stats.get('data_health', 'ok')}\n"
            f"Model health: {stats.get('model_health', 'ok')}\n"
            f"Telegram: {'connected' if TELEGRAM_ENABLED else 'disabled'}\n"
            f"Execution: MANUAL ONLY — 0 broker orders"
        )
        send_message_channel(msg)
        return True
    except Exception as e:
        logger.error(f"Heartbeat failed — {e}")
        return False


def broadcast_daily_summary(stats: Dict[str, Any]) -> bool:
    """Send daily summary."""
    if not TELEGRAM_ENABLED:
        return False
    try:
        _, send_message_channel, _ = _import_telegram()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        symbol_counts = stats.get("symbol_counts", {})
        per_symbol = "\n".join(
            f"{sym}: {symbol_counts.get(sym, 0)}"
            for sym in SUPPORTED_SYMBOLS
        )

        msg = (
            f"📊 FLUX DAILY PAPER REPORT\n\n"
            f"Date: {today}\n\n"
            f"Signals generated: {stats.get('total_signals', 0)}\n"
            f"{per_symbol}\n\n"
            f"Engine uptime: {stats.get('uptime', 'unknown')}\n"
            f"Data health: {stats.get('data_health', 'ok')}\n"
            f"Model health: {stats.get('model_health', 'ok')}\n"
            f"Telegram: {'connected' if TELEGRAM_ENABLED else 'disabled'}\n\n"
            f"Execution:\n"
            f"MANUAL ONLY — 0 broker orders"
        )
        send_message_channel(msg)
        return True
    except Exception as e:
        logger.error(f"Daily summary failed — {e}")
        return False


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

STATE_FILE = PROJECT_ROOT / "models" / "rf_paper_state.json"


def load_state() -> Dict[str, Any]:
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "last_scan": None,
        "signals_generated_today": 0,
        "symbol_counts": {sym: 0 for sym in SUPPORTED_SYMBOLS},
        "data_health": "unknown",
        "model_health": "unknown",
        "telegram_healthy": False,
        "start_time": None,
        "last_heartbeat": None,
    }


def save_state(state: Dict[str, Any]):
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2, default=str)
    except Exception as e:
        logger.warning(f"State save failed: {e}")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

class RFPaperSignalRunner:
    """Continuous RF paper signal runner."""

    def __init__(self):
        self.dedup = SignalDedupStore()
        self.state = load_state()
        self.running = False
        self.scan_count = 0
        self.signals_today = self.state.get("signals_generated_today", 0)

        if self.state.get("start_time") is None:
            self.state["start_time"] = datetime.now(timezone.utc).isoformat()
            save_state(self.state)

    def run_single_cycle(self) -> List[Dict[str, Any]]:
        """Run one signal cycle. Returns list of signals sent."""
        self.scan_count += 1
        self.state["last_scan"] = datetime.now(timezone.utc).isoformat()
        self.state["data_health"] = "ok"
        self.state["model_health"] = "ok"

        logger.info(f"─── RF Paper Signal Cycle #{self.scan_count} ───")

        # Check model
        rf = _import_rf_barrier()
        if not rf[8]():
            self.state["model_health"] = "NOT_AVAILABLE"
            logger.error("RF champion not available — cycle blocked")
            return []

        # Check Telegram
        if TELEGRAM_ENABLED:
            try:
                _, _, telegram_health_check = _import_telegram()
                self.state["telegram_healthy"] = telegram_health_check()
            except Exception:
                self.state["telegram_healthy"] = False

        # Scan symbols
        symbols_evaluated = 0
        signals_sent = []

        for symbol in SUPPORTED_SYMBOLS:
            try:
                df = fetch_daily_ohlcv(symbol)
                if df is None:
                    self.state["data_health"] = "degraded"
                    logger.info(f"{symbol}: no data — skipped")
                    continue

                symbols_evaluated += 1
                sig = generate_rf_signal(symbol, df)
                if sig is not None:
                    if self.dedup.is_duplicate(sig):
                        logger.info(f"{symbol}: duplicate suppressed")
                        continue

                    broadcast_signal(sig)
                    signals_sent.append(sig)
                    self.signals_today += 1
                    self.state["symbol_counts"][symbol] = self.state.get("symbol_counts", {}).get(symbol, 0) + 1
                    logger.info(f"{symbol}: signal sent to Telegram")
                else:
                    logger.info(f"{symbol}: no qualifying signal")
            except Exception as e:
                logger.error(f"{symbol}: scan error — {e}")
                self.state["data_health"] = "degraded"

        self.state["symbols_evaluated"] = symbols_evaluated
        self.state["signals_generated_today"] = self.signals_today
        save_state(self.state)

        logger.info(
            f"Cycle #{self.scan_count} complete: "
            f"{len(signals_sent)} signals sent, {symbols_evaluated} symbols evaluated"
        )
        return signals_sent

    def run(self):
        """Run continuously."""
        self.running = True
        logger.info(f"RF PAPER SIGNAL RUNNER starting — scan every {SCAN_INTERVAL_SECONDS}s")
        logger.info(f"Champion: {MODEL_ID} ({MODEL_VERSION}), Timeframe: {TIMEFRAME}")
        logger.info(f"Symbols: {', '.join(SUPPORTED_SYMBOLS)}")
        logger.info("PAPER/MANUAL ONLY — no broker execution")

        broadcast_startup_message()

        # Initial cycle
        self.run_single_cycle()

        # Loop
        while self.running:
            try:
                time.sleep(SCAN_INTERVAL_SECONDS)
                if not self.running:
                    break

                self.run_single_cycle()

                # Hourly heartbeat
                now = time.time()
                last_hb = self.state.get("last_heartbeat")
                if last_hb is None or (now - last_hb) >= 3600:
                    self.state["last_heartbeat"] = now
                    save_state(self.state)
                    stats = {
                        "last_scan": self.state.get("last_scan"),
                        "symbols_evaluated": self.state.get("symbols_evaluated", 0),
                        "signals_today": self.signals_today,
                        "data_health": self.state.get("data_health", "ok"),
                        "model_health": self.state.get("model_health", "ok"),
                    }
                    broadcast_heartbeat(stats)

            except KeyboardInterrupt:
                logger.info("Shutdown requested")
                break
            except Exception as e:
                logger.error(f"Runner loop error: {e}")
                time.sleep(60)

        logger.info("RF PAPER SIGNAL RUNNER stopped")
        self.running = False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RF Paper Signal Runner")
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit")
    parser.add_argument("--scan-interval", type=int, default=SCAN_INTERVAL_SECONDS)
    args = parser.parse_args()

    SCAN_INTERVAL_SECONDS = args.scan_interval

    if args.once:
        runner = RFPaperSignalRunner()
        signals = runner.run_single_cycle()
        print(f"\nSignals generated this cycle: {len(signals)}")
        for sig in signals:
            print(format_rf_signal_card(sig))
            print()
        sys.exit(0)
    else:
        runner = RFPaperSignalRunner()
        runner.run()
