#!/usr/bin/env python3
# File: app/models/signal_engine.py
"""
Flux Continuous Paper/Manual Signal Engine — RF Champion

Wraps the recovered RF Barrier champion (FLUX-RF-BARRIER-v1.0) and runs
the complete signal pipeline:

    DATA → VALIDATION → RF PREDICTION → SMA50 FILTER → ATR → LEVELS
    → SIGNAL CARD → DEDUPLICATION → TELEGRAM BROADCAST

PAPER/MANUAL ONLY. No broker execution. No MT5. No Deriv orders.

The engine is designed for continuous operation: it wakes every scan_interval
to check whether the daily market state has changed and whether new signals
are warranted.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
import json
import logging
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger("flux.signal_engine")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Scan interval (seconds). Default 5 minutes. The model timeframe remains 1D.
SCAN_INTERVAL_SECONDS = int(os.getenv("SCAN_INTERVAL_SECONDS", "300"))

# Daily summary hour (UTC)
DAILY_SUMMARY_HOUR = int(os.getenv("DAILY_SUMMARY_HOUR", "23"))

# Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID", "")

TELEGRAM_ENABLED = bool(TELEGRAM_BOT_TOKEN) and (bool(TELEGRAM_CHAT_ID) or bool(TELEGRAM_CHANNEL_ID))

# Supported symbols (EXACT match to frozen model artifact)
SUPPORTED_SYMBOLS = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]

# RF champion config (matches frozen_model_config.json exactly)
PROB_THRESHOLD = 0.55
TP_MULT = 0.5
SL_MULT = 1.0
ATR_PERIOD = 14
SMA_PERIOD = 50
MODEL_ID = "FLUX-RF-BARRIER-v1.0"
MODEL_VERSION = "v1.0"
TIMEFRAME = "1D"

# Data freshness: reject data older than this many seconds
DATA_STALE_SECONDS = int(os.getenv("DATA_STALE_SECONDS", "86400"))  # 24h default

# Deduplication window: suppress duplicate signals within this many seconds
DEDUP_WINDOW_SECONDS = int(os.getenv("DEDUP_WINDOW_SECONDS", "3600"))  # 1h default

# ---------------------------------------------------------------------------
# Lazy imports
# ---------------------------------------------------------------------------

def _import_rf_barrier():
    from app.models.rf_barrier import (
        predict_symbol,
        predict_all,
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
        predict_symbol, predict_all, compute_trade_levels,
        build_features_and_context, RFBarrierPrediction, RBasedTradeLevels,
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
    """Raised when market data cannot be obtained for a symbol."""


def fetch_daily_ohlcv(symbol: str) -> Optional[Any]:
    """
    Fetch daily OHLC data for a symbol.

    Uses yfinance for FX pairs (EURUSD=X, etc.) and for XAUUSD (GC=F).
    Returns a pandas DataFrame with columns: open, high, low, close
    indexed by datetime. Must have >= 55 rows for the RF model.

    Returns None if data is unavailable.
    """
    yf = _import_yfinance()

    # Map symbols to yfinance tickers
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

        # Basic validation
        if len(df) < 55:
            logger.warning(f"Insufficient data for {symbol}: {len(df)} bars (need >= 55)")
            return None

        # Check for NaN
        if df[["open", "high", "low", "close"]].isna().any().any():
            logger.warning(f"NaN values in data for {symbol}")
            return None

        # Check monotonic timestamps
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()

        # Check for duplicate timestamps
        if df.index.duplicated().any():
            df = df[~df.index.duplicated(keep="last")]

        # Check prices are positive
        if (df["close"] <= 0).any():
            logger.warning(f"Non-positive close prices for {symbol}")
            return None

        # Check OHLC validity: high >= max(open, close), low <= min(open, close)
        invalid_ohlcv = (df["high"] < df[["open", "close"]].max(axis=1)) | \
                        (df["low"] > df[["open", "close"]].min(axis=1))
        if invalid_ohlcv.any():
            logger.warning(f"Invalid OHLC for {symbol}: {invalid_ohlcv.sum()} bars")
            df = df[~invalid_ohlcv]

        if len(df) < 55:
            logger.warning(f"Insufficient valid data for {symbol} after filtering: {len(df)} bars")
            return None

        # Check staleness: last bar must not be too old
        last_bar = df.index[-1]
        age_seconds = (datetime.now(timezone.utc) - last_bar.tz_localize("UTC")).total_seconds()
        if age_seconds > DATA_STALE_SECONDS:
            logger.warning(f"Stale data for {symbol}: last bar {age_seconds:.0f}s old")
            return None

        logger.info(f"Data OK for {symbol}: {len(df)} bars, last={df['close'].iloc[-1]:.5f}, age={age_seconds:.0f}s")
        return df

    except Exception as e:
        logger.error(f"Data fetch failed for {symbol}: {e}")
        return None


# ---------------------------------------------------------------------------
# Signal quality gate
# ---------------------------------------------------------------------------

@dataclass
class SignalQualityGateResult:
    """Result of the signal quality gate check."""

    passed: bool
    reasons: List[str] = field(default_factory=list)
    probe: Optional[RFBarrierPrediction] = None
    trade_levels: Optional[RBasedTradeLevels] = None

    def add_failure(self, reason: str):
        self.reasons.append(f"FAIL: {reason}")
        self.passed = False

    def add_pass(self, reason: str):
        self.reasons.append(f"PASS: {reason}")


def run_quality_gate(
    symbol: str,
    probe: RFBarrierPrediction,
    trade_levels: RBasedTradeLevels,
    df: Any,
) -> SignalQualityGateResult:
    """
    Run the signal quality gate.

    Checks:
    - Data: sufficient bars, no NaN, valid OHLC, monotonic timestamps, fresh
    - Model: correct symbol model, finite probability, valid range, version available
    - Trade: valid entry/SL/TP, positive ATR, correct ordering
    """
    result = SignalQualityGateResult(passed=True)

    # --- Data checks ---
    if df is None or len(df) < 55:
        result.add_failure("insufficient_data")
        return result

    close = df["close"]
    high = df["high"]
    low = df["low"]

    if close.isna().any() or high.isna().any() or low.isna().any():
        result.add_failure("NaN_in_OHLC")
        return result

    if not df.index.is_monotonic_increasing:
        result.add_failure("non_monotonic_timestamps")
        return result

    if df.index.duplicated().any():
        result.add_failure("duplicate_timestamps")
        return result

    if (close <= 0).any():
        result.add_failure("non_positive_prices")
        return result

    if (high < df[["open", "close"]].max(axis=1)).any() or (low > df[["open", "close"]].min(axis=1)).any():
        result.add_failure("invalid_OHLC")
        return result

    # Check staleness
    last_bar = df.index[-1]
    if last_bar.tzinfo is not None:
        age_seconds = (datetime.now(timezone.utc) - last_bar).total_seconds()
    else:
        age_seconds = (datetime.now(timezone.utc) - last_bar.tz_localize("UTC")).total_seconds()
    if age_seconds > DATA_STALE_SECONDS:
        result.add_failure(f"stale_data_age_{age_seconds:.0f}s")
        return result

    result.add_pass("data_valid")

    # --- Model checks ---
    if probe is None:
        result.add_failure("no_prediction")
        return result

    if not probe.model_id:
        result.add_failure("missing_model_id")
        return result

    if not probe.model_version:
        result.add_failure("missing_model_version")
        return result

    if not np.isfinite(probe.probability_barrier):
        result.add_failure("non_finite_probability")
        return result

    if probe.probability_barrier < 0 or probe.probability_barrier > 1:
        result.add_failure("probability_out_of_range")
        return result

    result.add_pass(f"model_{probe.model_id}_v{probe.model_version}")

    # --- Trade checks ---
    if trade_levels is None:
        result.add_failure("no_trade_levels")
        return result

    if trade_levels.entry <= 0:
        result.add_failure("invalid_entry")
        return result

    if trade_levels.sl <= 0:
        result.add_failure("invalid_sl")
        return result

    if trade_levels.tp <= 0:
        result.add_failure("invalid_tp")
        return result

    if trade_levels.sl >= trade_levels.entry:
        result.add_failure("sl_not_below_entry")
        return result

    if trade_levels.tp <= trade_levels.entry:
        result.add_failure("tp_not_above_entry")
        return result

    if trade_levels.r_value <= 0:
        result.add_failure("invalid_atr")
        return result

    result.add_pass("trade_levels_valid")

    return result


# ---------------------------------------------------------------------------
# Signal identity and deduplication
# ---------------------------------------------------------------------------

@dataclass
class SignalIdentity:
    """Deterministic identity for a signal to prevent duplicate spam."""

    signal_id: str  # unique per signal instance
    symbol: str
    bar_timestamp: str  # the bar timestamp used for evaluation
    direction: str
    model_version: str
    entry: float
    sl: float
    tp: float
    probability: float

    @property
    def dedup_key(self) -> str:
        """Key used for duplicate suppression: same symbol + bar + direction + model."""
        return f"{self.symbol}:{self.bar_timestamp}:{self.direction}:{self.model_version}"

    def __repr__(self):
        return f"SignalIdentity({self.symbol} {self.direction} P={self.probability:.2%})"


class SignalDedupStore:
    """In-memory store for signal deduplication state."""

    def __init__(self):
        self._seen: Dict[str, SignalIdentity] = {}  # dedup_key -> latest SignalIdentity
        self._by_symbol: Dict[str, List[SignalIdentity]] = {}  # symbol -> recent signals

    def check_and_record(self, identity: SignalIdentity, window_seconds: float = DEDUP_WINDOW_SECONDS) -> bool:
        """
        Check if this signal is a duplicate. If not, record it.

        Returns True if this is a NEW signal (not suppressed).
        Returns False if it's a duplicate within the window.
        """
        now = time.time()
        key = identity.dedup_key

        if key in self._seen:
            prev = self._seen[key]
            age = now - prev.bar_timestamp_epoch if hasattr(prev, 'bar_timestamp_epoch') else 0
            # If the exact same bar+timestamp+model+direction, suppress
            if age < window_seconds:
                logger.info(f"Dedup: suppressing duplicate {identity.symbol} {identity.direction} (same bar)")
                return False

        # Record this signal
        self._seen[key] = identity
        if identity.symbol not in self._by_symbol:
            self._by_symbol[identity.symbol] = []
        self._by_symbol[identity.symbol].append(identity)

        # Prune old entries
        self._prune(now - window_seconds)

        return True

    def _prune(self, cutoff_epoch: float):
        """Remove entries older than cutoff."""
        keys_to_remove = [k for k, v in self._seen.items()
                          if hasattr(v, 'bar_timestamp_epoch') and v.bar_timestamp_epoch < cutoff_epoch]
        for k in keys_to_remove:
            del self._seen[k]

    def get_signals_today(self, symbol: Optional[str] = None) -> int:
        """Count signals generated today (approximate)."""
        today = datetime.now(timezone.utc).date().isoformat()
        count = 0
        for ident in self._seen.values():
            if hasattr(ident, 'bar_timestamp_epoch'):
                bar_date = datetime.fromtimestamp(ident.bar_timestamp_epoch, tz=timezone.utc).date().isoformat()
                if bar_date == today:
                    if symbol is None or ident.symbol == symbol:
                        count += 1
        return count


# ---------------------------------------------------------------------------
# Signal representation
# ---------------------------------------------------------------------------

@dataclass
class PaperSignal:
    """A complete paper/manual trading signal."""

    signal_id: str
    symbol: str
    direction: str = "LONG"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    entry: float = 0.0
    sl: float = 0.0
    tp: float = 0.0
    r_value: float = 0.0
    risk_distance: float = 0.0
    reward_distance: float = 0.0
    reward_risk_ratio: float = 0.0
    probability_barrier: float = 0.0
    probability_fail: float = 0.0
    sma50: float = 0.0
    atr: float = 0.0
    trend_pass: bool = False
    threshold: float = PROB_THRESHOLD
    model_id: str = MODEL_ID
    model_version: str = MODEL_VERSION
    timeframe: str = TIMEFRAME
    data_source: str = "yfinance"
    status: str = "GENERATED"
    eligible: bool = False
    eligible_reason: str = ""
    bar_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    thesis: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "symbol": self.symbol,
            "direction": self.direction,
            "timestamp": self.timestamp.isoformat(),
            "entry": self.entry,
            "sl": self.sl,
            "tp": self.tp,
            "r_value": self.r_value,
            "risk_distance": self.risk_distance,
            "reward_distance": self.reward_distance,
            "reward_risk_ratio": self.reward_risk_ratio,
            "probability_barrier": self.probability_barrier,
            "probability_fail": self.probability_fail,
            "sma50": self.sma50,
            "atr": self.atr,
            "trend_pass": self.trend_pass,
            "threshold": self.threshold,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "timeframe": self.timeframe,
            "data_source": self.data_source,
            "status": self.status,
            "eligible": self.eligible,
            "eligible_reason": self.eligible_reason,
            "bar_timestamp": self.bar_timestamp.isoformat(),
            "thesis": self.thesis,
            "paper_warning": "PAPER/MANUAL ONLY — NO BROKER ORDER PLACED",
        }

    def to_signal_card(self) -> str:
        """Format as a Telegram-friendly signal card."""
        return format_paper_signal_card(self)


# ---------------------------------------------------------------------------
# Signal card formatting
# ---------------------------------------------------------------------------

def format_paper_signal_card(signal: PaperSignal) -> str:
    """
    Format a paper signal as a clean Telegram card.

    Optimized for copy-paste readability. Uses backtick formatting for
    numeric values to make them easily selectable.
    """
    sym = signal.symbol
    dir_emoji = "🟢" if signal.direction == "LONG" else "🔴"

    # Format prices appropriately
    if sym == "XAUUSD":
        # Gold: 2 decimal places
        entry_fmt = f"{signal.entry:.2f}"
        sl_fmt = f"{signal.sl:.2f}"
        tp_fmt = f"{signal.tp:.2f}"
        sma_fmt = f"{signal.sma50:.2f}"
        atr_fmt = f"{signal.atr:.2f}"
        risk_fmt = f"${signal.risk_distance:.2f}"
        reward_fmt = f"${signal.reward_distance:.2f}"
    else:
        # FX: 5 decimal places
        entry_fmt = f"{signal.entry:.5f}"
        sl_fmt = f"{signal.sl:.5f}"
        tp_fmt = f"{signal.tp:.5f}"
        sma_fmt = f"{signal.sma50:.5f}"
        atr_fmt = f"{signal.atr:.5f}"
        risk_fmt = f"{signal.risk_distance:.5f}"
        reward_fmt = f"{signal.reward_distance:.5f}"

    ts = signal.timestamp.strftime("%d %b %Y · %H:%M UTC")

    lines = [
        "━━━━━━━━━━━━━━━━━━━━",
        "⚡ FLUX — PAPER SIGNAL",
        "━━━━━━━━━━━━━━━━━━━━",
        "",
        f"{dir_emoji} {sym} {signal.direction}",
        "",
        f"Entry:  `{entry_fmt}`",
        f"SL:     `{sl_fmt}`",
        f"TP:     `{tp_fmt}`",
        "",
        f"RF Probability: {signal.probability_barrier:.1%}",
        f"Threshold:      >{signal.threshold:.1%}",
        "",
        f"SMA50:    {sma_fmt}",
        f"ATR(14):  {atr_fmt}",
        "",
        f"Risk:  {risk_fmt}",
        f"Reward: {reward_fmt}",
        f"R:R:   {signal.reward_risk_ratio:.2f}:1",
        "",
        f"Timeframe: {signal.timeframe}",
        f"Model:     {signal.model_id} ({signal.model_version})",
        f"Source:    {signal.data_source}",
        f"Bar:       {signal.bar_timestamp.strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "⚠️ PAPER / MANUAL ONLY",
        "   No broker order was placed.",
        "   Verify before manual execution.",
        "",
        f"Signal ID: {signal.signal_id}",
        f"Generated: {ts}",
        "━━━━━━━━━━━━━━━━━━━━",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core signal generation
# ---------------------------------------------------------------------------

def generate_signal_for_symbol(symbol: str, df: Any) -> Optional[PaperSignal]:
    """
    Generate a paper signal for a single symbol.

    Pipeline:
    1. Build features and context (ret1, ret5, SMA50, ATR)
    2. Run RF prediction
    3. Check probability > threshold AND trend filter
    4. Compute trade levels (TP/SL from ATR)
    5. Run quality gate
    6. Return PaperSignal or None
    """
    rf = _import_rf_barrier()
    predict_symbol_fn = rf[0]
    compute_trade_levels_fn = rf[2]
    RFBarrierPrediction = rf[4]
    RBasedTradeLevels = rf[5]

    # Step 1: Guard against None/empty DataFrame BEFORE calling rf_barrier
    if df is None:
        logger.info(f"{symbol}: no data (DataFrame is None)")
        return None
    if not hasattr(df, "columns") or len(df) == 0:
        logger.info(f"{symbol}: no data (empty DataFrame)")
        return None

    # Step 1: Build features and context
    build_features_fn = rf[3]  # build_features_and_context from rf_barrier
    ctx = build_features_fn(df)
    if not ctx.get("valid", False):
        logger.info(f"{symbol}: features rejected — {ctx.get('reason', 'unknown')}")
        return None

    # Step 2: Run RF prediction
    try:
        probe = predict_symbol_fn(symbol, df)
    except Exception as e:
        logger.error(f"{symbol}: prediction failed — {e}")
        return None

    if probe is None:
        logger.info(f"{symbol}: no prediction returned")
        return None

    if not probe.eligible:
        logger.info(f"{symbol}: not eligible — {probe.eligible_reason}")
        return None

    # Step 3: Compute trade levels
    try:
        levels = compute_trade_levels_fn(probe.current_price, probe.atr)
    except Exception as e:
        logger.error(f"{symbol}: trade level computation failed — {e}")
        return None

    # Step 4: Run quality gate
    gate_result = run_quality_gate(symbol, probe, levels, df)
    if not gate_result.passed:
        logger.info(f"{symbol}: quality gate failed — {'; '.join(gate_result.reasons)}")
        return None

    # Step 5: Build PaperSignal
    risk_dist = abs(levels.sl - levels.entry)
    reward_dist = abs(levels.tp - levels.entry)
    rr_ratio = reward_dist / risk_dist if risk_dist > 0 else 0.0

    sig = PaperSignal(
        signal_id=str(uuid.uuid4())[:8].upper(),
        symbol=symbol,
        direction="LONG",
        entry=levels.entry,
        sl=levels.sl,
        tp=levels.tp,
        r_value=levels.r_value,
        risk_distance=risk_dist,
        reward_distance=reward_dist,
        reward_risk_ratio=rr_ratio,
        probability_barrier=probe.probability_barrier,
        probability_fail=probe.probability_fail,
        sma50=probe.sma50,
        atr=probe.atr,
        trend_pass=probe.trend_pass,
        threshold=probe.threshold,
        model_id=probe.model_id,
        model_version=probe.model_version,
        timeframe=TIMEFRAME,
        data_source="yfinance",
        status="GENERATED",
        eligible=True,
        eligible_reason="; ".join(gate_result.reasons),
        bar_timestamp=df.index[-1],
        thesis=f"{symbol} daily close above SMA{SMA_PERIOD} with RF P(+0.5R)={probe.probability_barrier:.1%} > {PROB_THRESHOLD:.0%}",
    )

    # Set bar_timestamp_epoch for dedup
    if sig.bar_timestamp.tzinfo is not None:
        sig.bar_timestamp_epoch = sig.bar_timestamp.timestamp()
    else:
        sig.bar_timestamp_epoch = time.mktime(sig.bar_timestamp.timetuple())

    logger.info(f"{symbol}: SIGNAL GENERATED — P={sig.probability_barrier:.1%}, entry={sig.entry:.5f}, SL={sig.sl:.5f}, TP={sig.tp:.5f}")
    return sig


def scan_all_symbols() -> List[PaperSignal]:
    """
    Scan all supported symbols and return any generated signals.

    One broken symbol does NOT prevent the others from being evaluated.
    """
    signals = []
    for symbol in SUPPORTED_SYMBOLS:
        try:
            df = fetch_daily_ohlcv(symbol)
            if df is None or df.empty:
                logger.info(f"{symbol}: no data — skipped")
                continue

            sig = generate_signal_for_symbol(symbol, df)
            if sig is not None:
                signals.append(sig)

        except Exception as e:
            logger.error(f"{symbol}: scan failed — {e}")
            # Continue to next symbol

    return signals


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def build_signal_identity(signal: PaperSignal) -> SignalIdentity:
    """Build a deterministic signal identity for deduplication."""
    return SignalIdentity(
        signal_id=signal.signal_id,
        symbol=signal.symbol,
        bar_timestamp=signal.bar_timestamp.isoformat(),
        direction=signal.direction,
        model_version=signal.model_version,
        entry=signal.entry,
        sl=signal.sl,
        tp=signal.tp,
        probability=signal.probability_barrier,
    )


# ---------------------------------------------------------------------------
# Telegram broadcast
# ---------------------------------------------------------------------------

def broadcast_signal(signal: PaperSignal) -> bool:
    """
    Send a paper signal card to Telegram channel.

    Returns True if sent successfully, False otherwise.
    """
    if not TELEGRAM_ENABLED:
        logger.info(f"{signal.symbol}: Telegram disabled — signal logged locally")
        return False

    try:
        _, send_message_channel, _ = _import_telegram()
        card = signal.to_signal_card()
        send_message_channel(card)
        logger.info(f"{signal.symbol}: signal broadcast to Telegram channel")
        return True
    except Exception as e:
        logger.error(f"{signal.symbol}: Telegram broadcast failed — {e}")
        return False


def broadcast_startup_message() -> bool:
    """Send the engine startup message to Telegram."""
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
        logger.info("Startup message sent to Telegram")
        return True
    except Exception as e:
        logger.error(f"Startup message failed — {e}")
        return False


def broadcast_heartbeat(stats: Dict[str, Any]) -> bool:
    """Send a periodic health heartbeat to Telegram."""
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
    """Send the daily paper signal summary to Telegram."""
    if not TELEGRAM_ENABLED:
        return False

    try:
        _, send_message_channel, _ = _import_telegram()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        # Per-symbol counts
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
        logger.info("Daily summary sent to Telegram")
        return True
    except Exception as e:
        logger.error(f"Daily summary failed — {e}")
        return False


# ---------------------------------------------------------------------------
# State persistence (lightweight JSON)
# ---------------------------------------------------------------------------

STATE_FILE = PROJECT_ROOT / "models" / "paper_signal_state.json"


def load_state() -> Dict[str, Any]:
    """Load persisted state from disk."""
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
    """Persist state to disk."""
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2, default=str)
    except Exception as e:
        logger.warning(f"State save failed: {e}")


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class PaperSignalEngine:
    """
    Continuous paper signal engine.

    Usage:
        engine = PaperSignalEngine()
        engine.run()  # blocks, scanning continuously
    """

    def __init__(self):
        self.dedup = SignalDedupStore()
        self.state = load_state()
        self.running = False
        self.scan_count = 0
        self.signals_today = self.state.get("signals_generated_today", 0)

        # Ensure state dir exists
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

        if self.state.get("start_time") is None:
            self.state["start_time"] = datetime.now(timezone.utc).isoformat()
            save_state(self.state)

    def run_single_scan(self) -> List[PaperSignal]:
        """Run one scan cycle. Returns list of signals generated."""
        self.scan_count += 1
        self.state["last_scan"] = datetime.now(timezone.utc).isoformat()
        self.state["data_health"] = "ok"
        self.state["model_health"] = "ok"

        logger.info(f"Scan #{self.scan_count} starting...")

        # Validate model is available
        rf = _import_rf_barrier()
        if not rf[9]():  # is_champion
            self.state["model_health"] = "NOT_AVAILABLE"
            logger.error("RF champion not available — signaling blocked")
            return []

        # Check Telegram health
        if TELEGRAM_ENABLED:
            try:
                _, _, telegram_health_check = _import_telegram()
                self.state["telegram_healthy"] = telegram_health_check()
            except Exception:
                self.state["telegram_healthy"] = False

        # Scan all symbols
        symbols_evaluated = 0
        signals = []
        for symbol in SUPPORTED_SYMBOLS:
            try:
                df = fetch_daily_ohlcv(symbol)
                if df is None:
                    self.state["data_health"] = "degraded"
                    continue

                symbols_evaluated += 1
                sig = generate_signal_for_symbol(symbol, df)
                if sig is not None:
                    # Deduplication check
                    identity = build_signal_identity(sig)
                    if self.dedup.check_and_record(identity):
                        signals.append(sig)
                        self.signals_today += 1
                        self.state["symbol_counts"][symbol] = self.state.get("symbol_counts", {}).get(symbol, 0) + 1
                        logger.info(f"{symbol}: new signal — dedup passed")
                    else:
                        logger.info(f"{symbol}: duplicate suppressed")
            except Exception as e:
                logger.error(f"{symbol}: scan error — {e}")
                self.state["data_health"] = "degraded"

        self.state["symbols_evaluated"] = symbols_evaluated
        self.state["signals_generated_today"] = self.signals_today
        save_state(self.state)

        logger.info(f"Scan #{self.scan_count} complete: {len(signals)} signals, {symbols_evaluated} symbols")
        return signals

    def run(self):
        """Run the continuous engine loop."""
        self.running = True
        logger.info(f"FLUX PAPER SIGNAL ENGINE starting — scan every {SCAN_INTERVAL_SECONDS}s")
        logger.info(f"Champion: {MODEL_ID} ({MODEL_VERSION}), Timeframe: {TIMEFRAME}")
        logger.info(f"Symbols: {', '.join(SUPPORTED_SYMBOLS)}")
        logger.info(f"PAPER/MANUAL ONLY — no broker execution")

        # Send startup message
        broadcast_startup_message()

        # Run initial scan
        signals = self.run_single_scan()
        for sig in signals:
            broadcast_signal(sig)

        # Main loop
        while self.running:
            try:
                time.sleep(SCAN_INTERVAL_SECONDS)
                if not self.running:
                    break

                signals = self.run_single_scan()
                for sig in signals:
                    broadcast_signal(sig)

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
                logger.error(f"Engine loop error: {e}")
                time.sleep(60)  # Back off on error

        logger.info("FLUX PAPER SIGNAL ENGINE stopped")
        self.running = False


# ---------------------------------------------------------------------------
# CLI entry point for testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Flux Paper Signal Engine")
    parser.add_argument("--once", action="store_true", help="Run one scan and exit")
    parser.add_argument("--scan-interval", type=int, default=SCAN_INTERVAL_SECONDS,
                        help=f"Scan interval in seconds (default {SCAN_INTERVAL_SECONDS})")
    args = parser.parse_args()

    SCAN_INTERVAL_SECONDS = args.scan_interval

    if args.once:
        # Single scan for testing
        engine = PaperSignalEngine()
        signals = engine.run_single_scan()
        print(f"\nSignals generated: {len(signals)}")
        for sig in signals:
            print(sig.to_signal_card())
            print()
        sys.exit(0 if signals else 1)
    else:
        engine = PaperSignalEngine()
        engine.run()
