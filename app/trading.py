# app/trading.py
"""Core trading engine for Flux.

Generates model-driven trade signals, executes through broker/mock.

P1: Broker confirmation is authoritative. Trades are only marked closed
    after the broker confirms the close. Failed closes remain open/close-pending.
P2: SL/TP displayed to users = SL/TP sent to broker. The broker-side
    compute_trade_levels() is the single source of truth.
P3: Market data provider failure is an explicit data failure. No random
    OHLCV is generated. Data failure → reject → no signal → no trade.
P4: Model path resolved from project root. Feature validation before predict.
P5: If mt5 is None (mock mode or failed init), execution is not attempted.
"""
import pandas as pd
import numpy as np
import time
import os
from pathlib import Path
from datetime import datetime, timezone
import joblib

from config import get_today_symbols, SL_AMOUNT, TP_AMOUNT, USE_MOCK_MT5
from app.market_data import fetch_market_data
from app.mt5_handler import initialize_mt5, shutdown_mt5, open_trade, close_trade, monitor_positions, compute_trade_levels
from app.news import get_news_sentiment
from app.telegram_bot import send_message, send_message_channel
from app.state import increment_trade_count
from app.trade_logger import log_trade_event
from app.risk_manager import RiskManager
from app.id_manager import IDManager
from app.models.features import (
    build_features,
    build_panel,
    detect_regime,
    FEATURE_NAMES,
    validate_features,
)

MOCK_TRADE_HOLD_SECONDS = int(os.getenv("MOCK_TRADE_HOLD_SECONDS", 120))
PRE_SIGNAL_WAIT = 30  # seconds between cycles

# P4: Resolve model path from actual project structure.
# The production model bundle lives at models/production/fx_regime_models.joblib
_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "production" / "fx_regime_models.joblib"

# Load production models bundle
# Structure: production_models[regime] = {"model": model, "features": [...]}
if _MODEL_PATH.exists():
    bundle = joblib.load(_MODEL_PATH)
    raw_models = bundle.get("models", {})
    global_features = bundle.get("features", [])
    production_models = {}
    for k, m in raw_models.items():
        try:
            rk = int(k)
        except Exception:
            rk = k
        production_models[rk] = {"model": m, "features": global_features}
    _MODEL_ID = bundle.get("model_id", "fx_regime_models")
    _MODEL_VERSION = bundle.get("version", "unknown")
else:
    production_models = {}
    _MODEL_ID = None
    _MODEL_VERSION = None


def detect_regime(df):
    """Detect numeric volatility regime (0, 1, 2) from price series.

    Delegates to app.models.features.detect_regime for the canonical
    implementation. Kept here for backward compatibility.
    """
    from app.models.features import detect_regime as _detect
    return _detect(df)


def _validate_features(df, required_features):
    """Validate that required feature columns exist in the DataFrame.

    Uses the canonical 19-feature validation from app.models.features.
    Kept for backward compatibility with source-level tests.

    Returns (ok, missing_features, reason).
    """
    from app.models.features import validate_features as _vfmt
    # _validate_features takes (df, required_features) — delegate to
    # the canonical validate_features which checks all 19 features.
    if required_features is None or required_features == []:
        return _vfmt(df)
    # For backward compat: if caller passes specific feature list,
    # check those against the DataFrame columns.
    if df is None or df.empty:
        return False, required_features, "DataFrame is empty or None"
    missing = [f for f in required_features if f not in df.columns]
    if missing:
        return False, missing, f"Missing required features: {missing}"
    return True, [], ""





def trading_job():
    """Main trading cycle.

    P1: Broker confirmation is authoritative. Trades are only marked closed
        after the broker confirms the close. Failed closes remain open/close-pending.
    P2: SL/TP displayed to users = SL/TP sent to broker. The broker-side
        compute_trade_levels() is the single source of truth.
    P3: Market data provider failure is an explicit data failure. No random
        OHLCV is generated. Data failure → reject → no signal → no trade.
    P4: Model path resolved from project root. Features validated before predict.
    P5: If mt5 is None (mock mode or failed init), execution is not attempted.
    """
    symbols = get_today_symbols()
    print(f"[{datetime.now(timezone.utc)}] Trading cycle: {symbols}")

    mt5 = initialize_mt5()
    rm = RiskManager()
    idm = IDManager()

    # P3: Explicit data failure tracking
    data_failures = []

    for sym in symbols:
        pre = (
            "⚠️ Risk Alert:\n"
            "Market conditions indicate heightened risk.\n"
            "Ensure proper risk management.\n"
            "⏳ Preparing trade signal..."
        )
        send_message(pre)
        send_message_channel(pre)
        time.sleep(PRE_SIGNAL_WAIT)

        # P3: Fetch market data with explicit failure handling
        try:
            df = fetch_market_data(sym)
        except Exception as e:
            failure_reason = f"Market data fetch failed for {sym}: {e}"
            print(f"❌ {failure_reason}")
            data_failures.append(sym)
            log_trade_event(
                symbol=sym,
                signal="NO_SIGNAL",
                status="failed",
                volume=0,
                entry_price=None,
                model_name="N/A",
                indicator_used="None",
                indicator_reason="Market data unavailable",
                strategy_explanation="No trade without valid market data.",
                sl_price=None,
                tp1_price=None,
                tp2_price=None,
                tp3_price=None,
                sl_calculation="N/A",
                tp_calculation="N/A",
                news_sentiment=None,
                predicted_change_pct=None,
                confidence_pct=None,
                failure_reason=failure_reason,
            )
            continue

        # Validate data is non-empty and has required columns
        if df is None or df.empty or not all(c in df.columns for c in ("open", "high", "low", "close", "volume")):
            failure_reason = f"Market data for {sym} is empty or missing required columns"
            print(f"❌ {failure_reason}")
            data_failures.append(sym)
            log_trade_event(
                symbol=sym,
                signal="NO_SIGNAL",
                status="failed",
                volume=0,
                entry_price=None,
                model_name="N/A",
                indicator_used="None",
                indicator_reason="Market data invalid",
                strategy_explanation="No trade without valid market data.",
                sl_price=None,
                tp1_price=None,
                tp2_price=None,
                tp3_price=None,
                sl_calculation="N/A",
                tp_calculation="N/A",
                news_sentiment=None,
                predicted_change_pct=None,
                confidence_pct=None,
                failure_reason=failure_reason,
            )
            continue

        ns = get_news_sentiment(sym)

        # Build canonical 19 features from raw OHLCV
        try:
            feats = build_features(df)
        except ValueError as e:
            failure_reason = f"Feature build failed for {sym}: {e}"
            print(f"❌ {failure_reason}")
            log_trade_event(
                symbol=sym,
                signal="NO_SIGNAL",
                status="failed",
                volume=0,
                entry_price=None,
                model_name="N/A",
                indicator_used="Feature build",
                indicator_reason=str(e),
                strategy_explanation="No trade without valid features.",
                sl_price=None,
                tp1_price=None,
                tp2_price=None,
                tp3_price=None,
                sl_calculation="N/A",
                tp_calculation="N/A",
                news_sentiment=ns,
                predicted_change_pct=None,
                confidence_pct=None,
                failure_reason=failure_reason,
            )
            continue

        # Detect regime from raw OHLCV
        try:
            regime = detect_regime(df)
        except ValueError as e:
            failure_reason = f"Regime detection failed for {sym}: {e}"
            print(f"❌ {failure_reason}")
            log_trade_event(
                symbol=sym,
                signal="NO_SIGNAL",
                status="failed",
                volume=0,
                entry_price=None,
                model_name="N/A",
                indicator_used="Regime detection",
                indicator_reason=str(e),
                strategy_explanation="No trade without valid regime.",
                sl_price=None,
                tp1_price=None,
                tp2_price=None,
                tp3_price=None,
                sl_calculation="N/A",
                tp_calculation="N/A",
                news_sentiment=ns,
                predicted_change_pct=None,
                confidence_pct=None,
                failure_reason=failure_reason,
            )
            continue

        # Use production model if available
        if regime in production_models:
            pm = production_models[regime]
            _model_obj = pm["model"]

            # Validate the built features match what the model expects
            feat_ok, missing_feats, feat_reason = validate_features(feats)
            if not feat_ok:
                failure_reason = f"Feature validation failed for {sym}: {feat_reason}"
                print(f"❌ {failure_reason}")
                log_trade_event(
                    symbol=sym,
                    signal="NO_SIGNAL",
                    status="failed",
                    volume=0,
                    entry_price=None,
                    model_name=f"fx_regime_models (regime={regime})",
                    indicator_used="Feature validation",
                    indicator_reason=feat_reason,
                    strategy_explanation="No trade without valid features.",
                    sl_price=None,
                    tp1_price=None,
                    tp2_price=None,
                    tp3_price=None,
                    sl_calculation="N/A",
                    tp_calculation="N/A",
                    news_sentiment=ns,
                    predicted_change_pct=None,
                    confidence_pct=None,
                    failure_reason=failure_reason,
                )
                continue

            # Predict using the built features (XGBRegressor → predicted return)
            try:
                pc = float(_model_obj.predict(feats[FEATURE_NAMES].iloc[[-1]])[0])
            except Exception as e:
                failure_reason = f"Model prediction failed for {sym}: {e}"
                print(f"❌ {failure_reason}")
                log_trade_event(
                    symbol=sym,
                    signal="NO_SIGNAL",
                    status="failed",
                    volume=0,
                    entry_price=None,
                    model_name=f"fx_regime_models (regime={regime})",
                    indicator_used="Model prediction",
                    indicator_reason=str(e),
                    strategy_explanation="No trade when model prediction fails.",
                    sl_price=None,
                    tp1_price=None,
                    tp2_price=None,
                    tp3_price=None,
                    sl_calculation="N/A",
                    tp_calculation="N/A",
                    news_sentiment=ns,
                    predicted_change_pct=None,
                    confidence_pct=None,
                    failure_reason=failure_reason,
                )
                continue

            sig = "BUY" if pc > 0 else "SELL"
            conf = abs(pc)
            model_name = (
                f"fx_regime_models (regime={regime}, "
                f"model_id={_MODEL_ID}, version={_MODEL_VERSION})"
            )
            indicator_used = "Rolling volatility regime + trained regime-specific model"
            indicator_reason = (
                "Regime chosen from rolling volatility percentile (200-bar std ranked over 500 bars), "
                "then the matching model predicts direction for current market condition."
            )
            strategy_explanation = (
                "If model output > 0, bias is BUY; otherwise SELL. Confidence is the absolute model output."
            )
        else:
            # Fallback: no production model, use deterministic fallback
            sig = "HOLD"
            conf = 0.0
            pc = 0.0
            model_name = "Fallback (no production model)"
            indicator_used = "None"
            indicator_reason = "No production model available; returning HOLD."
            strategy_explanation = "System does not trade without a validated production model."

        sid = idm.next()

        # Get broker symbol properties for SL/TP calculation
        broker_sym = sym.upper()
        broker_info = None
        if mt5 is not None:
            try:
                import MetaTrader5 as mt5mod
                _, broker_info = mt5_handler_get_symbol_info(mt5mod, sym)
                if broker_info:
                    broker_sym = _
            except Exception:
                pass

        # P2: Compute SL/TP using the broker-side compute_trade_levels BEFORE placing order.
        # This ensures the Telegram message shows exactly what will be sent to the broker.
        sl_price = None
        tp1_price = None
        tp2_price = None
        tp3_price = None
        sl_calculation = "N/A"
        tp_calculation = "N/A"
        broker_sl = None
        broker_tp = None

        entry = None
        if USE_MOCK_MT5:
            entry = df["close"].iloc[-1]
        elif mt5 is not None:
            try:
                import MetaTrader5 as mt5mod
                mt5mod.symbol_select(sym, True)
                tick = mt5mod.symbol_info_tick(sym)
                if tick and (
                    (sig == "BUY" and tick.ask is not None)
                    or (sig == "SELL" and tick.bid is not None)
                ):
                    entry = tick.ask if sig == "BUY" else tick.bid
            except Exception:
                entry = None

        if entry is None:
            if USE_MOCK_MT5:
                failure_reason = "No mock reference price available; execution skipped."
            else:
                failure_reason = "MT5 unavailable in LIVE; cannot execute without broker quote."
            log_trade_event(
                symbol=sym,
                signal=sig,
                status="failed",
                volume=0,
                entry_price=None,
                model_name=model_name,
                indicator_used=indicator_used,
                indicator_reason=indicator_reason,
                strategy_explanation=strategy_explanation,
                sl_price=None,
                tp1_price=None,
                tp2_price=None,
                tp3_price=None,
                sl_calculation="N/A",
                tp_calculation="N/A",
                news_sentiment=ns,
                predicted_change_pct=pc * 100,
                confidence_pct=conf * 100,
                failure_reason=failure_reason,
            )
            continue

        # P2: Now compute SL/TP with the known entry price (single source of truth).
        if broker_info is not None:
            levels = compute_trade_levels(entry, sig, broker_info, broker_sym)
            sl_price = levels["sl"]
            tp1_price = levels["tp"]
            broker_sl = sl_price
            broker_tp = tp1_price
            pip = 0.01 if sym.endswith("JPY") else 0.0001
            sl_calculation = (
                f"SL = entry {'-' if sig == 'BUY' else '+'} "
                f"(SL_AMOUNT={SL_AMOUNT} * pip={pip}) [BROKER-CONFIRMED]"
            )
            tp_calculation = (
                f"TP1 = entry {'+' if sig == 'BUY' else '-'} "
                f"(TP_AMOUNT={TP_AMOUNT} * pip={pip}) [BROKER-CONFIRMED]"
            )
            tp2_price = None
            tp3_price = None
        elif USE_MOCK_MT5:
            # Fallback to local calculation when no broker info available (mock mode)
            pip = 0.01 if sym.endswith("JPY") else 0.0001
            sl_price = entry - SL_AMOUNT * pip if sig == "BUY" else entry + SL_AMOUNT * pip
            tp1_price = entry + TP_AMOUNT * pip if sig == "BUY" else entry - TP_AMOUNT * pip
            tp2_price = None
            tp3_price = None
            sl_calculation = (
                f"SL = entry {'-' if sig == 'BUY' else '+'} (SL_AMOUNT={SL_AMOUNT} * pip={pip}) [MOCK]"
            )
            tp_calculation = (
                f"TP1 = entry {'+' if sig == 'BUY' else '-'} (TP_AMOUNT={TP_AMOUNT} * pip={pip}) [MOCK]"
            )
            broker_sl = sl_price
            broker_tp = tp1_price

        # Volume from risk manager
        volume = rm.get_lot()
        digits = broker_info.digits if broker_info is not None else 5
        # Request the order through the broker (real or mock).
        # open_trade returns: (result, broker_sym, sent_sl, sent_tp)
        # sent_sl/sent_tp are the broker-confirmed SL/TP values.
        result, broker_sym, sent_sl, sent_tp = open_trade(mt5, sym, sig, volume)

        # P0.1: Broker confirmation is authoritative.
        # Trades are only marked closed after broker confirms the close.
        # Failed opens remain open/pending.
        if result is None:
            failure_reason = f"open_trade returned None for {sym} {sig} — broker rejected order."
            log_sl = sent_sl if sent_sl is not None else sl_price
            log_tp = sent_tp if sent_tp is not None else tp1_price
            log_trade_event(
                symbol=sym, signal=sig, status="failed",
                volume=0, entry_price=entry, model_name=model_name,
                indicator_used=indicator_used, indicator_reason=indicator_reason,
                strategy_explanation=strategy_explanation,
                sl_price=log_sl, tp1_price=log_tp, tp2_price=None, tp3_price=None,
                sl_calculation=sl_calculation, tp_calculation=tp_calculation,
                news_sentiment=ns, predicted_change_pct=pc * 100, confidence_pct=conf * 100,
                failure_reason=failure_reason,
            )
            continue

        retcode = getattr(result, "retcode", result.get("retcode", -1)) if not isinstance(result, dict) else result.get("retcode", -1)
        if retcode == 0:
            log_sl = sent_sl if sent_sl is not None else sl_price
            log_tp = sent_tp if sent_tp is not None else tp1_price
            is_mock = isinstance(result, dict) and result.get("mock", False)
            msg = (
                f"📊 {sig} {broker_sym} "
                f"vol={volume:.5f} "
                f"entry≈{entry:.{digits}f} "
                f"SL={log_sl:.{digits}f} "
                f"TP={log_tp:.{digits}f} "
                + ("[MOCK]" if is_mock else "")
            )
            send_message(msg)
            send_message_channel(msg)
            print(msg)

            log_trade_event(
                symbol=sym, signal=sig, status="open",
                volume=volume, entry_price=entry, model_name=model_name,
                indicator_used=indicator_used, indicator_reason=indicator_reason,
                strategy_explanation=strategy_explanation,
                sl_price=log_sl, tp1_price=log_tp, tp2_price=None, tp3_price=None,
                sl_calculation=sl_calculation, tp_calculation=tp_calculation,
                news_sentiment=ns, predicted_change_pct=pc * 100, confidence_pct=conf * 100,
                broker_sym=broker_sym,
            )

            increment_trade_count(symbol=sym)
        else:
            failure_reason = (
                f"open_trade returned retcode={retcode} "
                f"for {sym} {sig}: {result.get('comment', 'unknown') if isinstance(result, dict) else getattr(result, 'comment', 'unknown')}"
            )
            log_sl = sent_sl if sent_sl is not None else sl_price
            log_tp = sent_tp if sent_tp is not None else tp1_price
            log_trade_event(
                symbol=sym, signal=sig, status="failed",
                volume=0, entry_price=entry, model_name=model_name,
                indicator_used=indicator_used, indicator_reason=indicator_reason,
                strategy_explanation=strategy_explanation,
                sl_price=log_sl, tp1_price=log_tp, tp2_price=None, tp3_price=None,
                sl_calculation=sl_calculation, tp_calculation=tp_calculation,
                news_sentiment=ns, predicted_change_pct=pc * 100, confidence_pct=conf * 100,
                failure_reason=failure_reason,
            )
            continue


    # P6: Position monitoring — reconcile broker positions with local state
    if mt5 is not None:
        monitor_positions(mt5)

    shutdown_mt5(mt5)


def mt5_handler_get_symbol_info(mt5mod, symbol):
    """Helper to get symbol info from MT5. Returns (broker_sym, info) or (None, None)."""
    for candidate in (
        symbol.replace("USDT", "USD").upper(),
        symbol.replace("/", "").upper(),
        symbol.upper(),
    ):
        if mt5mod.symbol_select(candidate, True):
            info = mt5mod.symbol_info(candidate)
            if info:
                return candidate, info
    return None, None
