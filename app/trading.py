# app/trading.py
"""Core trading engine for Flux.

Generates model-driven trade signals, executes through broker/mock.
"""
import pandas as pd
import numpy as np
import random
import time
import os
from pathlib import Path
from datetime import datetime, timezone
import joblib

from config import get_today_symbols, SL_AMOUNT, TP_AMOUNT, USE_MOCK_MT5
from app.market_data import fetch_market_data
from app.mt5_handler import initialize_mt5, shutdown_mt5, open_trade, close_trade
from app.news import get_news_sentiment
from app.telegram_bot import send_message, send_message_channel
from app.state import increment_trade_count
from app.trade_logger import log_trade_event
from app.risk_manager import RiskManager
from app.id_manager import IDManager

MOCK_TRADE_HOLD_SECONDS = int(os.getenv("MOCK_TRADE_HOLD_SECONDS", 120))
PRE_SIGNAL_WAIT = 30  # seconds between cycles
MODEL_PATH = str(
    Path(__file__).resolve().parent.parent / "models" / "production" / "fx_regime_models.joblib"
)

# Load production models bundle
# Structure: production_models[regime] = {"model": model, "features": [...]}
if os.path.exists(MODEL_PATH):
    bundle = joblib.load(MODEL_PATH)
    raw_models = bundle.get("models", {})
    global_features = bundle.get("features", [])
    production_models = {}
    for k, m in raw_models.items():
        try:
            rk = int(k)
        except Exception:
            rk = k
        production_models[rk] = {"model": m, "features": global_features}
else:
    production_models = {}


def detect_regime(df):
    """Detect numeric volatility regime (0, 1, 2) from price series."""
    s = df.copy()
    ret = s["close"].pct_change()
    vol = ret.rolling(200).std()
    pct = vol.rolling(500).rank(pct=True)
    regime = pd.cut(pct, bins=[0.0, 0.33, 0.66, 1.0], labels=[0, 1, 2]).astype(float)
    return int(regime.iloc[-1])


def trading_job():
    """Main trading cycle."""
    symbols = get_today_symbols()
    print(f"[{datetime.now(timezone.utc)}] Trading cycle: {symbols}")

    mt5 = initialize_mt5()
    rm = RiskManager()
    idm = IDManager()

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

        df = fetch_market_data(sym)
        ns = get_news_sentiment(sym)

        # Use production model if available
        regime = detect_regime(df)
        if regime in production_models:
            pm = production_models[regime]
            features = pm["features"]
            latest = df.iloc[-1:]
            pc = pm["model"].predict(latest[features])[0]
            sig = "BUY" if pc > 0 else "SELL"
            conf = abs(pc)
            model_name = f"fx_regime_models (regime={regime})"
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

        # Default SL/TP values (will be overridden if entry succeeds)
        sl_price = None
        tp1_price = None
        tp2_price = None
        tp3_price = None
        sl_calculation = "N/A"
        tp_calculation = "N/A"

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
                sl_price=sl_price,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp3_price=tp3_price,
                sl_calculation=sl_calculation,
                tp_calculation=tp_calculation,
                news_sentiment=ns,
                predicted_change_pct=pc * 100,
                confidence_pct=conf * 100,
                failure_reason=failure_reason,
            )
            continue

        # Calculate SL/TP now that we have entry
        pip = 0.01 if sym.endswith("JPY") else 0.0001
        sl_price = entry - SL_AMOUNT * pip if sig == "BUY" else entry + SL_AMOUNT * pip
        tp1_price = entry + TP_AMOUNT * pip if sig == "BUY" else entry - TP_AMOUNT * pip
        tp2_price = entry + 2 * TP_AMOUNT * pip if sig == "BUY" else entry - 2 * TP_AMOUNT * pip
        tp3_price = entry + 3 * TP_AMOUNT * pip if sig == "BUY" else entry - 3 * TP_AMOUNT * pip
        sl_calculation = (
            f"SL = entry {'-' if sig == 'BUY' else '+'} (SL_AMOUNT={SL_AMOUNT} * pip={pip})"
        )
        tp_calculation = (
            f"TP1/2/3 = entry {'+' if sig == 'BUY' else '-'} (TP_AMOUNT={TP_AMOUNT} * pip={pip}) * [1,2,3]"
        )

        log_trade_event(
            symbol=sym,
            signal=sig,
            status="signal_generated",
            entry_price=entry,
            model_name=model_name,
            indicator_used=indicator_used,
            indicator_reason=indicator_reason,
            strategy_explanation=strategy_explanation,
            sl_price=sl_price,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            tp3_price=tp3_price,
            sl_calculation=sl_calculation,
            tp_calculation=tp_calculation,
            news_sentiment=ns,
            predicted_change_pct=pc * 100,
            confidence_pct=conf * 100,
            notes="Signal generated before order placement.",
        )

        if sig == "HOLD":
            log_trade_event(
                symbol=sym,
                signal=sig,
                status="failed",
                entry_price=entry,
                model_name=model_name,
                indicator_used=indicator_used,
                indicator_reason=indicator_reason,
                strategy_explanation=strategy_explanation,
                sl_price=sl_price,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp3_price=tp3_price,
                sl_calculation=sl_calculation,
                tp_calculation=tp_calculation,
                news_sentiment=ns,
                predicted_change_pct=pc * 100,
                confidence_pct=conf * 100,
                failure_reason="Model returned HOLD signal; no order submitted.",
            )
            continue

        box = (
            "┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓\n"
            "┃ 🚀 Flux Trade Signal 🚀 ┃\n"
            "┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛\n\n"
            f"Signal ID: {sid}\n"
            f"Pair/Asset: {sym}\n"
            f"Predicted Change: {pc*100:.2f}%\n"
            f"News Sentiment: {ns:.1f}%\n"
            f"AI Signal: {sig}\n"
            f"Confidence: {conf*100:.1f}%\n\n"
            f"Entry: {entry:.5f}\n"
            f"Stop Loss: {sl_price:.5f}\n"
            "——————————————\nTake Profits:\n"
            f"  • TP1: {tp1_price:.5f}\n"
            f"  • TP2: {tp2_price:.5f}\n"
            f"  • TP3: {tp3_price:.5f}\n\n"
            "⚠️ Risk Warning: Trading involves significant risk.\n\n"
            "┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓\n"
            "┃   Flux - Autonomous Trading   ┃\n"
            "┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┛"
        )
        send_message(f"<pre>{box}</pre>")
        send_message_channel(f"<pre>{box}</pre>")

        volume = rm.get_lot()
        if not rm.risk_approve_intent(sym, sig, volume):
            failure_reason = "Risk approval denied intent."
            log_trade_event(
                symbol=sym,
                signal=sig,
                status="failed",
                volume=volume,
                entry_price=entry,
                model_name=model_name,
                indicator_used=indicator_used,
                indicator_reason=indicator_reason,
                strategy_explanation=strategy_explanation,
                sl_price=sl_price,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp3_price=tp3_price,
                sl_calculation=sl_calculation,
                tp_calculation=tp_calculation,
                news_sentiment=ns,
                predicted_change_pct=pc * 100,
                confidence_pct=conf * 100,
                failure_reason=failure_reason,
            )
            continue

        res = open_trade(mt5, sym, sig, volume)
        if not res or (hasattr(res, "retcode") and res.retcode != 0):
            failure_reason = "open_trade returned no result. Check broker logs."
            if hasattr(res, "retcode"):
                failure_reason = f"retcode={res.retcode} comment={getattr(res, 'comment', '')}".strip()
            log_trade_event(
                symbol=sym,
                signal=sig,
                status="failed",
                volume=volume,
                entry_price=entry,
                model_name=model_name,
                indicator_used=indicator_used,
                indicator_reason=indicator_reason,
                strategy_explanation=strategy_explanation,
                sl_price=sl_price,
                tp1_price=tp1_price,
                tp2_price=tp2_price,
                tp3_price=tp3_price,
                sl_calculation=sl_calculation,
                tp_calculation=tp_calculation,
                news_sentiment=ns,
                predicted_change_pct=pc * 100,
                confidence_pct=conf * 100,
                failure_reason=failure_reason,
            )
            continue
        ticket = getattr(res, "order", None)

        log_trade_event(
            symbol=sym,
            signal=sig,
            status="executed",
            volume=volume,
            entry_price=entry,
            model_name=model_name,
            indicator_used=indicator_used,
            indicator_reason=indicator_reason,
            strategy_explanation=strategy_explanation,
            sl_price=sl_price,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            tp3_price=tp3_price,
            sl_calculation=sl_calculation,
            tp_calculation=tp_calculation,
            news_sentiment=ns,
            predicted_change_pct=pc * 100,
            confidence_pct=conf * 100,
            notes=f"Order accepted. ticket={ticket}",
        )

        # Stage 0: no unconditional auto-close.
        # Realized outcome must come from broker history or explicit position management.
        log_trade_event(
            symbol=sym,
            signal=sig,
            status="executed_pending_close",
            volume=volume,
            entry_price=entry,
            model_name=model_name,
            indicator_used=indicator_used,
            indicator_reason=indicator_reason,
            strategy_explanation=strategy_explanation,
            sl_price=sl_price,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            tp3_price=tp3_price,
            sl_calculation=sl_calculation,
            tp_calculation=tp_calculation,
            news_sentiment=ns,
            predicted_change_pct=pc * 100,
            confidence_pct=conf * 100,
            notes=f"Order accepted. ticket={ticket}. Close not automated in Stage 0.",
        )

    shutdown_mt5(mt5)
