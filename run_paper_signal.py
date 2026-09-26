#!/usr/bin/env python3
"""Flux SIGNAL/PAPER mode entrypoint.

Runs Flux in non-live mode:
- Telegram bot (send startup + heartbeats + signals)
- Signal-generation loop using the canonical pipeline
- Scheduler (heartbeat, daily summary, signal loop)
- Market-data polling via yfinance (no MT5)
- Daily summary mechanism

NO broker order submission.
NO live execution.
NO MT5 order execution.
"""

from dotenv import load_dotenv
load_dotenv()

import os
import sys
import time
import schedule
import signal
from datetime import datetime, timezone
from pathlib import Path

# ── Ensure project root on path ────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Signal handler for graceful shutdown ──────────────────────────────────────
_shutdown = False

def _handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    print(f"\nReceived signal {signum}. Shutting down Flux...")

signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)

# ── Lazy imports (avoid blocking if deps missing) ─────────────────────────────
def _import_telegram():
    from app.telegram_bot import send_message, send_message_channel, telegram_health_check
    return send_message, send_message_channel, telegram_health_check

def _import_signal_card():
    from scripts.signal_card import format_signal_card
    return format_signal_card

def _import_trade_logger():
    from app.trade_logger import build_daily_summary
    return build_daily_summary

def _import_risk_manager():
    from app.risk_manager import RiskManager
    return RiskManager

def _import_state():
    from app.state import get_bot_status, reset_daily_trades
    return get_bot_status, reset_daily_trades

def _import_features():
    from app.models.features import build_features, detect_regime, FEATURE_NAMES, validate_features
    return build_features, detect_regime, FEATURE_NAMES, validate_features

def _import_ai_model():
    from app.models.ai_model import load_production_model, predict_symbol, Prediction
    return load_production_model, predict_symbol, Prediction

def _import_opportunity():
    from app.models.opportunity import build_opportunity, Direction
    return build_opportunity, Direction

def _import_strategy():
    from app.models.strategy import select_strategy, StrategyType
    return select_strategy, StrategyType

def _import_qualification():
    from app.models.qualification import qualify_opportunity, QualificationStatus
    return qualify_opportunity, QualificationStatus

def _import_expected_value():
    from app.models.expected_value import compute_expected_value, CostModel
    return compute_expected_value, CostModel

def _import_risk_decision():
    from app.models.risk_decision import run_trade_pipeline, RiskDecisionStatus
    return run_trade_pipeline, RiskDecisionStatus

def _import_market_data():
    from app.market_data import fetch_market_data
    return fetch_market_data

def _import_id_manager():
    from app.id_manager import IDManager
    return IDManager

def _import_trading():
    from app.trading import trading_job
    return trading_job

# ── Environment validation ─────────────────────────────────────────────────────
def _check_env():
    """Check critical environment for SIGNAL/PAPER mode."""
    missing = []
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "")
    tg_channel = os.getenv("TELEGRAM_CHANNEL_ID", "")

    if not tg_token:
        missing.append("TELEGRAM_BOT_TOKEN")
    if not tg_chat and not tg_channel:
        missing.append("TELEGRAM_CHAT_ID or TELEGRAM_CHANNEL_ID")

    if missing:
        print(f"❌ Missing Telegram environment: {missing}")
        print("   Flux can still run locally but will not broadcast signals.")
        return False
    return True

def _env_bool(name, default):
    v = os.getenv(name, str(default)).lower()
    return v in ("true", "1", "yes")

# ── Telegram signal broadcast ──────────────────────────────────────────────────
def broadcast_signal_card(signal_dict):
    """Send a formatted signal card to Telegram channel."""
    try:
        format_signal_card = _import_signal_card()
        card = format_signal_card(signal_dict)
        send_message_channel, _, _ = _import_telegram()
        send_message_channel(card)
        print(f"📡 Signal broadcast to channel: {signal_dict.get('symbol')} {signal_dict.get('direction')}")
    except Exception as e:
        print(f"❌ Signal broadcast failed: {e}")

def broadcast_plain_signal(signal_dict):
    """Send a plain-text signal as fallback."""
    try:
        send_message, send_message_channel, _ = _import_telegram()
        lines = [
            "⚡ FLUX PAPER SIGNAL",
            "",
            f"Symbol: {signal_dict.get('symbol', 'N/A')}",
            f"Direction: {signal_dict.get('direction', 'N/A')}",
            f"Regime: {signal_dict.get('regime', 'N/A')}",
            f"Predicted Return: {signal_dict.get('predicted_return', 0):+.4%}",
            f"Strategy: {signal_dict.get('strategy', 'N/A')}",
            f"Qualification: {signal_dict.get('qualification', 'N/A')}",
            f"EV: {signal_dict.get('ev', 0):+.4%}",
            f"Risk Decision: {signal_dict.get('risk_decision', 'N/A')}",
            f"Status: MANUAL/PAPER — NOT EXECUTED BY FLUX",
            f"Signal ID: {signal_dict.get('signal_id', 'N/A')}",
            f"Timestamp: {signal_dict.get('timestamp', 'N/A')}",
        ]
        msg = "\n".join(lines)
        send_message_channel(msg)
        print(f"📡 Plain signal broadcast: {signal_dict.get('symbol')}")
    except Exception as e:
        print(f"❌ Plain signal broadcast failed: {e}")

# ── Paper-signal job (canonical pipeline) ──────────────────────────────────────
def paper_signal_job():
    """Run the canonical FLUX pipeline and broadcast PAPER signals to Telegram.

    MARKET DATA → FEATURES → REGIME → MODEL → PREDICTED RETURN
    → OPPORTUNITY → STRATEGY → QUALIFICATION → EV → RISK DECISION
    → TELEGRAM BROADCAST (PAPER/MANUAL)

    No broker order submission. No live execution. No MT5.
    """
    print(f"\n[{datetime.now(timezone.utc).isoformat()}] 🔄 Paper signal cycle starting...")

    try:
        send_message, send_message_channel, _ = _import_telegram()
        format_signal_card = _import_signal_card()
        build_daily_summary = _import_trade_logger()
        RiskManager = _import_risk_manager()
        get_bot_status, reset_daily_trades = _import_state()
        build_features, detect_regime, FEATURE_NAMES, validate_features = _import_features()
        load_production_model, predict_symbol, Prediction = _import_ai_model()
        build_opportunity, Direction = _import_opportunity()
        select_strategy, StrategyType = _import_strategy()
        qualify_opportunity, QualificationStatus = _import_qualification()
        compute_expected_value, CostModel = _import_expected_value()
        run_trade_pipeline, RiskDecisionStatus = _import_risk_decision()
        fetch_market_data = _import_market_data()
        IDManager = _import_id_manager()
    except Exception as e:
        print(f"❌ Import failed in paper_signal_job: {e}")
        return

    # ── Market data ────────────────────────────────────────────────────────────
    from config import get_today_symbols
    symbols = get_today_symbols()
    print(f"📡 Symbols to scan: {symbols}")

    model = None
    try:
        model = load_production_model()
        print(f"✅ Model loaded: {model.model_id} v{model.model_version}")
    except Exception as e:
        print(f"⚠️ Model load failed: {e}")
        send_message_channel(f"⚠️ FLUX: Model load failed — {e}")
        return

    if model is None:
        print("❌ No model available — skipping cycle")
        return

    # ── Per-symbol signal generation ───────────────────────────────────────────
    for sym in symbols:
        print(f"\n─── Processing {sym} ───")

        # Fetch market data
        try:
            df = fetch_market_data(sym, timeframe="1h", limit=800)
            if df is None or df.empty:
                print(f"❌ No market data for {sym}")
                continue
            print(f"✅ Data: {len(df)} rows for {sym}")
        except Exception as e:
            print(f"❌ Market data failed for {sym}: {e}")
            continue

        # Build features
        try:
            features_df = build_features(df)
            if features_df is None or features_df.empty:
                print(f"❌ Feature build returned empty for {sym}")
                continue
            print(f"✅ Features: {features_df.shape[1]} cols, {features_df.shape[0]} rows")
        except Exception as e:
            print(f"❌ Feature build failed for {sym}: {e}")
            continue

        # Validate features
        ok, missing, reason = validate_features(features_df, FEATURE_NAMES)
        if not ok:
            print(f"⚠️ Feature validation failed: {missing} — {reason}")
            continue

        # Detect regime
        try:
            regime = detect_regime(df)
            print(f"🌐 Regime: {regime}")
        except Exception as e:
            print(f"❌ Regime detection failed: {e}")
            continue

        # Predict
        try:
            pred = predict_symbol(df, sym)
            print(f"🎯 Prediction: {pred.predicted_return:+.4%} (regime={pred.regime}, valid={pred.feature_valid})")
        except Exception as e:
            print(f"❌ Prediction failed for {sym}: {e}")
            continue

        # Build opportunity
        try:
            opp = build_opportunity(pred, f"paper-{sym}-{int(time.time())}")
            print(f"📝 Opportunity: {opp.id} dir={opp.direction} magnitude={opp.magnitude:.4%}")
        except Exception as e:
            print(f"❌ Opportunity build failed: {e}")
            continue

        # Select strategy
        strategy_sel = select_strategy(opp)
        print(f"🎯 Strategy: {strategy_sel.strategy.value} — {strategy_sel.reason}")

        if strategy_sel.strategy == StrategyType.NO_TRADE:
            print(f"⏭️ No trade strategy — skipping {sym}")
            # Still log the rejection for observability
            continue

        # Qualify
        qual = qualify_opportunity(
            opp,
            strategy_sel.strategy,
            allowed_symbols=None,
            banned_symbols=None,
            min_signal_magnitude=0.0001,
        )
        print(f"🔐 Qualification: {qual.status.value} — {qual.reason}")

        if not qual.is_pass():
            print(f"⏭️ Not qualified — skipping {sym}")
            continue

        # Expected value
        try:
            ev = compute_expected_value(opp, CostModel())
            print(f"💰 EV: {ev.expected_value:+.4%} (costs={ev.total_costs:.4%}, positive={ev.is_positive_ev})")
        except Exception as e:
            print(f"❌ EV computation failed: {e}")
            continue

        # Risk decision
        rm = RiskManager()
        risk_dec = rm.risk_approve_intent(opp.symbol, "BUY" if opp.direction == Direction.LONG else "SELL", rm.get_lot())
        print(f"🛡️ RiskManager: {'APPROVED' if risk_dec else 'REJECTED'} (lot={rm.get_lot():.5f})")

        if not risk_dec:
            print(f"⏭️ RiskManager rejected — skipping {sym}")
            continue

        # ── BUILD SIGNAL DICTIONARY ────────────────────────────────────────────
        signal_dict = {
            "signal_id": opp.id,
            "symbol": opp.symbol,
            "direction": opp.direction.value,
            "regime": opp.regime,
            "predicted_return": opp.predicted_return,
            "strategy": strategy_sel.strategy.value,
            "qualification": qual.status.value,
            "ev": ev.expected_value,
            "risk_decision": "APPROVED" if risk_dec else "REJECTED",
            "risk_lot": rm.get_lot(),
            "model_id": pred.model_id,
            "model_version": pred.model_version,
            "feature_schema": pred.feature_schema,
            "feature_valid": pred.feature_valid,
            "sufficient_history": pred.sufficient_history,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "thesis": opp.thesis,
            "entry_reference": df["close"].iloc[-1],
            "status": "PAPER_TRADE",
            "paper_warning": "MANUAL/PAPER SIGNAL — NOT EXECUTED BY FLUX",
            # SL/TP are not yet computed by the canonical pipeline
            # They would come from compute_trade_levels in mt5_handler or a future execution plan component
            "sl_price": None,
            "tp_price": None,
            "sl_note": "SL/TP not yet computed — execution plan component needed",
            "tp_note": "TP not yet computed — execution plan component needed",
        }

        # ── BROADCAST ──────────────────────────────────────────────────────────
        print(f"\n📡 Broadcasting PAPER signal for {sym}...")
        try:
            card = format_signal_card(signal_dict)
            send_message_channel(card)
            print(f"✅ Signal card sent for {sym}")
        except Exception as e:
            print(f"❌ Signal card failed, sending plain text: {e}")
            broadcast_plain_signal(signal_dict)

        # ── LOG ────────────────────────────────────────────────────────────────
        try:
            from app.trade_logger import log_trade_event
            log_trade_event(
                symbol=opp.symbol,
                signal=opp.direction.value,
                status="open",
                volume=rm.get_lot(),
                entry_price=signal_dict["entry_reference"],
                model_name=signal_dict["model_id"],
                indicator_used="Canonical 19-feature XGBRegressor pipeline",
                indicator_reason=f"Regime {opp.regime}, predicted_return {opp.predicted_return:+.4%}",
                strategy_explanation=strategy_sel.reason,
                sl_price=None,
                tp1_price=None,
                tp2_price=None,
                tp3_price=None,
                sl_calculation="Not computed — execution plan pending",
                tp_calculation="Not computed — execution plan pending",
                predicted_change_pct=opp.predicted_return * 100,
                confidence_pct=abs(opp.predicted_return) * 100,
                notes="PAPER signal — not executed",
            )
            print(f"📝 Logged paper signal for {sym}")
        except Exception as e:
            print(f"⚠️ Log failed: {e}")

        # Small delay between symbols
        time.sleep(2)

    print(f"\n[{datetime.now(timezone.utc).isoformat()}] ✅ Paper signal cycle complete")


# ── Heartbeat job ──────────────────────────────────────────────────────────────
def heartbeat_job():
    """Send heartbeat to Telegram."""
    try:
        send_message, send_message_channel, _ = _import_telegram()
        get_bot_status, _ = _import_state()
        up, total_trades, top_syms, wins, losses = get_bot_status()
        lines = [
            "💓 All systems go.",
            "🛰️ Tracking markets.",
            "🎯 Aiming high.",
        ]
        idx = (total_trades + int(time.time()) // 3600) % len(lines)
        msg = lines[idx] + "\n"
        msg += f"⏱ Uptime: {up}\n"
        msg += f"📊 Trades: {total_trades}  ✅{wins}  ❌{losses}\n"
        msg += f"🏆 Top Symbols: {', '.join(top_syms) or '–'}"
        send_message(msg)
        print(f"💓 Heartbeat sent")
    except Exception as e:
        print(f"⚠️ Heartbeat failed: {e}")


# ── Daily summary job ──────────────────────────────────────────────────────────
def daily_summary_job():
    """Send daily summary to Telegram channel."""
    try:
        build_daily_summary = _import_trade_logger()
        send_message_channel, _, _ = _import_telegram()
        summary = build_daily_summary()
        send_message_channel(summary["message"])
        print(f"📊 Daily summary sent")
    except Exception as e:
        print(f"⚠️ Daily summary failed: {e}")
        try:
            send_message_channel(f"❌ Daily summary failed: {e}")
        except Exception:
            pass


# ── Startup notification ───────────────────────────────────────────────────────
def send_startup_notification():
    """Send startup message to Telegram."""
    try:
        send_message, send_message_channel, _ = _import_telegram()
        now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
        msg = f"🤖 FLUX SIGNAL/PAPER MODE ONLINE\n🕒 {now}\n📡 Mode: SIGNAL/PAPER (no live execution)"
        send_message(msg)
        send_message_channel(msg)
        print(f"✅ Startup notification sent")
    except Exception as e:
        print(f"⚠️ Startup notification failed: {e}")


# ── Main entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("FLUX — SIGNAL/PAPER MODE")
    print(f"Started: {datetime.now(timezone.utc).isoformat()}")
    print("=" * 60)

    # Check environment
    telegram_ok = _check_env()
    if not telegram_ok:
        print("⚠️ Running without Telegram — signals will be logged locally only")

    # Send startup notification
    send_startup_notification()

    # Run a quick initial paper signal cycle
    print("\n─── Initial paper signal cycle ───")
    paper_signal_job()

    # Set up scheduler
    # Default to 5-minute intervals if not configured
    trading_interval = int(os.getenv("TRADING_INTERVAL_MINUTES", "5"))
    testing_mode = _env_bool("TESTING_MODE", "false")

    if testing_mode:
        schedule.every(30).seconds.do(paper_signal_job)
        print("⚡ TEST MODE: paper signal every 30s")
    else:
        schedule.every(trading_interval).minutes.do(paper_signal_job)
        print(f"📡 Paper signal every {trading_interval} minutes")

    # Heartbeat hourly
    schedule.every().hour.do(heartbeat_job)
    print("💓 Heartbeat every hour")

    # Daily summary at 23:59
    schedule.every().day.at("23:59").do(daily_summary_job)
    print("📊 Daily summary at 23:59 UTC")

    # Reset daily trades at midnight
    from app.state import reset_daily_trades
    schedule.every().day.at("00:00").do(reset_daily_trades)
    print("🔄 Daily reset at 00:00 UTC")

    print("\n☐ Flux running. Press Ctrl+C to stop.")
    print("═" * 60)

    # Main loop
    while not _shutdown:
        schedule.run_pending()
        time.sleep(1)

    print("\n⏹ Flux shut down.")
