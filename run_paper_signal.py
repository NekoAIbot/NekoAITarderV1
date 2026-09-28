#!/usr/bin/env python3
"""Flux SIGNAL/PAPER mode entrypoint — RF Barrier v1.0 pipeline.

Runs Flux in non-live mode:
- Telegram bot (send startup + heartbeats + signals)
- RF Barrier v1.0 signal-generation loop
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

def _import_rf_barrier():
    from app.models.rf_barrier import (
        predict_symbol, compute_trade_levels,
        RFBarrierPrediction, SUPPORTED_SYMBOLS,
        PROB_THRESHOLD, MODEL_ID, MODEL_VERSION,
        get_artifact_path, get_model_id, get_model_version,
    )
    return (predict_symbol, compute_trade_levels,
            RFBarrierPrediction, SUPPORTED_SYMBOLS,
            PROB_THRESHOLD, MODEL_ID, MODEL_VERSION,
            get_artifact_path, get_model_id, get_model_version)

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

# ── Paper-signal job (RF Barrier v1.0 canonical pipeline) ─────────────────────
def paper_signal_job():
    """Run the RF Barrier v1.0 pipeline and broadcast PAPER signals to Telegram.

    MARKET DATA → RF FEATURES (ret1, ret5) → RF INFERENCE
    → PROBABILITY → SMA50 QUALIFICATION → ATR14
    → ENTRY/SL/TP → TRADE INTELLIGENCE → RISK DECISION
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
        build_opportunity, Direction = _import_opportunity()
        select_strategy, StrategyType = _import_strategy()
        qualify_opportunity, QualificationStatus = _import_qualification()
        compute_expected_value, CostModel = _import_expected_value()
        run_trade_pipeline, RiskDecisionStatus = _import_risk_decision()
        fetch_market_data = _import_market_data()
        IDManager = _import_id_manager()
        (predict_symbol, compute_trade_levels,
         RFBarrierPrediction, SUPPORTED_SYMBOLS,
         PROB_THRESHOLD, MODEL_ID, MODEL_VERSION,
         get_artifact_path, get_model_id, get_model_version) = _import_rf_barrier()
    except Exception as e:
        print(f"❌ Import failed in paper_signal_job: {e}")
        return

    # ── Verify RF model artifact ───────────────────────────────────────────────
    artifact_path = get_artifact_path()
    if not artifact_path.exists():
        print(f"❌ RF model artifact not found: {artifact_path}")
        try:
            send_message_channel(f"⚠️ FLUX: RF model artifact not found: {artifact_path}")
        except Exception:
            pass
        return

    print(f"✅ RF Barrier v1.0 champion loaded: {MODEL_ID} v{MODEL_VERSION}")
    print(f"   Artifact: {artifact_path}")
    print(f"   Symbols: {SUPPORTED_SYMBOLS}")
    print(f"   Threshold: {PROB_THRESHOLD}")
    print(f"   Features: ['ret1', 'ret5']")

    # ── Per-symbol signal generation ───────────────────────────────────────────
    processed = 0
    qualified = 0
    rejected = 0

    for sym in SUPPORTED_SYMBOLS:
        processed += 1
        print(f"\n─── Processing {sym} ───")

        # Fetch DAILY market data (RF needs daily OHLC with 55+ bars)
        try:
            df = fetch_market_data(sym, timeframe="1d", limit=200)
            if df is None or df.empty:
                print(f"❌ No market data for {sym}")
                rejected += 1
                continue
            if len(df) < 55:
                print(f"⚠️ Insufficient data for {sym}: {len(df)} bars (need 55+)")
                rejected += 1
                continue
            print(f"✅ Data: {len(df)} rows for {sym} "
                  f"({df.index[0].date()} → {df.index[-1].date()})")
        except Exception as e:
            print(f"❌ Market data failed for {sym}: {e}")
            rejected += 1
            continue

        # ── RF inference ──────────────────────────────────────────────────────
        try:
            pred = predict_symbol(sym, df)
            if pred is None:
                print(f"❌ RF prediction returned None for {sym}")
                rejected += 1
                continue

            print(f"🎯 RF Prediction for {sym}:")
            print(f"   ret1={pred.ret1:.6f}  ret5={pred.ret5:.6f}")
            print(f"   close={pred.current_price:.5f}  SMA50={pred.sma50:.5f}")
            print(f"   ATR14={pred.atr:.5f}")
            print(f"   P(+0.5R)={pred.probability_barrier:.4f}  "
                  f"threshold={PROB_THRESHOLD}")
            print(f"   Trend filter: {'PASS' if pred.trend_pass else 'FAIL'} "
                  f"(close {'>' if pred.trend_pass else '<='} SMA50)")
            print(f"   Eligible: {pred.eligible} ({pred.eligible_reason})")
        except Exception as e:
            print(f"❌ RF prediction failed for {sym}: {e}")
            rejected += 1
            continue

        # ── Eligibility check ─────────────────────────────────────────────────
        if not pred.eligible:
            print(f"⏭️ {sym} not eligible — {pred.eligible_reason}")
            rejected += 1
            continue

        # ── Trade levels ──────────────────────────────────────────────────────
        try:
            levels = compute_trade_levels(pred.current_price, pred.atr)
            print(f"📊 Trade levels: "
                  f"Entry={levels.entry:.5f}  "
                  f"SL={levels.sl:.5f}  "
                  f"TP={levels.tp:.5f}  "
                  f"R={levels.r_value:.5f}")
        except Exception as e:
            print(f"❌ Trade level computation failed for {sym}: {e}")
            rejected += 1
            continue

        # ── Adapt RF prediction for downstream pipeline ──────────────────────
        # The existing pipeline expects a Prediction-like object with
        # predicted_return (float). We adapt the RF probability output.
        class RFPredictionAdapter:
            """Adapts RFBarrierPrediction to the PredictionLike protocol."""

            def __init__(self, rf_pred, symbol, artifact_path):
                self.symbol = symbol
                self.timestamp = rf_pred.timestamp or datetime.now(timezone.utc)
                self.regime = 0  # RF doesn't use regimes
                # Center probability around 0: P > 0.55 → positive return
                self.predicted_return = rf_pred.probability_barrier - 0.5
                self.model_id = rf_pred.model_id
                self.model_version = rf_pred.model_version
                self.model_artifact = str(artifact_path)
                self.feature_schema = "rf_barrier_v1.0"
                self.feature_names = ["ret1", "ret5"]
                self.feature_valid = True
                self.sufficient_history = True
                self.raw_features = {
                    "ret1": rf_pred.ret1,
                    "ret5": rf_pred.ret5,
                }

            @property
            def magnitude(self):
                return abs(self.predicted_return)

        adapter = RFPredictionAdapter(pred, sym, artifact_path)

        # ── Build opportunity ─────────────────────────────────────────────────
        try:
            opp = build_opportunity(adapter, f"rf-{sym}-{int(time.time())}")
            print(f"📝 Opportunity: {opp.id}  "
                  f"dir={opp.direction}  "
                  f"magnitude={opp.magnitude:.4f}")
        except Exception as e:
            print(f"❌ Opportunity build failed for {sym}: {e}")
            rejected += 1
            continue

        # ── Select strategy ───────────────────────────────────────────────────
        strategy_sel = select_strategy(opp)
        print(f"🎯 Strategy: {strategy_sel.strategy.value} — {strategy_sel.reason}")

        if strategy_sel.strategy == StrategyType.NO_TRADE:
            print(f"⏭️ No trade strategy — skipping {sym}")
            rejected += 1
            continue

        # ── Qualify ───────────────────────────────────────────────────────────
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
            rejected += 1
            continue

        # ── Expected value ────────────────────────────────────────────────────
        try:
            ev = compute_expected_value(opp, CostModel())
            print(f"💰 EV: {ev.expected_value:+.4f}  "
                  f"(costs={ev.total_costs:.4f}, positive={ev.is_positive_ev})")
        except Exception as e:
            print(f"❌ EV computation failed for {sym}: {e}")
            rejected += 1
            continue

        # ── Risk decision ─────────────────────────────────────────────────────
        rm = RiskManager()
        risk_dec = rm.risk_approve_intent(
            sym, "BUY" if opp.direction == Direction.LONG else "SELL", rm.get_lot()
        )
        print(f"🛡️ RiskManager: {'APPROVED' if risk_dec else 'REJECTED'} "
              f"(lot={rm.get_lot():.5f})")

        if not risk_dec:
            print(f"⏭️ RiskManager rejected — skipping {sym}")
            rejected += 1
            continue

        # ── BUILD SIGNAL DICTIONARY ───────────────────────────────────────────
        signal_dict = {
            "signal_id": opp.id,
            "symbol": sym,
            "direction": opp.direction.value,
            "regime": "RF-BARRIER",
            "predicted_return": pred.probability_barrier,
            "strategy": strategy_sel.strategy.value,
            "qualification": qual.status.value,
            "ev": ev.expected_value,
            "risk_decision": "APPROVED",
            "risk_lot": rm.get_lot(),
            "model_id": MODEL_ID,
            "model_version": MODEL_VERSION,
            "feature_schema": "rf_barrier_v1.0",
            "feature_valid": True,
            "sufficient_history": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "thesis": (
                f"RF Barrier v1.0: P(+0.5R)={pred.probability_barrier:.1%} | "
                f"SMA50={'ABOVE' if pred.trend_pass else 'BELOW'} | "
                f"ATR14={pred.atr:.5f}"
            ),
            "entry_reference": levels.entry,
            "entry": levels.entry,
            "stop_loss": levels.sl,
            "take_profit": levels.tp,
            "sl_price": levels.sl,
            "tp_price": levels.tp,
            "status": "PAPER_TRADE",
            "paper_warning": "MANUAL/PAPER SIGNAL — NOT EXECUTED BY FLUX",
            # RF-specific observability fields
            "model_probability": pred.probability_barrier,
            "confidence": pred.probability_barrier,
            "threshold": PROB_THRESHOLD,
            "sma50_qualification": "QUALIFIED" if pred.trend_pass else "REJECTED",
            "atr": pred.atr,
            "timeframe": "1D",
            "volatility": f"ATR14={pred.atr:.5f}",
            "structure": f"SMA50={'ABOVE' if pred.trend_pass else 'BELOW'}",
            "ret1": pred.ret1,
            "ret5": pred.ret5,
            "close": pred.current_price,
            "sma50": pred.sma50,
            "signal_time": datetime.now(timezone.utc).isoformat(),
        }

        # ── BROADCAST ─────────────────────────────────────────────────────────
        print(f"\n📡 Broadcasting PAPER signal for {sym}...")
        try:
            card = format_signal_card(signal_dict)
            send_message_channel(card)
            print(f"✅ Signal card sent for {sym}")
        except Exception as e:
            print(f"❌ Signal card failed, sending plain text: {e}")
            broadcast_plain_signal(signal_dict)

        # ── LOG ───────────────────────────────────────────────────────────────
        try:
            from app.trade_logger import log_trade_event
            log_trade_event(
                symbol=opp.symbol,
                signal=opp.direction.value,
                status="open",
                volume=rm.get_lot(),
                entry_price=levels.entry,
                model_name=MODEL_ID,
                indicator_used="RF Barrier v1.0 (ret1, ret5, +0.5R/-1.0R barrier)",
                indicator_reason=(
                    f"P(+0.5R)={pred.probability_barrier:.4f} > {PROB_THRESHOLD}, "
                    f"close > SMA50"
                ),
                strategy_explanation=strategy_sel.reason,
                sl_price=levels.sl,
                tp1_price=levels.tp,
                tp2_price=None,
                tp3_price=None,
                sl_calculation=(
                    f"SL = Entry - 1.0 * ATR14 = {levels.entry:.5f} - "
                    f"{levels.r_value:.5f} = {levels.sl:.5f}"
                ),
                tp_calculation=(
                    f"TP = Entry + 0.5 * ATR14 = {levels.entry:.5f} + "
                    f"{levels.r_value * 0.5:.5f} = {levels.tp:.5f}"
                ),
                predicted_change_pct=pred.probability_barrier * 100,
                confidence_pct=pred.probability_barrier * 100,
                notes="PAPER signal — not executed",
            )
            print(f"📝 Logged paper signal for {sym}")
        except Exception as e:
            print(f"⚠️ Log failed: {e}")

        qualified += 1
        time.sleep(2)

    # ── Cycle summary ──────────────────────────────────────────────────────────
    print(f"\n[{datetime.now(timezone.utc).isoformat()}] ✅ Paper signal cycle complete")
    print(f"   Processed: {processed}")
    print(f"   Qualified: {qualified}")
    print(f"   Rejected: {rejected}")

    if qualified == 0 and processed > 0:
        try:
            send_message_channel(
                f"🔍 FLUX RF SCAN COMPLETE — No qualifying signals. "
                f"Processed {processed} symbols, 0 qualified."
            )
        except Exception:
            pass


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
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        msg = (
            f"🤖 FLUX SIGNAL/PAPER MODE ONLINE\n"
            f"🕒 {now}\n"
            f"📡 Mode: SIGNAL/PAPER (no live execution)\n"
            f"🤖 Model: FLUX-RF-BARRIER-v1.0"
        )
        send_message(msg)
        send_message_channel(msg)
        print(f"✅ Startup notification sent")
    except Exception as e:
        print(f"⚠️ Startup notification failed: {e}")


# ── Main entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("FLUX — SIGNAL/PAPER MODE")
    print(f"Model: FLUX-RF-BARRIER-v1.0")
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
