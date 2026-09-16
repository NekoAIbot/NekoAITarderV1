# app/scheduler.py
"""Job scheduler for Flux.

Orchestrates trading, heartbeat, daily summary, and retraining.
Each job is wrapped in error containment so one failure doesn't crash the scheduler.
"""
import schedule
import time
import signal
import subprocess
import sys
from config import TESTING_MODE, TRADING_INTERVAL_MINUTES
from app.trading import trading_job
from app.telegram_bot import send_message, send_message_channel
from app.state import get_bot_status, reset_daily_trades, daily_summary

_shutdown = False


def _handle_signal(signum, frame):
    global _shutdown
    _shutdown = True
    print(f"\nReceived signal {signum}. Shutting down gracefully...")


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


def heartbeat_job():
    up, total_trades, top_syms, wins, losses = get_bot_status()
    lines = [
        "💓 All systems go.",
        "🛰️ Tracking markets.",
        "🎯 Aiming high.",
    ]
    # Deterministic selection based on uptime hours
    idx = (total_trades + int(time.time()) // 3600) % len(lines)
    msg = lines[idx] + "\n"
    msg += f"⏱ Uptime: {up}\n"
    msg += f"📊 Trades: {total_trades}  ✅{wins}  ❌{losses}\n"
    msg += f"🏆 Top Symbols: {', '.join(top_syms) or '–'}"
    send_message(msg)


def daily_summary_job():
    send_message_channel(daily_summary())


def _run_bounded(cmd, label, channel_note):
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=600,
            check=False,
        )
        out = proc.stdout or ""
        if proc.returncode != 0:
            send_message_channel(f"❌ {channel_note} failed (rc={proc.returncode}):\n```\n{out[:4000]}\n```")
            return
        send_message_channel(f"✅ {channel_note} complete:\n```\n{out[:4000]}\n```")
    except FileNotFoundError:
        send_message_channel(f"❌ {channel_note} missing script: {' '.join(cmd)}")
    except subprocess.TimeoutExpired:
        send_message_channel(f"❌ {channel_note} timed out after 600s.")
    except Exception as e:
        send_message_channel(f"❌ {channel_note} error: {e}")


def retrain_backtest_job():
    """Every 6 hours: retrain and backtest."""
    send_message_channel("🔄 Starting scheduled retrain & backtest…")
    _run_bounded([sys.executable, "scripts/production_backtest.py"], "Backtest", "Backtest")


def _safe_job(job_func, label):
    """Run a job with error containment."""
    try:
        job_func()
    except Exception as e:
        print(f"Job '{label}' failed: {e}")
        try:
            send_message_channel(f"❌ Job '{label}' failed: {e}")
        except Exception:
            pass


def run_scheduler():
    global _shutdown

    # Trading job
    if TESTING_MODE:
        schedule.every(30).seconds.do(_safe_job, trading_job, "trading")
        print("⚡ TEST MODE: trading every 30s")
    else:
        schedule.every(TRADING_INTERVAL_MINUTES).minutes.do(_safe_job, trading_job, "trading")
        print(f"Scheduler: trading every {TRADING_INTERVAL_MINUTES} minutes")

    # Heartbeat & daily summary
    schedule.every().hour.do(_safe_job, heartbeat_job, "heartbeat")
    schedule.every().day.at("23:59").do(_safe_job, daily_summary_job, "daily_summary")
    schedule.every().day.at("00:00").do(_safe_job, reset_daily_trades, "daily_reset")

    # Retrain every 6 hours
    schedule.every(6).hours.do(_safe_job, retrain_backtest_job, "retrain")
    print("Scheduler: retrain every 6 hours")

    # Main loop
    while not _shutdown:
        schedule.run_pending()
        time.sleep(1)

    print("Scheduler shut down.")
