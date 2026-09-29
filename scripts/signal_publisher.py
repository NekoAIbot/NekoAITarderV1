#!/usr/bin/env python3
"""Flux Signal Publisher — Phase 7.

Publishes qualified signals to Telegram users and channels.
Signals contain factual information only.
"""
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.telegram_bot_v2 import send_message, send_message_channel

SUPPORTED_MARKETS = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]


def format_signal(signal: dict) -> str:
    """Format a signal for Telegram display."""
    status_emoji = {
        "PAPER_TRADE": "🟡",
        "REJECTED": "🔴",
        "QUALIFIED": "🟢",
        "MONITORING": "🔵",
    }.get(signal.get("status", ""), "⚪")

    lines = [
        "⚡ <b>FLUX SIGNAL</b> ⚡",
        "",
        f"<b>{signal.get('symbol', 'N/A')}</b>",
        "",
        f"<b>Direction:</b> {signal.get('direction', 'N/A')}",
        f"<b>Model probability:</b> {signal.get('model_probability', 0):.3f}",
        f"<b>Entry:</b> {signal.get('entry_reference', 0):.5f}",
        f"<b>TP:</b> {signal.get('take_profit', 0):.5f}",
        f"<b>SL:</b> {signal.get('stop_loss', 0):.5f}",
        f"<b>Risk (R):</b> {signal.get('r_value', 0):.5f}",
        f"<b>Strategy/model:</b> {signal.get('model_version', 'N/A')}",
        f"<b>Status:</b> {status_emoji} {signal.get('status', 'N/A')}",
        "",
        "<i>Prediction vs Execution vs Outcome are tracked separately.</i>",
    ]
    return "\n".join(lines)


def publish_signal(chat_id: int, signal: dict):
    """Publish a signal to a user."""
    text = format_signal(signal)
    send_message(chat_id, text)


def publish_signal_channel(signal: dict):
    """Publish a signal to the channel."""
    text = format_signal(signal)
    send_message_channel(text)


def main():
    print("Flux Signal Publisher — Phase 7")
    print(f"Supported markets: {', '.join(SUPPORTED_MARKETS)}")


if __name__ == "__main__":
    main()
