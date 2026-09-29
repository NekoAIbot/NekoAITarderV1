#!/usr/bin/env python3
"""Flux Telegram Branding — uses curl for API calls (DNS workaround)."""
import os
import sys
import json
import subprocess
from pathlib import Path

# Load .env
env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHANNEL_ID = os.environ.get("TELEGRAM_CHANNEL_ID", "")
LOGO_PATH = Path(__file__).parent.parent / "assets" / "branding" / "flux-logo.png"

FLUX_NAME = "Flux"
FLUX_DESCRIPTION = (
    "Autonomous quantitative trading and market-intelligence system. "
    "Analyzes Forex and Gold markets, generates signals, monitors predictions, "
    "and applies risk controls. Current mode: DEMO/PAPER. Live trading: DISABLED."
)
FLUX_SHORT_DESCRIPTION = (
    "Autonomous quantitative trading and market-intelligence system. "
    "DEMO/PAPER mode. Live trading disabled."
)
FLUX_CHANNEL_TITLE = "FLUX — Trading Intelligence"
FLUX_CHANNEL_DESCRIPTION = (
    "Flux is an autonomous quantitative trading and market-intelligence system. "
    "It continuously analyzes supported markets (EURUSD, GBPUSD, AUDUSD, USDCHF, XAUUSD), "
    "identifies qualified opportunities, monitors every prediction, and applies risk controls "
    "before any execution. Current mode: DEMO/PAPER. Live trading: DISABLED."
)

FLUX_COMMANDS = [
    {"command": "start", "description": "Start / Welcome"},
    {"command": "markets", "description": "View supported markets"},
    {"command": "signals", "description": "View active signals"},
    {"command": "status", "description": "System status"},
    {"command": "help", "description": "How Flux works"},
]


def curl_api(method, params=None, files=None):
    """Call Telegram Bot API via curl."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"
    cmd = ["curl", "-s", "-X", "POST", url]
    
    if files:
        for key, val in files.items():
            cmd.extend(["-F", f"{key}={val}"])
    elif params:
        cmd.extend(["-H", "Content-Type: application/json"])
        cmd.extend(["-d", json.dumps(params)])
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return json.loads(result.stdout)
    except Exception as e:
        return {"ok": False, "error": str(e)}


def curl_api_get(method, params=None):
    """Call Telegram Bot API via curl (GET)."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/{method}"
    if params:
        query = "&".join(f"{k}={v}" for k, v in params.items())
        url = f"{url}?{query}"
    
    cmd = ["curl", "-s", url]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return json.loads(result.stdout)
    except Exception as e:
        return {"ok": False, "error": str(e)}


def set_bot_name():
    result = curl_api("setMyName", {"name": FLUX_NAME})
    return result.get("ok", False)


def set_bot_description():
    result = curl_api("setMyDescription", {"description": FLUX_DESCRIPTION})
    return result.get("ok", False)


def set_bot_short_description():
    result = curl_api("setMyShortDescription", {"short_description": FLUX_SHORT_DESCRIPTION})
    return result.get("ok", False)


def set_bot_commands():
    result = curl_api("setMyCommands", {"commands": FLUX_COMMANDS})
    return result.get("ok", False)


def set_channel_title():
    result = curl_api("setChatTitle", {"chat_id": TELEGRAM_CHANNEL_ID, "title": FLUX_CHANNEL_TITLE})
    return result.get("ok", False)


def set_channel_description():
    result = curl_api("setChatDescription", {
        "chat_id": TELEGRAM_CHANNEL_ID,
        "description": FLUX_CHANNEL_DESCRIPTION
    })
    return result.get("ok", False)


def set_channel_avatar():
    """Set channel profile photo using curl."""
    if not LOGO_PATH.exists():
        return False
    
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/setChatPhoto"
    cmd = [
        "curl", "-s", "-X", "POST", url,
        "-F", f"chat_id={TELEGRAM_CHANNEL_ID}",
        "-F", f"photo=@{LOGO_PATH}"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        data = json.loads(result.stdout)
        return data.get("ok", False)
    except Exception as e:
        return False


def test_publish():
    """Send a test message to the channel."""
    result = curl_api("sendMessage", {
        "chat_id": TELEGRAM_CHANNEL_ID,
        "text": (
            "<b>FLUX — Trading Intelligence</b>\n\n"
            "Channel configured. DEMO/PAPER mode. Live trading disabled.\n\n"
            "Flux is an autonomous quantitative trading and market-intelligence system. "
            "It continuously analyzes supported markets, identifies qualified opportunities, "
            "monitors every prediction, and applies risk controls before any execution."
        ),
        "parse_mode": "HTML"
    })
    return result.get("ok", False)


def verify_bot():
    """Verify bot identity."""
    result = curl_api_get("getMe")
    if result.get("ok"):
        return {
            "ok": True,
            "username": result.get("result", {}).get("username", ""),
            "name": result.get("result", {}).get("first_name", ""),
            "id": result.get("result", {}).get("id", ""),
        }
    return {"ok": False}


def verify_channel():
    """Verify channel identity."""
    result = curl_api_get("getChat", {"chat_id": TELEGRAM_CHANNEL_ID})
    if result.get("ok"):
        return {
            "ok": True,
            "title": result.get("result", {}).get("title", ""),
            "type": result.get("result", {}).get("type", ""),
            "description": result.get("result", {}).get("description", ""),
        }
    return {"ok": False}


def main():
    print("=" * 60)
    print("Flux Telegram Branding")
    print("=" * 60)
    print()

    # Verify current state
    print("VERIFICATION:")
    bot = verify_bot()
    if bot["ok"]:
        print(f"  Bot username: @{bot['username']}")
        print(f"  Bot name: {bot['name']}")
    else:
        print("  Bot verification FAILED")
    
    channel = verify_channel()
    if channel["ok"]:
        print(f"  Channel title: {channel['title']}")
        print(f"  Channel type: {channel['type']}")
    else:
        print("  Channel verification FAILED")
    print()

    # Bot branding
    print("BOT BRANDING:")
    
    print("  Setting bot name...", end=" ")
    print("SUCCESS" if set_bot_name() else "FAILED")
    
    print("  Setting bot description...", end=" ")
    print("SUCCESS" if set_bot_description() else "FAILED")
    
    print("  Setting bot short description...", end=" ")
    print("SUCCESS" if set_bot_short_description() else "FAILED")
    
    print("  Setting bot commands...", end=" ")
    print("SUCCESS" if set_bot_commands() else "FAILED")
    
    print("  Setting bot avatar...", end=" ")
    print("MANUAL ACTION REQUIRED (via @BotFather)")
    
    print()

    # Channel branding
    print("CHANNEL BRANDING:")
    
    print("  Setting channel title...", end=" ")
    print("SUCCESS" if set_channel_title() else "FAILED")
    
    print("  Setting channel description...", end=" ")
    print("SUCCESS" if set_channel_description() else "FAILED")
    
    print("  Setting channel avatar...", end=" ")
    print("SUCCESS" if set_channel_avatar() else "FAILED")
    
    print()

    # Test publish
    print("TEST PUBLISH:")
    print("  Sending test message...", end=" ")
    print("SUCCESS" if test_publish() else "FAILED")
    
    print()
    
    # Final verification
    print("FINAL VERIFICATION:")
    bot = verify_bot()
    if bot["ok"]:
        print(f"  Bot username: @{bot['username']}")
        print(f"  Bot name: {bot['name']}")
    
    channel = verify_channel()
    if channel["ok"]:
        print(f"  Channel title: {channel['title']}")
        print(f"  Channel description: {channel['description'][:50]}...")
    
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
