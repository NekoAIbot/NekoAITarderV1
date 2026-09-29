#!/usr/bin/env python3
"""Flux Telegram Configuration Validation — checks connectivity without exposing secrets."""
import os
import sys
from pathlib import Path

import requests

# Load .env
env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
TELEGRAM_CHANNEL_ID = os.environ.get("TELEGRAM_CHANNEL_ID", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")

def check_bot_auth():
    """Check if bot token is valid by calling getMe."""
    if not TELEGRAM_BOT_TOKEN:
        return {"status": "SKIPPED", "detail": "No bot token configured"}
    
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getMe"
        resp = requests.get(url, timeout=10)
        data = resp.json()
        if data.get("ok"):
            result = {
                "status": "SUCCESS",
                "bot_username": data.get("result", {}).get("username", "unknown"),
                "bot_id": data.get("result", {}).get("id", "unknown"),
            }
            return result
        else:
            return {"status": "FAILED", "detail": data.get("description", "Unknown error")}
    except Exception as e:
        return {"status": "ERROR", "detail": str(e)}


def check_channel_access():
    """Check if the channel can be accessed."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHANNEL_ID:
        return {"status": "SKIPPED", "detail": "Bot token or channel ID missing"}
    
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getChat"
        resp = requests.get(url, params={"chat_id": TELEGRAM_CHANNEL_ID}, timeout=10)
        data = resp.json()
        if data.get("ok"):
            return {
                "status": "SUCCESS",
                "channel_title": data.get("result", {}).get("title", "unknown"),
                "channel_type": data.get("result", {}).get("type", "unknown"),
            }
        else:
            return {"status": "FAILED", "detail": data.get("description", "Unknown error")}
    except Exception as e:
        return {"status": "ERROR", "detail": str(e)}


def check_bot_in_channel(bot_id=None):
    """Check if bot is a member/admin of the channel."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHANNEL_ID:
        return {"status": "SKIPPED", "detail": "Bot token or channel ID missing"}
    
    if not bot_id:
        return {"status": "SKIPPED", "detail": "Bot ID not available"}
    
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/getChatMember"
        resp = requests.get(url, params={"chat_id": TELEGRAM_CHANNEL_ID, "user_id": bot_id}, timeout=10)
        data = resp.json()
        if data.get("ok"):
            member = data.get("result", {})
            return {
                "status": "SUCCESS",
                "member_status": member.get("status", "unknown"),
                "can_post": member.get("can_post_messages", False),
            }
        else:
            return {"status": "FAILED", "detail": data.get("description", "Unknown error")}
    except Exception as e:
        return {"status": "ERROR", "detail": str(e)}


def main():
    print("=" * 60)
    print("Flux Telegram Configuration Validation")
    print("=" * 60)
    print()
    
    # Configuration status
    print("CONFIGURATION STATUS:")
    print(f"  TELEGRAM_BOT_TOKEN: {'PRESENT' if TELEGRAM_BOT_TOKEN else 'ABSENT'}")
    print(f"  TELEGRAM_CHAT_ID:   {'PRESENT' if TELEGRAM_CHAT_ID else 'ABSENT'}")
    print(f"  TELEGRAM_CHANNEL_ID: {'PRESENT' if TELEGRAM_CHANNEL_ID else 'ABSENT'}")
    print(f"  LLM_API_KEY:         {'PRESENT' if LLM_API_KEY else 'ABSENT'}")
    print()
    
    # .gitignore check
    gitignore = Path(__file__).parent.parent / ".gitignore"
    if gitignore.exists():
        content = gitignore.read_text()
        if ".env" in content:
            print(f"  .env in .gitignore: YES")
        else:
            print(f"  .env in .gitignore: NO (SECURITY RISK)")
    print()
    
    # Bot authentication
    print("TELEGRAM BOT API AUTHENTICATION:")
    auth = check_bot_auth()
    print(f"  Status: {auth['status']}")
    if auth['status'] == 'SUCCESS':
        print(f"  Bot username: @{auth['bot_username']}")
        print(f"  Bot ID: {auth['bot_id']}")
    elif auth['status'] == 'FAILED':
        print(f"  Error: {auth['detail']}")
    print()
    
    # Channel access
    print("CHANNEL ACCESS:")
    channel = check_channel_access()
    print(f"  Status: {channel['status']}")
    if channel['status'] == 'SUCCESS':
        print(f"  Channel title: {channel['channel_title']}")
        print(f"  Channel type: {channel['channel_type']}")
    elif channel['status'] == 'FAILED':
        print(f"  Error: {channel['detail']}")
    print()
    
    # Bot in channel
    print("BOT IN CHANNEL:")
    bot_id = auth.get('bot_id') if auth['status'] == 'SUCCESS' else None
    member = check_bot_in_channel(bot_id)
    print(f"  Status: {member['status']}")
    if member['status'] == 'SUCCESS':
        print(f"  Member status: {member['member_status']}")
        print(f"  Can post messages: {member['can_post']}")
    elif member['status'] == 'FAILED':
        print(f"  Error: {member['detail']}")
    print()
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    
    bot_ready = auth['status'] == 'SUCCESS'
    channel_ready = channel['status'] == 'SUCCESS'
    can_publish = (
        member['status'] == 'SUCCESS' 
        and member.get('can_post', False)
    )
    
    # Determine branding capability
    branding_ready = bot_ready
    
    print(f"  Telegram Bot API authentication: {'SUCCESS' if bot_ready else 'BLOCKED'}")
    print(f"  Bot identity readable: {'YES' if bot_ready else 'NO'}")
    print(f"  Channel accessible: {'YES' if channel_ready else 'NO'}")
    print(f"  Bot can publish to channel: {'YES' if can_publish else 'NO'}")
    print(f"  Branding can be applied: {'YES' if branding_ready else 'NO'}")
    print()
    
    if not bot_ready:
        print("BLOCKER: Telegram bot token is required for authentication.")
        print("The bot token is ABSENT from all secure storage locations.")
        print("It must be provided via the secure .env mechanism.")
        print()
        print("Remaining work that requires bot token:")
        print("  - Bot identity verification")
        print("  - Channel access verification")
        print("  - Publishing to channel")
        print("  - Applying branding (bot avatar)")
        print("  - Live bot testing")
    
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
