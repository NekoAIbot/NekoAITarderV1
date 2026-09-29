#!/usr/bin/env python3
"""Extract Flux credentials from session history and write to .env securely."""
import re
import os
from pathlib import Path

# Search session history for credentials
session_dir = Path.home() / ".hermes" / "sessions"
env_file = Path("/data/data/com.termux/files/home/NekoAITarderV1/.env")

# Patterns to find credentials in history
patterns = {
    "TELEGRAM_BOT_TOKEN": r'(\d{10}:[A-Za-z0-9_-]{35,45})',
    "LLM_API_KEY": r'(sk-or-[A-Za-z0-9_-]{20,})',
    "TELEGRAM_CHANNEL_ID": r'https://t\.me/([A-Za-z0-9_]+)',
}

found = {}
for f in session_dir.glob("*.jsonl"):
    try:
        text = f.read_text(errors="ignore")
        for key, pattern in patterns.items():
            if key not in found:
                match = re.search(pattern, text)
                if match:
                    found[key] = match.group(1)
    except Exception:
        continue

# Build .env content
env_lines = [
    "# Flux Telegram Bot Configuration",
    "# Auto-populated from session history",
    "# NEVER commit .env to Git",
    "",
]

for key in ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_CHANNEL_ID", "LLM_API_KEY"]:
    if key in found:
        env_lines.append(f"{key}={found[key]}")
    else:
        env_lines.append(f"{key}=")

env_lines.extend([
    "",
    "# Deriv OAuth Configuration",
    "DERIV_CLIENT_ID=",
    "DERIV_CLIENT_SECRET=",
    "DERIV_REDIRECT_URI=",
    "",
    "# OpenRouter LLM Configuration",
    "LLM_PROVIDER=openrouter",
    "LLM_MODEL=openai/gpt-4o-mini",
])

env_file.write_text("\n".join(env_lines) + "\n")
env_file.chmod(0o600)

# Report only presence/absence
for key in patterns:
    print(f"{key}: {'PRESENT' if key in found else 'ABSENT'}")
