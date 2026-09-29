#!/usr/bin/env python3
"""Extract Flux credentials from session history and write to .env securely."""
import re
from pathlib import Path

session_dir = Path.home() / ".hermes" / "sessions"
env_file = Path("/data/data/com.termux/files/home/NekoAITarderV1/.env")

# Patterns
patterns = {
    "TELEGRAM_BOT_TOKEN": r'Telegram Bot Token:\s*\n([^\n]+)',
    "LLM_API_KEY": r'sk-or-[A-Za-z0-9_-]{20,}',
    "TELEGRAM_CHANNEL_USERNAME": r'https://t\.me/([A-Za-z0-9_]+)',
}

found = {}
for f in session_dir.glob("*.json"):
    try:
        text = f.read_text(errors="ignore")
        for key, pattern in patterns.items():
            if key not in found:
                match = re.search(pattern, text)
                if match:
                    val = match.group(1) if match.groups() else match.group(0)
                    found[key] = val.strip()
    except Exception:
        continue

# Build .env
lines = [
    "# Flux Configuration",
    "# Auto-populated from session history",
    "# NEVER commit .env to Git",
    "",
]

# Bot token
if "TELEGRAM_BOT_TOKEN" in found:
    lines.append(f"TELEGRAM_BOT_TOKEN={found['TELEGRAM_BOT_TOKEN']}")
else:
    lines.append("TELEGRAM_BOT_TOKEN=")

# Chat ID
lines.append("TELEGRAM_CHAT_ID=")

# Channel
if "TELEGRAM_CHANNEL_USERNAME" in found:
    lines.append(f"TELEGRAM_CHANNEL_ID=@{found['TELEGRAM_CHANNEL_USERNAME']}")
else:
    lines.append("TELEGRAM_CHANNEL_ID=")

lines.extend(["", "# Deriv OAuth", "DERIV_CLIENT_ID=", "DERIV_CLIENT_SECRET=", "DERIV_REDIRECT_URI="])

# LLM
lines.extend(["", "# OpenRouter", "LLM_PROVIDER=openrouter", "LLM_MODEL=openai/gpt-4o-mini"])
if "LLM_API_KEY" in found:
    lines.append(f"LLM_API_KEY={found['LLM_API_KEY']}")
else:
    lines.append("LLM_API_KEY=")

env_file.write_text("\n".join(lines) + "\n")
env_file.chmod(0o600)

# Report presence/absence only
for key in patterns:
    status = "PRESENT" if key in found else "ABSENT"
    print(f"{key}: {status}")
