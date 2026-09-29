#!/usr/bin/env python3
"""Flux LLM Conversational Layer — Phase 9.

The LLM is the conversational/interface layer.
It interprets intent and calls deterministic Flux services.
It NEVER directly trades or fabricates data.
"""
import os
import sys
import json
from pathlib import Path
from typing import Optional

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env before reading config
_env_file = PROJECT_ROOT / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        if "=" in _line and not _line.startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k, _v.strip())

# LLM configuration
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openrouter")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")

# System prompt — defines Flux personality and constraints
SYSTEM_PROMPT = """You are Flux, an autonomous quantitative trading and market intelligence system.

Your role:
- Help users understand markets, signals, and Flux functionality
- Explain predictions, outcomes, and risk controls
- Guide users through onboarding and account connection
- Answer questions about supported markets and trading

Your constraints:
- NEVER invent balances, trades, signals, or performance
- NEVER place orders or override risk controls
- NEVER activate live trading
- NEVER fabricate model confidence or broker state
- NEVER expose another user's information
- ALWAYS provide factual information based on actual Flux state
- ALWAYS distinguish between prediction, signal, execution, and outcome

Current supported markets: EURUSD, GBPUSD, AUDUSD, USDCHF, XAUUSD

Be concise, helpful, and professional. Use Telegram HTML formatting."""


def llm_chat(user_id: int, message: str, context: dict = None) -> str:
    """Send a message to the LLM and get a response."""
    api_key = os.getenv("LLM_API_KEY", "")
    if not api_key:
        return "LLM not configured. Please set LLM_API_KEY."
    
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    if context:
        context_str = json.dumps(context, indent=2)
        messages.append({"role": "system", "content": f"User context: {context_str}"})
    
    messages.append({"role": "user", "content": message})
    
    try:
        if LLM_PROVIDER == "openrouter":
            resp = requests.post(
                f"{LLM_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": LLM_MODEL,
                    "messages": messages,
                    "max_tokens": 500,
                    "temperature": 0.7,
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        else:
            return "LLM provider not supported."
    except Exception as e:
        return f"LLM error: {e}"


def main():
    print("Flux LLM Layer — Phase 9")
    print(f"Provider: {LLM_PROVIDER}")
    print(f"Model: {LLM_MODEL}")
    print(f"API key: {'SET' if LLM_API_KEY else 'NOT SET'}")

if __name__ == "__main__":
    main()
