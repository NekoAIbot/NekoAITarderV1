# config.py
import os
from dotenv import load_dotenv
from datetime import datetime, timezone

load_dotenv()


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    cleaned = raw.split("#", 1)[0].strip()
    try:
        return float(cleaned)
    except ValueError:
        return default


# Telegram
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TELEGRAM_CHANNEL_ID = os.getenv("TELEGRAM_CHANNEL_ID")

# MT5
MT5_LOGIN = os.getenv("MT5_LOGIN")
MT5_PASSWORD = os.getenv("MT5_PASSWORD")
MT5_SERVER = os.getenv("MT5_SERVER")
USE_MOCK_MT5 = os.getenv("USE_MOCK_MT5", "false").lower() == "true"

# API Keys
FOREX_API_KEY = os.getenv("FOREX_API_KEY")
TWELVEDATA_API_KEY = os.getenv("TWELVEDATA_API_KEY")
ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY")
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
ECONOMIC_API_KEY = os.getenv("ECONOMIC_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Feature flags
EXHAUSTIVE_SEARCH = os.getenv("EXHAUSTIVE_SEARCH", "false").lower() == "true"
TESTING_MODE = os.getenv("TESTING_MODE", "false").lower() == "true"

# Trading interval
TRADING_INTERVAL_MINUTES = int(os.getenv("TRADING_INTERVAL_MINUTES", "5"))

# Position-sizing
LOT_MIN = _get_float("LOT_MIN", 0.01)
LOT_MAX = _get_float("LOT_MAX", 0.20)
LOT_BASE = _get_float("LOT_BASE", LOT_MIN)
LOT_ADJUST_PERCENT = _get_float("LOT_ADJUST_PERCENT", 10.0)

# SL/TP defaults
SL_AMOUNT = _get_float("SL_AMOUNT", 2.0)
TP_AMOUNT = _get_float("TP_AMOUNT", 3.0)

# Assets
FOREX_MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]
CRYPTO_ASSETS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "ADAUSDT", "DOTUSDT", "XRPUSDT"]


def _require_env(keys, label):
    missing = [k for k in keys if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing {label} configuration: {missing}")


def validate_startup_config():
    mode = os.getenv("TRADING_MODE", "RESEARCH").upper()

    # CRITICAL: Block mock mode in LIVE
    if mode == "LIVE" and USE_MOCK_MT5:
        raise RuntimeError(
            "USE_MOCK_MT5 must be 'false' or unset in TRADING_MODE=LIVE. "
            "Mock data cannot drive live trades."
        )

    if mode == "LIVE":
        _require_env(
            ["MT5_LOGIN", "MT5_PASSWORD", "MT5_SERVER"],
            "LIVE MT5",
        )
        _require_env(
            ["TWELVEDATA_API_KEY", "ALPHAVANTAGE_API_KEY", "FOREX_API_KEY"],
            "LIVE market-data provider",
        )
        _require_env(
            ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"],
            "LIVE Telegram notification",
        )
    elif mode in {"PAPER", "MOCK"}:
        _require_env(
            ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"],
            "PAPER/MOCK Telegram notification",
        )


def get_today_symbols():
    """
    Weekdays: trade forex; weekends: trade crypto.
    """
    weekday = datetime.now(timezone.utc).weekday()
    return FOREX_MAJORS if weekday < 5 else CRYPTO_ASSETS
