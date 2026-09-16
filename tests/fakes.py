"""Synthetic market data fixtures for research and tests only.

These helpers are explicitly isolated from the live trading path.
Production code must never import from tests/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_ohlcv(
    symbol: str = "SYNTH",
    timeframe: str = "1m",
    limit: int = 1000,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Return a DataFrame with random-but-realistic OHLCV values.

    This function exists solely for unit tests and offline research.
    It is NOT used by app/market_data.py in the live path.
    """
    if seed is not None:
        np.random.seed(seed)

    end = pd.Timestamp.utcnow().floor("min")
    freq_map = {
        "1m": "1min",
        "5m": "5min",
        "15m": "15min",
        "30m": "30min",
        "1h": "1h",
        "4h": "4h",
        "1d": "1d",
    }
    freq = freq_map.get(timeframe, "1min")
    idx = pd.date_range(end=end, periods=limit, freq=freq)

    close = np.cumsum(np.random.randn(limit)) + 100.0
    high = close + np.random.rand(limit) * 0.5
    low = close - np.random.rand(limit) * 0.5
    open_ = close + np.random.randn(limit) * 0.2
    volume = np.random.randint(1, 1000, size=limit).astype(float)

    df = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=idx,
    )
    df.index.name = "datetime"
    return df
