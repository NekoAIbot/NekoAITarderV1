"""Conftest for paper signal tests."""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys_path = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, sys_path)


def make_daily_df(
    symbol: str = "EURUSD",
    n_bars: int = 200,
    start_date: str = "2024-01-01",
    close_price: float = 1.1000,
    daily_vol: float = 0.005,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic daily OHLC data."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_bars, freq="D")
    returns = rng.normal(0, daily_vol, n_bars)
    close = close_price * np.cumprod(1 + returns)
    open_ = np.concatenate([[close_price], close[:-1]])
    high = np.maximum(open_, close) + rng.uniform(0, daily_vol * close_price, n_bars)
    low = np.minimum(open_, close) - rng.uniform(0, daily_vol * close_price, n_bars)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close},
        index=dates,
    )
    return df


@pytest.fixture
def make_valid_df():
    """Return a callable that produces a pre-built valid DataFrame."""
    return lambda: make_daily_df(n_bars=200, close_price=1.1000, daily_vol=0.003, seed=42)
