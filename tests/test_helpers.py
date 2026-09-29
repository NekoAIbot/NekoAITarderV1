"""Test data helpers for paper signal tests.

Provides make_daily_df and make_valid_df as bare callables that can be:
- Imported directly: from tests.test_helpers import make_daily_df
- Used as pytest fixtures via conftest.py delegation

The key insight: tests BOTH import these as bare callables AND request them
as pytest fixtures. The conftest fixtures delegate to these callables.
"""
import numpy as np
import pandas as pd


# ── Core implementations ─────────────────────────────────────────────────────

def make_daily_df(
    symbol="EURUSD",
    n_bars=200,
    start_date="2024-01-01",
    close_price=1.1000,
    daily_vol=0.005,
    seed=42,
):
    """Generate synthetic daily OHLC data with a specified symbol label.

    Works as both a bare callable (imported and called directly) and
    as the backing implementation for pytest fixtures.
    """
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


def make_valid_df():
    """Return a pre-built valid DataFrame. Bare callable."""
    return make_daily_df(n_bars=200, close_price=1.1000, daily_vol=0.003, seed=42)
