"""Conftest for paper signal tests."""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from datetime import datetime, timezone, timedelta

sys_path = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, sys_path)


# ── Core implementations ──────────────────────────────────────────────────────

def _make_daily_df(
    symbol="EURUSD",
    n_bars=200,
    start_date=None,
    close_price=1.1000,
    daily_vol=0.005,
    seed=42,
):
    """Generate synthetic daily OHLC data.
    
    If start_date is None, uses 200 days ago (ensures freshness for quality gate).
    """
    if start_date is None:
        # Recent data: end at today's midnight UTC, go back n_bars days
        end_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        dates = pd.date_range(end=end_date, periods=n_bars, freq="D")
    else:
        dates = pd.date_range(start=start_date, periods=n_bars, freq="D")
    dates = dates.tz_localize("UTC")
    rng = np.random.default_rng(seed)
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


def _make_valid_df():
    """Return a pre-built valid DataFrame with last bar = now."""
    return _make_daily_df(n_bars=200, close_price=1.1000, daily_vol=0.003, seed=42)


# ── Pytest fixtures (return callables) ───────────────────────────────────────
# Tests that request these fixtures get the bare callable, then call it.
# This matches what ALL tests expect: make_daily_df(n_bars=30), make_valid_df().

@pytest.fixture(name="make_daily_df")
def _make_daily_df_fixture():
    """Fixture returning the bare callable. Tests call it: make_daily_df(n_bars=30)."""
    return _make_daily_df


@pytest.fixture(name="make_valid_df")
def _make_valid_df_fixture():
    """Fixture returning the bare callable. Tests call it: make_valid_df()."""
    return _make_valid_df


# ── Module-level callables (for: from tests.conftest import make_daily_df) ───

make_daily_df = _make_daily_df
make_valid_df = _make_valid_df
