# app/models/features.py
"""Canonical feature pipeline for Flux production model.

This is the SINGLE authoritative implementation of the 19 features
expected by models/production/fx_regime_models.joblib (XGBRegressor).

Source: scripts/production_train.py — build_features() + cs_momentum.
Both training and inference MUST use this module. Do NOT use
app/models/feature_builder.py (wrong 13-feature schema).

Features (19 total):
  RAW (5):   open, high, low, close, volume
  ENGINEERED (14): ret_1, ret_3, ret_12, ema_8, ema_21, ema_spread,
                   atr, atr_pct, vol_regime, hour_sin, hour_cos,
                   dow_sin, dow_cos, cs_momentum

Regime logic (volatility percentile):
  0 = low volatility  (pct <= 0.33)
  1 = medium volatility (0.33 < pct <= 0.66)
  2 = high volatility (pct > 0.66)
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Canonical feature names — MUST match the production model bundle exactly
# ---------------------------------------------------------------------------

RAW_FEATURES = ["open", "high", "low", "close", "volume"]

ENGINEERED_FEATURES = [
    "ret_1",
    "ret_3",
    "ret_12",
    "ema_8",
    "ema_21",
    "ema_spread",
    "atr",
    "atr_pct",
    "vol_regime",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "cs_momentum",
]

FEATURE_NAMES = RAW_FEATURES + ENGINEERED_FEATURES

# Longest rolling window used: vol_regime needs rolling(500).rank()
# plus build_features needs ret_12 (12-bar), ema_21, atr(14).
# cs_momentum needs the full panel.
MIN_LOOKBACK = 500


def _pd():
    """Lazy import of pandas — only when a pandas-based function is called."""
    import pandas as pd
    return pd


# ---------------------------------------------------------------------------
# Core feature builder (single symbol)
# ---------------------------------------------------------------------------

def build_features(df):
    """Compute the 14 engineered features for a single symbol.

    Args:
        df: DataFrame with columns open/high/low/close/volume and a DatetimeIndex.

    Returns:
        DataFrame with the same index, containing RAW_FEATURES + ENGINEERED_FEATURES
        (cs_momentum will be NaN — fill it via compute_cs_momentum() on a panel).

    Raises:
        ValueError: if required columns are missing or index is not DatetimeIndex.
    """
    pd = _pd()
    _validate_ohlcv(df)

    x = df[RAW_FEATURES].copy()

    # -- Returns -----------------------------------------------------------
    x["ret_1"] = x["close"].pct_change()
    x["ret_3"] = x["close"].pct_change(3)
    x["ret_12"] = x["close"].pct_change(12)

    # -- Trend: EMAs -------------------------------------------------------
    x["ema_8"] = x["close"].ewm(span=8, adjust=False).mean()
    x["ema_21"] = x["close"].ewm(span=21, adjust=False).mean()
    x["ema_spread"] = (x["ema_8"] - x["ema_21"]) / x["close"]

    # -- Volatility: ATR ---------------------------------------------------
    tr = pd.concat(
        [
            (x["high"] - x["low"]).abs(),
            (x["high"] - x["close"].shift()).abs(),
            (x["low"] - x["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    x["atr"] = tr.rolling(14).mean()
    x["atr_pct"] = x["atr"] / x["close"]

    # -- Volatility regime -------------------------------------------------
    vol = x["ret_1"].rolling(200).std()
    pct = vol.rolling(500).rank(pct=True)
    x["vol_regime"] = pd.cut(
        pct,
        bins=[0.0, 0.33, 0.66, 1.0],
        labels=[0, 1, 2],
    ).astype(float)

    # -- Cyclical time encoding --------------------------------------------
    hour = x.index.hour
    x["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    x["dow_sin"] = np.sin(2 * np.pi * x.index.dayofweek / 7)
    x["dow_cos"] = np.cos(2 * np.pi * x.index.dayofweek / 7)

    # cs_momentum is set to NaN here — fill via compute_cs_momentum() on a panel
    x["cs_momentum"] = np.nan

    # Replace inf with NaN (matches production_train.py line 117)
    x = x.replace([np.inf, -np.inf], np.nan)

    return x


def _ret_ok(x):
    """Quick check: does x have enough rows for ret_12 to be non-NaN at the end?"""
    close = x["close"]
    if len(close) < 13:
        return False
    # ret_12 needs 12 bars, plus we need the current row
    return not np.isnan(close.pct_change(12).iloc[-1])


# ---------------------------------------------------------------------------
# Cross-sectional momentum (panel-level)
# ---------------------------------------------------------------------------

def compute_cs_momentum(panel):
    """Compute cross-sectional rank of ret_3 across all symbols at each timestamp.

    Matches production_train.py: panel.groupby(panel.index)[\"ret_3\"].rank(pct=True)

    Args:
        panel: DataFrame with a MultiIndex or regular Index, must contain 'ret_3' column
               and ideally a 'symbol' column for clarity (but rank is across all rows
               sharing the same index value).

    Returns:
        Series with same index as panel, values in [0, 1].
    """
    pd = _pd()
    if "ret_3" not in panel.columns:
        raise ValueError("panel must contain 'ret_3' column for cs_momentum")
    return panel.groupby(panel.index)["ret_3"].rank(pct=True)


# ---------------------------------------------------------------------------
# Regime detection
# ---------------------------------------------------------------------------

def detect_regime(df):
    """Detect numeric volatility regime (0, 1, or 2) from price series.

    Uses the EXACT same calculation as production_train.py:
        ret = close.pct_change()
        vol = ret.rolling(200).std()
        pct = vol.rolling(500).rank(pct=True)
        regime = pd.cut(pct, bins=[0, 0.33, 0.66, 1.0], labels=[0, 1, 2])

    Args:
        df: DataFrame with 'close' column and DatetimeIndex.

    Returns:
        int: 0 (low vol), 1 (medium vol), or 2 (high vol).

    Raises:
        ValueError: if regime cannot be determined (insufficient data, NaN).
    """
    pd = _pd()
    _validate_ohlcv(df)

    ret = df["close"].pct_change()
    vol = ret.rolling(200).std()
    pct = vol.rolling(500).rank(pct=True)
    regime_series = pd.cut(
        pct,
        bins=[0.0, 0.33, 0.66, 1.0],
        labels=[0, 1, 2],
    ).astype(float)

    last = regime_series.iloc[-1]
    if pd.isna(last):
        raise ValueError(
            f"Cannot determine regime: insufficient data. "
            f"Need at least {MIN_LOOKBACK} rows with valid close prices."
        )
    return int(last)


# ---------------------------------------------------------------------------
# Feature validation
# ---------------------------------------------------------------------------

def _validate_ohlcv(df):
    """Raise ValueError if df is missing required OHLCV data."""
    if df is None or df.empty:
        raise ValueError("DataFrame is empty or None")
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {sorted(missing)}")
    pd = _pd()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex")


def validate_features(df):
    """Validate that a DataFrame contains all 19 canonical features.

    Returns:
        (ok, missing_features, reason)
    """
    if df is None or df.empty:
        return False, FEATURE_NAMES.copy(), "DataFrame is empty or None"
    missing = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing:
        return False, missing, f"Missing required features: {missing}"
    return True, [], ""


# ---------------------------------------------------------------------------
# Panel builder — combines single-symbol features into a cross-sectional panel
# ---------------------------------------------------------------------------

def build_panel(symbol_data):
    """Build a cross-sectional panel with all 19 features for multiple symbols.

    This is the canonical way to prepare data for cs_momentum computation
    and matches how production_train.py:assemble_panel() works.

    Args:
        symbol_data: dict mapping symbol name -> OHLCV DataFrame (with DatetimeIndex).

    Returns:
        DataFrame with columns: symbol + all FEATURE_NAMES.
        Indexed by timestamp, with a 'symbol' column for identifying rows.
    """
    pd = _pd()
    rows = []
    for sym, df in symbol_data.items():
        _validate_ohlcv(df)
        feat = build_features(df)
        feat["symbol"] = sym
        rows.append(feat)

    if not rows:
        raise ValueError("No symbol data provided")

    panel = pd.concat(rows).sort_index()
    panel["cs_momentum"] = compute_cs_momentum(panel)
    panel = panel.replace([np.inf, -np.inf], np.nan)

    return panel


def model_features_from_panel(panel):
    """Return the feature list that should be passed to model.predict().

    This mirrors production_train.py:191:
        features = [c for c in panel.columns if c not in {"target_return", "symbol"}]

    Returns the 19 canonical feature names (assumes panel has the standard columns).
    """
    exclude = {"target_return", "symbol"}
    return [c for c in panel.columns if c not in exclude]


# ---------------------------------------------------------------------------
# Convenience: build features for a single symbol WITH cs_momentum via panel
# ---------------------------------------------------------------------------

def build_features_with_cs(df, other_symbols_data=None):
    """Build features for a single symbol, computing cs_momentum from a panel.

    If other_symbols_data is provided, it is combined with df to form a panel
    for cross-sectional momentum computation. Otherwise cs_momentum is NaN.

    Args:
        df: OHLCV DataFrame for the primary symbol.
        other_symbols_data: optional dict of other symbols' OHLCV data.

    Returns:
        DataFrame with all 19 FEATURE_NAMES for the primary symbol only.
    """
    _validate_ohlcv(df)

    if other_symbols_data:
        panel = build_panel({"primary": df, **other_symbols_data})
        # Extract just the primary symbol's rows
        if "symbol" in panel.columns:
            primary_rows = panel[panel["symbol"] == "primary"]
        else:
            primary_rows = panel.iloc[: len(df)]
        # Re-index to match original df index
        result = primary_rows.reindex(df.index)
    else:
        result = build_features(df)

    return result
