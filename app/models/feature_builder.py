# app/models/feature_builder.py
"""DEPRECATED — DO NOT USE FOR PRODUCTION INFERENCE.

This module produces a 13-feature schema that is INCOMPATIBLE with
the verified production model bundle (models/production/fx_regime_models.joblib).

The canonical 19-feature schema lives in: app/models/features.py

All production inference and training MUST use app.models.features instead.

Old schema (WRONG for production): 13 features
  ret1, ret3, ma5, ma20, ma_diff, rsi, atr, adx, bb_width,
  macd, macd_hist, obv, sentiment

Correct schema for production: 19 features
  open, high, low, close, volume,
  ret_1, ret_3, ret_12, ema_8, ema_21, ema_spread,
  atr, atr_pct, vol_regime, hour_sin, hour_cos,
  dow_sin, dow_cos, cs_momentum
"""

import pandas as pd
import numpy as np

# Canonical feature names (always 13 features, no conditional logic)
FEATURE_NAMES = [
    "ret1", "ret3", "ma5", "ma20", "ma_diff",
    "rsi", "atr", "adx", "bb_width",
    "macd", "macd_hist", "obv", "sentiment"
]

# Lookback window required for all features to be valid
MIN_LOOKBACK = 26  # EMA26 is the longest window used


def build_features(df: pd.DataFrame, news) -> pd.DataFrame:
    """
    Compute canonical 13 technical features.

    Args:
        df: DataFrame with columns: open, high, low, close, volume
        news: scalar float or pd.Series aligned to df.index

    Returns:
        DataFrame with 13 feature columns. Rows with NaN are dropped.
    """
    X = df.copy()

    # 1) Returns
    X["ret1"] = X["close"].pct_change(1)
    X["ret3"] = X["close"].pct_change(3)

    # 2) Moving averages
    X["ma5"] = X["close"].rolling(5).mean()
    X["ma20"] = X["close"].rolling(20).mean()
    X["ma_diff"] = X["ma5"] - X["ma20"]

    # 3) RSI(14) — with epsilon guard
    delta = X["close"].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    rs = up.rolling(14).mean() / down.rolling(14).mean().clip(lower=1e-10)
    X["rsi"] = 100 - (100 / (1 + rs))

    # 4) ATR(14)
    tr = pd.concat([
        X["high"] - X["low"],
        (X["high"] - X["close"].shift()).abs(),
        (X["low"] - X["close"].shift()).abs()
    ], axis=1).max(axis=1)
    X["atr"] = tr.rolling(14).mean()

    # 5) ADX(14) — with epsilon guard
    upm = X["high"] - X["high"].shift()
    downm = X["low"].shift() - X["low"]
    plus_dm = np.where((upm > downm) & (upm > 0), upm, 0.0)
    minus_dm = np.where((downm > upm) & (downm > 0), downm, 0.0)

    atr_safe = X["atr"].clip(lower=1e-10)
    plus_di = 100 * pd.Series(plus_dm, index=X.index).rolling(14).mean() / atr_safe
    minus_di = 100 * pd.Series(minus_dm, index=X.index).rolling(14).mean() / atr_safe

    di_sum = (plus_di + minus_di).clip(lower=1e-10)
    dx = 100 * (abs(plus_di - minus_di) / di_sum).replace([np.inf, -np.inf], 0)
    X["adx"] = dx.rolling(14).mean()

    # 6) Bollinger Band width
    mb = X["close"].rolling(20).mean()
    sd = X["close"].rolling(20).std()
    mb_safe = mb.clip(lower=1e-10)
    X["bb_width"] = ((mb + 2 * sd) - (mb - 2 * sd)) / mb_safe

    # 7) MACD
    ema12 = X["close"].ewm(span=12, adjust=False).mean()
    ema26 = X["close"].ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig_line = macd.ewm(span=9, adjust=False).mean()
    X["macd"] = macd
    X["macd_hist"] = macd - sig_line

    # 8) OBV
    X["obv"] = (np.sign(X["close"].diff()) * X["volume"].fillna(0)).cumsum()

    # 9) Sentiment
    if isinstance(news, pd.Series):
        news_aligned = news.reindex(X.index).fillna(0.0)
        X["sentiment"] = news_aligned.values
    else:
        X["sentiment"] = float(news)

    # Drop NaN rows and return canonical features
    return X.dropna()[FEATURE_NAMES]
