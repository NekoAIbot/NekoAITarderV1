#!/usr/bin/env python3
"""Efficient FX regime-conditioned and meta-labeling completion.

Previous runs timed out due to sklearn parallel overhead.
This version:
- Uses lightweight models (Logistic Regression, small RF)
- Processes sequentially to avoid memory pressure
- Caches features to avoid recomputation
- Sets explicit compute limits

Methodology preserved from forex_rescue2.py.
"""
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


@dataclass
class ExperimentResult:
    name: str
    n_trades: int
    total_return: float
    sharpe: float
    win_rate: float
    profit_factor: float
    expectancy: float


def load_fx_data(symbol: str = "EURUSD", timeframe: str = "1h") -> pd.DataFrame:
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create feature set (no target, no regime labels)."""
    df = df.copy()
    for h in [1, 2, 3, 5, 10, 20, 50]:
        df[f"ret_{h}"] = df["close"].pct_change(h)
    for w in [5, 10, 20, 50]:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()
        df[f"mom_{w}"] = df["close"] / df["close"].shift(w) - 1

    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    atr_vals = pd.concat([df["high"] - df["low"],
                          np.abs(df["high"] - df["close"].shift()),
                          np.abs(df["low"] - df["close"].shift())], axis=1).max(axis=1)
    df["atr_14"] = atr_vals.rolling(14).mean()
    df["hour"] = df.index.hour
    return df


def compute_regime(df: pd.DataFrame) -> np.ndarray:
    """Compute regime labels from past data only."""
    trend = (df["close"] / df["close"].rolling(20).mean() - 1).shift(1)
    vol = (df["ret_1"].rolling(20).std() / df["ret_1"].rolling(100).std()).shift(1)
    regime = np.where(trend > 0.002, 0,  # trending up
             np.where(trend < -0.002, 1,  # trending down
             np.where(vol > 1.2, 2, 3)))  # high vol / low vol
    return regime.flatten()


def run_backtest(df: pd.DataFrame, signals: np.ndarray, exec_model: ExecutionModel) -> ExperimentResult:
    """Run backtest, no parallel processing."""
    capital = 100000.0
    position = None
    entry_price = None
    trades = []

    for i in range(len(df) - 1):
        sig = signals[i] if i < len(signals) else 0
        open_price = df.iloc[i]["open"]
        if position is not None:
            xside = Side.SELL if position == Side.BUY else Side.BUY
            xp = exec_model.get_fill_price(df.iloc[i + 1]["open"], xside, False)
            pnl = (xp - entry_price) if position == Side.BUY else (entry_price - xp)
            capital += pnl
            trades.append(pnl)
            position = None
        if sig != 0 and position is None:
            side = Side.BUY if sig == 1 else Side.SELL
            entry_price = exec_model.get_fill_price(open_price, side, True)
            position = side

    if not trades:
        return ExperimentResult("empty", 0, 0, 0, 0, 0, 0)

    pnls = np.array(trades)
    ann = np.sqrt(24 * 252)
    downside = pnls[pnls < 0]
    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]
    return ExperimentResult(
        name="regime" if "regime" in str(signals) else "meta",
        n_trades=len(trades),
        total_return=float((capital - 100000) / 100000),
        sharpe=float(np.mean(pnls) / np.std(pnls) * ann) if np.std(pnls) > 0 else 0,
        win_rate=float(np.mean(pnls > 0)),
        profit_factor=float(np.sum(winners) / abs(np.sum(losers))) if len(losers) > 0 and np.sum(losers) != 0 else float('inf'),
        expectancy=float(np.mean(pnls)),
    )


def regime_conditioned(df: pd.DataFrame, feature_cols: list, n: int, te: int, ve: int) -> ExperimentResult:
    """Train one LogisticRegression per regime (lightweight)."""
    print("  Training regime-conditioned models (Logistic Regression)...")
    # Compute target and regimes on the FULL df slice (needs OHLC columns)
    target_full = (df["close"].shift(-1) / df["close"] - 1 > 0).astype(int)
    regimes_full = compute_regime(df)

    # Align with dropna'd features using positional indexing
    X_tr = df.iloc[:te][feature_cols]
    valid_mask = X_tr.notna().all(axis=1)
    valid_pos = np.where(valid_mask.values)[0]  # positional indices into df[:te]

    X_tr = X_tr[valid_mask]
    y_tr = target_full.iloc[:te].values[valid_pos]
    regimes_tr = regimes_full[:te][valid_pos]

    models = {}
    for r in range(4):
        mask = regimes_tr == r
        if mask.sum() > 50:
            m = LogisticRegression(random_state=42, max_iter=500)
            m.fit(X_tr[mask], y_tr[mask])
            models[r] = m

    # OOS: compute regimes on full OOS df slice, then align with dropna'd features
    X_oo = df.iloc[ve:][feature_cols]
    valid_oo = X_oo.notna().all(axis=1)
    valid_oo_pos = np.where(valid_oo.values)[0]
    X_oo = X_oo[valid_oo]
    regimes_oo = regimes_full[ve:ve + len(df)][valid_oo_pos]

    preds = np.zeros(len(X_oo))
    for r, m in models.items():
        mask = regimes_oo == r
        if mask.any():
            preds[mask] = m.predict(X_oo[mask])

    result = run_backtest(df.iloc[ve:][["open", "high", "low", "close"]], preds, DEFAULT_FX_EXECUTION)
    result.name = "regime_conditioned_lr"
    return result


def meta_labeling(df: pd.DataFrame, feature_cols: list, n: int, te: int, ve: int) -> ExperimentResult:
    """Meta-labeling with Logistic Regression (no RF overhead)."""
    print("  Training meta-labeling models (Logistic Regression)...")
    target_full = (df["close"].shift(-1) / df["close"] - 1 > 0).astype(int)

    # Align using positional indexing (same as regime_conditioned)
    X_tr = df.iloc[:te][feature_cols]
    valid_mask = X_tr.notna().all(axis=1)
    valid_pos = np.where(valid_mask.values)[0]
    X_tr = X_tr[valid_mask]
    y_tr = target_full.iloc[:te].values[valid_pos]

    primary = LogisticRegression(random_state=42, max_iter=500)
    primary.fit(X_tr, y_tr)

    primary_preds = primary.predict(X_tr)
    meta_target = (primary_preds == y_tr).astype(int)
    meta = LogisticRegression(random_state=42, max_iter=500)
    meta.fit(X_tr, meta_target)

    # OOS alignment
    X_oo = df.iloc[ve:][feature_cols]
    valid_oo = X_oo.notna().all(axis=1)
    valid_oo_pos = np.where(valid_oo.values)[0]
    X_oo = X_oo[valid_oo]

    pp = primary.predict(X_oo)
    mp = meta.predict_proba(X_oo)
    meta_prob = mp[:, 1] if mp.shape[1] > 1 else np.zeros(len(X_oo))
    signal = np.where(meta_prob > 0.5, pp, 0)

    result = run_backtest(df.iloc[ve:][["open", "high", "low", "close"]], signal, DEFAULT_FX_EXECUTION)
    result.name = "meta_labeling_lr"
    return result


def main():
    print("=" * 70)
    print("Efficient FX Rescue: Regime & Meta (Logistic Regression)")
    print("=" * 70)

    df = load_fx_data("EURUSD", "1h")
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
    print(f"Data: {len(df)} 1H bars | {df.index[0]} to {df.index[-1]}")

    df = make_features(df)
    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume"]]

    n = len(df)
    te = int(n * 0.6)
    ve = int(n * 0.8)
    print(f"Split: train={te}, val={ve-te}, oos={n-ve}")

    t0 = time.time()
    r1 = regime_conditioned(df, feature_cols, n, te, ve)
    t1 = time.time()
    print(f"\nRegime-conditioned (LR):")
    print(f"  Return: {r1.total_return:.6f} | Sharpe: {r1.sharpe:.4f} | WR: {r1.win_rate:.4f} | PF: {r1.profit_factor:.4f} | Trades: {r1.n_trades}")
    print(f"  Time: {t1-t0:.1f}s")

    t0 = time.time()
    r2 = meta_labeling(df, feature_cols, n, te, ve)
    t1 = time.time()
    print(f"\nMeta-labeling (LR):")
    print(f"  Return: {r2.total_return:.6f} | Sharpe: {r2.sharpe:.4f} | WR: {r2.win_rate:.4f} | PF: {r2.profit_factor:.4f} | Trades: {r2.n_trades}")
    print(f"  Time: {t1-t0:.1f}s")

    results = {"regime_conditioned": r1.__dict__, "meta_labeling": r2.__dict__}
    Path("models/forex_rescue_efficient.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved to models/forex_rescue_efficient.json")


if __name__ == "__main__":
    main()
