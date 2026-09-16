#!/usr/bin/env python3
"""Forex rescue: regime-conditioned and meta-labeling approaches."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_fx_data(symbol: str = "EURUSD", timeframe: str = "1h") -> pd.DataFrame:
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for h in [1, 2, 3, 5, 10, 20, 50]:
        df[f"ret_{h}"] = df["close"].pct_change(h)
    for w in [10, 20, 50]:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()
        df[f"mom_{w}"] = df["close"] / df["close"].shift(w) - 1
    tr = pd.concat([df["high"] - df["low"],
                    np.abs(df["high"] - df["close"].shift()),
                    np.abs(df["low"] - df["close"].shift())], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    # Regime labels (computed from PAST data only)
    df["trend_strength"] = (df["close"] / df["close"].rolling(20).mean() - 1).shift(1)
    df["vol_regime"] = (df["vol_20"] / df["vol_20"].rolling(100).median()).shift(1)
    df["regime"] = np.where(
        df["trend_strength"] > 0.002, "trend_up",
        np.where(df["trend_strength"] < -0.002, "trend_down",
                 np.where(df["vol_regime"] > 1.5, "high_vol", "ranging")))
    return df


def run_backtest(df: pd.DataFrame, signals: np.ndarray, execution_model: ExecutionModel) -> dict:
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    for i in range(len(df) - 1):
        signal = signals[i] if i < len(signals) else 0
        open_price = df.iloc[i]["open"]
        if position is not None:
            exit_mid = df.iloc[i + 1]["open"]
            exit_side = Side.SELL if position == Side.BUY else Side.BUY
            exit_price = execution_model.get_fill_price(exit_mid, exit_side, is_entry=False)
            pnl = (exit_price - entry_price) * 1.0 if position == Side.BUY else (entry_price - exit_price) * 1.0
            capital += pnl
            trades.append(pnl)
            position = None
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = execution_model.get_fill_price(open_price, side, is_entry=True)
            position = side
    if not trades:
        return {"total_return": 0, "sharpe": 0, "sortino": 0, "max_drawdown": 0,
                "profit_factor": 0, "expectancy": 0, "win_rate": 0, "n_trades": 0}
    pnls = np.array(trades)
    ann = np.sqrt(24 * 252)
    downside = pnls[pnls < 0]
    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]
    return {
        "total_return": (capital - 100000) / 100000,
        "sharpe": np.mean(pnls) / np.std(pnls) * ann if np.std(pnls) > 0 else 0,
        "sortino": np.mean(pnls) / np.std(downside) * ann if len(downside) > 0 and np.std(downside) > 0 else 0,
        "max_drawdown": np.max(np.maximum.accumulate(np.cumsum(pnls)) - np.cumsum(pnls)),
        "profit_factor": np.sum(winners) / abs(np.sum(losers)) if len(losers) > 0 and np.sum(losers) != 0 else float('inf'),
        "expectancy": np.mean(pnls),
        "win_rate": np.mean(pnls > 0),
        "n_trades": len(trades),
    }


def regime_conditioned_test(df: pd.DataFrame):
    """Train separate model per regime (regime computed from past data only)."""
    df = make_features(df)
    df = df.iloc[:-1]  # drop last row (NaN target)
    df["target"] = (df["close"].shift(-1) / df["close"] - 1 > 0).astype(int)

    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume", "target", "regime"]]
    n = len(df)
    te, ve = int(n * 0.6), int(n * 0.8)

    X_tr = df.iloc[:te][feature_cols].dropna()
    y_tr = df["target"].loc[X_tr.index]
    X_oo = df.iloc[ve:][feature_cols].dropna()

    # Train one model per regime
    regime_models = {}
    for regime in ["trend_up", "trend_down", "high_vol", "ranging"]:
        mask = df.loc[X_tr.index, "regime"] == regime
        if mask.sum() > 500:
            regime_models[regime] = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1)
            regime_models[regime].fit(X_tr[mask], y_tr[mask])

    # Predict on OOS
    oos_df = df.iloc[ve:]
    preds = np.zeros(len(X_oo))
    for i, (idx, row) in enumerate(X_oo.iterrows()):
        regime = oos_df.loc[idx, "regime"] if idx in oos_df.index else "ranging"
        if regime in regime_models:
            preds[i] = regime_models[regime].predict(row.values.reshape(1, -1))[0]
        else:
            preds[i] = 0
    return run_backtest(oos_df[["open","high","low","close"]], preds, DEFAULT_FX_EXECUTION)


def meta_labeling_test(df: pd.DataFrame):
    """Meta-labeling: stage 1 predicts direction; stage 2 filters trades by confidence."""
    df = make_features(df)
    df = df.iloc[:-1]
    df["primary_label"] = (df["close"].shift(-1) / df["close"] - 1 > 0).astype(int)

    # Primary model
    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume", "regime"]]
    n = len(df)
    te, ve = int(n * 0.6), int(n * 0.8)

    X_tr = df.iloc[:te][feature_cols].dropna()
    y_tr = df["primary_label"].loc[X_tr.index]
    primary_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    primary_model.fit(X_tr, y_tr)

    # Meta-label: was the primary prediction CORRECT? (1 if correct, 0 if wrong)
    primary_preds = primary_model.predict(X_tr)
    meta_label = (primary_preds == y_tr.values).astype(int)

    # Meta model: predicts whether primary model is correct
    meta_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    meta_model.fit(X_tr, meta_label)

    # OOS: trade only when meta-model says primary is likely correct
    X_oo = df.iloc[ve:][feature_cols].dropna()
    oos_df = df.iloc[ve:]
    primary_pred_oo = primary_model.predict(X_oo)
    meta_proba = meta_model.predict_proba(X_oo)
    # Handle case where meta model only predicts one class
    if meta_proba.shape[1] > 1:
        meta_prob_oo = meta_proba[:, 1]
    else:
        meta_prob_oo = np.zeros(len(X_oo))  # no confidence signal
    # Trade only if meta-model confidence > 0.55
    signal = np.where(meta_prob_oo > 0.55, primary_pred_oo, 0)
    return run_backtest(oos_df[["open","high","low","close"]], signal, DEFAULT_FX_EXECUTION)


def main():
    print("=" * 70)
    print("FOREX RESCUE: REGIME-CONDITIONED & META-LABELING")
    print("=" * 70)

    df = load_fx_data("EURUSD", "1h")
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
    print(f"\nDataset: {len(df)} 1H bars")

    print("\n--- Regime-Conditioned Model ---")
    r1 = regime_conditioned_test(df)
    print(f"  Return: {r1['total_return']:.6f} | Sharpe: {r1['sharpe']:.4f} | Trades: {r1['n_trades']}")

    print("\n--- Meta-Labeling (Two-Stage) ---")
    r2 = meta_labeling_test(df)
    print(f"  Return: {r2['total_return']:.6f} | Sharpe: {r2['sharpe']:.4f} | Trades: {r2['n_trades']}")

    results = {
        "regime_conditioned": r1,
        "meta_labeling": r2,
    }
    output_file = Path("models/forex_rescue_results2.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
