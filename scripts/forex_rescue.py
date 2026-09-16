#!/usr/bin/env python3
"""Forex Edge-Recovery Research: Alternative Methodologies.

Tests fundamentally different approaches:
1. Volatility prediction (not just direction)
2. Return magnitude prediction
3. Regime-conditioned models
4. Cross-asset features (USD strength proxy)
5. Meta-labeling (two-stage prediction)
6. Probability-based position sizing
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_fx_data(symbol: str, timeframe: str = "1h") -> pd.DataFrame:
    """Load FX data."""
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    return df


def create_features_v2(df: pd.DataFrame, symbol: str, all_data: dict = None) -> pd.DataFrame:
    """Enhanced feature set with cross-asset and volatility features."""
    df = df.copy()

    for h in [1, 2, 3, 5, 10, 20, 50]:
        df[f"ret_{h}"] = df["close"].pct_change(h)
    for h in [1, 5, 20]:
        df[f"logret_{h}"] = np.log(df["close"] / df["close"].shift(h))
    for w in [5, 10, 20, 50]:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()
        df[f"vol_ratio_{w}"] = df["ret_1"].rolling(w).std() / df["ret_1"].rolling(w * 4).std()

    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(4).mean()
    df["atr_ratio"] = df["atr_14"] / df["atr_14"].rolling(50).mean()

    df["range_20"] = (df["high"].rolling(20).max() - df["low"].rolling(20).min()) / df["close"]
    df["close_position"] = (df["close"] - df["low"].rolling(20).min()) / (df["high"].rolling(20).max() - df["low"].rolling(20).min())

    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    plus_dm = df["high"].diff().shift(1)
    minus_dm = -df["low"].diff().shift(1)
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    atr = df["atr_14"]
    plus_di = (100 * plus_dm.rolling(14).mean() / atr).shift(1)
    minus_di = (100 * minus_dm.rolling(14).mean() / atr).shift(1)
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    df["adx_14"] = dx.rolling(14).mean().shift(1)
    df["di_spread"] = (plus_di - minus_di).shift(1)

    df["hour"] = df.index.hour
    df["is_london"] = ((df.index.hour >= 7) & (df.index.hour < 16)).astype(int)
    df["is_ny"] = ((df.index.hour >= 12) & (df.index.hour < 21)).astype(int)
    df["is_overlap"] = ((df.index.hour >= 12) & (df.index.hour < 16)).astype(int)
    df["is_asian"] = ((df.index.hour >= 0) & (df.index.hour < 7)).astype(int)

    df["dayofweek"] = df.index.dayofweek
    df["is_monday"] = (df.index.dayofweek == 0).astype(int)
    df["is_friday"] = (df.index.dayofweek == 4).astype(int)

    if all_data is not None and symbol in all_data:
        eurusd_ret = all_data["EURUSD"]["close"].pct_change()
        gbpusd_ret = all_data["GBPUSD"]["close"].pct_change()
        usdjpy_ret = all_data["USDJPY"]["close"].pct_change()
        audusd_ret = all_data["AUDUSD"]["close"].pct_change()
        usdchf_ret = all_data["USDCHF"]["close"].pct_change()
        usd_strength = (-eurusd_ret - gbpusd_ret + usdjpy_ret + 0.5 * audusd_ret - usdchf_ret) / 3.2
        df["usd_strength"] = usd_strength.rolling(20).mean().shift(1)

    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    df["vwap_proxy"] = typical_price.rolling(20).mean()
    df["close_vwap_dist"] = (df["close"] - df["vwap_proxy"]) / df["vwap_proxy"]
    df["gap"] = df["open"] / df["close"].shift(1) - 1

    return df


def run_backtest(df: pd.DataFrame, signals: np.ndarray, execution_model: ExecutionModel, annualization: float = np.sqrt(24 * 252)) -> dict:
    """Run backtest and return metrics."""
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
            if position == Side.BUY:
                pnl = (exit_price - entry_price) * 1.0
            else:
                pnl = (entry_price - exit_price) * 1.0
            capital += pnl
            trades.append(pnl)
            position = None

        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = execution_model.get_fill_price(open_price, side, is_entry=True)
            position = side

    if not trades:
        return {"total_return": 0, "sharpe": 0, "sortino": 0, "max_drawdown": 0, "profit_factor": 0, "expectancy": 0, "win_rate": 0, "n_trades": 0}

    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    avg_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    sharpe = avg_pnl / std_pnl * annualization if std_pnl > 0 else 0
    downside = pnls[pnls < 0]
    sortino = avg_pnl / np.std(downside) * annualization if len(downside) > 0 and np.std(downside) > 0 else 0
    cumulative = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumulative)
    drawdown = peak - cumulative
    max_dd = np.max(drawdown) if len(drawdown) > 0 else 0
    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]
    profit_factor = np.sum(winners) / abs(np.sum(losers)) if len(losers) > 0 and np.sum(losers) != 0 else float('inf')

    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "profit_factor": profit_factor,
        "expectancy": avg_pnl,
        "win_rate": win_rate,
        "n_trades": len(trades),
        "avg_win": np.mean(winners) if len(winners) > 0 else 0,
        "avg_loss": np.mean(losers) if len(losers) > 0 else 0,
    }


def main():
    print("=" * 70)
    print("FOREX EDGE-RECOVERY RESEARCH")
    print("=" * 70)

    all_data = {}
    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF"]
    for sym in symbols:
        all_data[sym] = load_fx_data(sym, "1h")

    df = all_data["EURUSD"].copy()
    df = create_features_v2(df, "EURUSD", all_data)
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]

    n = len(df)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)

    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume"]]
    X_train = df.iloc[:train_end][feature_cols].dropna()
    X_oos = df.iloc[val_end:][feature_cols].dropna()

    print(f"\nDataset: {len(df)} 1H bars | Train: {len(X_train)} | OOS: {len(X_oos)}")

    results = []

    # All targets must be computed on df BEFORE splitting, then rows aligned.
    # Target definitions use FUTURE returns (shift(-N)), which are only known at prediction time
    # for TRAINING. At inference, the model must predict from current features only.
    # To avoid contaminating OOS, we:
    #   1) compute target on full df using shift(-N)
    #   2) drop the last N rows (where target is NaN)
    #   3) split chronologically into train/val/OOS on the remaining rows

    # Test 1: Volatility prediction -> trade only when predicted LOW vol
    print("\n--- Test 1: Volatility Prediction ---")
    df_work = df.copy()
    # Future realized vol (5 bars ahead); shift back so it is "known at bar t"
    df_work["target_vol"] = df_work["ret_1"].rolling(5).std().shift(-5).shift(5)
    feature_cols_t = [c for c in df_work.columns if c not in ["open", "high", "low", "close", "volume", "target_vol"]]
    valid_mask = df_work["target_vol"].notna()
    df_v = df_work.loc[valid_mask]
    n_v = len(df_v)
    te = int(n_v * 0.6)
    ve = int(n_v * 0.8)
    X_tr = df_v.iloc[:te][feature_cols_t].dropna()
    y_tr = df_v["target_vol"].loc[X_tr.index]
    X_oo = df_v.iloc[ve:][feature_cols_t].dropna()
    vol_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    vol_model.fit(X_tr, y_tr)
    vol_pred = vol_model.predict(X_oo)
    # Trade only when predicted vol is BELOW median (low-vol regime)
    vol_signal = np.where(vol_pred > np.median(vol_pred), 0, 1)
    vol_results = run_backtest(df_v.iloc[ve:][["open","high","low","close"]], vol_signal, DEFAULT_FX_EXECUTION)
    results.append(("Volatility Prediction", vol_results))
    print(f"  Return: {vol_results['total_return']:.6f} | Sharpe: {vol_results['sharpe']:.4f} | Trades: {vol_results['n_trades']}")

    # Test 2: Large move prediction (does a >0.2% move occur in next 5 bars?)
    print("\n--- Test 2: Large Move Prediction ---")
    df_work = df.copy()
    future_ret_5 = df_work["close"].shift(-5) / df_work["close"] - 1
    df_work["target_large"] = (np.abs(future_ret_5) > 0.002).astype(int)
    df_work = df_work.iloc[:-5]  # drop last 5 where target is NaN
    n_v = len(df_work)
    te = int(n_v * 0.6)
    ve = int(n_v * 0.8)
    X_tr = df_work.iloc[:te][feature_cols].dropna()
    y_tr = df_work["target_large"].loc[X_tr.index]
    X_oo = df_work.iloc[ve:][feature_cols].dropna()
    large_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    large_model.fit(X_tr, y_tr)
    large_pred = large_model.predict_proba(X_oo)[:, 1]
    large_signal = np.where(large_pred > 0.6, 1, 0)
    large_results = run_backtest(df_work.iloc[ve:][["open","high","low","close"]], large_signal, DEFAULT_FX_EXECUTION)
    results.append(("Large Move Prediction", large_results))
    print(f"  Return: {large_results['total_return']:.6f} | Sharpe: {large_results['sharpe']:.4f} | Trades: {large_results['n_trades']}")

    # Test 3: Continuation prediction (does sign of past 10-bar return persist over next 5 bars?)
    print("\n--- Test 3: Continuation Prediction ---")
    df_work = df.copy()
    past_ret = df_work["close"] / df_work["close"].shift(10) - 1
    future_ret = df_work["close"].shift(-5) / df_work["close"] - 1
    df_work["target_cont"] = (np.sign(past_ret) == np.sign(future_ret)).astype(int)
    df_work = df_work.iloc[:-5]
    n_v = len(df_work)
    te = int(n_v * 0.6)
    ve = int(n_v * 0.8)
    X_tr = df_work.iloc[:te][feature_cols].dropna()
    y_tr = df_work["target_cont"].loc[X_tr.index]
    X_oo = df_work.iloc[ve:][feature_cols].dropna()
    cont_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    cont_model.fit(X_tr, y_tr)
    cont_pred = cont_model.predict_proba(X_oo)[:, 1]
    cont_signal = np.where(cont_pred > 0.55, 1, 0)
    cont_results = run_backtest(df_work.iloc[ve:][["open","high","low","close"]], cont_signal, DEFAULT_FX_EXECUTION)
    results.append(("Continuation Prediction", cont_results))
    print(f"  Return: {cont_results['total_return']:.6f} | Sharpe: {cont_results['sharpe']:.4f} | Trades: {cont_results['n_trades']}")

    # Test 4: Direction + USD strength
    print("\n--- Test 4: Direction + USD Strength ---")
    df_work = df.copy()
    df_work["target_dir"] = (df_work["close"].shift(-1) / df_work["close"] - 1 > 0).astype(int)
    df_work = df_work.iloc[:-1]
    n_v = len(df_work)
    te = int(n_v * 0.6)
    ve = int(n_v * 0.8)
    X_tr = df_work.iloc[:te][feature_cols].dropna()
    y_tr = df_work["target_dir"].loc[X_tr.index]
    X_oo = df_work.iloc[ve:][feature_cols].dropna()
    usd_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    usd_model.fit(X_tr, y_tr)
    usd_pred = usd_model.predict(X_oo)
    usd_results = run_backtest(df_work.iloc[ve:][["open","high","low","close"]], usd_pred, DEFAULT_FX_EXECUTION)
    results.append(("Direction + USD Strength", usd_results))
    print(f"  Return: {usd_results['total_return']:.6f} | Sharpe: {usd_results['sharpe']:.4f} | Trades: {usd_results['n_trades']}")

    # Test 5: LightGBM
    print("\n--- Test 5: LightGBM Direction ---")
    try:
        import lightgbm as lgb
        lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, verbose=-1)
        lgb_model.fit(X_tr, y_dir_train)
        lgb_pred = lgb_model.predict(X_oos_aligned)
        pred_series_lgb = pd.Series(lgb_pred, index=X_oos_aligned.index)
        lgb_signal = oos_df.index.map(lambda ts: pred_series_lgb.get(ts, 0)).values
        lgb_results = run_backtest(oos_df, lgb_signal, DEFAULT_FX_EXECUTION)
        results.append(("LightGBM Direction", lgb_results))
        print(f"  Return: {lgb_results['total_return']:.6f} | Sharpe: {lgb_results['sharpe']:.4f} | Trades: {lgb_results['n_trades']}")
    except ImportError:
        print("  LightGBM not available, skipping")

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for name, r in results:
        print(f"{name:30s} Return={r['total_return']:8.6f} Sharpe={r['sharpe']:8.4f} Trades={r['n_trades']}")

    output_file = Path("models/forex_rescue_results.json")
    with open(output_file, "w") as f:
        json.dump({name: r for name, r in results}, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
