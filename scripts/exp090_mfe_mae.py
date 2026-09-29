#!/usr/bin/env python3
"""EXP-090: MFE/MAE prediction for asymmetric payoff strategies."""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Model registry integration
from app.model_registry import ModelRegistry, ModelRecord

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_mfe_mae_targets(df, hold_bars=3):
    """Compute MFE and MAE for each signal bar."""
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(df)
    mfe = np.full(n, np.nan)
    mae = np.full(n, np.nan)
    for i in range(n - hold_bars):
        entry = close[i]
        h = high[i+1:i+hold_bars+1]
        l = low[i+1:i+hold_bars+1]
        mfe[i] = (h.max() - entry) / entry
        mae[i] = (entry - l.min()) / entry
    return (pd.Series(mfe, index=df.index, name="mfe"),
            pd.Series(mae, index=df.index, name="mae"))

def build_features(df_eurusd, df_usdjpy=None):
    """Build feature matrix."""
    close = df_eurusd["close"]
    high = df_eurusd["high"]
    low = df_eurusd["low"]
    tr = pd.concat([
        high - low, abs(high - close.shift(1)), abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    vol_pct = vol.rolling(120).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)
    if df_usdjpy is not None:
        common = df_eurusd.index.intersection(df_usdjpy.index)
        e = df_eurusd.loc[common, "close"]
        u = df_usdjpy.loc[common, "close"]
        spread = np.log(e / u)
        cross = ((spread - spread.rolling(60).mean())
                 / spread.rolling(60).std()).reindex(df_eurusd.index)
    else:
        cross = pd.Series(0.0, index=df_eurusd.index)
    return pd.DataFrame({
        "atr_disp": disp, "vol_pct": vol_pct, "trend": trend,
        "ret1": ret1, "ret5": ret5, "cross_disp": cross,
    })

def evaluate_mfe_mae_model(X, y_mfe, y_mae, n_periods=6, min_train=200):
    """Walk-forward MFE/MAE model evaluation."""
    n = len(X)
    period_size = (n - min_train) // n_periods
    results = []
    for p in range(n_periods):
        train_end = min_train + p * period_size
        test_start = train_end
        test_end = min(test_start + period_size, n)
        if test_end <= test_start:
            continue
        tm = (X.iloc[:train_end].notna().all(axis=1)
              & y_mfe.iloc[:train_end].notna()
              & y_mae.iloc[:train_end].notna())
        tsm = (X.iloc[test_start:test_end].notna().all(axis=1)
               & y_mfe.iloc[test_start:test_end].notna()
               & y_mae.iloc[test_start:test_end].notna())
        X_tr, mfe_tr, mae_tr = (X.iloc[:train_end][tm],
                                y_mfe.iloc[:train_end][tm],
                                y_mae.iloc[:train_end][tm])
        X_te, mfe_te, mae_te = (X.iloc[test_start:test_end][tsm],
                                y_mfe.iloc[test_start:test_end][tsm],
                                y_mae.iloc[test_start:test_end][tsm])
        if len(X_tr) < 50 or len(X_te) < 15:
            continue
        mfe_model = RandomForestRegressor(
            n_estimators=100, max_depth=5, random_state=42, n_jobs=2)
        mae_model = RandomForestRegressor(
            n_estimators=100, max_depth=5, random_state=42, n_jobs=2)
        mfe_model.fit(X_tr.values, mfe_tr.values)
        mae_model.fit(X_tr.values, mae_tr.values)
        mfe_pred = mfe_model.predict(X_te.values)
        mae_pred = mae_model.predict(X_te.values)
        results.append({
            "period": p + 1,
            "test_size": len(X_te),
            "mfe_mae": mean_absolute_error(mfe_te, mfe_pred),
            "mae_mae": mean_absolute_error(mae_te, mae_pred),
            "mfe_r2": r2_score(mfe_te, mfe_pred),
            "mae_r2": r2_score(mae_te, mae_pred),
            "mean_mfe_actual": float(mfe_te.mean()),
            "mean_mae_actual": float(mae_te.mean()),
            "mean_mfe_pred": float(mfe_pred.mean()),
            "mean_mae_pred": float(mae_pred.mean()),
        })
    return results

def main():
    print("=" * 70)
    print("EXP-090: MFE/MAE Prediction Model")
    print("=" * 70)
    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")
    X = build_features(eurusd, usdjpy)
    mfe, mae = build_mfe_mae_targets(eurusd, hold_bars=3)
    print(f"\nFeatures: {X.shape}")
    print(f"MFE: mean={mfe.mean():.6f}, std={mfe.std():.6f}")
    print(f"MAE: mean={mae.mean():.6f}, std={mae.std():.6f}")
    print(f"\nMFE/MAE ratio: {mfe.mean() / mae.mean():.3f}")
    print("\nWalk-forward MFE/MAE prediction:")
    print("-" * 70)
    results = evaluate_mfe_mae_model(X, mfe, mae)
    if results:
        df = pd.DataFrame(results)
        print(f"\n{'Period':>8} | {'Test':>6} | {'MFE MAE':>8} | {'MAE MAE':>8} | "
              f"{'MFE R2':>8} | {'MAE R2':>8} | {'MFE act':>8} | {'MAE act':>8}")
        print(f"{'-'*8}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
        for _, r in df.iterrows():
            print(f"{int(r['period']):>8} | {int(r['test_size']):>6} | "
                  f"{r['mfe_mae']:>8.6f} | {r['mae_mae']:>8.6f} | "
                  f"{r['mfe_r2']:>8.4f} | {r['mae_r2']:>8.4f} | "
                  f"{r['mean_mfe_actual']:>8.6f} | {r['mean_mae_actual']:>8.6f}")
        print(f"\nSummary:")
        print(f"  MFE mean MAE: {df['mfe_mae'].mean():.6f}")
        print(f"  MAE mean MAE: {df['mae_mae'].mean():.6f}")
        print(f"  MFE R2: {df['mfe_r2'].mean():.4f}")
        print(f"  MAE R2: {df['mae_r2'].mean():.4f}")
        print(f"\n  Mean actual MFE: {df['mean_mfe_actual'].mean():.6f}")
        print(f"  Mean actual MAE: {df['mean_mae_actual'].mean():.6f}")
        print(f"\n  Key ratio (MFE/MAE): "
              f"{df['mean_mfe_actual'].mean() / df['mean_mae_actual'].mean():.3f}")
        print(f"  Mean predicted MFE: {df['mean_mfe_pred'].mean():.6f}")
        print(f"  Mean predicted MAE: {df['mean_mae_pred'].mean():.6f}")
        if df['mfe_r2'].mean() > 0.1:
            print(f"  *** MFE MODEL HAS PREDICTIVE VALUE (R2 > 0.1) ***")
        else:
            print(f"  MFE model has LOW predictive value (R2 < 0.1)")
        Path("models/exp090_mfe_mae.json").write_text(json.dumps({
            "experiment_id": "EXP-090",
            "model": "RandomForestRegressor",
            "target": "MFE and MAE over 3 days",
            "summary": {
                "mfe_mae": float(df['mfe_mae'].mean()),
                "mae_mae": float(df['mae_mae'].mean()),
                "mfe_r2": float(df['mfe_r2'].mean()),
                "mae_r2": float(df['mae_r2'].mean()),
                "mean_mfe_actual": float(df['mean_mfe_actual'].mean()),
                "mean_mae_actual": float(df['mean_mae_actual'].mean()),
                "mfe_mae_ratio": float(df['mean_mfe_actual'].mean() / df['mean_mae_actual'].mean()),
            },
            "walk_forward": results,
        }, indent=2))
        print(f"\n  Results saved.")
    print("\nDONE")

if __name__ == "__main__":
    main()
