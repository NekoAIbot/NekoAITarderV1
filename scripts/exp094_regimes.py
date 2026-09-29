#!/usr/bin/env python3
"""EXP-094: Regime-conditional model performance.

Tests whether the RF barrier model works only under particular
market states. Groups predictions by volatility regime, trend,
and dislocation state.

Pre-declared regimes (defined BEFORE evaluation):
- Low volatility (vol_pct < 0.30)
- High volatility (vol_pct > 0.70)
- Trending (close > SMA50)
- Ranged (close <= SMA50)
- Extreme dislocation (|atr_disp| > 2.0)
- Normal (|atr_disp| <= 2.0)

For each regime, measure:
- Number of trades
- Predicted probability
- Actual outcome
- Net expectancy

This determines whether the model is a CONDITIONAL predictor
rather than always-on.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from app.execution_model import ExecutionModel

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features(df_eurusd, df_usdjpy=None):
    close = df_eurusd["close"]; high = df_eurusd["high"]; low = df_eurusd["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    vol_pct = vol.rolling(120).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)
    ret1 = close.pct_change(1); ret5 = close.pct_change(5)
    if df_usdjpy is not None:
        common = df_eurusd.index.intersection(df_usdjpy.index)
        e = df_eurusd.loc[common, "close"]; u = df_usdjpy.loc[common, "close"]
        spread = np.log(e / u)
        cross = ((spread - spread.rolling(60).mean()) / spread.rolling(60).std()).reindex(df_eurusd.index)
    else:
        cross = pd.Series(0.0, index=df_eurusd.index)
    return pd.DataFrame({"atr_disp": disp, "vol_pct": vol_pct, "trend": trend,
                         "ret1": ret1, "ret5": ret5, "cross_disp": cross})

def build_barrier_target(df, hold_bars=3):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift(1)
    target = np.full(len(df), np.nan)
    for i in range(len(df) - hold_bars):
        r = atr.iloc[i]
        if np.isnan(r) or r <= 0: continue
        tp = close.iloc[i] + r; sl = close.iloc[i] - r
        for j in range(i, min(i + hold_bars, len(df))):
            if high.iloc[j] >= tp: target[i] = 1; break
            elif low.iloc[j] <= sl: target[i] = 0; break
    return pd.Series(target, index=df.index)

def eval_with_regime(model, X, y, df, prob_threshold=0.55):
    """Evaluate and group by regime."""
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    em = ExecutionModel(spread=0.00006, slippage=0.00003)
    results = []
    for i in range(len(X) - 5):
        if np.isnan(y.iloc[i]): continue
        x_row = X.iloc[i].values.reshape(1, -1)
        if np.any(np.isnan(x_row)): continue
        pp = model.predict_proba(x_row)[0][1]
        if pp < prob_threshold: continue
        direction = 1 if pp >= 0.5 else -1
        ep = close.iloc[i + 1]; ea = atr.iloc[i + 1]
        if np.isnan(ea) or ea <= 0: continue
        tp = ep + ea; sl = ep - ea
        xp = None
        for j in range(i + 1, min(i + 4, len(df))):
            if high.iloc[j] >= tp: xp = tp; break
            elif low.iloc[j] <= sl: xp = sl; break
        if xp is None: xp = close.iloc[min(i + 3, len(df) - 1)]
        ef = ep + 0.00009; xf = xp - 0.00009
        pnl = (xf - ef) * 100000 * direction
        # Regime classification
        regime = "normal"
        if abs(X.iloc[i]["atr_disp"]) > 2.0:
            regime = "extreme_dislocation"
        elif X.iloc[i]["vol_pct"] < 0.30:
            regime = "low_vol"
        elif X.iloc[i]["vol_pct"] > 0.70:
            regime = "high_vol"
        if X.iloc[i]["trend"] > 0.5:
            regime += "_trending"
        results.append({"pnl": pnl, "pred": pp, "actual": y.iloc[i],
                        "regime": regime, "vol_pct": X.iloc[i]["vol_pct"],
                        "atr_disp": X.iloc[i]["atr_disp"],
                        "trend": X.iloc[i]["trend"]})
    return pd.DataFrame(results)

def main():
    print("=" * 70)
    print("EXP-094: Regime-Conditional Model Performance")
    print("=" * 70)
    eurusd = load_fx_daily("EURUSD"); usdjpy = load_fx_daily("USDJPY")
    X = build_features(eurusd, usdjpy); y = build_barrier_target(eurusd)
    n = len(X); min_train = 200; period_size = (n - min_train) // 6

    all_results = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
        if te2 <= ts: continue
        tm = X.iloc[:te].notna().all(axis=1); tsm = X.iloc[ts:te2].notna().all(axis=1)
        # Combine X and y, drop rows where either has NaN
        train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
        X_tr, y_tr = train_df.iloc[:, :-1], train_df.iloc[:, -1]
        X_te, y_te = test_df.iloc[:, :-1], test_df.iloc[:, -1]
        if len(X_tr) < 50 or len(X_te) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(X_tr.values, y_tr.values)
        test_df = eurusd.iloc[ts:te2]
        df_r = eval_with_regime(rf, X_te, y_te, test_df)
        if len(df_r) > 0:
            df_r["period"] = p + 1
            all_results.append(df_r)

    if all_results:
        df_all = pd.concat(all_results, ignore_index=True)
        print(f"\nTotal trades: {len(df_all)}")
        print(f"Total PnL: ${df_all['pnl'].sum():.2f}")
        print(f"Mean PnL/trade: ${df_all['pnl'].mean():.2f}")

        # Group by regime
        print(f"\n{'Regime':>25} | {'Trades':>6} | {'PnL':>10} | {'Exp/Trade':>10} | {'Pred':>6} | {'Actual':>7}")
        print("-" * 80)
        for regime, grp in df_all.groupby("regime"):
            tp = grp["pnl"].sum()
            tm = grp["pnl"].mean()
            pred = grp["pred"].mean()
            actual = grp["actual"].mean()
            print(f"{regime:>25} | {len(grp):>6} | ${tp:>9.2f} | ${tm:>9.2f} | {pred:>6.3f} | {actual:>7.3f}")

        # Conditional filter test
        print(f"\n--- Conditional filtering ---")
        for regime_filter in ["extreme_dislocation", "low_vol", "high_vol"]:
            mask = df_all["regime"].str.contains(regime_filter)
            if mask.sum() == 0: continue
            sub = df_all[mask]
            tp = sub["pnl"].sum(); tm = tp / len(sub)
            print(f"  {regime_filter:>20}: {len(sub):>3} trades, ${tp:>9.2f}, exp=${tm:>9.2f}")
            if tp > 0:
                print(f"    *** POSITIVE in {regime_filter} ***")

        Path("models/exp094_regimes.json").write_text(json.dumps({
            "experiment_id": "EXP-094",
            "total_trades": int(len(df_all)),
            "total_pnl": float(df_all["pnl"].sum()),
            "regimes": df_all.groupby("regime").apply(lambda g: {
                "trades": int(len(g)), "total_pnl": float(g["pnl"].sum()),
                "mean_pnl": float(g["pnl"].mean()), "pred": float(g["pred"].mean()),
                "actual": float(g["actual"].mean()),
            }).to_dict(),
        }, indent=2))
        print("\nResults saved.")

    print("\nDONE")

if __name__ == "__main__":
    main()
