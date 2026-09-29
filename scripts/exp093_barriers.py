#!/usr/bin/env python3
"""EXP-093: Barrier target redesign — asymmetric payoff structures.

Tests whether different R-multiple barriers produce economically
viable results with the RF model. Each barrier structure gets its
own trained model (scientifically correct — different targets).

Pre-declared targets (defined BEFORE evaluation):
- +0.5R before -1R (asymmetric, favors winners)
- +1R before -1R (symmetric, baseline)
- +1.5R before -1R (favorable payoff)
- +2R before -1R (strong asymmetry)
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

def build_asymmetric_target(df, tp_mult=1.0, sl_mult=1.0, hold_bars=3):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift(1)
    target = np.full(len(df), np.nan)
    for i in range(len(df) - hold_bars):
        r = atr.iloc[i]
        if np.isnan(r) or r <= 0: continue
        tp = close.iloc[i] + r * tp_mult
        sl = close.iloc[i] - r * sl_mult
        for j in range(i, min(i + hold_bars, len(df))):
            if high.iloc[j] >= tp: target[i] = 1; break
            elif low.iloc[j] <= sl: target[i] = 0; break
    return pd.Series(target, index=df.index)

def eval_barrier(model, X, y, df, tp_mult, sl_mult, prob_threshold=0.55):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    cap = 100000.0; trades = []; preds = []; acts = []
    for i in range(len(X) - 5):
        if np.isnan(y.iloc[i]): continue
        x_row = X.iloc[i].values.reshape(1, -1)
        if np.any(np.isnan(x_row)): continue
        pp = model.predict_proba(x_row)[0][1]
        if pp < prob_threshold: continue
        direction = 1 if pp >= 0.5 else -1
        ep = close.iloc[i + 1]; ea = atr.iloc[i + 1]
        if np.isnan(ea) or ea <= 0: continue
        tp = ep + ea * tp_mult; sl = ep - ea * sl_mult
        xp = None
        for j in range(i + 1, min(i + 4, len(df))):
            if high.iloc[j] >= tp: xp = tp; break
            elif low.iloc[j] <= sl: xp = sl; break
        if xp is None: xp = close.iloc[min(i + 3, len(df) - 1)]
        ef = ep + 0.00009; xf = xp - 0.00009
        pnl = (xf - ef) * 100000 * direction
        cap += pnl; trades.append(pnl); preds.append(pp); acts.append(y.iloc[i])
    if not trades: return None
    pnls = np.array(trades)
    return {"tp_mult": tp_mult, "sl_mult": sl_mult, "n_trades": len(trades),
            "total_pnl": float(pnls.sum()), "mean_pnl": float(pnls.mean()),
            "win_rate": float((pnls > 0).mean()),
            "mean_pred": float(np.mean(preds)), "mean_actual": float(np.mean(acts))}

def main():
    print("=" * 70)
    print("EXP-093: Barrier Target Redesign")
    print("=" * 70)
    eurusd = load_fx_daily("EURUSD"); usdjpy = load_fx_daily("USDJPY")
    X = build_features(eurusd, usdjpy)
    n = len(X); min_train = 200; period_size = (n - min_train) // 6

    barriers = [(0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (2.0, 1.0)]
    results = {f"+{tp}R/-{sl}R": [] for tp, sl in barriers}

    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
        if te2 <= ts: continue

        for tp, sl in barriers:
            # Build target for this barrier structure
            full_target = build_asymmetric_target(eurusd, tp_mult=tp, sl_mult=sl)

            # Combine X and y, drop NaN — CRITICAL: same rows for both
            train_df = pd.concat([X.iloc[:te], full_target.iloc[:te]], axis=1).dropna()
            test_df = pd.concat([X.iloc[ts:te2], full_target.iloc[ts:te2]], axis=1).dropna()

            X_tr = train_df.iloc[:, :-1]
            y_tr = train_df.iloc[:, -1].astype(int)
            X_te = test_df.iloc[:, :-1]
            y_te = test_df.iloc[:, -1].astype(int)

            if len(X_tr) < 50 or len(X_te) < 15: continue

            rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                         min_samples_leaf=10, random_state=42, n_jobs=2)
            rf.fit(X_tr.values, y_tr.values)

            test_df_eurusd = eurusd.iloc[ts:te2]
            r = eval_barrier(rf, X_te, y_te, test_df_eurusd, tp, sl)
            if r: results[f"+{tp}R/-{sl}R"].append(r)

    print(f"\n{'Barrier':>12} | {'Trades':>6} | {'Total PnL':>12} | {'Exp/Trade':>10} | {'WR':>6} | {'Pred':>6} | {'Actual':>7}")
    print("-" * 75)
    for label, rs in results.items():
        if not rs: continue
        tt = sum(r["n_trades"] for r in rs)
        tp = sum(r["total_pnl"] for r in rs)
        ap = tp / tt if tt > 0 else 0
        aw = np.mean([r["win_rate"] for r in rs])
        apred = np.mean([r["mean_pred"] for r in rs])
        aact = np.mean([r["mean_actual"] for r in rs])
        print(f"{label:>12} | {tt:>6} | ${tp:>11.2f} | ${ap:>9.2f} | {aw:>6.3f} | {apred:>6.3f} | {aact:>7.3f}")

    Path("models/exp093_barriers.json").write_text(json.dumps({
        "experiment_id": "EXP-093",
        "barriers": {k: v for k, v in results.items() if v},
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
