#!/usr/bin/env python3
"""EXP-092: Selective prediction — probability threshold analysis.

Tests whether trading only high-confidence predictions produces
positive expectancy. Pre-declared thresholds: 0.55, 0.60, 0.65, 0.70, 0.75, 0.80.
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
    return pd.DataFrame({"atr_disp": disp, "vol_pct": vol_pct, "trend": trend, "ret1": ret1, "ret5": ret5, "cross_disp": cross})

def build_barrier_target(df, hold_bars=3):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_shifted = atr.shift(1)
    target = np.full(len(df), np.nan)
    for i in range(len(df) - hold_bars):
        r = atr_shifted.iloc[i]
        if np.isnan(r) or r <= 0: continue
        tp = close.iloc[i] + r; sl = close.iloc[i] - r
        for j in range(i, min(i + hold_bars, len(df))):
            if high.iloc[j] >= tp: target[i] = 1; break
            elif low.iloc[j] <= sl: target[i] = 0; break
    return pd.Series(target, index=df.index)

def eval_threshold(model, X, y, df, prob_threshold, hold_bars=3):
    """Evaluate single threshold."""
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    em = ExecutionModel(spread=0.00006, slippage=0.00003)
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
        tp = ep + ea; sl = ep - ea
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
    return {"threshold": prob_threshold, "n_trades": len(trades), "total_pnl": float(pnls.sum()),
            "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
            "mean_pred": float(np.mean(preds)), "mean_actual": float(np.mean(acts))}

def main():
    print("=" * 70)
    print("EXP-092: Selective Prediction — Probability Thresholds")
    print("=" * 70)
    eurusd = load_fx_daily("EURUSD"); usdjpy = load_fx_daily("USDJPY")
    X = build_features(eurusd, usdjpy); y = build_barrier_target(eurusd)
    n = len(X); min_train = 200; period_size = (n - min_train) // 6

    # Aggregate across walk-forward periods
    thresholds = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    all_results = {t: [] for t in thresholds}

    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
        if te2 <= ts: continue
        tm = X.iloc[:te].notna().all(axis=1) & y.iloc[:te].notna()
        tsm = X.iloc[ts:te2].notna().all(axis=1) & y.iloc[ts:te2].notna()
        X_tr, y_tr = X.iloc[:te][tm], y.iloc[:te][tm]
        X_te, y_te = X.iloc[ts:te2][tsm], y.iloc[ts:te2][tsm]
        if len(X_tr) < 50 or len(X_te) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6, min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(X_tr.values, y_tr.values)
        test_df = eurusd.iloc[ts:te2]
        for thr in thresholds:
            r = eval_threshold(rf, X_te, y_te, test_df, thr)
            if r: all_results[thr].append(r)

    print(f"\n{'Threshold':>10} | {'Trades':>6} | {'Total PnL':>12} | {'Exp/Trade':>10} | {'WR':>6} | {'Pred':>6} | {'Actual':>7}")
    print("-" * 75)
    for thr in thresholds:
        rs = all_results[thr]
        if not rs: continue
        total_trades = sum(r["n_trades"] for r in rs)
        total_pnl = sum(r["total_pnl"] for r in rs)
        avg_pnl = total_pnl / total_trades if total_trades > 0 else 0
        avg_wr = np.mean([r["win_rate"] for r in rs])
        avg_pred = np.mean([r["mean_pred"] for r in rs])
        avg_actual = np.mean([r["mean_actual"] for r in rs])
        print(f"{thr:>10.2f} | {total_trades:>6} | ${total_pnl:>11.2f} | ${avg_pnl:>9.2f} | {avg_wr:>6.3f} | {avg_pred:>6.3f} | {avg_actual:>7.3f}")

    # Find best threshold
    best = None; best_pnl = -999999
    for thr in thresholds:
        rs = all_results[thr]
        if not rs: continue
        tp = sum(r["total_pnl"] for r in rs)
        if tp > best_pnl: best_pnl = tp; best = thr
    if best is not None:
        print(f"\nBest threshold: {best:.2f} (total PnL: ${best_pnl:.2f})")
        rs = all_results[best]
        tt = sum(r["n_trades"] for r in rs)
        if best_pnl > 0:
            print(f"*** POSITIVE EXPECTANCY at threshold {best:.2f} ***")
        else:
            print(f"Still negative at all thresholds")

    Path("models/exp092_thresholds.json").write_text(json.dumps({
        "experiment_id": "EXP-092",
        "thresholds": {str(k): v for k, v in all_results.items() if v},
        "best_threshold": best,
        "best_pnl": float(best_pnl) if best else None,
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
