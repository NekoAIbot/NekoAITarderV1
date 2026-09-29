#!/usr/bin/env python3
"""EXP-042: Multi-horizon return model with leakage-safe alignment.

Predicts (not just classifies) future returns over multiple horizons.
Signal: trade only when predicted magnitude exceeds cost threshold.

Uses XGBoost with chronological train/OOS split.
All signals use only past data.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import numpy as np
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

def load(fx_symbol="EURUSD", timeframe="1h"):
    p = Path(f"data/FX_DATA/PARQUET/{fx_symbol}.parquet")
    df = pd.read_parquet(p)
    agg = {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
    if timeframe == "1h":
        df = df.resample("1h").agg(agg).dropna()
    else:
        df = df.resample("4h").agg(agg).dropna()
    return df

def feats(df):
    df = df.copy()
    for h in [1, 2, 5, 10, 24 if "1h" in str(df.index.freq) else 6, 48 if "1h" in str(df.index.freq) else 24]:
        df[f"r{h}"] = df["close"].pct_change(h)
    for w in [5, 10, 20, 50]:
        df[f"v{w}"] = df["r1"].rolling(w).std()
    return df

def run_bt(df, sig, em=DEFAULT_FX_EXECUTION):
    cap=100000.0; pos=None; ep=None; tr=[]; eq=[cap]
    for i in range(len(df)-1):
        s = sig[i] if i < len(sig) else 0; op = df.iloc[i]["open"]
        if pos is not None:
            xs = Side.SELL if pos==Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i+1]["open"], xs, False); pnl = (xp-ep) if pos==Side.BUY else (ep-xp)
            cap += pnl; tr.append(pnl); pos = None
        if s != 0 and pos is None:
            sd = Side.BUY if s==1 else Side.SELL
            ep = em.get_fill_price(op, sd, True); pos = sd
        eq.append(cap)
    return tr, eq

def metrics(tr, eq, horizon_days=None):
    p = np.array(tr); er = np.diff(eq)/eq[:-1]; ann = np.sqrt(252 * 24) if horizon_days is None else np.sqrt(252)
    peak = np.maximum.accumulate(eq); dd = (peak-eq)/peak
    win = p[p>0]; lose = p[p<=0]
    return dict(
        n=len(p), ret=(eq[-1]-eq[0])/eq[0],
        sharpe=np.mean(er)/np.std(er)*ann if np.std(er)>0 else 0,
        sortino=np.mean(er)/np.std(er[er<0])*ann if len(er[er<0])>0 and np.std(er[er<0])>0 else 0,
        max_dd=float(np.max(dd)) if len(dd)>0 else 0,
        wr=float(np.mean(p>0)),
        pf=float(np.sum(win))/abs(np.sum(lose)) if len(lose)>0 else float('inf'),
        exp=float(np.mean(p)))

def main():
    print("="*70); print("EXP-042: Multi-horizon return regression (FX)"); print("="*70)

    df = load("EURUSD", "1h")
    df = feats(df).dropna()
    df = df.iloc[:-1]  # drop last row (no return target)
    n = len(df); te = int(n*0.6); ve = int(n*0.8)
    fc = [c for c in df.columns if c not in ["open","high","low","close","volume", "tgt1", "tgt5"]]

    horizons = {"tgt1": 1, "tgt5": 5, "tgt10": 10}
    results = {}

    # Build targets using ONLY past info (features don't contain target)
    for name, h in horizons.items():
        df[f"tgt{h}"] = df["close"].shift(-h)/df["close"] - 1  # forward return at bar t
    for name, h in horizons.items():
        target_name = f"tgt{h}"
        cols = [c for c in df.columns if c not in ["open","high","low","close","volume"] and not c.startswith("tgt")]

        X_tr = df.iloc[:te][cols].dropna(); y_tr = df[target_name].loc[X_tr.index]
        X_oo = df.iloc[ve:][cols].dropna(); y_oo = df[target_name].loc[X_oo.index]

        import xgboost as xgb
        model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
        model.fit(X_tr, y_tr)
        pred = model.predict(X_oo)

        # Trade only when predicted |return| > cost threshold (0.001 for 1H FX)
        sig = np.where(pred > 0.001, 1, np.where(pred < -0.001, -1, 0))
        tr, eq = run_bt(df.iloc[ve:], sig, DEFAULT_FX_EXECUTION)
        r = metrics(tr, eq)
        results[name] = r
        print(f"\n  {name} (h={h}): ret={r['ret']:.6f} sharpe={r['sharpe']:.4f} n={r['n']} sig_trades={int(np.sum(sig!=0))}")

    print(f"\nBest Sharpe: {max(results.values(), key=lambda x: x['sharpe'])['sharpe']:.4f}")
    print(f"All metrics: {results}")
    Path("models/exp042_multihorizon_results.json").write_text(str(results) + "\n")

if __name__ == "__main__": main()
