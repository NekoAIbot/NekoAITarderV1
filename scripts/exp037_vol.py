#!/usr/bin/env python3
"""EXP-037: Volatility forecasting with XGBoost."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import numpy as np
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

def load(symbol="EURUSD"):
    df = pd.read_parquet(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    return df.resample("1h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def feats(df):
    df = df.copy()
    for h in [1,2,3,5,10,20]:
        df[f"r{h}"] = df["close"].pct_change(h)
    for w in [5,10,20]:
        df[f"v{w}"] = df["r1"].rolling(w).std()
    return df

def bt(df, sig, em=DEFAULT_FX_EXECUTION):
    cap = 100000.0; pos = None; ep = None; tr = []; eq = [cap]
    for i in range(len(df)-1):
        s = sig[i] if i < len(sig) else 0
        if pos is not None:
            xs = Side.SELL if pos==Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i+1]["open"], xs, False)
            cap += (xp-ep) if pos==Side.BUY else (ep-xp); tr.append(cap-100000); pos=None
        if s!=0 and pos is None:
            sd = Side.BUY if s==1 else Side.SELL
            ep = em.get_fill_price(df.iloc[i]["open"], sd, True); pos = sd
        eq.append(cap)
    return tr, eq

def metrics(tr, eq):
    p = np.array(tr); er = np.diff(np.array(eq))/np.array(eq)[:-1]; ann=np.sqrt(24*252)
    return dict(n=len(p), ret=(eq[-1]-eq[0])/eq[0],
        sharpe=np.mean(er)/np.std(er)*ann if np.std(er)>0 else 0,
        wr=float(np.mean(p>0)),
        pf=float(np.sum(p[p>0]))/abs(np.sum(p[p<=0])) if np.sum(p[p<=0])!=0 else float('inf'),
        exp=float(np.mean(p)))

def main():
    print("EXP-037: Volatility forecasting")
    df = load(); df = feats(df); df = df.iloc[:-1]
    n = len(df); te=int(n*0.6); ve=int(n*0.8)
    fc = [c for c in df.columns if c not in ["open","high","low","close","volume"]]

    # Target: future 5h realized volatility (regression)
    target = pd.Series(df["r1"].rolling(5).std().shift(-5).values, index=df.index)

    X_tr = df.iloc[:te][fc].dropna()
    y_tr = target.loc[X_tr.index]
    X_oo = df.iloc[ve:][fc].dropna()
    y_oo = target.loc[X_oo.index]

    import xgboost as xgb
    model = xgb.XGBRegressor(n_estimators=80, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)

    pred = model.predict(X_oo)

    # Strategy: trade when predicted vol > median (high vol = wider stops, smaller size)
    # For simplicity: trade direction based on momentum, size inversely to predicted vol
    med = np.median(pred)
    sig = np.where(pred > med, 0, 1)  # only trade low-vol periods

    tr, eq = bt(df.iloc[ve:], sig)
    r = metrics(tr, eq)
    print(f"  Vol-filtered momentum: ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} wr={r['wr']:.4f} n={r['n']}")

    # Also test: predict volatility, trade direction only when vol is low
    sig2 = np.where(pred < med, 1, 0)  # trade when low vol predicted
    tr2, eq2 = bt(df.iloc[ve:], sig2)
    r2 = metrics(tr2, eq2)
    print(f"  Low-vol momentum: ret={r2['ret']:.4f} sharpe={r2['sharpe']:.4f} wr={r2['wr']:.4f} n={r2['n']}")

    results = {"vol_filtered": r, "low_vol": r2}
    Path("models/exp037_vol.json").write_text(pd.Series(results).to_json())

main()
