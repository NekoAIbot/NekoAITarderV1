#!/usr/bin/env python3
"""EXP-036: XGBoost multi-target comparison."""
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
    print("EXP-036: XGBoost multi-target")
    df = load(); df = feats(df); df = df.iloc[:-1]
    cl = df["close"].values
    n = len(df); te=int(n*0.6); ve=int(n*0*0.8) if False else int(n*0.8)
    fc = [c for c in df.columns if c not in ["open","high","low","close","volume"]]

    targets = {
        "dir1": (np.roll(cl,-1)/cl-1 > 0).astype(int),
        "dir5": (np.roll(cl,-5)/cl-1 > 0).astype(int),
        "mag01": (np.abs(np.roll(cl,-1)/cl-1) > 0.001).astype(int),
        "mag03": (np.abs(np.roll(cl,-3)/cl-1) > 0.003).astype(int),
        "bigup": (np.roll(cl,-5)/cl-1 > 0.003).astype(int),
        "bigdn": (np.roll(cl,-5)/cl-1 < -0.003).astype(int),
    }
    import xgboost as xgb
    results = {}
    for name, tgt in targets.items():
        X_tr = df.iloc[:te][fc].dropna()
        y_tr = pd.Series(tgt, index=df.index).loc[X_tr.index]
        m = xgb.XGBClassifier(n_estimators=80, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1)
        m.fit(X_tr, y_tr)
        p = m.predict(df.iloc[ve:][fc])
        # FIX: prediction at bar i predicts next-bar direction, so apply it to entry at bar i+1
        p = np.concatenate([[0], p[:-1]])  # shift by 1 for correct alignment
        tr, eq = bt(df.iloc[ve:], p)
        r = metrics(tr, eq); r["target"] = name
        results[name] = r
        print(f"  {name}: ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} wr={r['wr']:.4f} n={r['n']}")
    Path("models/exp036_xgb_multitarget.json").write_text(pd.Series(results).to_json())

main()
