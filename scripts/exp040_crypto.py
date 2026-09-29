#!/usr/bin/env python3
"""EXP-040: Crypto market research — BTCUSDT directional edge."""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

def load_crypto(symbol="BTCUSDT"):
    p = Path(f"data/processed/btcusdt/1h/{symbol}_1H.parquet")
    if not p.exists():
        print(f"Data not found: {p}")
        return None
    df = pd.read_parquet(p)
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index, utc=True)
        except:
            df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df

def create_features(df):
    df = df.copy()
    for h in [1, 2, 3, 5, 10, 20, 50]:
        df[f"r{h}"] = df["close"].pct_change(h)
    for w in [5, 10, 20, 50]:
        df[f"v{w}"] = df["r1"].rolling(w).std()
        df[f"mom{w}"] = df["close"]/df["close"].shift(w) - 1
    delta = df["close"].diff()
    gain = (delta.where(delta>0,0)).rolling(14).mean()
    loss = (-delta.where(delta<0,0)).rolling(14).mean()
    df["rsi"] = 100-(100/(1+gain/loss))
    return df

def run_backtest(df, signals, em):
    cap = 100000.0; pos=None; ep=None; tr=[]; eq=[cap]
    for i in range(len(df)-1):
        s = signals[i] if i<len(signals) else 0
        op = df.iloc[i]["open"]
        if pos is not None:
            xs = Side.SELL if pos==Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i+1]["open"], xs, False)
            pnl = (xp-ep) if pos==Side.BUY else (ep-xp)
            cap+=pnl; tr.append(pnl); pos=None
        if s!=0 and pos is None:
            sd = Side.BUY if s==1 else Side.SELL
            ep = em.get_fill_price(op, sd, True); pos=sd
        eq.append(cap)
    return tr, eq

def metrics(tr, eq):
    p = np.array(tr); er = np.diff(eq)/eq[:-1]; ann=np.sqrt(24*365)
    peak = np.maximum.accumulate(eq); dd = (peak-eq)/peak
    return dict(n=len(p), ret=(eq[-1]-eq[0])/eq[0],
        sharpe=np.mean(er)/np.std(er)*ann if np.std(er)>0 else 0,
        sortino=np.mean(er)/np.std(er[er<0])*ann if np.std(er[er<0])>0 else 0,
        max_dd=float(np.max(dd)) if len(dd)>0 else 0,
        wr=float(np.mean(p>0)),
        pf=float(np.sum(p[p>0]))/abs(np.sum(p[p<=0])) if np.sum(p[p<=0])!=0 else float('inf'),
        exp=float(np.mean(p)))

def main():
    print("="*70)
    print("EXP-040: Crypto BTCUSDT directional research")
    print("="*70)
    df = load_crypto("BTCUSDT")
    if df is None:
        print("SKIP: no crypto data")
        return

    df = create_features(df)
    n = len(df); te=int(n*0.6); ve=int(n*0.8)
    fc = [c for c in df.columns if c not in ["open","high","low","close","volume"]]
    target = (df["close"].shift(-1)/df["close"]-1>0).astype(int)

    from sklearn.linear_model import LogisticRegression
    X_tr = df.iloc[:te][fc].dropna()
    y_tr = target.loc[X_tr.index]
    X_oo = df.iloc[ve:][fc].dropna()
    m = LogisticRegression(random_state=42, max_iter=500)
    m.fit(X_tr, y_tr)
    p = m.predict(X_oo)
    tr, eq = run_backtest(df.iloc[ve:], p)
    r = metrics(tr, eq)
    print(f"Crypto LR: ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} wr={r['wr']:.4f} n={r['n']}")
    verdict = "REJECTED" if r['sharpe'] < 1.0 else "PROMISING"
    print(f"Verdict: {verdict}")
    Path("models/exp040_crypto_results.json").write_text(str(r))

if __name__ == "__main__":
    main()
