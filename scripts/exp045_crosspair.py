#!/usr/bin/env python3
"""EXP-045: Cross-pair lead/lag features for FX direction.

Hypothesis: GBPUSD and USDJPY lead EURUSD at 1H timeframe.
Features include past returns of correlated pairs.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import numpy as np
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION

def load_pair(symbol):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("1h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def build_features(target_df, aux_dfs):
    """Merge auxiliary pair returns onto target timestamps."""
    df = target_df.copy()
    for name, aux in aux_dfs.items():
        close = aux["close"]
        rets = close.pct_change()
        # Reindex to target timestamps (forward-fill last known value)
        rets = rets.reindex(df.index, method="ffill")
        for h in [1, 3, 5, 10]:
            df[f"{name}_r{h}"] = rets.shift(h)  # shift ensures past-only
    return df

def run_bt(df, sig, em=DEFAULT_FX_EXECUTION):
    cap = 100000.0; pos = None; ep = None; tr = []; eq = [cap]
    for i in range(len(df)-1):
        s = sig[i] if i < len(sig) else 0
        op = df.iloc[i]["open"]
        if pos is not None:
            xs = Side.SELL if pos == Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i+1]["open"], xs, False)
            pnl = (xp-ep) if pos == Side.BUY else (ep-xp)
            cap += pnl; tr.append(pnl); pos = None
        if s != 0 and pos is None:
            sd = Side.BUY if s == 1 else Side.SELL
            ep = em.get_fill_price(op, sd, True); pos = sd
        eq.append(cap)
    return tr, eq

def metrics(tr, eq):
    p = np.array(tr); er = np.diff(eq)/eq[:-1]; ann = np.sqrt(24*252)
    peak = np.maximum.accumulate(eq); dd = (peak-eq)/peak
    return dict(n=len(p), ret=(eq[-1]-eq[0])/eq[0],
        sharpe=np.mean(er)/np.std(er)*ann if np.std(er)>0 else 0,
        sortino=np.mean(er)/np.std(er[er<0])*ann if len(er[er<0])>0 and np.std(er[er<0])>0 else 0,
        max_dd=float(np.max(dd)) if len(dd)>0 else 0,
        wr=float(np.mean(p>0)),
        pf=float(np.sum(p[p>0]))/abs(np.sum(p[p<=0])) if np.sum(p[p<=0])!=0 else float('inf'),
        exp=float(np.mean(p)))

def main():
    print("="*70)
    print("EXP-045: Cross-pair lead/lag features for FX direction")
    print("="*70)

    target = load_pair("EURUSD")
    gbp = load_pair("GBPUSD")
    jpy = load_pair("USDJPY")

    # Use overlapping period
    start = max(target.index[0], gbp.index[0], jpy.index[0])
    end = min(target.index[-1], gbp.index[-1], jpy.index[-1])
    target = target[(target.index >= start) & (target.index <= end)]
    gbp = gbp[(gbp.index >= start) & (gbp.index <= end)]
    jpy = jpy[(jpy.index >= start) & (jpy.index <= end)]

    print(f"Data: {len(target)} 1H bars | {target.index[0]} to {target.index[-1]}")

    # Build features with cross-pair returns
    df = build_features(target, {"gbp": gbp, "jpy": jpy})
    df["r1"] = df["close"].pct_change()
    for w in [5, 10, 20]:
        df[f"v{w}"] = df["r1"].rolling(w).std()
    df = df.dropna()

    n = len(df); te = int(n*0.6); ve = int(n*0.8)
    fc = [c for c in df.columns if c not in ["open","high","low","close","volume"]]
    target_col = (df["close"].shift(-1)/df["close"] - 1 > 0).astype(int)

    from sklearn.ensemble import RandomForestClassifier

    # Base: only EURUSD features
    base_fc = ["r1", "v5", "v10", "v20"]
    X_tr = df.iloc[:te][base_fc].dropna()
    y_tr = target_col.loc[X_tr.index]
    m_base = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42, n_jobs=-1)
    m_base.fit(X_tr, y_tr)
    p_base = m_base.predict(df.iloc[ve:][base_fc])
    tr_base, eq_base = run_bt(df.iloc[ve:], p_base)
    r_base = metrics(tr_base, eq_base)

    # Cross-pair: add GBPUSD and USDJPY features
    X_tr2 = df.iloc[:te][fc].dropna()
    y_tr2 = target_col.loc[X_tr2.index]
    m_cross = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42, n_jobs=-1)
    m_cross.fit(X_tr2, y_tr2)
    p_cross = m_cross.predict(df.iloc[ve:][fc])
    tr_cross, eq_cross = run_bt(df.iloc[ve:], p_cross)
    r_cross = metrics(tr_cross, eq_cross)

    print(f"\nBase RF:   ret={r_base['ret']:.6f} sharpe={r_base['sharpe']:.4f} wr={r_base['wr']:.4f} n={r_base['n']}")
    print(f"Cross RF:  ret={r_cross['ret']:.6f} sharpe={r_cross['sharpe']:.4f} wr={r_cross['wr']:.4f} n={r_cross['n']}")
    print(f"Improvement: sharpe {r_base['sharpe']:.4f} -> {r_cross['sharpe']:.4f}")

    results = {"base": r_base, "cross": r_cross}
    Path("models/exp045_crosspair.json").write_text(pd.Series(results).to_json())

if __name__ == "__main__":
    main()
