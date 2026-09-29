#!/usr/bin/env python3
"""EXP-038: CPCV statistical validation of Gold 1H momentum."""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side

def load():
    df = Path("data/raw/xauusd/GC_F_1h.parquet")
    d = pd.read_parquet(df)
    if not isinstance(d.index, pd.DatetimeIndex):
        try: d.index = pd.to_datetime(d.index, utc=True)
        except: d.index = pd.DatetimeIndex(d.index).tz_localize(None)
    return d

def run_bt(df, em):
    cv = df["close"].values; n = len(df)
    sig = np.zeros(n, dtype=int)
    for t in range(2, n): sig[t] = 1 if cv[t-1] > cv[t-2] else -1
    dw = df.iloc[1:-1]; sw = sig[:-1]
    cap = 100000.0; pos = None; ep = None; tr = []; eq = [cap]
    for i in range(len(dw)-1):
        s = sw[i]; op = dw.iloc[i]["open"]
        if pos is not None:
            xs = Side.SELL if pos==Side.BUY else Side.BUY
            xp = em.get_fill_price(dw.iloc[i+1]["open"], xs, False)
            cap += (xp-ep) if pos==Side.BUY else (ep-xp); tr.append(cap-100000); pos = None
        if s != 0 and pos is None:
            sd = Side.BUY if s==1 else Side.SELL
            ep = em.get_fill_price(op, sd, True); pos = sd
        eq.append(cap)
    return np.array(tr), np.array(eq)

def sharpe(eq, ann=24*252):
    """Equity-curve Sharpe (time-normalized)."""
    er = np.diff(eq)/eq[:-1]
    if len(er) < 2 or np.std(er) == 0: return 0.0
    return np.mean(er)/np.std(er)*np.sqrt(ann)

def cpcv_pbo(returns, n_groups=6, n_splits=100):
    """Simplified CPCV: estimate PBO via group permutation."""
    n = len(returns); g = n//n_groups
    groups = [returns[i:i+g] for i in range(0, n-g+1, g)]
    if len(groups) < n_groups: return None, None
    actual_best = max(np.mean(r) for r in groups)
    wins = 0
    rng = np.random.default_rng(42)
    for _ in range(n_splits):
        perm = rng.permutation(len(groups))
        best_perm = max(np.mean(groups[i]) for i in perm[:n_groups])
        if best_perm >= actual_best: wins += 1
    return wins/n_splits, actual_best

def dsr(observed, n_trials, n_obs):
    """Deflated Sharpe Ratio."""
    from scipy import stats
    euler = 0.5772156649
    e_max = (1-euler)*stats.norm.ppf(1-1/n_trials) + euler*stats.norm.ppf(1-1/(n_trials*np.exp(1)))
    var = (1 + (-0.0) + 0)/1  # simplified: assume normal
    var = 1/n_obs
    d = (observed - e_max)/np.sqrt(var)
    return d, 1-stats.norm.cdf(d)

def main():
    print("EXP-038: CPCV/DSR for Gold 1H Momentum")
    df = load(); em = ExecutionModel(spread=0.001, slippage=0.0005)
    tr, eq = run_bt(df, em)
    s = sharpe(eq)
    print(f"  Trades: {len(tr)} Sharpe (equity): {s:.4f}")
    pbo, ab = cpcv_pbo(tr)
    print(f"  PBO: {pbo:.4f} (lower=better)")
    d, p = dsr(s, 34, len(eq))
    print(f"  DSR: {d:.4f} p={p:.4f}")
    verdict = "REJECTED" if (pbo and pbo > 0.5) or (d and p > 0.05) else "PROMISING"
    print(f"  Verdict: {verdict}")
    Path("models/exp038_cpcv.json").write_text(str({"sharpe": s, "pbo": pbo, "dsr": d, "p": p, "verdict": verdict}))

main()
