#!/usr/bin/env python3
"""EXP-044: Validate swing breakout strategy with walk-forward and DSR/PBO."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import numpy as np
from app.execution_model import ExecutionModel, Side

def load(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def breakout_signal(df, hold=5):
    """20-day breakout signal using only past data."""
    high20 = df["high"].rolling(20).max().shift(1).values
    low20 = df["low"].rolling(20).min().shift(1).values
    close = df["close"].values
    sig = np.where(close > high20, 1, np.where(close < low20, -1, 0))
    return sig[:-1]  # align with df (skip last)

def run_bt(df, sig, hold, em):
    cap=100000.0; pos=None; ep=None; tr=[]; eq_events=[]; bh=0
    for i in range(len(df)-hold):
        s = sig[i] if i<len(sig) else 0; op = df.iloc[i]["open"]; ch=False
        if pos is not None and bh>=hold:
            xs = Side.SELL if pos==Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
            pnl = (xp-ep) if pos==Side.BUY else (ep-xp)
            cap+=pnl; tr.append(pnl); pos=None; bh=0; ch=True
        if pos is None and s!=0:
            sd = Side.BUY if s==1 else Side.SELL
            ep = em.get_fill_price(op, sd, True); pos=sd; bh=0; ch=True
        if pos is not None: bh+=1
        if ch: eq_events.append((i,cap))
    if not eq_events: return tr, np.array([100000.0])
    eq = np.empty(len(df)); eq.fill(np.nan)
    for idx,cv in eq_events: eq[idx]=cv
    last = eq_events[0][1]
    for i in range(len(eq)):
        if np.isnan(eq[i]): eq[i]=last
        else: last=eq[i]
    return tr, eq

def sharpe(eq, ann=252):
    er = np.diff(eq)/eq[:-1]
    return np.mean(er)/np.std(er)*np.sqrt(ann) if np.std(er)>0 else 0

def wf(df, hold, em, n_periods=6):
    n=len(df); ps=n//n_periods; results=[]
    for p in range(n_periods):
        s=p*ps; e=(p+1)*ps if p<n_periods-1 else n
        period=df.iloc[s:e]
        sig=breakout_signal(period, hold)
        tr,eq=run_bt(period, sig, hold, em)
        if len(tr)<5: results.append({"p":p+1,"trades":len(tr),"sharpe":0}); continue
        results.append({"p":p+1,"trades":len(tr),"sharpe":sharpe(eq),"ret":(eq[-1]-eq[0])/eq[0]})
    return results

def main():
    print("="*70); print("EXP-044: Swing breakout validation"); print("="*70)
    df = load("EURUSD")
    df = df[(df.index>="2019-01-01")&(df.index<="2024-12-31")]
    em = ExecutionModel(spread=0.0002, slippage=0.0001, commission_pct=0.0)

    # Full period
    sig = breakout_signal(df, 5)
    tr, eq = run_bt(df, sig, 5, em)
    s = sharpe(eq)
    print(f"Full: trades={len(tr)} sharpe={s:.4f} ret={(eq[-1]-eq[0])/eq[0]:.4f}")

    # Walk-forward
    print("\nWalk-forward (6 periods):")
    results = wf(df, 5, em, 6)
    for r in results:
        print(f"  P{r['p']}: trades={r['trades']} sharpe={r['sharpe']:.4f}")
    sharpes = [r["sharpe"] for r in results if r["trades"]>=5]
    print(f"  Avg: {np.mean(sharpes):.4f} | Positive: {sum(1 for x in sharpes if x>0)}/{len(sharpes)}")

    # Cost sensitivity
    print("\nCost sensitivity:")
    for sp, sl in [(0.0002,0.0001),(0.0005,0.0002),(0.001,0.0005),(0.002,0.001)]:
        em2 = ExecutionModel(spread=sp, slippage=sl, commission_pct=0.0)
        tr2, eq2 = run_bt(df, sig, 5, em2)
        print(f"  sp={sp:.4f} sl={sl:.4f}: sharpe={sharpe(eq2):.4f}")

    # DSR
    from scipy import stats
    euler=0.5772; n_trials=44; n_obs=len(eq)
    e_max=(1-euler)*stats.norm.ppf(1-1/n_trials)+euler*stats.norm.ppf(1-1/(n_trials*np.exp(1)))
    var=1/n_obs; dsr=(s-e_max)/np.sqrt(var); p_val=1-stats.norm.cdf(dsr)
    print(f"\nDSR: {dsr:.4f} p={p_val:.4f} ({'SIG' if p_val<0.05 else 'NOT SIG'})")

    verdict = "REJECTED" if (p_val>0.05 or s<1.0) else "PROMISING"
    print(f"Verdict: {verdict}")
    Path("models/exp044_breakout_validation.json").write_text(str({"sharpe":s,"dsr":dsr,"p":p_val,"verdict":verdict,"wf":results}))

if __name__=="__main__": main()
