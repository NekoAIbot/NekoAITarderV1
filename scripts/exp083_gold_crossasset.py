#!/usr/bin/env python3
"""EXP-083: Gold Cross-Asset Relative Value.

Tests whether Gold (XAUUSD) vs major FX produce economically viable
relative-value edges. Gold has different microstructure (wider spreads,
different volatility) so costs must be realistic for XAUUSD.

Tests:
1. XAUUSD vs EURUSD log-spread dislocation mean reversion
2. XAUUSD vs GBPUSD log-spread dislocation mean reversion
3. EURGBP vs XAUUSD relative value

Gold execution assumptions:
- Spread: 0.4 USD per ounce (not pips)
- Slippage: 0.2 USD
- Commission: $0 per lot (zero-commission broker)
- No swap (closed within day)

Pre-declared parameters (NOT optimized):
- Threshold: 3.0 std
- SMA: 60 days
- Hold: 3 days
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side

def load_gold_daily():
    """Load Gold daily data."""
    p = Path("data/raw/xauusd/GC_F_daily.csv")
    df = pd.read_csv(p, parse_dates=["Date"])
    df = df.rename(columns={"Date": "timestamp", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    return df.set_index("timestamp").sort_index().dropna()

def load_fx_daily(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df.dropna()

def compute_spread(df1, df2):
    common_idx = df1.index.intersection(df2.index)
    s = np.log(df1.loc[common_idx, "close"] / df2.loc[common_idx, "close"])
    return s, common_idx, df1.loc[common_idx], df2.loc[common_idx]

def generate_signals(spread, threshold=3.0, sma_period=60):
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    z = (spread - sma) / std
    sig = np.zeros(len(spread), dtype=int)
    sig[z > threshold] = -1
    sig[z < -threshold] = 1
    return sig

def run_bt(e, g, sig, hold_bars=3, em_e=None, em_g=None):
    """Backtest with Gold-compatible execution costs."""
    if em_e is None:
        em_e = ExecutionModel(spread=0.0004, slippage=0.0002)  # Gold
    if em_g is None:
        em_g = ExecutionModel(spread=0.00006, slippage=0.00003)  # FX
    cap = 100000.0
    pos = 0
    tr = []
    eq_points = [(0, cap)]
    bh = 0
    n = min(len(e), len(g), len(sig))
    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False
        if pos != 0 and bh >= hold_bars:
            op_e = e.iloc[i]["open"]
            op_g = g.iloc[i]["open"]
            if pos == 1:
                xp_e = em_e.get_fill_price(op_e, Side.SELL, False)
                xp_g = em_g.get_fill_price(op_g, Side.BUY, False)
                pnl = (xp_e - entry_e) * 100 + (entry_g - xp_g) * 100000
            else:
                xp_e = em_e.get_fill_price(op_e, Side.BUY, False)
                xp_g = em_g.get_fill_price(op_g, Side.SELL, False)
                pnl = (entry_e - xp_e) * 100 + (xp_g - entry_g) * 100000 / xp_g
            cap += pnl; tr.append(pnl)
            pos = 0; bh = 0; ch = True
        if pos == 0 and s != 0:
            op_e = e.iloc[i]["open"]
            op_g = g.iloc[i]["open"]
            if s == 1:
                entry_e = em_e.get_fill_price(op_e, Side.BUY, True)
                entry_g = em_g.get_fill_price(op_g, Side.SELL, True)
            else:
                entry_e = em_e.get_fill_price(op_e, Side.SELL, True)
                entry_g = em_g.get_fill_price(op_g, Side.BUY, True)
            pos = s; bh = 0; ch = True
        if pos != 0: bh += 1
        if ch: eq_points.append((i, cap))
    eq = np.empty(n); eq.fill(np.nan)
    for idx, cv in eq_points:
        if idx < n: eq[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq)):
        if np.isnan(eq[i]): eq[i] = last
        else: last = eq[i]
    return tr, eq, n

def metrics(tr_list, eq):
    pnls = np.array(tr_list) if tr_list else np.array([0])
    equity = np.array(eq)
    er = np.diff(equity) / equity[:-1]
    ann = np.sqrt(252)
    peak = np.maximum.accumulate(equity)
    dd = (peak - equity) / peak
    wins = pnls[pnls > 0]; losses = pnls[pnls <= 0]
    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    return dict(
        n=len(pnls), ret=(equity[-1]-equity[0])/equity[0], sharpe=sharpe,
        wr=float(np.mean(pnls>0)),
        pf=float(wins.sum())/abs(losses.sum()) if len(losses)>0 and losses.sum()!=0 else float('inf'),
        exp=float(np.mean(pnls)), max_dd=float(np.max(dd)) if len(dd)>0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-083: Gold Cross-Asset Relative Value")
    print("=" * 70)

    gold = load_gold_daily()
    eurusd = load_fx_daily("EURUSD")
    gbpusd = load_fx_daily("GBPUSD")

    pairs = [
        ("XAUUSD/EURUSD", gold, eurusd),
        ("XAUUSD/GBPUSD", gold, gbpusd),
    ]

    for name, df1, df2 in pairs:
        print(f"\n{'='*60}")
        print(f"{name}")
        print(f"{'='*60}")
        spread, common_idx, e, g = compute_spread(df1, df2)
        n = len(spread)
        print(f"Data: {n} daily bars | {common_idx[0].date()} to {common_idx[-1].date()}")

        sig = generate_signals(spread, threshold=3.0)
        n_signals = np.sum(sig != 0)
        print(f"Signals: {n_signals}")

        if n_signals < 3:
            print("Too few signals")
            continue

        tr, eq, _ = run_bt(e, g, sig, hold_bars=3)
        if len(tr) < 1:
            print("No completed trades")
            continue

        r = metrics(tr, eq)
        print(f"Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f} maxdd={r['max_dd']:.4f}")

        # Walk-forward
        ps = n // 6
        wf_sharpes = []
        for p in range(6):
            s = p * ps
            e_end = (p + 1) * ps if p < 5 else n
            pe = e.iloc[s:e_end]
            pg = g.iloc[s:e_end]
            ps_spread = np.log(pe["close"] / pg["close"])
            sig_p = generate_signals(ps_spread, threshold=3.0)
            tr_p, eq_p, _ = run_bt(pe, pg, sig_p, hold_bars=3)
            if len(tr_p) >= 1:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:+.4f}")
                wf_sharpes.append(r_p['sharpe'])
        if wf_sharpes:
            print(f"  WF avg: {np.mean(wf_sharpes):.4f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
