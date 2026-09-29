#!/usr/bin/env python3
"""EXP-074: Large Dislocation Relative-Value Research.

Tests whether MORE EXTREME dislocations in economically related FX pairs
produce proportionally larger gross edge per trade.

Pre-declared parameters (NOT optimized):
- Pairs: EURUSD/GBPUSD, EURUSD/USDJPY, GBPUSD/USDJPY
- Divergence thresholds: 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 std
- SMA window: 60 days
- Hold: 5 days
- Costs: realistic per market

Economic question:
Does edge increase faster than transaction costs?

If a 4-std dislocation produces >$500 gross edge per trade,
it may be economically viable even after commission.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side

JPY_SYMBOLS = {"USDJPY", "EURJPY", "GBPJPY"}
def get_exec(symbol):
    if symbol in JPY_SYMBOLS:
        return ExecutionModel(spread=0.006, slippage=0.003)
    return ExecutionModel(spread=0.00006, slippage=0.00003)

def load_fx_daily(symbol="EURUSD", start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    df = df[(df.index >= start) & (df.index <= end)].dropna()
    return df

def compute_spread(df1, df2):
    """Compute log spread."""
    common_idx = df1.index.intersection(df2.index)
    s = np.log(df1.loc[common_idx, "close"] / df2.loc[common_idx, "close"])
    return s, common_idx, df1.loc[common_idx], df2.loc[common_idx]

def generate_signals(spread, threshold, sma_period=60):
    """Generate signals at given threshold."""
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    z = (spread - sma) / std
    sig = np.zeros(len(spread), dtype=int)
    sig[z > threshold] = -1
    sig[z < -threshold] = 1
    return sig

def run_pair_bt(e, g, sig, hold_bars=5, em_e=None, em_g=None):
    """Run pairs backtest with execution costs."""
    if em_e is None:
        em_e = get_exec("EURUSD")
    if em_g is None:
        em_g = get_exec("GBPUSD")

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
                pnl = (xp_e - entry_e) * 100000 + (entry_g - xp_g) * 100000
            else:
                xp_e = em_e.get_fill_price(op_e, Side.BUY, False)
                xp_g = em_g.get_fill_price(op_g, Side.SELL, False)
                pnl = (entry_e - xp_e) * 100000 + (xp_g - entry_g) * 100000
            cap += pnl
            tr.append(pnl)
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

def test_pair(sym1, sym2, thresholds):
    """Test a pair across multiple thresholds."""
    df1 = load_fx_daily(sym1)
    df2 = load_fx_daily(sym2)
    spread, common_idx, e, g = compute_spread(df1, df2)
    n = len(spread)

    em1 = get_exec(sym1)
    em2 = get_exec(sym2)

    results = {}
    for thr in thresholds:
        sig = generate_signals(spread, thr)
        n_signals = np.sum(sig != 0)
        if n_signals < 3:
            results[thr] = {"trades": 0, "sharpe": 0, "exp": 0}
            continue

        tr, eq, n_trades = run_pair_bt(e, g, sig, em_e=em1, em_g=em2)
        if len(tr) < 2:
            results[thr] = {"trades": 0, "sharpe": 0, "exp": 0}
            continue

        r = metrics(tr, eq)
        results[thr] = {
            "trades": r["n"],
            "sharpe": r["sharpe"],
            "pf": r["pf"],
            "exp": r["exp"],
            "wr": r["wr"],
            "ret": r["ret"],
        }
    return results

def main():
    print("=" * 70)
    print("EXP-074: Large Dislocation Relative-Value Research")
    print("=" * 70)

    thresholds = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

    pairs = [
        ("EURUSD", "GBPUSD"),
        ("EURUSD", "USDJPY"),
        ("GBPUSD", "USDJPY"),
    ]

    all_results = {}
    for sym1, sym2 in pairs:
        print(f"\n{'='*60}")
        print(f"{sym1}/{sym2}")
        print(f"{'='*60}")
        results = test_pair(sym1, sym2, thresholds)
        all_results[f"{sym1}/{sym2}"] = results

        print(f"\n  {'Threshold':>10} | {'Trades':>6} | {'Sharpe':>8} | {'PF':>8} | {'Exp($)':>10} | {'WR':>6}")
        print(f"  {'-'*10}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}-+-{'-'*10}-+-{'-'*6}")
        for thr in thresholds:
            r = results[thr]
            if r["trades"] > 0:
                print(f"  {thr:>10.1f} | {r['trades']:>6d} | {r['sharpe']:>+8.4f} | {r['pf']:>8.4f} | {r['exp']:>10.2f} | {r['wr']:>6.3f}")
            else:
                print(f"  {thr:>10.1f} | {'N/A':>6} | {'N/A':>8} | {'N/A':>8} | {'N/A':>10} | {'N/A':>6}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Find the best threshold for each pair
    for pair_name, results in all_results.items():
        best_thr = None
        best_sharpe = -999
        for thr, r in results.items():
            if r["trades"] > 0 and r["sharpe"] > best_sharpe:
                best_sharpe = r["sharpe"]
                best_thr = thr
        if best_thr:
            r = results[best_thr]
            print(f"\n  {pair_name}: Best threshold = {best_thr:.1f} std")
            print(f"    Trades={r['trades']} Sharpe={r['sharpe']:+.4f} Exp=${r['exp']:.2f}")
            if r["exp"] > 50:
                print(f"    *** ECONOMICALLY VIABLE (exp > $50/trade) ***")
            elif r["exp"] > 20:
                print(f"    Marginally viable (exp > $20/trade)")
            else:
                print(f"    NOT economically viable (exp < $20/trade)")

    # Key question: does edge scale with threshold?
    print("\n" + "=" * 70)
    print("KEY QUESTION: Does edge increase faster than costs?")
    print("=" * 70)
    for pair_name, results in all_results.items():
        exps = [(thr, r["exp"]) for thr, r in results.items() if r["trades"] > 0]
        if len(exps) >= 2:
            exp_15 = exps[0][1] if exps[0][0] == 1.5 else None
            exp_40 = exps[-1][1] if exps[-1][0] == 4.0 else None
            if exp_15 and exp_40:
                ratio = exp_40 / exp_15 if exp_15 > 0 else 0
                print(f"  {pair_name}: Exp at 1.5std=${exp_15:.2f}, at 4.0std=${exp_40:.2f}, ratio={ratio:.2f}x")
                if ratio > 2.0:
                    print(f"    *** Edge scales SUPER-linearly with threshold ***")
                elif ratio > 1.0:
                    print(f"    Edge scales sub-linearly")
                else:
                    print(f"    Edge does NOT scale with threshold")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
