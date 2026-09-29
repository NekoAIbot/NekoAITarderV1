#!/usr/bin/env python3
"""EXP-063: Cross-Pair Divergence/Convergence (EURUSD vs GBPUSD Spread).

Hypothesis: The EURUSD-GBPUSD spread exhibits mean-reverting behavior. When the
spread deviates significantly from its rolling equilibrium, it tends to revert.
This is a relative-value trade: long the underperformer, short the outperformer.

Economic rationale:
- EURUSD and GBPUSD share the EUR/GBP cross-rate
- When EURUSD outperforms GBPUSD (or vice versa), it creates a divergence in
  relative value vs the cross-rate
- Mean reversion occurs when the EUR/GBP cross-rate adjusts
- This is a pairs/trading mechanism, not directional prediction

Mechanism:
1. Compute spread = EURUSD close - GBPUSD close (log ratio)
2. Compute rolling SMA of spread (60-day)
3. Signal: spread > rolling SMA + 2*std -> SELL spread (short EURUSD, long GBPUSD)
4. Signal: spread < rolling SMA - 2*std -> BUY spread (long EURUSD, short GBPUSD)
5. Each "trade" is a pair: 1 lot EURUSD + 1 lot GBPUSD
6. Exit after 5 days or when spread reverts to mean

All signals are leakage-free.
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

def compute_spread(eurusd, gbpusd):
    """Compute log spread: log(EURUSD close / GBPUSD close)"""
    return np.log(eurusd["close"] / gbpusd["close"])

def spread_signals(spread, sma_period=60, threshold=2.0):
    """Generate spread mean-reversion signals.

    spread = log(EURUSD / GBPUSD)

    Signal:
    - 1 = BUY spread (long EURUSD, short GBPUSD): spread below mean - threshold*std
    - -1 = SELL spread (short EURUSD, long GBPUSD): spread above mean + threshold*std
    - 0 = no signal
    """
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    sig = np.zeros(len(spread), dtype=int)

    for i in range(sma_period, len(spread)):
        if np.isnan(sma.iloc[i]) or np.isnan(std.iloc[i]):
            continue
        if spread.iloc[i] > sma.iloc[i] + threshold * std.iloc[i]:
            sig[i] = -1  # SELL spread
        elif spread.iloc[i] < sma.iloc[i] - threshold * std.iloc[i]:
            sig[i] = 1  # BUY spread

    return sig

def run_pair_bt(eurusd, gbpusd, sig, hold_bars=5, em_eur=None, em_gbp=None):
    """Run backtest for the pair trade.

    Each trade involves:
    - Buying EURUSD (if sig=1) or Selling EURUSD (if sig=-1)
    - Doing the opposite for GBPUSD
    - Exiting both legs after hold_bars
    """
    if em_eur is None:
        em_eur = ExecutionModel(spread=0.00006, slippage=0.00003)
    if em_gbp is None:
        em_gbp = ExecutionModel(spread=0.00006, slippage=0.00003)

    cap = 100000.0
    pos = None  # Direction: 1=buy spread, -1=sell spread
    ep_eur = None
    ep_gbp = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0

    for i in range(len(sig) - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False

        # Manage existing position
        if pos is not None and bh >= hold_bars:
            # Exit EURUSD leg
            xs_eur = Side.SELL if pos == 1 else Side.BUY
            xp_eur = em_eur.get_fill_price(eurusd.iloc[i]["open"], xs_eur, False)
            pnl_eur = (xp_eur - ep_eur) if pos == 1 else (ep_eur - xp_eur)
            # Exit GBPUSD leg (opposite direction)
            xs_gbp = Side.BUY if pos == 1 else Side.SELL
            xp_gbp = em_gbp.get_fill_price(gbpusd.iloc[i]["open"], xs_gbp, False)
            pnl_gbp = (ep_gbp - xp_gbp) if pos == 1 else (xp_gbp - ep_gbp)

            total_pnl = pnl_eur + pnl_gbp
            cap += total_pnl
            tr.append((total_pnl, ep_eur, ep_gbp, xp_eur, xp_gbp, i))
            pos = None
            bh = 0
            ch = True

        # Enter new position
        if pos is None and s != 0:
            op_eur = eurusd.iloc[i]["open"]
            op_gbp = gbpusd.iloc[i]["open"]
            # EURUSD leg
            sd_eur = Side.BUY if s == 1 else Side.SELL
            ep_eur = em_eur.get_fill_price(op_eur, sd_eur, True)
            # GBPUSD leg (opposite direction)
            sd_gbp = Side.SELL if s == 1 else Side.BUY
            ep_gbp = em_gbp.get_fill_price(op_gbp, sd_gbp, True)
            pos = s
            bh = 0
            ch = True

        if pos is not None:
            bh += 1

        if ch:
            eq_points.append((i, cap))

    eq_full = np.empty(len(sig))
    eq_full.fill(np.nan)
    for idx, cv in eq_points:
        eq_full[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq_full)):
        if np.isnan(eq_full[i]):
            eq_full[i] = last
        else:
            last = eq_full[i]

    return tr, eq_full

def metrics(tr_list, eq):
    pnls = np.array([t[0] for t in tr_list]) if tr_list else np.array([0])
    er = np.diff(eq) / eq[:-1]
    ann = np.sqrt(252)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    win = pnls[pnls > 0]
    lose = pnls[pnls <= 0]

    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    sortino = np.mean(er) / np.std(er[er < 0]) * ann if len(er[er < 0]) > 0 and np.std(er[er < 0]) > 0 else 0

    return dict(
        n=len(pnls),
        ret=(eq[-1] - eq[0]) / eq[0],
        sharpe=sharpe,
        sortino=sortino,
        max_dd=float(np.max(dd)) if len(dd) > 0 else 0,
        wr=float(np.mean(pnls > 0)),
        pf=float(np.sum(win)) / abs(np.sum(lose)) if len(lose) > 0 and np.sum(lose) != 0 else float('inf'),
        exp=float(np.mean(pnls)),
    )

def main():
    print("=" * 70)
    print("EXP-063: Cross-Pair Divergence/Convergence (EURUSD vs GBPUSD)")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    gbpusd = load_fx_daily("GBPUSD")

    # Align by date
    common_idx = eurusd.index.intersection(gbpusd.index)
    eurusd = eurusd.loc[common_idx]
    gbpusd = gbpusd.loc[common_idx]

    print(f"\nData: {len(common_idx)} common daily bars")
    print(f"  EURUSD: {eurusd.index[0].date()} to {eurusd.index[-1].date()}")
    print(f"  GBPUSD: {gbpusd.index[0].date()} to {gbpusd.index[-1].date()}")

    # Compute spread
    spread = compute_spread(eurusd, gbpusd)

    # Generate signals
    sig = spread_signals(spread)
    n_signals = np.sum(sig != 0)
    print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

    if n_signals < 5:
        print("  Too few signals")
        return

    # Run backtest
    tr, eq = run_pair_bt(eurusd, gbpusd, sig)
    print(f"  Completed trades: {len(tr)}")

    if len(tr) < 3:
        print("  Too few completed trades")
        return

    r = metrics(tr, eq)
    print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
          f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f} "
          f"sortino={r['sortino']:.4f} maxdd={r['max_dd']:.4f}")

    # Walk-forward
    ps = len(sig) // 6
    wf_sharpes = []
    wf_trades = []
    for p in range(6):
        s = p * ps
        e = (p + 1) * ps if p < 5 else len(sig)
        period_eur = eurusd.iloc[s:e]
        period_gbp = gbpusd.iloc[s:e]
        period_spread = compute_spread(period_eur, period_gbp)
        sig_p = spread_signals(period_spread)
        tr_p, eq_p = run_pair_bt(period_eur, period_gbp, sig_p)
        if len(tr_p) >= 2:
            r_p = metrics(tr_p, eq_p)
            print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                  f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")
            wf_sharpes.append(r_p['sharpe'])
            wf_trades.append(r_p['n'])

    if wf_sharpes:
        print(f"  WF avg: {np.mean(wf_sharpes):.4f}")

    # DSR and PBO
    returns = np.diff(eq) / eq[:-1]
    n = len(returns)
    if n >= 10:
        sr = np.mean(returns) / np.std(returns) * np.sqrt(252) if np.std(returns) > 0 else 0
        if 63 > 1:
            em = np.sqrt(2 * np.log(63)) - (np.log(4 * np.pi) + np.log(np.log(63))) / (2 * np.sqrt(2 * np.log(63)))
        else:
            em = 0
        sigma_sr = np.sqrt(1 / (n - 1))
        dsr = (sr - em) / sigma_sr if sigma_sr > 0 else 0
        from math import erf
        p_value = 0.5 * (1 - erf(dsr / np.sqrt(2)))
        p_value = max(0.0, min(1.0, p_value))
        print(f"\n  DSR: {dsr:.4f} (p={p_value:.4f})")
        if p_value < 0.05:
            print(f"  *** STATISTICALLY SIGNIFICANT ***")
        else:
            print(f"  NOT significant at 5%")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
