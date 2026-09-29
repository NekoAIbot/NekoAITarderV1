#!/usr/bin/env python3
"""EXP-069: Phase 5 — Temporal Robustness

Tests whether the EXP-063 result survives:
- Different training windows
- Expanding windows
- Leave-one-period-out testing
- High/low volatility sub-periods
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def load_fx_daily(symbol="EURUSD", start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    df = df[(df.index >= start) & (df.index <= end)].dropna()
    return df

def compute_metrics(e, g, sig, hold_bars=5):
    """Close-to-close backtest."""
    n = min(len(e), len(g), len(sig))
    tr = []
    cap = 100000.0
    eq_points = [(0, cap)]
    pos = 0
    bh = 0
    entry_e = entry_g = None

    for i in range(n - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        ch = False

        if pos != 0 and bh >= hold_bars:
            exit_e = e.iloc[i]["close"]
            exit_g = g.iloc[i]["close"]
            if pos == 1: pnl = (exit_e - entry_e) + (entry_g - exit_g)
            else: pnl = (entry_e - exit_e) + (exit_g - entry_g)
            cap += pnl; tr.append(pnl)
            pos = 0; bh = 0; ch = True

        if pos == 0 and s != 0:
            entry_e = e.iloc[i]["close"]
            entry_g = g.iloc[i]["close"]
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

    pnls = np.array(tr) if tr else np.array([0])
    er = np.diff(eq) / eq[:-1]
    ann = np.sqrt(252)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    wins = pnls[pnls > 0]; losses = pnls[pnls <= 0]
    sharpe = np.mean(er) / np.std(er) * ann if np.std(er) > 0 and len(er) > 1 else 0
    return dict(
        n=len(pnls), ret=(eq[-1]-eq[0])/eq[0], sharpe=sharpe,
        wr=float(np.mean(pnls>0)),
        pf=float(wins.sum())/abs(losses.sum()) if len(losses)>0 and losses.sum()!=0 else float('inf'),
        exp=float(np.mean(pnls)), max_dd=float(np.max(dd)) if len(dd)>0 else 0,
    )

def generate_signals(spread, sma_period=60, threshold=2.0):
    """Generate signals from spread."""
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    z = (spread - sma) / std
    sig = np.zeros(len(spread), dtype=int)
    sig[z > threshold] = -1
    sig[z < -threshold] = 1
    return sig

def main():
    print("=" * 70)
    print("EXP-069: Temporal Robustness Analysis")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    gbpusd = load_fx_daily("GBPUSD")
    common_idx = eurusd.index.intersection(gbpusd.index)
    e = eurusd.loc[common_idx]
    g = gbpusd.loc[common_idx]
    spread = np.log(e["close"] / g["close"])
    n = len(spread)

    # Baseline
    print("\n1. BASELINE (full period)")
    sig = generate_signals(spread)
    r = compute_metrics(e, g, sig)
    print(f"  Trades={r['n']} Sharpe={r['sharpe']:+.4f} PF={r['pf']:.4f}")

    # 2. Leave-one-period-out
    print("\n2. LEAVE-ONE-PERIOD-OUT")
    chunk_size = n // 6
    for p in range(6):
        s = p * chunk_size
        end = (p + 1) * chunk_size if p < 5 else n
        # Remove period p
        mask = np.ones(n, dtype=bool)
        mask[s:end] = False
        period_spread = spread[mask]
        period_e = e[mask]
        period_g = g[mask]
        # Align by index
        common = period_e.index.intersection(period_g.index)
        pe = period_e.loc[common]
        pg = period_g.loc[common]
        ps = np.log(pe["close"] / pg["close"])
        sig_p = generate_signals(ps)
        r = compute_metrics(pe, pg, sig_p)
        removed_year = spread.index[s].year if s < n else "?"
        print(f"  Without period {p+1} ({removed_year}): Trades={r['n']} Sharpe={r['sharpe']:+.4f}")

    # 3. Expanding window (train on first N, test on rest)
    print("\n3. EXPANDING WINDOW (growing training set)")
    for train_frac in [0.3, 0.5, 0.7]:
        train_end = int(n * train_frac)
        # Compute SMA only on training portion
        train_spread = spread.iloc[:train_end]
        train_sma = train_spread.rolling(60).mean()
        train_std = train_spread.rolling(60).std()
        # Apply to test portion
        test_spread = spread.iloc[train_end:]
        # Use last SMA from training as constant for test
        last_sma = train_sma.iloc[-1]
        last_std = train_std.iloc[-1]
        if np.isnan(last_std) or last_std == 0:
            print(f"  Train {train_frac:.0%}: insufficient training data")
            continue
        test_z = (test_spread - last_sma) / last_std
        test_sig = np.zeros(len(test_spread), dtype=int)
        test_sig[test_z > 2.0] = -1
        test_sig[test_z < -2.0] = 1
        # Need aligned e, g for test
        test_e = e.iloc[train_end:]
        test_g = g.iloc[train_end:]
        min_len = min(len(test_e), len(test_g), len(test_sig))
        r = compute_metrics(test_e, test_g, test_sig[:min_len])
        print(f"  Train {train_frac:.0%} ({spread.index[0].date()} to {spread.index[train_end].date()}): "
              f"Trades={r['n']} Sharpe={r['sharpe']:+.4f}")

    # 4. Rolling windows (re-estimate SMA/STD each year)
    print("\n4. ROLLING WINDOW (re-estimate parameters each year)")
    for year_start in [2019, 2020, 2021, 2022, 2023, 2024]:
        year_end = year_start + 1
        mask = (spread.index >= f"{year_start}-01-01") & (spread.index < f"{year_end}-01-01")
        if mask.sum() < 20:
            continue
        period_spread = spread[mask]
        sma = period_spread.rolling(60).mean()
        std = period_spread.rolling(60).std()
        z = (period_spread - sma) / std
        sig_p = np.zeros(len(period_spread), dtype=int)
        sig_p[z > 2.0] = -1
        sig_p[z < -2.0] = 1
        period_e = e[mask]
        period_g = g[mask]
        common = period_e.index.intersection(period_g.index)
        pe = period_e.loc[common]
        pg = period_g.loc[common]
        sig_p = sig_p[:len(common)]
        r = compute_metrics(pe, pg, sig_p)
        print(f"  {year_start}: Trades={r['n']} Sharpe={r['sharpe']:+.4f}")

    # 5. High/low volatility sub-periods
    print("\n5. VOLATILITY SUB-PERIODS")
    eurusd_ret = eurusd["close"].pct_change()
    spread_vol = spread.rolling(60).std()
    spread_vol_pct = spread_vol.rank(pct=True)
    for vol_label, vol_low, vol_high in [("Low Vol Bottom 20%", 0, 0.2),
                                          ("Mid Vol 40-60%", 0.4, 0.6),
                                          ("High Vol Top 20%", 0.8, 1.0)]:
        mask = (spread_vol_pct >= vol_low) & (spread_vol_pct < vol_high)
        mask = mask.reindex(spread.index, fill_value=False).values
        period_spread = spread[mask]
        if len(period_spread) < 20:
            continue
        sma = period_spread.rolling(30).mean()
        std = period_spread.rolling(30).std()
        z = (period_spread - sma) / std
        sig_p = np.zeros(len(period_spread), dtype=int)
        sig_p[z > 2.0] = -1
        sig_p[z < -2.0] = 1
        period_e = e[mask]
        period_g = g[mask]
        r = compute_metrics(period_e, period_g, sig_p)
        print(f"  {vol_label}: Trades={r['n']} Sharpe={r['sharpe']:+.4f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
