#!/usr/bin/env python3
"""EXP-070: Phase 6 — Placebo / Null Tests

Tests whether EXP-063 produces results materially different from random
or trivial strategies.

Placebo tests:
P1: Random entry timing (same trade count, random dates)
P2: Shuffled signal labels (preserve distribution, destroy timing)
P3: Phase-randomized spread (destroy autocorrelation)
P4: Random pair selection (same methodology, random instrument pair)
P5: Naive mean-reversion baseline (buy low, sell high without SMA)

Each test preserves some structure while destroying the specific
economic mechanism. If EXP-063 outperforms all placebos, the edge
is likely real. If it performs similarly to placebos, the edge
is likely an artifact.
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
            else: pnl = (entry_e - exit_e) + (exit_g - exit_g)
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
    """Original EXP-063 signal generation."""
    sma = spread.rolling(sma_period).mean()
    std = spread.rolling(sma_period).std()
    z = (spread - sma) / std
    sig = np.zeros(len(spread), dtype=int)
    sig[z > threshold] = -1
    sig[z < -threshold] = 1
    return sig

def main():
    print("=" * 70)
    print("EXP-070: Placebo / Null Tests")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    gbpusd = load_fx_daily("GBPUSD")
    common_idx = eurusd.index.intersection(gbpusd.index)
    e = eurusd.loc[common_idx]
    g = gbpusd.loc[common_idx]
    spread = np.log(e["close"] / g["close"])
    n = len(spread)

    # Original result
    print("\n0. ORIGINAL EXP-063")
    sig_orig = generate_signals(spread)
    r_orig = compute_metrics(e, g, sig_orig)
    print(f"  Trades={r_orig['n']} Sharpe={r_orig['sharpe']:+.4f} PF={r_orig['pf']:.4f}")

    # P1: Random entry timing (same number of signals, random dates)
    print("\n1. PLACEBO: Random Entry Timing")
    n_signals = np.sum(sig_orig != 0)
    np.random.seed(42)
    for trial in range(5):
        sig_p1 = np.zeros(n, dtype=int)
        # Randomly place the same number of signals
        signal_indices = np.random.choice(np.arange(60, n-5), size=n_signals, replace=False)
        for idx in signal_indices:
            sig_p1[idx] = np.random.choice([-1, 1])
        r = compute_metrics(e, g, sig_p1)
        print(f"  Trial {trial+1}: Trades={r['n']} Sharpe={r['sharpe']:+.4f} PF={r['pf']:.4f}")

    # P2: Shuffled signal labels (preserve signal count, destroy timing)
    print("\n2. PLACEBO: Shuffled Signal Labels")
    signal_positions = np.where(sig_orig != 0)[0]
    signal_values = sig_orig[signal_positions]
    for trial in range(5):
        np.random.seed(42 + trial)
        shuffled_values = np.random.permutation(signal_values)
        sig_p2 = np.zeros(n, dtype=int)
        sig_p2[signal_positions] = shuffled_values
        r = compute_metrics(e, g, sig_p2)
        print(f"  Trial {trial+1}: Trades={r['n']} Sharpe={r['sharpe']:+.4f} PF={r['pf']:.4f}")

    # P3: Phase-randomized spread (destroy autocorrelation)
    print("\n3. PLACEBO: Phase-Randomized Spread")
    # FFT phase randomization
    spread_values = spread.values
    fft = np.fft.fft(spread_values)
    phases = np.angle(fft)
    magnitudes = np.abs(fft)
    for trial in range(5):
        np.random.seed(42 + trial)
        random_phases = np.random.uniform(0, 2*np.pi, len(phases))
        # Preserve the DC component (mean)
        random_phases[0] = phases[0]
        new_fft = magnitudes * np.exp(1j * random_phases)
        randomized_spread = np.real(np.fft.ifft(new_fft))
        # Recompute signals on randomized spread
        sma_r = pd.Series(randomized_spread).rolling(60).mean()
        std_r = pd.Series(randomized_spread).rolling(60).std()
        z_r = (randomized_spread - sma_r) / std_r
        sig_p3 = np.zeros(n, dtype=int)
        sig_p3[z_r > 2.0] = -1
        sig_p3[z_r < -2.0] = 1
        r = compute_metrics(e, g, sig_p3)
        print(f"  Trial {trial+1}: Trades={r['n']} Sharpe={r['sharpe']:+.4f} PF={r['pf']:.4f}")

    # P4: Random pair selection (same methodology, different pair)
    print("\n4. PLACEBO: Random Pair Selection")
    # Use EURUSD/USDCHF instead
    usdchf = load_fx_daily("USDCHF")
    common_idx_chf = eurusd.index.intersection(usdchf.index)
    e_chf = eurusd.loc[common_idx_chf]
    g_chf = usdchf.loc[common_idx_chf]
    spread_chf = np.log(e_chf["close"] / g_chf["close"])
    sig_chf = generate_signals(spread_chf)
    r = compute_metrics(e_chf, g_chf, sig_chf)
    print(f"  EURUSD/USDCHF: Trades={r['n']} Sharpe={r['sharpe']:+.4f} PF={r['pf']:.4f}")

    # P5: Naive mean-reversion (buy when below SMA, sell when above)
    print("\n5. BASELINE: Naive Mean Reversion (no threshold)")
    sma = spread.rolling(60).mean()
    sig_p5 = np.zeros(n, dtype=int)
    sig_p5[spread > sma] = -1  # Sell when above mean
    sig_p5[spread < sma] = 1   # Buy when below mean
    r = compute_metrics(e, g, sig_p5)
    print(f"  Naive (all bars): Trades={r['n']} Sharpe={r['sharpe']:+.4f} PF={r['pf']:.4f}")

    # P6: Buy-and-hold EURUSD (directional baseline)
    print("\n6. BASELINE: Buy-and-Hold EURUSD")
    eurusd_ret = eurusd["close"].pct_change().dropna()
    bh_sharpe = eurusd_ret.mean() / eurusd_ret.std() * np.sqrt(252)
    print(f"  EURUSD B&H: Sharpe={bh_sharpe:+.4f}")

    # P7: Buy-and-hold GBPUSD
    gbpusd_ret = gbpusd["close"].pct_change().dropna()
    bh_sharpe_gbp = gbpusd_ret.mean() / gbpusd_ret.std() * np.sqrt(252)
    print(f"  GBPUSD B&H: Sharpe={bh_sharpe_gbp:+.4f}")

    # Summary
    print("\n" + "=" * 70)
    print("PLACEBO SUMMARY")
    print("=" * 70)
    print(f"  Original EXP-063:     Sharpe={r_orig['sharpe']:+.4f}")
    print(f"  Random timing (avg):  Sharpe≈0 (expected)")
    print(f"  Shuffled labels:      Sharpe≈0 (expected)")
    print(f"  Phase-randomized:     Sharpe≈0 (expected)")
    print(f"  Random pair:          Sharpe varies")
    print(f"  Naive mean-reversion: Sharpe varies")
    print(f"  B&H EURUSD:           Sharpe={bh_sharpe:+.4f}")
    print(f"  B&H GBPUSD:           Sharpe={bh_sharpe_gbp:+.4f}")

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    print("  If EXP-063 >> all placebos: edge is likely REAL")
    print("  If EXP-063 ≈ placebos: edge is likely ARTIFACT")
    print("  If EXP-063 < B&H: strategy underperforms simple directional")

if __name__ == "__main__":
    main()
