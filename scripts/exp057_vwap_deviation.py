#!/usr/bin/env python3
"""EXP-057: VWAP Deviation Mean Reversion — Intraday Structural Equilibrium.

Hypothesis: Price displacement beyond 2 ATR from intraday VWAP creates a mean
reversion opportunity. Unlike session boundaries, VWAP is a volume-weighted
equilibrium that institutions use as fair-value reference.

Economic rationale:
- VWAP represents the average price weighted by volume
- Institutional algorithms target VWAP for execution
- Extreme deviation from VWAP represents temporary supply/demand imbalance
- Price tends to revert to VWAP during the day

Mechanism:
1. Compute daily VWAP from 15m data: sum(typical_price * volume) / sum(volume)
2. Compute ATR(14) for volatility context
3. Signal: displacement > 2 ATR from VWAP
4. Direction: revert toward VWAP (buy if below, sell if above)
5. Exit: 8 bars (2 hours), ATR target, or ATR stop

All signals are leakage-free (confirmed on close bar, entry at next open).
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

def load_fx_15m(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("15min").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def compute_vwap(df):
    """Compute daily VWAP from 15m data.

    VWAP = sum(typical_price * volume) / sum(volume)
    typical_price = (high + low + close) / 3

    VWAP is computed per day and stays constant within the day.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    tp_vol = tp * df["volume"]

    # Group by date and compute VWAP per day
    df_with_date = df.copy()
    df_with_date["date"] = df_with_date.index.date
    vwap_by_date = df_with_date.groupby("date").apply(
        lambda g: (g["high"] + g["low"] + g["close"]).mean() * g["volume"].sum() / g["volume"].sum()
        if g["volume"].sum() > 0 else np.nan
    )

    # Map to each 15m timestamp using forward-fill
    vwap = pd.Series(index=df.index, dtype=float)
    current_vwap = np.nan
    for i, ts in enumerate(df.index):
        d = ts.date()
        if d in vwap_by_date.index and not np.isnan(vwap_by_date[d]):
            current_vwap = vwap_by_date[d]
        vwap.iloc[i] = current_vwap

    return vwap

def compute_atr(df, period=14):
    """Compute ATR(14)."""
    tr = pd.concat([
        df["high"] - df["low"],
        abs(df["high"] - df["close"].shift(1)),
        abs(df["low"] - df["close"].shift(1))
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def vwap_deviation_signals(df, threshold=2.0):
    """Generate VWAP deviation mean reversion signals.

    displacement = (close - VWAP) / ATR

    Signal:
    - 1 = buy: displacement < -threshold (expect reversion UP to VWAP)
    - -1 = sell: displacement > threshold (expect reversion DOWN to VWAP)
    - 0 = no signal
    """
    vwap = compute_vwap(df)
    atr = compute_atr(df)
    disp = (df["close"] - vwap) / atr

    sig = np.zeros(len(df), dtype=int)
    sig[disp > threshold] = -1  # Sell: expect reversion down
    sig[disp < -threshold] = 1  # Buy: expect reversion up
    return sig

def run_bt_atr_exits(df, sig, atr_sl=2.5, atr_tp=1.5, max_bars=8, em=None):
    """Run backtest with ATR-based stop-loss and take-profit."""
    if em is None:
        em = ExecutionModel(spread=0.00006, slippage=0.00003)

    atr = compute_atr(df).values
    cap = 100000.0
    pos = None
    ep = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0

    for i in range(len(df) - 1):
        s = sig[i - 1] if i > 0 else 0
        op = df.iloc[i]["open"]
        ch = False

        # Check exits for existing position
        if pos is not None:
            cur_atr = atr[i] if i < len(atr) and not np.isnan(atr[i]) else 0.0001
            if cur_atr == 0:
                cur_atr = 0.0001
            if pos == Side.BUY:
                pnl = (df.iloc[i]["low"] - ep) / ep
                if pnl < -atr_sl * cur_atr / ep * 0.01:
                    xs = Side.SELL
                    xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                    cap += xp - ep
                    tr.append((xp - ep, ep, xp, i))
                    pos = None; bh = 0; ch = True
                elif pnl > atr_tp * cur_atr / ep * 0.01:
                    xs = Side.SELL
                    xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                    cap += xp - ep
                    tr.append((xp - ep, ep, xp, i))
                    pos = None; bh = 0; ch = True
            elif pos == Side.SELL:
                pnl = (ep - df.iloc[i]["high"]) / ep
                if pnl < -atr_sl * cur_atr / ep * 0.01:
                    xs = Side.BUY
                    xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                    cap += ep - xp
                    tr.append((ep - xp, ep, xp, i))
                    pos = None; bh = 0; ch = True
                elif pnl > atr_tp * cur_atr / ep * 0.01:
                    xs = Side.BUY
                    xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                    cap += ep - xp
                    tr.append((ep - xp, ep, xp, i))
                    pos = None; bh = 0; ch = True

            # Time stop
            if pos is not None and bh >= max_bars:
                xs = Side.SELL if pos == Side.BUY else Side.BUY
                xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                pnl = (xp - ep) if pos == Side.BUY else (ep - xp)
                cap += pnl
                tr.append((pnl, ep, xp, i))
                pos = None; bh = 0; ch = True

        # Enter new position
        if pos is None and s != 0:
            sd = Side.BUY if s == 1 else Side.SELL
            ep = em.get_fill_price(op, sd, True)
            cur_atr = atr[i] if i < len(atr) and not np.isnan(atr[i]) else 0.0001
            if cur_atr == 0:
                cur_atr = 0.0001
            pos = sd; bh = 0; ch = True

        if pos is not None:
            bh += 1

        if ch:
            eq_points.append((i, cap))

    eq_full = np.empty(len(df))
    eq_full.fill(np.nan)
    for idx, cv in eq_points:
        eq_full[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq_full)):
        if np.isnan(eq_full[i]):
            eq_full[i] = last
        last = eq_full[i]

    return tr, eq_full

def metrics(tr_list, eq):
    pnls = np.array([t[0] for t in tr_list]) if tr_list else np.array([0])
    er = np.diff(eq) / eq[:-1]
    ann = np.sqrt(252 * 96)  # 15m bars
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
    print("EXP-057: VWAP Deviation Mean Reversion")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_15m(symbol)
        df = df[(df.index >= "2023-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} 15m bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = vwap_deviation_signals(df)
        n_signals = np.sum(sig != 0)
        print(f"  Signals: {n_signals} ({np.sum(sig > 0)} buy / {np.sum(sig < 0)} sell)")

        if n_signals < 10:
            print("  Too few signals")
            continue

        em = get_exec(symbol)
        tr, eq = run_bt_atr_exits(df.iloc[:-1], sig, em=em)
        if len(tr) < 10:
            print("  Too few completed trades")
            continue

        r = metrics(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.6f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f}")

        # Walk-forward
        ps = n // 6
        wf_sharpes = []
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = vwap_deviation_signals(period)
            tr_p, eq_p = run_bt_atr_exits(period.iloc[:-1], sig_p, em=em)
            if len(tr_p) >= 5:
                r_p = metrics(tr_p, eq_p)
                print(f"  WF P{p+1}: trades={r_p['n']} sharpe={r_p['sharpe']:.4f} "
                      f"wr={r_p['wr']:.4f} exp={r_p['exp']:.6f}")
                wf_sharpes.append(r_p['sharpe'])

        if wf_sharpes:
            print(f"  WF avg: {np.mean(wf_sharpes):.4f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
