#!/usr/bin/env python3
"""EXP-056: Asian Session Range Breakout with ATR Exits.

Hypothesis: The Asian session range (00:00-09:00 UTC) acts as a support/resistance
boundary. A breakout above/below this range during London/NY hours with a
volatility-based exit produces an asymmetric opportunity.

Economic rationale:
- Asian session establishes the day's structural reference range
- London and New York traders react to Asian extremes as liquidity boundaries
- Breakouts of this range during active sessions signal institutional intent
- ATR-based exits adapt to current volatility regime

Mechanism:
1. Compute Asian range (high/low of 00:00-09:00 UTC)
2. Trade breakout above/below this range
3. Exit using ATR-based stop (2.5x ATR) and take-profit (1.5x ATR)
4. Time stop: exit after 8 bars if neither target hit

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

def load_fx_1h(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("1h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()

def compute_atr(df, period=14):
    tr = pd.concat([
        df["high"] - df["low"],
        abs(df["high"] - df["close"].shift(1)),
        abs(df["low"] - df["close"].shift(1))
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def asian_range_breakout_signals(df_1h, asian_start=0, asian_end=9):
    """Generate Asian range breakout signals.

    The Asian range is 00:00-09:00 UTC. Signals are generated
    when price breaks above/below this range during London/NY hours.
    """
    n = len(df_1h)
    sig = np.zeros(n, dtype=int)

    dates = df_1h.index.date
    unique_dates = pd.Series(dates).unique()

    asian_high = pd.Series(index=df_1h.index, dtype=float)
    asian_low = pd.Series(index=df_1h.index, dtype=float)

    for d in unique_dates:
        day_mask = df_1h.index.date == d
        day_bars = df_1h[day_mask]
        asian_mask = (day_bars.index.hour >= asian_start) & (day_bars.index.hour < asian_end)
        asian_bars = day_bars[asian_mask]
        if len(asian_bars) > 0:
            ah = asian_bars["high"].max()
            al = asian_bars["low"].min()
            asian_high[day_mask] = ah
            asian_low[day_mask] = al

    close = df_1h["close"].values
    high = df_1h["high"].values
    low = df_1h["low"].values

    for i in range(1, n):
        ah = asian_high.iloc[i]
        al = asian_low.iloc[i]
        if np.isnan(ah) or np.isnan(al):
            continue
        if close[i] > ah:
            sig[i] = 1
        elif close[i] < al:
            sig[i] = -1

    return sig

def run_bt_atr_exits(df, sig, atr_period=14, atr_sl=2.5, atr_tp=1.5, max_bars=8, em=None):
    """Run backtest with ATR-based stop-loss and take-profit."""
    if em is None:
        em = ExecutionModel(spread=0.00006, slippage=0.00003)

    atr = compute_atr(df, atr_period).values
    cap = 100000.0
    pos = None
    ep = None
    sl = None
    tp = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0

    for i in range(len(df) - 1):
        s = sig[i - 1] if i > 0 else 0
        op = df.iloc[i]["open"]
        ch = False

        # Check exits for existing position
        if pos is not None:
            cur_atr = atr[i] if i < len(atr) else 0
            if cur_atr == 0:
                cur_atr = 0.0001
            if pos == Side.BUY:
                # Check stop
                pnl = (df.iloc[i]["low"] - ep) / ep
                if pnl < -atr_sl * cur_atr / ep * 0.01:
                    xs = Side.SELL
                    xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                    cap += xp - ep
                    tr.append((xp - ep, ep, xp, i))
                    pos = None
                    bh = 0
                    ch = True
                # Check take-profit
                elif pnl > atr_tp * cur_atr / ep * 0.01:
                    xs = Side.SELL
                    xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                    cap += xp - ep
                    tr.append((xp - ep, ep, xp, i))
                    pos = None
                    bh = 0
                    ch = True
            elif pos == Side.SELL:
                # Check stop
                pnl = (ep - df.iloc[i]["high"]) / ep
                if pnl < -atr_sl * cur_atr / ep * 0.01:
                    xs = Side.BUY
                    xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                    cap += ep - xp
                    tr.append((ep - xp, ep, xp, i))
                    pos = None
                    bh = 0
                    ch = True
                # Check take-profit
                elif pnl > atr_tp * cur_atr / ep * 0.01:
                    xs = Side.BUY
                    xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                    cap += ep - xp
                    tr.append((ep - xp, ep, xp, i))
                    pos = None
                    bh = 0
                    ch = True

            # Time stop
            if pos is not None and bh >= max_bars:
                xs = Side.SELL if pos == Side.BUY else Side.BUY
                xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
                pnl = (xp - ep) if pos == Side.BUY else (ep - xp)
                cap += pnl
                tr.append((pnl, ep, xp, i))
                pos = None
                bh = 0
                ch = True

        # Enter new position
        if pos is None and s != 0:
            sd = Side.BUY if s == 1 else Side.SELL
            ep = em.get_fill_price(op, sd, True)
            cur_atr = atr[i] if i < len(atr) else 0.0001
            if cur_atr == 0:
                cur_atr = 0.0001
            pos = sd
            sl = ep - atr_sl * cur_atr if sd == Side.BUY else ep + atr_sl * cur_atr
            tp = ep + atr_tp * cur_atr if sd == Side.BUY else ep - atr_tp * cur_atr
            bh = 0
            ch = True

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
    ann = np.sqrt(252 * 24)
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
        avg_win=float(np.mean(win)) if len(win) > 0 else 0,
        avg_loss=float(np.mean(lose)) if len(lose) > 0 else 0,
    )

def main():
    print("=" * 70)
    print("EXP-056: Asian Session Range Breakout with ATR Exits")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_1h(symbol)
        df = df[(df.index >= "2022-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} 1H bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = asian_range_breakout_signals(df)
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
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f} "
              f"sortino={r['sortino']:.4f} maxdd={r['max_dd']:.4f}")

        # Walk-forward
        ps = n // 6
        wf_sharpes = []
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = asian_range_breakout_signals(period)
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
