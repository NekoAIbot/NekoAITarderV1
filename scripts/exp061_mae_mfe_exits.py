#!/usr/bin/env python3
"""EXP-061: MAE/MFE-Based Exit Architecture — Dynamic Position Management."""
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

def load_fx_daily(symbol="EURUSD"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    return df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"}).dropna()

def compute_atr(df, period=14):
    tr = pd.concat([
        df["high"] - df["low"],
        abs(df["high"] - df["close"].shift(1)),
        abs(df["low"] - df["close"].shift(1))
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def sma_crossover_signals(df, fast=10, slow=20):
    """Vectorized SMA crossover: +1 when fast crosses above slow, -1 when below."""
    close = df["close"]
    fast_ma = close.rolling(fast).mean()
    slow_ma = close.rolling(slow).mean()
    above = (fast_ma > slow_ma).astype(int)
    below = (fast_ma < slow_ma).astype(int)
    cross_up = (above.diff() == 1).astype(int)
    cross_dn = (below.diff() == 1).astype(int)
    sig = np.zeros(len(df), dtype=int)
    sig[cross_up.values == 1] = 1
    sig[cross_dn.values == 1] = -1
    return sig

def run_bt_dynamic_exit(df, sig, atr_sl=2.0, atr_trail=1.0, max_bars=10, em=None):
    if em is None:
        em = ExecutionModel(spread=0.00006, slippage=0.00003)

    atr = compute_atr(df).values
    cap = 100000.0
    pos = None
    ep = None
    sl = None
    highest_ep = None
    lowest_ep = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0
    mae_list = []
    mfe_list = []

    for i in range(len(df) - 1):
        s = sig[i - 1] if i > 0 else 0
        op = df.iloc[i]["open"]
        cur_atr = atr[i] if i < len(atr) and not np.isnan(atr[i]) else 0.0001
        if cur_atr == 0:
            cur_atr = 0.0001
        ch = False

        # Manage existing position
        if pos is not None:
            cur_high = df.iloc[i]["high"]
            cur_low = df.iloc[i]["low"]
            cur_close = df.iloc[i]["close"]

            if pos == Side.BUY:
                if cur_high > highest_ep:
                    highest_ep = cur_high
                cur_pnl = (cur_close - ep) / ep
                mae_list.append(min(0, cur_pnl))
                mfe_list.append(max(0, cur_pnl))
                # Trail stop
                if highest_ep > ep and (highest_ep - ep) > atr_trail * cur_atr:
                    new_sl = highest_ep - atr_trail * cur_atr
                    if sl is None or new_sl > sl:
                        sl = new_sl
                # Hit stop?
                if sl is not None and cur_low <= sl:
                    xp = em.get_fill_price(sl, Side.SELL, False)
                    pnl = xp - ep
                    cap += pnl
                    tr.append((pnl, ep, xp, i))
                    pos = None; sl = None; highest_ep = None; lowest_ep = None; bh = 0; ch = True
                    if ch: eq_points.append((i, cap))
                    continue
                # Time stop?
                if bh >= max_bars:
                    xp = em.get_fill_price(df.iloc[i]["close"], Side.SELL, False)
                    pnl = xp - ep
                    cap += pnl
                    tr.append((pnl, ep, xp, i))
                    pos = None; sl = None; highest_ep = None; lowest_ep = None; bh = 0; ch = True
                    if ch: eq_points.append((i, cap))
                    continue

            elif pos == Side.SELL:
                if cur_low < lowest_ep or lowest_ep is None:
                    lowest_ep = cur_low
                cur_pnl = (ep - cur_close) / ep
                mae_list.append(min(0, cur_pnl))
                mfe_list.append(max(0, cur_pnl))
                if lowest_ep < ep and (ep - lowest_ep) > atr_trail * cur_atr:
                    new_sl = lowest_ep + atr_trail * cur_atr
                    if sl is None or new_sl < sl:
                        sl = new_sl
                if sl is not None and cur_high >= sl:
                    xp = em.get_fill_price(sl, Side.BUY, False)
                    pnl = ep - xp
                    cap += pnl
                    tr.append((pnl, ep, xp, i))
                    pos = None; sl = None; highest_ep = None; lowest_ep = None; bh = 0; ch = True
                    if ch: eq_points.append((i, cap))
                    continue
                if bh >= max_bars:
                    xp = em.get_fill_price(df.iloc[i]["close"], Side.BUY, False)
                    pnl = ep - xp
                    cap += pnl
                    tr.append((pnl, ep, xp, i))
                    pos = None; sl = None; highest_ep = None; lowest_ep = None; bh = 0; ch = True
                    if ch: eq_points.append((i, cap))
                    continue

        # Enter new position
        if pos is None and s != 0:
            sd = Side.BUY if s == 1 else Side.SELL
            ep = em.get_fill_price(op, sd, True)
            sl = ep - atr_sl * cur_atr if sd == Side.BUY else ep + atr_sl * cur_atr
            highest_ep = ep if sd == Side.BUY else None
            lowest_ep = ep if sd == Side.SELL else None
            pos = sd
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
        else:
            last = eq_full[i]

    return tr, eq_full, np.array(mae_list), np.array(mfe_list)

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
    print("EXP-061: MAE/MFE-Based Exit Architecture")
    print("=" * 70)

    for symbol in ["EURUSD", "GBPUSD", "USDJPY"]:
        df = load_fx_daily(symbol)
        df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
        n = len(df)
        print(f"\n{symbol}: {n} daily bars | {df.index[0].date()} to {df.index[-1].date()}")

        sig = sma_crossover_signals(df)
        n_signals = np.sum(sig != 0)
        print(f"  Crossover signals: {n_signals}")

        if n_signals < 5:
            print("  Too few signals")
            continue

        em = get_exec(symbol)
        tr, eq, maes, mfes = run_bt_dynamic_exit(df.iloc[:-1], sig, em=em)
        print(f"  Completed trades: {len(tr)}")
        if len(tr) < 3:
            print("  Too few completed trades")
            continue

        r = metrics(tr, eq)
        print(f"  Full: trades={r['n']} ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} "
              f"wr={r['wr']:.4f} pf={r['pf']:.4f} exp={r['exp']:.6f} "
              f"sortino={r['sortino']:.4f} maxdd={r['max_dd']:.4f}")

        if len(maes) > 0 and len(mfes) > 0:
            avg_mae = np.mean(maes[maes < 0]) if len(maes[maes < 0]) > 0 else 0
            avg_mfe = np.mean(mfes[mfes > 0]) if len(mfes[mfes > 0]) > 0 else 0
            print(f"  MAE/MFE: avg_mae={avg_mae:.6f}, avg_mfe={avg_mfe:.6f}")
            print(f"  MAE/MFE ratio: {abs(avg_mae)/avg_mfe if avg_mfe > 0 else 0:.4f}")

        # Walk-forward
        ps = n // 6
        wf_sharpes = []
        for p in range(6):
            s = p * ps
            e = (p + 1) * ps if p < 5 else n
            period = df.iloc[s:e]
            sig_p = sma_crossover_signals(period)
            tr_p, eq_p, _, _ = run_bt_dynamic_exit(period.iloc[:-1], sig_p, em=em)
            if len(tr_p) >= 2:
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
