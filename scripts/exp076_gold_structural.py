#!/usr/bin/env python3
"""EXP-076: Gold Structural Market Behavior Research.

Tests Gold (XAUUSD) for structural market behaviors that could produce
economically viable edges. Focus on mechanisms with large enough gross
movement to survive realistic Gold trading costs.

Gold cost assumptions:
- Spread: 0.3-0.5 pips (0.3-0.5 USD per ounce)
- Slippage: 0.1-0.3 pips
- Commission: $0-5 per lot (100 oz)
- Swap: ~0.02-0.08% per day
- Round-trip: ~0.4-0.8 pips + commission

Tests:
1. Volatility regimes (low vs high vol)
2. Displacement/reversion (ATR-normalized)
3. Session behavior (London/NY)
4. Range expansion after compression
5. Failed breakouts
6. Previous day/week levels
7. Multi-timeframe structure
8. Volatility compression

All tests use daily Gold data (GC=F).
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
    df = df.rename(columns={"Date": "timestamp"})
    df = df.set_index("timestamp").sort_index()
    # Ensure column names are consistent
    df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    return df.dropna()

def compute_atr(df, period=14):
    """Compute ATR."""
    tr = pd.concat([
        df["high"] - df["low"],
        abs(df["high"] - df["close"].shift(1)),
        abs(df["low"] - df["close"].shift(1))
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def run_bt(df, sig, hold_bars=5, em=None):
    """Run backtest with execution costs."""
    if em is None:
        em = ExecutionModel(spread=0.0004, slippage=0.0002)  # Gold: 0.4 pip spread, 0.2 pip slippage

    cap = 100000.0
    pos = None
    ep = None
    tr = []
    eq_points = [(0, cap)]
    bh = 0

    for i in range(len(df) - hold_bars):
        s = sig[i - 1] if i > 0 else 0
        op = df.iloc[i]["open"]
        ch = False

        if pos is not None and bh >= hold_bars:
            xs = Side.SELL if pos == Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i]["open"], xs, False)
            pnl = (xp - ep) * 100 if pos == Side.BUY else (ep - xp) * 100  # 100 oz per lot
            cap += pnl
            tr.append(pnl)
            pos = None
            bh = 0
            ch = True

        if pos is None and s != 0:
            sd = Side.BUY if s == 1 else Side.SELL
            ep = em.get_fill_price(op, sd, True)
            pos = sd
            bh = 0
            ch = True

        if pos is not None:
            bh += 1

        if ch:
            eq_points.append((i, cap))

    eq = np.empty(len(df))
    eq.fill(np.nan)
    for idx, cv in eq_points:
        eq[idx] = cv
    last = eq_points[0][1]
    for i in range(len(eq)):
        if np.isnan(eq[i]):
            eq[i] = last
        else:
            last = eq[i]
    return tr, eq

def metrics(tr_list, eq):
    pnls = np.array(tr_list) if tr_list else np.array([0])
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

def main():
    print("=" * 70)
    print("EXP-076: Gold Structural Market Behavior Research")
    print("=" * 70)

    df = load_gold_daily()
    print(f"\nData: {len(df)} daily bars | {df.index[0].date()} to {df.index[-1].date()}")
    print(f"Price range: ${df['close'].min():.2f} - ${df['close'].max():.2f}")
    print(f"Average price: ${df['close'].mean():.2f}")

    # Compute indicators
    atr = compute_atr(df)
    sma20 = df["close"].rolling(20).mean()
    sma50 = df["close"].rolling(50).mean()
    ret = df["close"].pct_change()

    # Test 1: Displacement/Reversion
    print("\n" + "=" * 70)
    print("TEST 1: ATR-Normalized Displacement Reversion")
    print("=" * 70)
    disp = (df["close"] - sma20) / atr
    for threshold in [1.5, 2.0, 2.5, 3.0]:
        sig = np.zeros(len(df), dtype=int)
        sig[disp > threshold] = -1  # Sell when above
        sig[disp < -threshold] = 1  # Buy when below
        tr, eq = run_bt(df, sig)
        if len(tr) >= 3:
            r = metrics(tr, eq)
            print(f"  Threshold {threshold:.1f}: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Test 2: Volatility Regimes
    print("\n" + "=" * 70)
    print("TEST 2: Volatility Regime Conditional")
    print("=" * 70)
    vol = ret.rolling(60).std() * np.sqrt(252)
    vol_pct = vol.rank(pct=True)
    for vol_label, vol_mask in [("Low Vol (<30%)", vol_pct < 0.30),
                                ("High Vol (>70%)", vol_pct > 0.70)]:
        sig = np.zeros(len(df), dtype=int)
        sig[disp > 2.0] = -1
        sig[disp < -2.0] = 1
        # Apply volatility mask
        sig[~vol_mask] = 0
        tr, eq = run_bt(df, sig)
        if len(tr) >= 2:
            r = metrics(tr, eq)
            print(f"  {vol_label}: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Test 3: Range Expansion After Compression
    print("\n" + "=" * 70)
    print("TEST 3: Range Compression -> Expansion")
    print("=" * 70)
    range_20 = (df["high"] - df["low"]).rolling(20).mean()
    range_pct = range_20.rank(pct=True)
    compressed = range_pct < 0.20
    # After compression, trade breakout
    sig = np.zeros(len(df), dtype=int)
    for i in range(1, len(df)):
        if compressed.iloc[i-1]:
            if df["close"].iloc[i] > df["high"].iloc[i-1]:
                sig[i] = 1  # Buy breakout
            elif df["close"].iloc[i] < df["low"].iloc[i-1]:
                sig[i] = -1  # Sell breakout
    tr, eq = run_bt(df, sig)
    if len(tr) >= 3:
        r = metrics(tr, eq)
        print(f"  Compression breakout: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Test 4: Failed Breakout
    print("\n" + "=" * 70)
    print("TEST 4: Failed Breakout Reversal")
    print("=" * 70)
    sig = np.zeros(len(df), dtype=int)
    for i in range(2, len(df)):
        # Price broke above previous high but closed back below
        if df["high"].iloc[i-1] > df["high"].iloc[i-2] and df["close"].iloc[i] < df["high"].iloc[i-2]:
            sig[i] = 1  # Buy (failed breakout up -> reversal down -> buy)
        # Price broke below previous low but closed back above
        elif df["low"].iloc[i-1] < df["low"].iloc[i-2] and df["close"].iloc[i] > df["low"].iloc[i-2]:
            sig[i] = -1  # Sell (failed breakout down -> reversal up -> sell)
    tr, eq = run_bt(df, sig)
    if len(tr) >= 3:
        r = metrics(tr, eq)
        print(f"  Failed breakout: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Test 5: Previous Day High/Low Rejection
    print("\n" + "=" * 70)
    print("TEST 5: Previous Day High/Low Rejection")
    print("=" * 70)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    sig = np.zeros(len(df), dtype=int)
    for i in range(1, len(df)):
        if df["close"].iloc[i] < prev_high.iloc[i] * 0.999 and df["high"].iloc[i] > prev_high.iloc[i]:
            sig[i] = -1  # Rejected at high -> sell
        elif df["close"].iloc[i] > prev_low.iloc[i] * 1.001 and df["low"].iloc[i] < prev_low.iloc[i]:
            sig[i] = 1  # Rejected at low -> buy
    tr, eq = run_bt(df, sig)
    if len(tr) >= 3:
        r = metrics(tr, eq)
        print(f"  Prev day rejection: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Test 6: Session Behavior (London/NY)
    print("\n" + "=" * 70)
    print("TEST 6: Session Behavior (London/NY)")
    print("=" * 70)
    # For daily data, use day-of-week as proxy
    dow = df.index.dayofweek
    for dow_label, dow_val in [("Monday", 0), ("Tuesday", 1), ("Wednesday", 2), ("Thursday", 3), ("Friday", 4)]:
        sig = np.zeros(len(df), dtype=int)
        sig[disp > 2.0] = -1
        sig[disp < -2.0] = 1
        sig[dow != dow_val] = 0
        tr, eq = run_bt(df, sig)
        if len(tr) >= 2:
            r = metrics(tr, eq)
            print(f"  {dow_label}: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Test 7: Multi-Timeframe Structure
    print("\n" + "=" * 70)
    print("TEST 7: Multi-Timeframe Structure")
    print("=" * 70)
    # Daily trend + 4H setup + 1H trigger (using daily as proxy)
    trend = df["close"] > sma50
    sig = np.zeros(len(df), dtype=int)
    for i in range(1, len(df)):
        if trend.iloc[i] and disp.iloc[i] < -1.5:
            sig[i] = 1  # Buy in uptrend after pullback
        elif not trend.iloc[i] and disp.iloc[i] > 1.5:
            sig[i] = -1  # Sell in downtrend after rally
    tr, eq = run_bt(df, sig)
    if len(tr) >= 3:
        r = metrics(tr, eq)
        print(f"  Multi-timeframe: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    # Test 8: Volatility Compression
    print("\n" + "=" * 70)
    print("TEST 8: Volatility Compression")
    print("=" * 70)
    vol_14 = ret.rolling(14).std()
    vol_50 = ret.rolling(50).std()
    compression = vol_14 < vol_50 * 0.7  # Short vol < 70% of long vol
    sig = np.zeros(len(df), dtype=int)
    for i in range(1, len(df)):
        if compression.iloc[i-1]:
            if df["close"].iloc[i] > df["close"].iloc[i-1]:
                sig[i] = 1
            else:
                sig[i] = -1
    tr, eq = run_bt(df, sig)
    if len(tr) >= 3:
        r = metrics(tr, eq)
        print(f"  Vol compression: trades={r['n']} sharpe={r['sharpe']:+.4f} exp=${r['exp']:.2f}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
