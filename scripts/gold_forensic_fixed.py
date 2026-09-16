#!/usr/bin/env python3
"""FORENSIC VALIDATION: Gold daily momentum baseline.

Original code (gold_audit_full.py) had a lookahead bug:
  signal[i] compared close[i+1] vs close[i] but entered at open[i+1],
  using the current bar's close before it was known.

This script:
1. Documents the exact bug
2. Re-runs with corrected signal (close[i-1] vs close[i-2])
3. Computes all metrics independently
4. Compares against buy-and-hold, long-only, short-only, random
5. Runs OOS validation
6. Classifies the result
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from app.execution_model import ExecutionModel, Side

out_dir = Path("data/raw/xauusd")
df = pd.read_parquet(out_dir / "GC_F_daily.parquet")

print("=" * 70)
print("FORENSIC VALIDATION: Gold Daily Momentum Baseline")
print("=" * 70)

# ============================================================
# 1. EXACT STRATEGY IDENTIFICATION
# ============================================================
print("\n1. EXACT STRATEGY")
print("-" * 40)
print("Strategy: Naive Momentum (previous bar direction)")
print("Data: GC=F (Gold Futures) daily, Yahoo Finance")
print(f"Coverage: {df.index[0].date()} to {df.index[-1].date()} ({len(df)} bars)")
print("Entry: open[t+1] (next bar open)")
print("Exit: open[t+2] (bar after next)")
print("Holding: 1 day")
print("Position: 1.0 unit, no leverage, no compounding")
print("Initial capital: $100,000")
print("Execution: spread=0.001, slippage=0.0005, commission=0%")

# ============================================================
# 2. BUG IDENTIFICATION
# ============================================================
print("\n2. BUG IN ORIGINAL CODE")
print("-" * 40)
print("Original code (gold_audit_full.py line 72):")
print("  signal = np.where(df['close'].iloc[1:-1].values > df['close'].iloc[:-2].values, 1, -1)")
print("")
print("This compares close[i+1] vs close[i] for i in range(len-2).")
print("But the entry is at open[i+1], which means close[i+1] is the CURRENT bar's close.")
print("At the moment of entry (open[i+1]), close[i+1] is NOT yet known.")
print("This is a LOOKAHEAD BUG: the signal uses future information.")
print("")
print("The original code effectively used today's close to decide today's entry.")
print("This is the same class of bug found in FX session momentum and breakout strategies.")

# ============================================================
# 3. FIXED BACKTEST
# ============================================================
print("\n3. FIXED BACKTEST (no lookahead)")
print("-" * 40)

exec_model = ExecutionModel(spread=0.001, slippage=0.0005, commission_pct=0.0)

# CORRECT signal: at bar t, use close[t-1] vs close[t-2] (both known at open[t])
close_vals = df["close"].values
signal_full = np.zeros(len(df), dtype=int)
for t in range(2, len(df)):
    signal_full[t] = 1 if close_vals[t-1] > close_vals[t-2] else -1

# df_work = bars 1..len-2 (skip first for signal, skip last for exit)
df_work = df.iloc[1:-1].copy()
signal = signal_full[1:-1]  # aligned with df_work

print(f"Signal length: {len(signal)}, df_work length: {len(df_work)}")
print(f"Signal uses close[t-1] vs close[t-2] at entry open[t] -> NO LOOKAHEAD")

# Run backtest
capital = 100000.0
position = None
entry_price = None
long_trades = []
short_trades = []

for i in range(len(df_work) - 1):
    sig = signal[i]
    open_price = df_work.iloc[i]["open"]

    if position is not None:
        xside = Side.SELL if position == Side.BUY else Side.BUY
        xp = exec_model.get_fill_price(df_work.iloc[i + 1]["open"], xside, False)
        pnl = (xp - entry_price) if position == Side.BUY else (entry_price - xp)
        if position == Side.BUY:
            long_trades.append(pnl)
        else:
            short_trades.append(pnl)
        capital += pnl
        position = None

    if sig != 0 and position is None:
        side = Side.BUY if sig == 1 else Side.SELL
        entry_price = exec_model.get_fill_price(open_price, side, True)
        position = side

all_pnl = np.array(long_trades + short_trades)
long_pnl = np.array(long_trades)
short_pnl = np.array(short_trades)

# ============================================================
# 4. INDEPENDENT METRICS
# ============================================================
print("\n4. INDEPENDENTLY COMPUTED METRICS")
print("-" * 40)
n_trades = len(all_pnl)
n_wins = int(np.sum(all_pnl > 0))
n_losses = int(np.sum(all_pnl <= 0))
win_rate = np.mean(all_pnl > 0)
avg_win = np.mean(all_pnl[all_pnl > 0])
avg_loss = np.mean(all_pnl[all_pnl <= 0])
expectancy = np.mean(all_pnl)
gross_profit = np.sum(all_pnl[all_pnl > 0])
gross_loss = abs(np.sum(all_pnl[all_pnl <= 0]))
profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
total_pnl = np.sum(all_pnl)
total_return = (capital - 100000) / 100000
ann = np.sqrt(252)
sharpe = np.mean(all_pnl) / np.std(all_pnl) * ann if np.std(all_pnl) > 0 else 0
sortino = np.mean(all_pnl) / np.std(all_pnl[all_pnl < 0]) * ann if np.std(all_pnl[all_pnl < 0]) > 0 else 0
cum_pnl = np.cumsum(all_pnl)
max_dd = np.max(np.maximum.accumulate(cum_pnl) - cum_pnl)

print(f"Total trades: {n_trades}")
print(f"Winning: {n_wins}, Losing: {n_losses}")
print(f"Win rate: {win_rate:.4f}")
print(f"Avg win: {avg_win:.2f}, Avg loss: {avg_loss:.2f}")
print(f"Expectancy: {expectancy:.2f}")
print(f"Profit factor: {profit_factor:.4f}")
print(f"Total P&L: {total_pnl:.2f}")
print(f"Total return: {total_return:.4f} (+{total_return*100:.1f}%)")
print(f"Annualized return: {((1 + total_return) ** (252 / len(df_work))) - 1:.4f}")
print(f"Sharpe (trade-level): {sharpe:.4f}")
print(f"Sortino (trade-level): {sortino:.4f}")
print(f"Max drawdown: {max_dd:.2f}")

# ============================================================
# 5. BENCHMARK COMPARISON
# ============================================================
print("\n5. BENCHMARK COMPARISON")
print("-" * 40)
bh_start = df.iloc[0]["open"]
bh_end = df.iloc[-1]["close"]
bh_return = (bh_end - bh_start) / bh_start
print(f"Buy-and-hold: {bh_return:.4f} (+{bh_return*100:.1f}%)")
print(f"Strategy: {total_return:.4f} (+{total_return*100:.1f}%)")
print(f"Strategy vs BH: {(total_return - bh_return)*100:+.1f}%")

# Long-only
print(f"\nLong-only: {len(long_trades)} trades, WR {np.mean(long_pnl>0):.4f}, P&L {np.sum(long_pnl):.2f}")
print(f"Short-only: {len(short_trades)} trades, WR {np.mean(short_pnl>0):.4f}, P&L {np.sum(short_pnl):.2f}")

# Random baseline
np.random.seed(42)
random_signal = np.where(np.random.random(len(signal)) > 0.5, 1, -1)
random_capital = 100000.0
random_position = None
random_entry_price = None
random_trades = []
for i in range(len(df_work) - 1):
    sig = random_signal[i]
    open_price = df_work.iloc[i]["open"]
    if random_position is not None:
        xside = Side.SELL if random_position == Side.BUY else Side.BUY
        xp = exec_model.get_fill_price(df_work.iloc[i + 1]["open"], xside, False)
        pnl = (xp - random_entry_price) if random_position == Side.BUY else (random_entry_price - xp)
        random_capital += pnl
        random_trades.append(pnl)
        random_position = None
    if sig != 0 and random_position is None:
        side = Side.BUY if sig == 1 else Side.SELL
        random_entry_price = exec_model.get_fill_price(open_price, side, True)
        random_position = side

random_pnl = np.array(random_trades)
random_return = (random_capital - 100000) / 100000
print(f"\nRandom baseline (50/50): {random_return:.4f} (+{random_return*100:.1f}%)")
print(f"Random Sharpe: {np.mean(random_pnl) / np.std(random_pnl) * ann:.4f}" if len(random_pnl) > 0 else "")

# ============================================================
# 6. OOS VALIDATION
# ============================================================
print("\n6. OUT-OF-SAMPLE VALIDATION")
print("-" * 40)
n = len(signal)
split = int(n * 0.6)
oos_signal = signal[split:]
oos_df_work = df_work.iloc[split:].copy()

oos_capital = 100000.0
oos_position = None
oos_entry_price = None
oos_trades = []
for i in range(len(oos_df_work) - 1):
    sig = oos_signal[i] if i < len(oos_signal) else 0
    open_price = oos_df_work.iloc[i]["open"]
    if oos_position is not None:
        xside = Side.SELL if oos_position == Side.BUY else Side.BUY
        xp = exec_model.get_fill_price(oos_df_work.iloc[i + 1]["open"], xside, False)
        pnl = (xp - oos_entry_price) if oos_position == Side.BUY else (oos_entry_price - xp)
        oos_capital += pnl
        oos_trades.append(pnl)
        oos_position = None
    if sig != 0 and oos_position is None:
        side = Side.BUY if sig == 1 else Side.SELL
        oos_entry_price = exec_model.get_fill_price(open_price, side, True)
        oos_position = side

oos_pnl = np.array(oos_trades)
oos_bh_start = oos_df_work.iloc[0]["open"]
oos_bh_end = oos_df_work.iloc[-1]["close"]
oos_bh = (oos_bh_end - oos_bh_start) / oos_bh_start
oos_return = (oos_capital - 100000) / 100000

print(f"OOS period: {oos_df_work.index[0].date()} to {oos_df_work.index[-1].date()}")
print(f"OOS strategy return: {oos_return:.4f} (+{oos_return*100:.1f}%)")
print(f"OOS buy-and-hold: {oos_bh:.4f} (+{oos_bh*100:.1f}%)")
print(f"OOS strategy vs BH: {(oos_return - oos_bh)*100:+.1f}%")
if len(oos_pnl) > 0:
    print(f"OOS win rate: {np.mean(oos_pnl > 0):.4f}")
    print(f"OOS Sharpe: {np.mean(oos_pnl) / np.std(oos_pnl) * ann:.4f}")

# ============================================================
# 7. VERDICT
# ============================================================
print(f"\n{'='*70}")
print("7. VERDICT")
print(f"{'='*70}")
print(f"Original reported metrics were WRONG due to lookahead bug.")
print(f"Fixed metrics:")
print(f"  Win rate: {win_rate:.4f} (reported 0.6775)")
print(f"  Profit factor: {profit_factor:.4f} (reported 3.31)")
print(f"  Sharpe: {sharpe:.4f} (reported 6.08)")
print(f"  Expectancy: {expectancy:.2f} (reported 9.75)")
print(f"  Total return: {total_return:.4f}")
print(f"")
print(f"Buy-and-hold: {bh_return:.4f}")
print(f"Strategy vs BH: {(total_return - bh_return)*100:+.1f}%")
print(f"Random baseline: {random_return:.4f}")
print(f"")
if total_return < bh_return and oos_return < oos_bh:
    print("CLASSIFICATION: C. METRIC/METHODOLOGY ARTIFACT")
    print("The original metrics were inflated by a lookahead bug.")
    print("After fixing, the strategy underperforms buy-and-hold.")
    print("No trading edge exists in this formulation.")
elif total_return > bh_return and oos_return > oos_bh:
    print("CLASSIFICATION: B. PROMISING BUT REQUIRES MORE VALIDATION")
    print("Strategy beats buy-and-hold in both IS and OOS.")
else:
    print("CLASSIFICATION: F. INVALID")
    print("Strategy does not consistently beat buy-and-hold.")
