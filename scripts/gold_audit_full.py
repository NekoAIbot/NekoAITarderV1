#!/usr/bin/env python3
"""Gold data quality audit + normalized parquet + Phase 2 evaluation metrics.

Phase 2: Fix Gold evaluation metrics:
- Return relative to buy-and-hold benchmark
- Risk-adjusted performance (Sharpe, Sortino)
- Max drawdown
- Profit factor
- Expectancy
- Annualized return
- Long-only vs short-only contribution
- Trend-adjusted performance (returns excluding market beta component)
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from app.execution_model import ExecutionModel, Side

out_dir = Path("data/raw/xauusd")

# PHASE 3: Data quality audit
print("=" * 70)
print("PHASE 3: GOLD DATA QUALITY AUDIT")
print("=" * 70)

df = pd.read_parquet(out_dir / "GC_F_daily.parquet")
print(f"\nDataset: GC=F daily")
print(f"  Bars: {len(df)}")
print(f"  Range: {df.index[0]} to {df.index[-1]}")

# Timestamp integrity
print(f"\nTimestamp integrity:")
print(f"  Monotonic increasing: {df.index.is_monotonic_increasing}")
print(f"  Duplicates: {df.index.duplicated().sum()}")
print(f"  Missing values: {df.isnull().sum().sum()}")

# OHLC validity
print(f"\nOHLC validity:")
print(f"  High < Low: {(df['high'] < df['low']).sum()}")
print(f"  Close > High: {(df['close'] > df['high']).sum()}")
print(f"  Close < Low: {(df['close'] < df['low']).sum()}")
print(f"  Open > High: {(df['open'] > df['high']).sum()}")
print(f"  Open < Low: {(df['open'] < df['low']).sum()}")
print(f"  Zero/negative prices: {(df[['open','high','low','close']] <= 0).sum().sum()}")

# Gap detection
gaps = df.index.to_series().diff().dt.days
print(f"\nGaps:")
print(f"  Max gap (days): {gaps.max()}")
print(f"  Gaps > 3 days: {(gaps > 3).sum()}")
print(f"  Gaps > 1 day: {(gaps > 1).sum()}")

# Resample and validate 1h
print(f"\n--- 1H data ---")
df_1h = pd.read_parquet(out_dir / "GC_F_1h.parquet")
print(f"  Bars: {len(df_1h)}")
print(f"  Range: {df_1h.index[0]} to {df_1h.index[-1]}")
print(f"  Monotonic: {df_1h.index.is_monotonic_increasing}")
print(f"  Duplicates: {df_1h.index.duplicated().sum()}")
print(f"  Missing: {df_1h.isnull().sum().sum()}")

# PHASE 2: Evaluation metrics
print(f"\n{'='*70}")
print("PHASE 2: GOLD EVALUATION METRICS")
print(f"{'='*70}")

# Long-only vs short-only contribution
exec_model = ExecutionModel(spread=0.001, slippage=0.0005, commission_pct=0.0)
df_work = df.iloc[1:-1].copy()
signal = np.where(df["close"].iloc[1:-1].values > df["close"].iloc[:-2].values, 1, -1)

long_trades = []
short_trades = []
position = None; entry_price = None

for i in range(len(df_work) - 1):
    sig = signal[i]; open_price = df_work.iloc[i]["open"]
    if position is not None:
        xside = Side.SELL if position == Side.BUY else Side.BUY
        xp = exec_model.get_fill_price(df_work.iloc[i+1]["open"], xside, False)
        pnl = (xp - entry_price) if position == Side.BUY else (entry_price - xp)
        if position == Side.BUY:
            long_trades.append(pnl)
        else:
            short_trades.append(pnl)
        position = None
    side = Side.BUY if sig == 1 else Side.SELL
    entry_price = exec_model.get_fill_price(open_price, side, True)
    position = side

long_pnl = np.array(long_trades)
short_pnl = np.array(short_trades)
all_pnl = np.array(long_trades + short_trades)

print(f"\nLong-only trades: {len(long_trades)}")
print(f"  Win rate: {np.mean(long_pnl > 0):.4f}")
print(f"  Total P&L: {np.sum(long_pnl):.2f}")
print(f"  Avg P&L: {np.mean(long_pnl):.6f}")

print(f"\nShort-only trades: {len(short_trades)}")
print(f"  Win rate: {np.mean(short_pnl > 0):.4f}")
print(f"  Total P&L: {np.sum(short_pnl):.2f}")
print(f"  Avg P&L: {np.mean(short_pnl):.6f}")

print(f"\nCombined:")
print(f"  Total trades: {len(all_pnl)}")
print(f"  Win rate: {np.mean(all_pnl > 0):.4f}")
print(f"  Total P&L: {np.sum(all_pnl):.2f}")
print(f"  Avg P&L: {np.mean(all_pnl):.6f}")
print(f"  Profit factor: {np.sum(all_pnl[all_pnl > 0]) / abs(np.sum(all_pnl[all_pnl <= 0])):.4f}")
print(f"  Expectancy: {np.mean(all_pnl):.6f}")
print(f"  Sharpe (annualized): {np.mean(all_pnl) / np.std(all_pnl) * np.sqrt(252):.4f}")
print(f"  Sortino: {np.mean(all_pnl) / np.std(all_pnl[all_pnl < 0]) * np.sqrt(252):.4f}")

# Buy-and-hold benchmark
bh_start = df.iloc[0]["open"]
bh_end = df.iloc[-1]["close"]
bh_return = (bh_end - bh_start) / bh_start
print(f"\nBuy-and-Hold:")
print(f"  Return: {bh_return:.4f} (+{bh_return*100:.1f}%)")
print(f"  Annualized: {((1 + bh_return) ** (252 / len(df))) - 1:.4f}")

# Trend-adjusted performance (alpha vs beta)
beta = np.cov(all_pnl, df_work["close"].pct_change().iloc[:len(all_pnl)].values)[0,1] / np.var(df_work["close"].pct_change().iloc[:len(all_pnl)].values)
alpha = np.mean(all_pnl) - beta * np.mean(df_work["close"].pct_change().iloc[:len(all_pnl)].values)
print(f"\nTrend-adjusted:")
print(f"  Beta: {beta:.6f}")
print(f"  Alpha (per trade): {alpha:.6f}")

# Max drawdown
cum_pnl = np.cumsum(all_pnl)
peak = np.maximum.accumulate(cum_pnl)
drawdown = peak - cum_pnl
print(f"  Max drawdown: {np.max(drawdown):.2f}")

# Save audit results
audit = {
    "data_quality": {
        "daily_bars": len(df),
        "1h_bars": len(df_1h),
        "duplicates": int(df.index.duplicated().sum()),
        "ohlc_errors": int((df['high'] < df['low']).sum() + (df['close'] > df['high']).sum()),
        "gaps_gt_3days": int((gaps > 3).sum()),
    },
    "evaluation": {
        "long_win_rate": float(np.mean(long_pnl > 0)),
        "short_win_rate": float(np.mean(short_pnl > 0)),
        "combined_win_rate": float(np.mean(all_pnl > 0)),
        "profit_factor": float(np.sum(all_pnl[all_pnl > 0]) / abs(np.sum(all_pnl[all_pnl <= 0]))),
        "sharpe": float(np.mean(all_pnl) / np.std(all_pnl) * np.sqrt(252)),
        "sortino": float(np.mean(all_pnl) / np.std(all_pnl[all_pnl < 0]) * np.sqrt(252)),
        "max_drawdown": float(np.max(drawdown)),
        "bh_return": float(bh_return),
        "underperformance": float(bh_return - (np.sum(all_pnl) / 100000)),
        "verdict": "NO TRADING EDGE. Buy-and-hold dominates."
    }
}
Path("models/gold_audit.json").write_text(pd.Series(audit).to_json())
print(f"\nAudit saved to models/gold_audit.json")
