import pandas as pd, numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from app.execution_model import ExecutionModel, Side

out_dir = Path("data/raw/xauusd")
df = pd.read_parquet(out_dir / "GC_F_daily.parquet")

# Buy-and-hold comparison
bh_start = df.iloc[0]["open"]
bh_end = df.iloc[-1]["close"]
bh_return = (bh_end - bh_start) / bh_start
print(f"Gold price: {bh_start:.2f} (2010-01-04) -> {bh_end:.2f} (2025-12-30)")
print(f"Buy-and-hold return: {bh_return:.4f} (+{bh_return*100:.1f}%)")
print(f"Momentum strategy return: 0.392 (+39.2%)")
print(f"Momentum UNDERPERFORMS buy-and-hold by {(bh_return-0.392)*100:.1f}% over 15 years")

# Per-year breakdown
print("\nYear-by-year (momentum vs buy-and-hold):")
exec_model = ExecutionModel(spread=0.001, slippage=0.0005, commission_pct=0.0)
for year in range(2010, 2026):
    yr_df = df[df.index.year == year]
    if len(yr_df) < 2: continue
    yr_start = yr_df.iloc[0]["open"]
    yr_end = yr_df.iloc[-1]["close"]
    bh_yr = (yr_end - yr_start) / yr_start
    yr_work = yr_df.iloc[1:-1].copy()
    if len(yr_work) < 2: continue
    sig = np.where(yr_df["close"].iloc[1:-1].values > yr_df["close"].iloc[:-2].values, 1, -1)
    capital = 1.0
    position=None; entry=None
    for i in range(len(yr_work)-1):
        if position is not None:
            xs = Side.SELL if position==Side.BUY else Side.BUY
            xp = exec_model.get_fill_price(yr_work.iloc[i+1]["open"], xs, False)
            capital += (xp-entry) if position==Side.BUY else (entry-xp)
            position=None
        sd = Side.BUY if sig[i]==1 else Side.SELL
        entry = exec_model.get_fill_price(yr_work.iloc[i]["open"], sd, True)
        position = sd
    mom_yr = capital - 1.0
    print(f"  {year}: BH={bh_yr*100:+7.2f}%  Mom={mom_yr*100:+7.2f}%  diff={(mom_yr-bh_yr)*100:+7.2f}%")
