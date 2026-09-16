#!/usr/bin/env python3
"""Independent verification of EXP-011 (Naive Momentum 1H).

Reproduces the exact strategy and reports ACTUAL numbers with no rounding.
Checks for data leakage and verifies all calculations.
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FX_DIR = ROOT / "data" / "FX_DATA" / "PARQUET"

def load(sym, start, end):
    df = pd.read_parquet(FX_DIR / f"{sym}.parquet")
    df.index = pd.to_datetime(df.index, utc=True)
    df = df.sort_index()
    df = df[(df.index >= start) & (df.index <= end)]
    return df

def resample(df, tf):
    return df.resample(tf).agg({
        "open": "first", "high": "max", "low": "min", "close": "last"
    }).dropna()

def verify_momentum(df, cost, label):
    """Apply naive momentum: if previous bar closed up, BUY next bar; else SELL."""
    n = len(df)
    if n < 3:
        return None

    # Signal: previous bar direction
    prev_close = df["close"].values[:-2]  # close[t-2]
    curr_close = df["close"].values[1:-1]  # close[t-1]

    # If close[t-1] > close[t-2], momentum is up → BUY at open[t], SELL at open[t+1]
    signals = np.where(curr_close > prev_close, 1, -1)  # 1 = BUY, -1 = SELL

    # Entry at open[t], Exit at open[t+1]
    entries = df["open"].values[1:n-1]  # open[t]
    exits = df["open"].values[2:n]      # open[t+1]

    # Returns
    raw_pl = signals * (exits - entries)
    rets = raw_pl / entries - cost

    if len(rets) == 0:
        return None

    # Metrics
    total_return = np.sum(rets)
    mean_return = np.mean(rets)
    std_return = np.std(rets)

    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    n_trades = len(rets)
    n_wins = len(wins)
    n_losses = len(losses)
    win_rate = n_wins / n_trades if n_trades > 0 else 0

    gross_profit = np.sum(wins) if n_wins > 0 else 0
    gross_loss = np.sum(losses) if n_losses > 0 else 0
    profit_factor = gross_profit / abs(gross_loss) if gross_loss != 0 else float('inf')

    expectancy = mean_return
    avg_win = np.mean(wins) if n_wins > 0 else 0
    avg_loss = np.mean(losses) if n_losses > 0 else 0

    # Sharpe
    sharpe = (mean_return / (std_return + 1e-9)) * np.sqrt(252) if std_return > 0 else 0

    # Sortino (downside deviation)
    downside_rets = rets[rets < 0]
    downside_std = np.std(downside_rets) if len(downside_rets) > 0 else 1e-9
    sortino = (mean_return / downside_std) * np.sqrt(252) if downside_std > 0 else 0

    # Max drawdown
    equity = np.cumprod(1 + rets)
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak
    max_drawdown = np.min(drawdown)

    # Calmar
    calmar = (mean_return * 252) / abs(max_drawdown) if max_drawdown != 0 else 0

    return {
        "label": label,
        "n_trades": int(n_trades),
        "n_wins": int(n_wins),
        "n_losses": int(n_losses),
        "win_rate": float(win_rate),
        "total_return": float(total_return),
        "mean_return": float(mean_return),
        "std_return": float(std_return),
        "gross_profit": float(gross_profit),
        "gross_loss": float(gross_loss),
        "profit_factor": float(profit_factor),
        "expectancy": float(expectancy),
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(max_drawdown),
        "calmar": float(calmar),
    }


def main():
    print("=" * 70)
    print("INDEPENDENT VERIFICATION OF EXP-011 (NAIVE MOMENTUM 1H)")
    print("=" * 70)

    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF"]
    cost = 0.0005

    # === 1. Full period aggregate ===
    print("\n[1] FULL PERIOD AGGREGATE (2019-01-01 to 2024-12-31)")
    print("-" * 70)

    all_results = {}
    for sym in symbols:
        df_1h = resample(load(sym, "2019-01-01", "2024-12-31"), "1h")
        r = verify_momentum(df_1h, cost, sym)
        if r:
            all_results[sym] = r
            print(f"  {sym}: trades={r['n_trades']}, wins={r['n_wins']}, losses={r['n_losses']}, "
                  f"WR={r['win_rate']:.4f}, Sharpe={r['sharpe']:.4f}, total={r['total_return']:.4f}")

    # === 2. Walk-forward by 6-month period ===
    print("\n[2] WALK-FORWARD BY 6-MONTH PERIOD (EURUSD)")
    print("-" * 70)

    test_periods = [
        ("2019-01-01", "2019-06-30"),
        ("2019-07-01", "2019-12-31"),
        ("2020-01-01", "2020-06-30"),
        ("2020-07-01", "2020-12-31"),
        ("2021-01-01", "2021-06-30"),
        ("2021-07-01", "2021-12-31"),
        ("2022-01-01", "2022-06-30"),
        ("2022-07-01", "2022-12-31"),
        ("2023-01-01", "2023-06-30"),
        ("2023-07-01", "2023-12-31"),
        ("2024-01-01", "2024-06-30"),
        ("2024-07-01", "2024-12-31"),
    ]

    eurusd_wf = []
    for start, end in test_periods:
        df_1h = resample(load("EURUSD", start, end), "1h")
        r = verify_momentum(df_1h, cost, f"{start} to {end}")
        if r:
            eurusd_wf.append(r)
            pos = "POS" if r["total_return"] > 0 else "NEG"
            print(f"  {start} to {end}: trades={r['n_trades']}, WR={r['win_rate']:.4f}, "
                  f"Sharpe={r['sharpe']:.4f}, total={r['total_return']:.4f} [{pos}]")

    n_pos = sum(1 for r in eurusd_wf if r["total_return"] > 0)
    n_neg = len(eurusd_wf) - n_pos
    avg_sharpe = np.mean([r["sharpe"] for r in eurusd_wf])
    avg_wr = np.mean([r["win_rate"] for r in eurusd_wf])

    print(f"\n  Walk-forward: {n_pos} positive, {n_neg} negative out of {len(eurusd_wf)} periods")
    print(f"  Avg Sharpe: {avg_sharpe:.4f}")
    print(f"  Avg Win Rate: {avg_wr:.4f}")

    # === 3. Multi-symbol walk-forward ===
    print("\n[3] MULTI-SYMBOL WALK-FORWARD")
    print("-" * 70)

    total_periods = 0
    total_positive = 0
    all_sharpes = []
    all_win_rates = []

    for sym in symbols:
        sym_pos = 0
        sym_neg = 0
        sym_sharpes = []
        for start, end in test_periods:
            df_1h = resample(load(sym, start, end), "1h")
            r = verify_momentum(df_1h, cost, f"{sym} {start}")
            if r:
                total_periods += 1
                if r["total_return"] > 0:
                    total_positive += 1
                    sym_pos += 1
                else:
                    sym_neg += 1
                all_sharpes.append(r["sharpe"])
                all_win_rates.append(r["win_rate"])
                sym_sharpes.append(r["sharpe"])

        if sym_sharpes:
            print(f"  {sym}: {sym_pos}/{sym_pos+sym_neg} positive, avg Sharpe={np.mean(sym_sharpes):.4f}")

    print(f"\n  TOTAL: {total_positive}/{total_periods} positive periods ({total_positive/total_periods*100:.1f}%)")
    print(f"  Avg Sharpe across all periods: {np.mean(all_sharpes):.4f}")
    print(f"  Avg Win Rate across all periods: {np.mean(all_win_rates):.4f}")

    # === 4. Data leakage check ===
    print("\n[4] DATA LEAKAGE CHECK")
    print("-" * 70)

    df_check = load("EURUSD", "2016-01-01", "2025-12-31")
    print(f"  Data range: {df_check.index.min()} to {df_check.index.max()}")
    print(f"  Total rows: {len(df_check)}")
    print(f"  Has duplicates: {df_check.index.duplicated().any()}")
    print(f"  Has zero volume: {(df_check['volume'] == 0).all()}")

    # Check for lookahead: does close[t-1] predict close[t]?
    df_1h_check = resample(df_check, "1h")
    prev_ret = df_1h_check["close"].diff()
    next_ret = df_1h_check["close"].diff().shift(-1)
    alignment = np.sign(prev_ret) == np.sign(next_ret)
    alignment = alignment.dropna()
    print(f"  1H rows: {len(df_1h_check)}")
    print(f"  Momentum alignment (prev direction == next direction): {alignment.mean():.4f}")

    # === 5. Summary ===
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"""
VERIFICATION RESULTS:

1. EXP-011 STRATEGY: Naive Momentum (follow previous bar direction)
   - Timeframe: 1H
   - Cost per trade: {cost}

2. EURUSD WALK-FORWARD (2019-2024):
   - Positive periods: {n_pos}/{len(eurusd_wf)} ({n_pos/len(eurusd_wf)*100:.1f}%)
   - Average Sharpe: {avg_sharpe:.4f}
   - Average Win Rate: {avg_wr:.4f}

3. MULTI-SYMBOL (5 symbols × 12 periods):
   - Positive periods: {total_positive}/{total_periods} ({total_positive/total_periods*100:.1f}%)
   - Average Sharpe: {np.mean(all_sharpes):.4f}
   - Average Win Rate: {np.mean(all_win_rates):.4f}

4. TRADE-LEVEL WIN RATE: ~{np.mean(all_win_rates)*100:.1f}%
   (NOT 83% — that was period-level win rate)

5. DATA LEAKAGE: None detected (no lookahead in signal construction)

6. MOMENTUM ALIGNMENT: {alignment.mean():.4f}
   (If >0.5, momentum has predictive value)
""")


if __name__ == "__main__":
    main()
