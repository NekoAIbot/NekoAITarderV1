#!/usr/bin/env python3
"""EXP-040: Volatility-Regime Opportunity Research.
Hypothesis: Forex directional edges vary by volatility regime and cross-asset context.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_fx_data(symbol: str, timeframe: str = "1h") -> pd.DataFrame:
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for h in [1, 2, 3, 5, 10, 20, 50]:
        df[f"ret_{h}"] = df["close"].pct_change(h)
    for w in [5, 10, 20, 50]:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / loss))
    tr = pd.concat([df["high"] - df["low"],
                    np.abs(df["high"] - df["close"].shift()),
                    np.abs(df["low"] - df["close"].shift())], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["vol_change"] = (df["vol_5"] / df["vol_5"].shift(1) - 1).shift(1)
    df["vol_expansion"] = (df["vol_20"] / df["vol_20"].shift(1) - 1).shift(1)
    return df


def main():
    print("=" * 70)
    print("EXP-040: Volatility-Regime Opportunity Research")
    print("=" * 70)

    df = load_fx_data("EURUSD", "1h")
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
    df = create_features(df)

    # VOLATILITY CONDITION:
    # Trade ONLY during low-volatility compression (pre-expansion)
    # Hypothesis: after vol compression, sharp direction moves are more likely

    low_vol = df["vol_5"] < df["vol_5"].rolling(100).quantile(0.3).shift(1)

    # Signal using past data (prev-1 vs prev-2 close)
    close_vals = df["close"].values
    signal_full = np.zeros(len(df), dtype=int)
    for t in range(2, len(df)):
        signal_full[t] = 1 if close_vals[t-1] > close_vals[t-2] else -1

    # Trade only during low vol regime, exit after 1 bar
    signal = np.where(low_vol.values, signal_full, 0)
    df_work = df.iloc[1:-1].copy()
    signal = signal[1:-1]

    # Run backtest
    exec_model = DEFAULT_FX_EXECUTION
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    equity = [capital]

    for i in range(len(df_work) - 1):
        sig = signal[i]
        open_price = df_work.iloc[i]["open"]

        if position is not None:
            xside = Side.SELL if position == Side.BUY else Side.BUY
            xp = exec_model.get_fill_price(df_work.iloc[i + 1]["open"], xside, False)
            pnl = (xp - entry_price) if position == Side.BUY else (entry_price - xp)
            capital += pnl
            trades.append(pnl)
            position = None

        if sig != 0 and position is None:
            side = Side.BUY if sig == 1 else Side.SELL
            entry_price = exec_model.get_fill_price(open_price, side, True)
            position = side

        equity.append(capital)

    # Metrics
    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    ann = np.sqrt(24 * 252)
    equity_arr = np.array(equity)
    eq_rets = np.diff(equity_arr) / equity_arr[:-1]
    sharpe = np.mean(eq_rets) / np.std(eq_rets) * ann if np.std(eq_rets) > 0 else 0
    downside = eq_rets[eq_rets < 0]
    sortino = np.mean(eq_rets) / np.std(downside) * ann if len(downside) > 0 and np.std(downside) > 0 else 0
    peak = np.maximum.accumulate(equity_arr)
    dd = (peak - equity_arr) / peak
    max_dd = np.max(dd) if len(dd) > 0 else 0

    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]
    pf = np.sum(winners) / abs(np.sum(losers)) if len(losers) > 0 and np.sum(losers) != 0 else float('inf')

    print(f"\nVolatility-Regime Filter ( Low Vol Compression -> Trade Direction ):")
    print(f"  Trades: {len(trades)}")
    print(f"  Return: {total_return:.4f}")
    print(f"  Sharpe (equity): {sharpe:.4f}")
    print(f"  Sortino: {sortino:.4f}")
    print(f"  Max DD: {max_dd:.4f}")
    print(f"  Win rate: {np.mean(pnls > 0):.4f}")
    print(f"  PF: {pf:.4f}")
    print(f"  Expectancy: {np.mean(pnls):.6f}")

    # OOS check using chronological split
    n = len(signal)
    split = int(n * 0.6)
    oos_signal = signal[split:]
    oos_df_work = df_work.iloc[split:].copy()

    oos_capital = 100000.0
    oos_position = None
    oos_entry_price = None
    oos_trades = []
    for i in range(len(oos_df_work) - 1):
        sig = oos_signal[i]
        open_price = oos_df_work.iloc[i]["open"]
        if oos_position is not None:
            xside = Side.SELL if oos_position == Side.BUY else Side.BUY
            xp = exec_model.get_fill_price(oos_df_work.iloc[i+1]["open"], xside, False)
            pnl = (xp - oos_entry_price) if oos_position == Side.BUY else (oos_entry_price - xp)
            oos_capital += pnl
            oos_trades.append(pnl)
            oos_position = None
        if sig != 0 and oos_position is None:
            side = Side.BUY if sig == 1 else Side.SELL
            oos_entry_price = exec_model.get_fill_price(open_price, side, True)
            oos_position = side

    oos_pnl = np.array(oos_trades)
    oos_return = (oos_capital - 100000) / 100000
    oos_eq_rets = np.diff(np.cumsum(np.concatenate([[100000], oos_pnl]))) / np.cumsum(np.concatenate([[100000], oos_pnl]))[:-1]
    oos_sharpe = np.mean(oos_eq_rets) / np.std(oos_eq_rets) * ann if np.std(oos_eq_rets) > 0 else 0

    print(f"\nOOS (60/40 split):")
    print(f"  Trades: {len(oos_trades)}")
    print(f"  Return: {oos_return:.4f}")
    print(f"  Sharpe (equity): {oos_sharpe:.4f}")

    print(f"\nClassification: COMPLETED")


if __name__ == "__main__":
    main()
