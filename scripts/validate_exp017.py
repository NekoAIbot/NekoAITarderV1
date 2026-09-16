#!/usr/bin/env python3
"""Walk-forward and cost sensitivity for EXP-017 (Momentum 1D)."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_data(symbol: str, timeframe: str) -> pd.DataFrame:
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1d":
        df = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return df


def run_strategy(df: pd.DataFrame, execution_model: ExecutionModel) -> dict:
    """Run 1D momentum strategy."""
    df = df.copy()
    signals = np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1)

    capital = 100000.0
    position = None
    entry_price = None
    trades = []

    for i in range(len(df) - 1):
        signal = signals[i]
        open_price = df.iloc[i]["open"]
        
        if position is not None:
            exit_mid = df.iloc[i + 1]["open"]
            exit_side = Side.SELL if position == Side.BUY else Side.BUY
            exit_price = execution_model.get_fill_price(exit_mid, exit_side, is_entry=False)
            if position == Side.BUY:
                pnl = (exit_price - entry_price) * 1.0
            else:
                pnl = (entry_price - exit_price) * 1.0
            capital += pnl
            trades.append(pnl)
            position = None
        
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = execution_model.get_fill_price(open_price, side, is_entry=True)
            position = side

    if not trades:
        return {"total_return": 0, "sharpe": 0, "sortino": 0, "max_drawdown": 0, "profit_factor": 0, "expectancy": 0, "win_rate": 0, "avg_win": 0, "avg_loss": 0, "n_trades": 0}

    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    avg_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    annualization = np.sqrt(252)
    sharpe = avg_pnl / std_pnl * annualization if std_pnl > 0 else 0
    downside = pnls[pnls < 0]
    sortino = avg_pnl / np.std(downside) * annualization if len(downside) > 0 and np.std(downside) > 0 else 0
    cumulative = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumulative)
    drawdown = peak - cumulative
    max_dd = np.max(drawdown) if len(drawdown) > 0 else 0
    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]
    profit_factor = np.sum(winners) / abs(np.sum(losers)) if len(losers) > 0 and np.sum(losers) != 0 else float('inf')
    return {"total_return": total_return, "sharpe": sharpe, "sortino": sortino, "max_drawdown": max_dd, "profit_factor": profit_factor, "expectancy": avg_pnl, "win_rate": win_rate, "avg_win": np.mean(winners) if len(winners) > 0 else 0, "avg_loss": np.mean(losers) if len(losers) > 0 else 0, "n_trades": len(trades)}


def main():
    print("=" * 70)
    print("EXP-017 DEEP VALIDATION: MOMENTUM 1D")
    print("=" * 70)

    df = load_data("EURUSD", "1d")
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
    print(f"\nDataset: {len(df)} 1D bars | {df.index[0]} to {df.index[-1]}")

    # Walk-forward: 6 periods
    print("\n--- Walk-Forward (6 periods) ---")
    period_size = len(df) // 6
    wf_results = []
    for i in range(6):
        start_idx = i * period_size
        end_idx = (i + 1) * period_size if i < 5 else len(df)
        period_df = df.iloc[start_idx:end_idx]
        result = run_strategy(period_df, DEFAULT_FX_EXECUTION)
        result["period"] = i + 1
        result["start"] = str(period_df.index[0])[:10]
        result["end"] = str(period_df.index[-1])[:10]
        wf_results.append(result)
        print(f"  Period {i+1} ({result['start']} to {result['end']}): Return={result['total_return']:.6f} Sharpe={result['sharpe']:.4f} WR={result['win_rate']:.4f} Trades={result['n_trades']}")

    sharpes = [r["sharpe"] for r in wf_results]
    returns = [r["total_return"] for r in wf_results]
    print(f"\n  Avg Sharpe: {np.mean(sharpes):.4f} | Min: {np.min(sharpes):.4f} | Max: {np.max(sharpes):.4f}")
    print(f"  Positive periods: {sum(1 for s in sharpes if s > 0)}/{len(sharpes)}")

    # Cost sensitivity
    print("\n--- Cost Sensitivity ---")
    spreads = [0.0001, 0.0002, 0.0003, 0.0005, 0.001]
    slippages = [0.00005, 0.0001, 0.0002]
    cs_results = []
    for spread in spreads:
        for slippage in slippages:
            em = ExecutionModel(spread=spread, slippage=slippage, commission_pct=0.0)
            result = run_strategy(df, em)
            result["spread"] = spread
            result["slippage"] = slippage
            result["round_trip_cost"] = em.round_trip_cost
            cs_results.append(result)
            print(f"  spread={spread:.4f} slip={slippage:.4f} cost={em.round_trip_cost:.4f}: Return={result['total_return']:.6f} Sharpe={result['sharpe']:.4f}")

    # Multi-symbol test
    print("\n--- Multi-Symbol (1D momentum, 2020-2024) ---")
    symbols = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCHF"]
    ms_results = []
    for symbol in symbols:
        sym_df = load_data(symbol, "1d")
        sym_df = sym_df[(sym_df.index >= "2020-01-01") & (sym_df.index <= "2024-12-31")]
        result = run_strategy(sym_df, DEFAULT_FX_EXECUTION)
        result["symbol"] = symbol
        ms_results.append(result)
        print(f"  {symbol}: Return={result['total_return']:.6f} Sharpe={result['sharpe']:.4f} WR={result['win_rate']:.4f} Trades={result['n_trades']}")

    avg_sharpe = np.mean([r["sharpe"] for r in ms_results])
    positive_count = sum(1 for r in ms_results if r["sharpe"] > 0)
    print(f"\n  Avg Sharpe: {avg_sharpe:.4f} | Positive: {positive_count}/{len(ms_results)}")

    # Save results
    import json
    output_file = Path("models/exp017_validation.json")
    with open(output_file, "w") as f:
        json.dump({
            "walk_forward": wf_results,
            "cost_sensitivity": cs_results,
            "multi_symbol": ms_results,
        }, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
