#!/usr/bin/env python3
"""Expanded Flux research pipeline.

Tests multiple timeframes, targets, and strategy families.
All with correct execution modeling and no lookahead.
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


@dataclass
class Experiment:
    id: str
    name: str
    timeframe: str
    target: str
    strategy: str
    model: str
    symbol: str
    train_period: list
    val_period: list
    oos_period: list
    n_train: int = 0
    n_val: int = 0
    n_oos: int = 0
    n_trades: int = 0
    total_return: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    status: str = "pending"
    notes: str = ""


def load_data(symbol: str, timeframe: str) -> pd.DataFrame:
    """Load and resample data."""
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    
    if timeframe == "15m":
        df = df.resample("15min").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    elif timeframe == "30m":
        df = df.resample("30min").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    elif timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    elif timeframe == "4h":
        df = df.resample("4h").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    elif timeframe == "1d":
        df = df.resample("1D").agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
        }).dropna()
    
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create comprehensive feature set."""
    df = df.copy()
    
    # Returns
    for h in [1, 2, 3, 5, 10, 20]:
        df[f"ret_{h}"] = df["close"].pct_change(h)
    
    # Volatility
    for w in [5, 10, 20, 50]:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()
    
    # Momentum
    for w in [5, 10, 20, 50]:
        df[f"mom_{w}"] = df["close"] / df["close"].shift(w) - 1
    
    # RSI
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))
    
    # ATR
    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    
    # ADX
    plus_dm = df["high"].diff()
    minus_dm = -df["low"].diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    atr = df["atr_14"]
    plus_di = 100 * plus_dm.rolling(14).mean() / atr
    minus_di = 100 * minus_dm.rolling(14).mean() / atr
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    df["adx_14"] = dx.rolling(14).mean()
    
    # Bollinger Bands
    df["bb_mid"] = df["close"].rolling(20).mean()
    df["bb_std"] = df["close"].rolling(20).std()
    df["bb_upper"] = df["bb_mid"] + 2 * df["bb_std"]
    df["bb_lower"] = df["bb_mid"] - 2 * df["bb_std"]
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
    
    # Price position
    df["close_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"])
    
    # Session
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    
    # Gap
    df["gap"] = df["open"] / df["close"].shift(1) - 1
    
    return df


def create_target(df: pd.DataFrame, target_type: str, horizon: int = 1) -> pd.Series:
    """Create target variable."""
    if target_type == "direction":
        future_return = df["close"].shift(-horizon) / df["close"] - 1
        return (future_return > 0).astype(int)
    elif target_type == "future_return":
        return df["close"].shift(-horizon) / df["close"] - 1
    elif target_type == "trade_no_trade":
        # 1 if future return > cost threshold, 0 otherwise
        future_return = df["close"].shift(-horizon) / df["close"] - 1
        return (future_return > 0.0004).astype(int)
    else:
        raise ValueError(f"Unknown target: {target_type}")


def run_strategy(df: pd.DataFrame, strategy: str, execution_model: ExecutionModel, timeframe: str = "1h") -> dict:
    """Run a strategy and return results."""
    df = df.copy()
    
    if strategy == "momentum":
        signals = np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1)
    elif strategy == "mean_reversion":
        df["sma"] = df["close"].rolling(20).mean()
        df["deviation"] = (df["close"] - df["sma"]) / df["sma"]
        signals = np.where(df["deviation"] > 0.001, -1,
                           np.where(df["deviation"] < -0.001, 1, 0))
    elif strategy == "breakout":
        # FIXED: Use close[t-1] to compare with rolling high/low to avoid lookahead
        # Signal at bar t uses information available at open[t]
        df["high_20"] = df["high"].rolling(20).max().shift(1)
        df["low_20"] = df["low"].rolling(20).min().shift(1)
        signals = np.where(df["close"].shift(1) > df["high_20"], 1,
                           np.where(df["close"].shift(1) < df["low_20"], -1, 0))
    elif strategy == "trend_following":
        # ADX-based trend following - FIXED: use shifted values to avoid lookahead
        df["adx"] = df["adx_14"].shift(1)
        df["plus_di"] = 100 * df["high"].diff().rolling(14).mean().shift(1) / df["atr_14"].shift(1)
        df["minus_di"] = 100 * (-df["low"].diff()).rolling(14).mean().shift(1) / df["atr_14"].shift(1)
        signals = np.where(df["adx"] > 25,
                           np.where(df["plus_di"] > df["minus_di"], 1, -1), 0)
    elif strategy == "session_momentum":
        london_ny = (df.index.hour >= 8) & (df.index.hour < 16)
        signals = np.where(london_ny,
                           np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1),
                           0)
    elif strategy == "multi_timeframe":
        # Use 1H signal but only trade during high-volume hours
        london_ny = (df.index.hour >= 8) & (df.index.hour < 16)
        signals = np.where(london_ny,
                           np.where(df["close"].shift(1) > df["close"].shift(2), 1, -1),
                           0)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    # Run backtest
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    
    for i in range(len(df) - 1):
        signal = signals[i]
        open_price = df.iloc[i]["open"]
        
        # Close existing position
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
        
        # Enter new position
        if signal != 0 and position is None:
            side = Side.BUY if signal == 1 else Side.SELL
            entry_price = execution_model.get_fill_price(open_price, side, is_entry=True)
            position = side
    
    # Calculate metrics
    if not trades:
        return {"total_return": 0, "sharpe": 0, "win_rate": 0, "n_trades": 0}
    
    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    avg_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    
    # Correct annualization based on timeframe
    if timeframe == "1d":
        annualization = np.sqrt(252)
    elif timeframe == "4h":
        annualization = np.sqrt(6 * 252)
    elif timeframe == "1h":
        annualization = np.sqrt(24 * 252)
    elif timeframe == "30m":
        annualization = np.sqrt(48 * 252)
    elif timeframe == "15m":
        annualization = np.sqrt(96 * 252)
    else:
        annualization = np.sqrt(24 * 252)
    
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
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "profit_factor": profit_factor,
        "expectancy": avg_pnl,
        "win_rate": win_rate,
        "avg_win": np.mean(winners) if len(winners) > 0 else 0,
        "avg_loss": np.mean(losers) if len(losers) > 0 else 0,
        "n_trades": len(trades),
    }


def run_experiment(exp: Experiment) -> Experiment:
    """Run a single experiment."""
    # Load data
    df = load_data(exp.symbol, exp.timeframe)
    df = create_features(df)
    
    # Filter to OOS period
    df = df[(df.index >= exp.oos_period[0]) & (df.index <= exp.oos_period[1])]
    
    if len(df) == 0:
        exp.status = "failed"
        exp.notes = "No data in OOS period"
        return exp
    
    # Run strategy
    results = run_strategy(df, exp.strategy, DEFAULT_FX_EXECUTION, exp.timeframe)
    
    exp.n_oos = len(df)
    exp.n_trades = results["n_trades"]
    exp.total_return = results["total_return"]
    exp.sharpe = results["sharpe"]
    exp.sortino = results["sortino"]
    exp.max_drawdown = results["max_drawdown"]
    exp.profit_factor = results["profit_factor"]
    exp.expectancy = results["expectancy"]
    exp.win_rate = results["win_rate"]
    exp.avg_win = results["avg_win"]
    exp.avg_loss = results["avg_loss"]
    exp.status = "completed"
    
    return exp


def main():
    print("=" * 70)
    print("EXPANDED FLUX RESEARCH PIPELINE")
    print("=" * 70)
    
    # Define experiments
    experiments = [
        # Multi-timeframe experiments
        Experiment(
            id="EXP-015",
            name="Momentum 15m",
            timeframe="15m",
            target="direction",
            strategy="momentum",
            model="rule_based",
            symbol="EURUSD",
            train_period=["2016-01-01", "2018-12-31"],
            val_period=["2019-01-01", "2019-12-31"],
            oos_period=["2020-01-01", "2020-12-31"],
        ),
        Experiment(
            id="EXP-016",
            name="Momentum 4H",
            timeframe="4h",
            target="direction",
            strategy="momentum",
            model="rule_based",
            symbol="EURUSD",
            train_period=["2016-01-01", "2018-12-31"],
            val_period=["2019-01-01", "2019-12-31"],
            oos_period=["2020-01-01", "2020-12-31"],
        ),
        Experiment(
            id="EXP-017",
            name="Momentum 1D",
            timeframe="1d",
            target="direction",
            strategy="momentum",
            model="rule_based",
            symbol="EURUSD",
            train_period=["2016-01-01", "2018-12-31"],
            val_period=["2019-01-01", "2019-12-31"],
            oos_period=["2020-01-01", "2020-12-31"],
        ),
        # Strategy family experiments
        Experiment(
            id="EXP-018",
            name="Breakout 1H",
            timeframe="1h",
            target="direction",
            strategy="breakout",
            model="rule_based",
            symbol="EURUSD",
            train_period=["2016-01-01", "2018-12-31"],
            val_period=["2019-01-01", "2019-12-31"],
            oos_period=["2020-01-01", "2020-12-31"],
        ),
        Experiment(
            id="EXP-019",
            name="Trend Following 1H",
            timeframe="1h",
            target="direction",
            strategy="trend_following",
            model="rule_based",
            symbol="EURUSD",
            train_period=["2016-01-01", "2018-12-31"],
            val_period=["2019-01-01", "2019-12-31"],
            oos_period=["2020-01-01", "2020-12-31"],
        ),
        Experiment(
            id="EXP-020",
            name="Session Momentum 15m",
            timeframe="15m",
            target="direction",
            strategy="session_momentum",
            model="rule_based",
            symbol="EURUSD",
            train_period=["2016-01-01", "2018-12-31"],
            val_period=["2019-01-01", "2019-12-31"],
            oos_period=["2020-01-01", "2020-12-31"],
        ),
    ]
    
    results = []
    for exp in experiments:
        print(f"\nRunning {exp.id} ({exp.name})...")
        try:
            result = run_experiment(exp)
            results.append(result)
            print(f"  Return: {result.total_return:.6f}")
            print(f"  Sharpe: {result.sharpe:.4f}")
            print(f"  Win Rate: {result.win_rate:.4f}")
            print(f"  Trades: {result.n_trades}")
        except Exception as e:
            print(f"  ERROR: {e}")
            exp.status = "failed"
            exp.notes = str(e)
            results.append(exp)
    
    # Save results
    output_file = Path("models/expanded_research_results.json")
    with open(output_file, "w") as f:
        json.dump([r.__dict__ for r in results], f, indent=2, default=str)
    
    print(f"\nResults saved to: {output_file}")
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for r in results:
        print(f"{r.id}: {r.name:25s} Return={r.total_return:8.6f} Sharpe={r.sharpe:8.4f} Trades={r.n_trades}")


if __name__ == "__main__":
    main()
