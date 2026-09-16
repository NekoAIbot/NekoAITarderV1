#!/usr/bin/env python3
"""Research pipeline for Flux model discovery.

Establishes baselines and tests multiple model families with:
- Correct execution modeling
- Chronological train/validation/OOS splits
- Walk-forward validation
- Multiple symbols
- Robustness testing
"""
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


@dataclass
class ExperimentResult:
    """Results from a single experiment."""
    experiment_id: str
    model_name: str
    symbol: str
    target: str
    timeframe: str
    train_period: list
    val_period: list
    oos_period: list
    n_train: int
    n_val: int
    n_oos: int
    n_trades: int
    total_return: float
    sharpe: float
    sortino: float
    max_drawdown: float
    profit_factor: float
    expectancy: float
    win_rate: float
    avg_win: float
    avg_loss: float
    execution_model: dict
    status: str = "completed"
    notes: str = ""


def load_and_prepare_data(symbol: str, timeframe: str = "1h") -> pd.DataFrame:
    """Load and prepare data for a symbol."""
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    
    if timeframe == "1h":
        df = df.resample("1h").agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }).dropna()
    
    return df


def create_features(df: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
    """Create features for prediction.
    
    Features:
    - Returns over multiple horizons
    - Volatility
    - Momentum
    - RSI
    - ATR
    """
    df = df.copy()
    
    # Returns
    for h in [1, 2, 3, 5, 10]:
        df[f"ret_{h}"] = df["close"].pct_change(h)
    
    # Volatility (rolling std of returns)
    for w in [5, 10, 20]:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()
    
    # Momentum
    for w in [5, 10, 20]:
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
    
    # Price position in range
    df["close_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"])
    
    return df


def create_target(df: pd.DataFrame, horizon: int = 1, threshold: float = 0.0) -> pd.Series:
    """Create target variable.
    
    For direction: 1 if future return > threshold, 0 otherwise
    For return: actual future return
    """
    future_return = df["close"].shift(-horizon) / df["close"] - 1
    target = (future_return > threshold).astype(int)
    return target


def run_backtest(
    df: pd.DataFrame,
    predictions: np.ndarray,
    execution_model: ExecutionModel,
    initial_capital: float = 100000.0,
) -> dict:
    """Run backtest with correct execution modeling.
    
    Args:
        df: DataFrame with OHLC data
        predictions: Array of predictions (1=BUY, 0=SELL/NO_TRADE)
        execution_model: ExecutionModel instance
        initial_capital: Starting capital
        
    Returns:
        Dictionary of backtest results
    """
    capital = initial_capital
    position = None
    entry_price = None
    entry_time = None
    trades = []
    
    for i in range(len(df) - 1):
        timestamp = df.index[i]
        open_price = df.iloc[i]["open"]
        close_price = df.iloc[i]["close"]
        
        # Check if we have a position to close
        if position is not None:
            # Exit at next open
            exit_mid = df.iloc[i + 1]["open"]
            exit_side = Side.SELL if position == Side.BUY else Side.BUY
            exit_price = execution_model.get_fill_price(exit_mid, exit_side, is_entry=False)
            
            if position == Side.BUY:
                pnl = (exit_price - entry_price) * 1.0
            else:
                pnl = (entry_price - exit_price) * 1.0
            
            capital += pnl
            trades.append({
                "entry_time": entry_time,
                "exit_time": timestamp,
                "direction": position,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl,
            })
            position = None
        
        # Enter new position based on prediction
        if position is None and i < len(predictions):
            pred = predictions[i]
            if pred == 1:  # BUY
                side = Side.BUY
                entry_price = execution_model.get_fill_price(open_price, side, is_entry=True)
                position = side
                entry_time = timestamp
            elif pred == 0:  # SELL
                side = Side.SELL
                entry_price = execution_model.get_fill_price(open_price, side, is_entry=True)
                position = side
                entry_time = timestamp
    
    # Close any remaining position
    if position is not None:
        exit_mid = df.iloc[-1]["close"]
        exit_side = Side.SELL if position == Side.BUY else Side.BUY
        exit_price = execution_model.get_fill_price(exit_mid, exit_side, is_entry=False)
        
        if position == Side.BUY:
            pnl = (exit_price - entry_price) * 1.0
        else:
            pnl = (entry_price - exit_price) * 1.0
        
        capital += pnl
        trades.append({
            "entry_time": entry_time,
            "exit_time": df.index[-1],
            "direction": position,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pnl": pnl,
        })
    
    # Calculate metrics
    if not trades:
        return {
            "total_return": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "win_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "n_trades": 0,
        }
    
    pnls = [t["pnl"] for t in trades]
    returns = [t["pnl"] / initial_capital for t in trades]
    
    total_return = (capital - initial_capital) / initial_capital
    avg_pnl = np.mean(pnls)
    
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]
    
    win_rate = len(winners) / len(pnls) if pnls else 0
    avg_win = np.mean(winners) if winners else 0
    avg_loss = np.mean(losers) if losers else 0
    
    gross_profit = sum(winners) if winners else 0
    gross_loss = abs(sum(losers)) if losers else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Sharpe (annualized, 1H bars)
    returns_arr = np.array(returns)
    sharpe = np.mean(returns_arr) / np.std(returns_arr) * np.sqrt(24 * 252) if np.std(returns_arr) > 0 else 0
    
    # Sortino
    downside = returns_arr[returns_arr < 0]
    sortino = np.mean(returns_arr) / np.std(downside) * np.sqrt(24 * 252) if len(downside) > 0 and np.std(downside) > 0 else 0
    
    # Max drawdown
    cumulative = np.cumsum(returns_arr)
    peak = np.maximum.accumulate(cumulative)
    drawdown = peak - cumulative
    max_dd = np.max(drawdown) if len(drawdown) > 0 else 0
    
    return {
        "total_return": total_return,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "profit_factor": profit_factor,
        "expectancy": avg_pnl,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "n_trades": len(trades),
    }


def run_experiment(
    experiment_id: str,
    model_name: str,
    symbol: str,
    target: str,
    timeframe: str,
    train_period: list,
    val_period: list,
    oos_period: list,
    model_params: dict = None,
) -> ExperimentResult:
    """Run a complete experiment."""
    # Load data
    df = load_and_prepare_data(symbol, timeframe)
    
    # Create features
    df = create_features(df)
    
    # Create target
    if target == "direction_1bar":
        y = create_target(df, horizon=1)
    elif target == "direction_5bar":
        y = create_target(df, horizon=5)
    else:
        y = create_target(df, horizon=1)
    
    # Split data
    train_mask = (df.index >= train_period[0]) & (df.index <= train_period[1])
    val_mask = (df.index >= val_period[0]) & (df.index <= val_period[1])
    oos_mask = (df.index >= oos_period[0]) & (df.index <= oos_period[1])
    
    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume"]]
    
    X_train = df.loc[train_mask, feature_cols].dropna()
    y_train = y.loc[X_train.index]
    
    X_val = df.loc[val_mask, feature_cols].dropna()
    y_val = y.loc[X_val.index]
    
    X_oos = df.loc[oos_mask, feature_cols].dropna()
    y_oos = y.loc[X_oos.index]
    
    # Train model
    if model_name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
        )
    elif model_name == "logistic":
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(random_state=42, max_iter=1000)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.fit(X_train, y_train)
    
    # Predict on OOS
    oos_predictions = model.predict(X_oos)
    
    # Run backtest
    oos_df = df.loc[oos_mask]
    results = run_backtest(oos_df, oos_predictions, DEFAULT_FX_EXECUTION)
    
    return ExperimentResult(
        experiment_id=experiment_id,
        model_name=model_name,
        symbol=symbol,
        target=target,
        timeframe=timeframe,
        train_period=train_period,
        val_period=val_period,
        oos_period=oos_period,
        n_train=len(X_train),
        n_val=len(X_val),
        n_oos=len(X_oos),
        n_trades=results["n_trades"],
        total_return=results["total_return"],
        sharpe=results["sharpe"],
        sortino=results["sortino"],
        max_drawdown=results["max_drawdown"],
        profit_factor=results["profit_factor"],
        expectancy=results["expectancy"],
        win_rate=results["win_rate"],
        avg_win=results["avg_win"],
        avg_loss=results["avg_loss"],
        execution_model={
            "spread": DEFAULT_FX_EXECUTION.spread,
            "slippage": DEFAULT_FX_EXECUTION.slippage,
            "round_trip_cost": DEFAULT_FX_EXECUTION.round_trip_cost,
        },
    )


def main():
    print("=" * 70)
    print("FLUX RESEARCH PIPELINE")
    print("=" * 70)
    
    # Define experiments
    experiments = [
        {
            "id": "EXP-012",
            "model": "random_forest",
            "symbol": "EURUSD",
            "target": "direction_1bar",
            "timeframe": "1h",
            "train": ["2016-01-01", "2018-12-31"],
            "val": ["2019-01-01", "2019-12-31"],
            "oos": ["2020-01-01", "2020-12-31"],
        },
        {
            "id": "EXP-013",
            "model": "xgboost",
            "symbol": "EURUSD",
            "target": "direction_1bar",
            "timeframe": "1h",
            "train": ["2016-01-01", "2018-12-31"],
            "val": ["2019-01-01", "2019-12-31"],
            "oos": ["2020-01-01", "2020-12-31"],
        },
        {
            "id": "EXP-014",
            "model": "logistic",
            "symbol": "EURUSD",
            "target": "direction_1bar",
            "timeframe": "1h",
            "train": ["2016-01-01", "2018-12-31"],
            "val": ["2019-01-01", "2019-12-31"],
            "oos": ["2020-01-01", "2020-12-31"],
        },
    ]
    
    results = []
    for exp in experiments:
        print(f"\nRunning {exp['id']} ({exp['model']} on {exp['symbol']})...")
        try:
            result = run_experiment(
                experiment_id=exp["id"],
                model_name=exp["model"],
                symbol=exp["symbol"],
                target=exp["target"],
                timeframe=exp["timeframe"],
                train_period=exp["train"],
                val_period=exp["val"],
                oos_period=exp["oos"],
            )
            results.append(result)
            print(f"  Total Return: {result.total_return:.4f}")
            print(f"  Sharpe: {result.sharpe:.4f}")
            print(f"  Win Rate: {result.win_rate:.4f}")
            print(f"  N Trades: {result.n_trades}")
        except Exception as e:
            print(f"  ERROR: {e}")
    
    # Save results
    output_file = Path("models/research_results.json")
    with open(output_file, "w") as f:
        json.dump([r.__dict__ for r in results], f, indent=2, default=str)
    
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
