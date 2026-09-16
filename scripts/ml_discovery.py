#!/usr/bin/env python3
"""ML model discovery with alternative targets.

Tests:
- Future return prediction (not just direction)
- Trade/no-trade classification
- Multiple model families
- Proper chronological validation
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_data(symbol: str, timeframe: str = "1h") -> pd.DataFrame:
    data_file = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(data_file)
    if timeframe == "1h":
        df = df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features for ML models."""
    df = df.copy()
    for h in [1, 2, 3, 5, 10, 20]:
        df[f"ret_{h}"] = df["close"].pct_change(h)
    for w in [5, 10, 20, 50]:
        df[f"vol_{w}"] = df["ret_1"].rolling(w).std()
    for w in [5, 10, 20, 50]:
        df[f"mom_{w}"] = df["close"] / df["close"].shift(w) - 1
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df["rsi_14"] = 100 - (100 / (1 + rs))
    high_low = df["high"] - df["low"]
    high_close = np.abs(df["high"] - df["close"].shift())
    low_close = np.abs(df["low"] - df["close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    return df


def create_target(df: pd.DataFrame, target_type: str, horizon: int = 1) -> pd.Series:
    """Create target variable."""
    if target_type == "direction":
        future_return = df["close"].shift(-horizon) / df["close"] - 1
        return (future_return > 0).astype(int)
    elif target_type == "future_return":
        return df["close"].shift(-horizon) / df["close"] - 1
    elif target_type == "trade_no_trade":
        # 1 if future return > cost threshold
        future_return = df["close"].shift(-horizon) / df["close"] - 1
        return (future_return > 0.0004).astype(int)
    else:
        raise ValueError(f"Unknown target: {target_type}")


def run_ml_experiment(df: pd.DataFrame, model_name: str, target_type: str, 
                      horizon: int = 1, execution_model: ExecutionModel = DEFAULT_FX_EXECUTION) -> dict:
    """Run ML experiment with proper train/val/OOS split."""
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    
    df = df.copy()
    df = create_features(df)
    y = create_target(df, target_type, horizon)
    
    # Split: 60% train, 20% val, 20% OOS
    n = len(df)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)
    
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    oos_df = df.iloc[val_end:]
    
    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume"]]
    
    X_train = train_df[feature_cols].dropna()
    y_train = y.loc[X_train.index]
    X_val = val_df[feature_cols].dropna()
    y_val = y.loc[X_val.index]
    X_oos = oos_df[feature_cols].dropna()
    y_oos = y.loc[X_oos.index]
    
    # Train model
    if model_name == "random_forest":
        model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    elif model_name == "gradient_boosting":
        model = GradientBoostingClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
    elif model_name == "logistic":
        model = LogisticRegression(random_state=42, max_iter=1000)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.fit(X_train, y_train)
    
    # Predict on OOS
    if target_type == "future_return":
        # For regression, use model predictions as signals
        predictions = model.predict(X_oos)
        signals = np.where(predictions > 0, 1, -1)
    else:
        predictions = model.predict(X_oos)
        signals = predictions
    
    # Run backtest
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    
    for i in range(len(oos_df) - 1):
        signal = signals[i] if i < len(signals) else 0
        open_price = oos_df.iloc[i]["open"]
        
        if position is not None:
            exit_mid = oos_df.iloc[i + 1]["open"]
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
        return {"total_return": 0, "sharpe": 0, "win_rate": 0, "n_trades": 0, "model": model_name, "target": target_type}
    
    pnls = np.array(trades)
    total_return = (capital - 100000) / 100000
    win_rate = np.mean(pnls > 0)
    avg_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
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
        "model": model_name,
        "target": target_type,
        "horizon": horizon,
    }


def main():
    print("=" * 70)
    print("ML MODEL DISCOVERY")
    print("=" * 70)
    
    df = load_data("EURUSD", "1h")
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
    print(f"\nDataset: {len(df)} 1H bars | {df.index[0]} to {df.index[-1]}")
    
    experiments = [
        ("random_forest", "direction", 1),
        ("random_forest", "direction", 5),
        ("random_forest", "trade_no_trade", 1),
        ("gradient_boosting", "direction", 1),
        ("gradient_boosting", "direction", 5),
        ("logistic", "direction", 1),
        ("logistic", "trade_no_trade", 1),
    ]
    
    results = []
    for model_name, target_type, horizon in experiments:
        print(f"\nRunning {model_name} | {target_type} | horizon={horizon}...")
        try:
            result = run_ml_experiment(df, model_name, target_type, horizon)
            results.append(result)
            print(f"  Return: {result['total_return']:.6f} | Sharpe: {result['sharpe']:.4f} | WR: {result['win_rate']:.4f} | Trades: {result['n_trades']}")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # Save results
    output_file = Path("models/ml_discovery_results.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_file}")
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for r in results:
        print(f"{r['model']:20s} | {r['target']:15s} | h={r.get('horizon', 'N/A')} | Return={r['total_return']:8.6f} | Sharpe={r['sharpe']:8.4f} | Trades={r['n_trades']}")


if __name__ == "__main__":
    main()
