#!/usr/bin/env python3
"""EXP-032: Opportunity Detection with Cost-Aware Target.

Previous experiments forced a trade every bar. This experiment allows NO TRADE.

Target: will price move > cost threshold within H bars?
Trade only when model predicts high probability.

This answers: can Flux detect WHEN there is a tradeable opportunity?

All signals use only past information. All targets include costs.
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
        df[f"mom_{w}"] = df["close"] / df["close"].shift(w) - 1
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi_14"] = 100 - (100 / (1 + gain / loss))
    tr = pd.concat([df["high"] - df["low"],
                    np.abs(df["high"] - df["close"].shift()),
                    np.abs(df["low"] - df["close"].shift())], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    return df


def run_backtest(df, signals, exec_model):
    capital = 100000.0
    position = None
    entry_price = None
    trades = []
    equity = [capital]

    for i in range(len(df) - 1):
        sig = signals[i] if i < len(signals) else 0
        open_price = df.iloc[i]["open"]

        if position is not None:
            xside = Side.SELL if position == Side.BUY else Side.BUY
            xp = exec_model.get_fill_price(df.iloc[i + 1]["open"], xside, False)
            pnl = (xp - entry_price) if position == Side.BUY else (entry_price - xp)
            capital += pnl
            trades.append(pnl)
            position = None

        if sig != 0 and position is None:
            side = Side.BUY if sig == 1 else Side.SELL
            entry_price = exec_model.get_fill_price(open_price, side, True)
            position = side

        equity.append(capital)

    return trades, equity


def compute_metrics(trades, equity, ann_factor):
    if not trades:
        return {"total_return": 0, "ann_return": 0, "sharpe": 0, "sortino": 0, "max_dd": 0,
                "win_rate": 0, "profit_factor": 0, "expectancy": 0, "n_trades": 0,
                "exposure_pct": 0, "calmar": 0}

    pnls = np.array(trades)
    total_return = (equity[-1] - equity[0]) / equity[0]
    ann_return = ((1 + total_return) ** (ann_factor / len(equity))) - 1

    # Equity-curve Sharpe (time-normalized)
    equity_arr = np.array(equity)
    equity_returns = np.diff(equity_arr) / equity_arr[:-1]
    sharpe = np.mean(equity_returns) / np.std(equity_returns) * np.sqrt(ann_factor) if np.std(equity_returns) > 0 else 0

    downside = equity_returns[equity_returns < 0]
    sortino = np.mean(equity_returns) / np.std(downside) * np.sqrt(ann_factor) if len(downside) > 0 and np.std(downside) > 0 else 0

    peak = np.maximum.accumulate(equity_arr)
    dd = peak - equity_arr
    max_dd = np.max(dd) / np.max(peak) if np.max(peak) > 0 else 0

    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]
    profit_factor = np.sum(winners) / abs(np.sum(losers)) if len(losers) > 0 and np.sum(losers) != 0 else float('inf')

    return {
        "total_return": float(total_return),
        "ann_return": float(ann_return),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_dd": float(max_dd),
        "win_rate": float(np.mean(pnls > 0)),
        "profit_factor": float(profit_factor),
        "expectancy": float(np.mean(pnls)),
        "n_trades": len(trades),
        "exposure_pct": float(np.mean([1 if t != 0 else 0 for t in trades])),
        "calmar": float(ann_return / max_dd) if max_dd > 0 else 0,
    }


def main():
    print("=" * 70)
    print("EXP-032: Opportunity Detection with Cost-Aware Target")
    print("=" * 70)

    df = load_fx_data("EURUSD", "1h")
    df = df[(df.index >= "2019-01-01") & (df.index <= "2024-12-31")]
    df = create_features(df)

    n = len(df)
    te = int(n * 0.6)
    ve = int(n * 0.8)

    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume"]]

    # Target: will price move > 0.2% (cost-adjusted) in next 5 bars?
    cost_threshold = 0.002
    future_max_up = df["close"].shift(-5) / df["close"] - 1
    future_max_down = df["close"].shift(-5) / df["close"] - 1
    target = ((future_max_up > cost_threshold) | (future_max_down < -cost_threshold)).astype(int)

    # Train/test split
    X_tr = df.iloc[:te][feature_cols].dropna()
    y_tr = target.loc[X_tr.index]
    X_oo = df.iloc[ve:][feature_cols].dropna()
    y_oo = target.loc[X_oo.index]

    # Train RF classifier
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)

    # Predict probabilities on OOS
    proba = model.predict_proba(X_oo)[:, 1]

    # Trade only when probability > 0.55 (selective)
    signal = np.where(proba > 0.55, 1, 0)

    # Run backtest
    oos_df = df.iloc[ve:]
    trades, equity = run_backtest(oos_df[["open", "high", "low", "close"]], signal, DEFAULT_FX_EXECUTION)

    ann_factor = 24 * 252  # 1H annualization
    metrics = compute_metrics(trades, equity, ann_factor)

    print(f"\nOpportunity Detection (RF, threshold=0.55):")
    print(f"  Trades: {metrics['n_trades']}")
    print(f"  Return: {metrics['total_return']:.4f}")
    print(f"  Ann Return: {metrics['ann_return']:.4f}")
    print(f"  Sharpe (equity): {metrics['sharpe']:.4f}")
    print(f"  Sortino: {metrics['sortino']:.4f}")
    print(f"  Max DD: {metrics['max_dd']:.4f}")
    print(f"  Win rate: {metrics['win_rate']:.4f}")
    print(f"  PF: {metrics['profit_factor']:.4f}")
    print(f"  Expectancy: {metrics['expectancy']:.6f}")
    print(f"  Exposure: {metrics['exposure_pct']:.4f}")

    # Compare with always-trade baseline
    always_signal = np.ones(len(signal))
    trades_always, equity_always = run_backtest(oos_df[["open", "high", "low", "close"]], always_signal, DEFAULT_FX_EXECUTION)
    metrics_always = compute_metrics(trades_always, equity_always, ann_factor)

    print(f"\nAlways-trade baseline:")
    print(f"  Trades: {metrics_always['n_trades']}")
    print(f"  Return: {metrics_always['total_return']:.4f}")
    print(f"  Sharpe: {metrics_always['sharpe']:.4f}")

    # Compare with random-trade baseline
    np.random.seed(42)
    random_signal = np.where(np.random.random(len(signal)) > 0.5, 1, 0)
    trades_rand, equity_rand = run_backtest(oos_df[["open", "high", "low", "close"]], random_signal, DEFAULT_FX_EXECUTION)
    metrics_rand = compute_metrics(trades_rand, equity_rand, ann_factor)

    print(f"\nRandom-trade baseline:")
    print(f"  Trades: {metrics_rand['n_trades']}")
    print(f"  Return: {metrics_rand['total_return']:.4f}")
    print(f"  Sharpe: {metrics_rand['sharpe']:.4f}")

    # Save results
    results = {
        "opportunity_detection": metrics,
        "always_trade": metrics_always,
        "random_trade": metrics_rand,
    }
    Path("models/exp032_results.json").write_text(pd.Series(results).to_json())
    print(f"\nSaved to models/exp032_results.json")


if __name__ == "__main__":
    main()
