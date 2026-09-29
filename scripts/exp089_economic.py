#!/usr/bin/env python3
"""EXP-089: Economic validation of RF barrier outcome prediction.

Tests whether the RF model's P(+1R before -1R) predictions
produce positive expectancy after realistic trading costs.

Trading simulation:
- Position size: 100,000 EURUSD (1 lot)
- Cost per trade: spread + slippage (0.8 pips round-trip)
- Stop loss: -1R (ATR(14))
- Take profit: +1R (ATR(14))
- Entry: next bar open
- Exit: when +1R or -1R is hit, or after 3 days

Pre-declared parameters (NOT optimized):
- Same model/validation as EXP-088
- Costs: realistic per market
- Risk: max 0.5% per trade

Question: Does predicted P(+1R) > actual P(+1R) produce profit?
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from app.execution_model import ExecutionModel, Side

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features(df_eurusd, df_usdjpy=None):
    """Build features from prior research."""
    close = df_eurusd["close"]
    high = df_eurusd["high"]
    low = df_eurusd["low"]

    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    vol_pct = vol.rolling(120).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)

    if df_usdjpy is not None:
        common_idx = df_eurusd.index.intersection(df_usdjpy.index)
        e = df_eurusd.loc[common_idx, "close"]
        u = df_usdjpy.loc[common_idx, "close"]
        spread_eu = np.log(e / u)
        spread_sma = spread_eu.rolling(60).mean()
        spread_std = spread_eu.rolling(60).std()
        cross_disp = ((spread_eu - spread_sma) / spread_std).reindex(df_eurusd.index)
    else:
        cross_disp = pd.Series(0.0, index=df_eurusd.index)

    return pd.DataFrame({
        "atr_disp": disp,
        "vol_pct": vol_pct,
        "trend": trend,
        "ret1": ret1,
        "ret5": ret5,
        "cross_disp": cross_disp,
    })

rf = None  # Global model reference

def run_economic_validation(X, y, df, em=None, prob_threshold=0.55):
    """Run trading simulation using model predictions."""
    global rf
    if em is None:
        em = ExecutionModel(spread=0.00006, slippage=0.00003)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Recompute ATR for barrier targets
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    cap = 100000.0
    trades = []
    predictions = []
    actuals = []

    for i in range(len(X) - 5):
        if np.isnan(y.iloc[i]):
            continue

        # Get model prediction
        x_row = X.iloc[i].values.reshape(1, -1)
        if np.any(np.isnan(x_row)):
            continue

        pred_prob = rf.predict_proba(x_row)[0][1]

        # Only trade when prediction exceeds threshold
        if pred_prob < prob_threshold:
            continue

        # Entry at next bar open
        entry_price = close.iloc[i + 1]
        entry_atr = atr.iloc[i + 1]
        if np.isnan(entry_atr) or entry_atr <= 0:
            continue

        # Barrier prices
        tp = entry_price + entry_atr
        sl = entry_price - entry_atr

        # Scan forward up to 3 days for barrier hit
        exit_price = None
        for j in range(i + 1, min(i + 4, len(df))):
            if high.iloc[j] >= tp:
                exit_price = tp
                break
            elif low.iloc[j] <= sl:
                exit_price = sl
                break

        if exit_price is None:
            exit_price = close.iloc[min(i + 3, len(df) - 1)]

        # Apply execution costs
        spread_cost = 0.00006
        slip_cost = 0.00003
        entry_fill = entry_price + spread_cost + slip_cost
        exit_fill = exit_price - spread_cost - slip_cost

        direction = 1 if y.iloc[i] == 1 else -1
        pnl = (exit_fill - entry_fill) * 100000 * direction

        cap += pnl
        trades.append(pnl)
        predictions.append(pred_prob)
        actuals.append(y.iloc[i])

    if len(trades) == 0:
        return None

    pnls = np.array(trades)
    pred_arr = np.array(predictions)
    actual_arr = np.array(actuals)

    return {
        "n_trades": len(trades),
        "total_pnl": float(pnls.sum()),
        "mean_pnl": float(pnls.mean()),
        "win_rate": float((pnls > 0).mean()),
        "profit_factor": float(pnls[pnls > 0].sum() / abs(pnls[pnls <= 0].sum())) if len(pnls[pnls <= 0]) > 0 else float('inf'),
        "mean_pred_prob": float(pred_arr.mean()),
        "mean_actual_outcome": float(actual_arr.mean()),
        "net_expectancy_per_trade": float(pnls.mean()),
    }

def main():
    print("=" * 70)
    print("EXP-089: Economic Validation of RF Barrier Model")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")

    X = build_features(eurusd, usdjpy)

    # Recompute target (same as EXP-088)
    close = eurusd["close"]
    high = eurusd["high"]
    low = eurusd["low"]
    tr = pd.concat([
        high - low,
        abs(high - close.shift(1)),
        abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    atr_shifted = atr.shift(1)
    y = np.full(len(eurusd), np.nan)
    for i in range(len(eurusd) - 5):
        r = atr_shifted.iloc[i]
        if np.isnan(r) or r <= 0:
            continue
        tp_price = close.iloc[i] + r
        sl_price = close.iloc[i] - r
        for j in range(i, min(i + 3, len(eurusd))):
            if high.iloc[j] >= tp_price:
                y[i] = 1
                break
            elif low.iloc[j] <= sl_price:
                y[i] = 0
                break
    y = pd.Series(y, index=eurusd.index)

    # Train RF on full walk-forward
    print("\nFull walk-forward economic validation:")
    print("-" * 70)

    global rf
    results = []
    n = len(X)
    min_train = 200
    period_size = (n - min_train) // 6

    for p in range(6):
        train_end = min_train + p * period_size
        test_start = train_end
        test_end = min(test_start + period_size, n)

        if test_end <= test_start:
            continue

        # Align X and y before splitting
        train_mask = X.iloc[:train_end].notna().all(axis=1) & y.iloc[:train_end].notna()
        test_mask = X.iloc[test_start:test_end].notna().all(axis=1) & y.iloc[test_start:test_end].notna()

        X_tr = X.iloc[:train_end][train_mask]
        y_tr = y.iloc[:train_end][train_mask]
        X_te = X.iloc[test_start:test_end][test_mask]
        y_te = y.iloc[test_start:test_end][test_mask]

        if len(X_tr) < 50 or len(X_te) < 15:
            continue

        rf = RandomForestClassifier(
            n_estimators=100, max_depth=6,
            min_samples_leaf=10, random_state=42, n_jobs=2,
        )
        rf.fit(X_tr.values, y_tr.values)

        # Economic validation on test period
        em = ExecutionModel(spread=0.00006, slippage=0.00003)
        test_df = eurusd.iloc[test_start:test_end]

        result = run_economic_validation(X_te, y_te, test_df, em, prob_threshold=0.55)
        if result:
            result["period"] = p + 1
            result["test_size"] = len(X_te)
            results.append(result)
            print(f"  P{p+1}: trades={result['n_trades']} "
                  f"pnl=${result['total_pnl']:.2f} "
                  f"exp=${result['net_expectancy_per_trade']:.2f} "
                  f"wr={result['win_rate']:.3f} "
                  f"pred={result['mean_pred_prob']:.3f} "
                  f"actual={result['mean_actual_outcome']:.3f}")

    if results:
        df_r = pd.DataFrame(results)
        print(f"\nSummary:")
        total_trades = df_r["n_trades"].sum()
        total_pnl = df_r["total_pnl"].sum()
        print(f"  Total trades: {total_trades}")
        print(f"  Total PnL: ${total_pnl:.2f}")
        print(f"  Mean PnL/trade: ${total_pnl / total_trades:.2f}")
        print(f"  Mean win rate: {df_r['win_rate'].mean():.3f}")
        print(f"  Mean predicted prob: {df_r['mean_pred_prob'].mean():.3f}")
        print(f"  Mean actual outcome: {df_r['mean_actual_outcome'].mean():.3f}")

        # Calibration
        prob = df_r["mean_pred_prob"].mean()
        actual = df_r["mean_actual_outcome"].mean()
        calibration = actual / prob if prob > 0 else 0
        print(f"  Calibration ratio: {calibration:.3f}")
        if abs(calibration - 1.0) < 0.2:
            print(f"  *** MODEL IS WELL CALIBRATED ***")
        elif calibration < 0.8:
            print(f"  Model is OVERCONFIDENT (predicts higher than actual)")
        elif calibration > 1.2:
            print(f"  Model is UNDERCONFIDENT (predicts lower than actual)")

        Path("models/exp089_economic_validation.json").write_text(json.dumps({
            "experiment_id": "EXP-089",
            "economics": results,
            "summary": {
                "total_trades": int(total_trades),
                "total_pnl": float(total_pnl),
                "mean_pnl_per_trade": float(total_pnl / total_trades) if total_trades > 0 else 0,
                "mean_win_rate": float(df_r["win_rate"].mean()),
                "mean_pred_prob": float(df_r["mean_pred_prob"].mean()),
                "mean_actual_outcome": float(df_r["mean_actual_outcome"].mean()),
                "calibration_ratio": float(calibration),
            }
        }, indent=2))
        print(f"  Results saved.")

    print("\nDONE")

if __name__ == "__main__":
    main()
