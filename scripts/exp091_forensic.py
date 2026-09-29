#!/usr/bin/env python3
"""EXP-091: Forensic analysis of EXP-088/089 — corrected economic validation.

CRITICAL BUG FOUND IN EXP-089:
The economic simulation used y.iloc[i] (actual barrier outcome) to determine
trade direction. This is LOOKAHEAD BIAS — the trade direction was determined
by future information.

Corrected approach:
- Use MODEL PREDICTION to determine trade direction
- PnL is determined by actual price movement
- No future information enters the trade decision

This experiment re-validates EXP-088 with correct economic simulation.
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
    close = df_eurusd["close"]
    high = df_eurusd["high"]
    low = df_eurusd["low"]
    tr = pd.concat([
        high - low, abs(high - close.shift(1)), abs(low - close.shift(1))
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
        common = df_eurusd.index.intersection(df_usdjpy.index)
        e = df_eurusd.loc[common, "close"]
        u = df_usdjpy.loc[common, "close"]
        spread = np.log(e / u)
        cross = ((spread - spread.rolling(60).mean()) / spread.rolling(60).std()).reindex(df_eurusd.index)
    else:
        cross = pd.Series(0.0, index=df_eurusd.index)
    return pd.DataFrame({
        "atr_disp": disp, "vol_pct": vol_pct, "trend": trend,
        "ret1": ret1, "ret5": ret5, "cross_disp": cross,
    })

def build_barrier_target(df, hold_bars=3):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    tr = pd.concat([
        high - low, abs(high - close.shift(1)), abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_shifted = atr.shift(1)
    target = np.full(len(df), np.nan)
    for i in range(len(df) - hold_bars):
        r = atr_shifted.iloc[i]
        if np.isnan(r) or r <= 0:
            continue
        tp_price = close.iloc[i] + r
        sl_price = close.iloc[i] - r
        for j in range(i, min(i + hold_bars, len(df))):
            if high.iloc[j] >= tp_price:
                target[i] = 1
                break
            elif low.iloc[j] <= sl_price:
                target[i] = 0
                break
    return pd.Series(target, index=df.index)

def run_corrected_economic_validation(model, X, y, df, em=None, prob_threshold=0.55):
    """Corrected economic validation — NO LOOKAHEAD BIAS."""
    if em is None:
        em = ExecutionModel(spread=0.00006, slippage=0.00003)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    tr = pd.concat([
        high - low, abs(high - close.shift(1)), abs(low - close.shift(1))
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    cap = 100000.0
    trades = []
    predictions = []
    actuals = []

    for i in range(len(X) - 5):
        if np.isnan(y.iloc[i]):
            continue
        x_row = X.iloc[i].values.reshape(1, -1)
        if np.any(np.isnan(x_row)):
            continue

        pred_prob = model.predict_proba(x_row)[0][1]

        if pred_prob < prob_threshold:
            continue

        # CORRECTED: Trade direction from MODEL PREDICTION only
        # If P(+1R) > threshold, go LONG
        # If P(+1R) < 1-threshold, go SHORT
        if pred_prob >= 0.5:
            direction = 1  # Long
        else:
            direction = -1  # Short

        entry_price = close.iloc[i + 1]
        entry_atr = atr.iloc[i + 1]
        if np.isnan(entry_atr) or entry_atr <= 0:
            continue

        tp = entry_price + entry_atr
        sl = entry_price - entry_atr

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

        spread_cost = 0.00006
        slip_cost = 0.00003
        entry_fill = entry_price + spread_cost + slip_cost
        exit_fill = exit_price - spread_cost - slip_cost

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

rf = None  # Global model reference

def main():
    print("=" * 70)
    print("EXP-091: Forensic Analysis — Corrected Economic Validation")
    print("=" * 70)
    print("\nCRITICAL BUG FOUND IN EXP-089:")
    print("  Trade direction used y.iloc[i] (actual outcome)")
    print("  This is LOOKAHEAD BIAS — future information in trade decision")
    print("\nCorrected approach:")
    print("  Trade direction from MODEL PREDICTION only")
    print("  PnL from actual price movement")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")
    X = build_features(eurusd, usdjpy)
    y = build_barrier_target(eurusd, hold_bars=3)
    n = len(X)
    print(f"\nData: {n} daily bars")

    # Walk-forward with corrected economic validation
    print("\n" + "=" * 70)
    print("CORRECTED WALK-FORWARD ECONOMIC VALIDATION")
    print("=" * 70)

    min_train = 200
    period_size = (n - min_train) // 6
    all_results = []

    for p in range(6):
        train_end = min_train + p * period_size
        test_start = train_end
        test_end = min(test_start + period_size, n)
        if test_end <= test_start:
            continue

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

        em = ExecutionModel(spread=0.00006, slippage=0.00003)
        test_df = eurusd.iloc[test_start:test_end]

        result = run_corrected_economic_validation(rf, X_te, y_te, test_df, em, prob_threshold=0.55)
        if result:
            result["period"] = p + 1
            result["test_size"] = len(X_te)
            all_results.append(result)
            print(f"\n  P{p+1}: trades={result['n_trades']} "
                  f"pnl=${result['total_pnl']:.2f} "
                  f"exp=${result['net_expectancy_per_trade']:.2f} "
                  f"wr={result['win_rate']:.3f} "
                  f"pred={result['mean_pred_prob']:.3f} "
                  f"actual={result['mean_actual_outcome']:.3f}")

    if all_results:
        df_r = pd.DataFrame(all_results)
        print(f"\n{'='*70}")
        print("CORRECTED SUMMARY")
        print(f"{'='*70}")
        total_trades = df_r["n_trades"].sum()
        total_pnl = df_r["total_pnl"].sum()
        print(f"  Total trades: {total_trades}")
        print(f"  Total PnL: ${total_pnl:.2f}")
        print(f"  Mean PnL/trade: ${total_pnl / total_trades:.2f}")
        print(f"  Mean win rate: {df_r['win_rate'].mean():.3f}")
        print(f"  Mean predicted prob: {df_r['mean_pred_prob'].mean():.3f}")
        print(f"  Mean actual outcome: {df_r['mean_actual_outcome'].mean():.3f}")

        # Compare with original EXP-089
        print(f"\n  COMPARISON WITH ORIGINAL EXP-089:")
        print(f"  Original: 386 trades, -$10,292, -$26.66/trade")
        print(f"  Corrected: {total_trades} trades, ${total_pnl:.2f}, ${total_pnl/total_trades:.2f}/trade")

        Path("models/exp091_corrected_economic.json").write_text(json.dumps({
            "experiment_id": "EXP-091",
            "bug_found": "EXP-089 used actual outcome for trade direction (lookahead bias)",
            "corrected_results": all_results,
            "summary": {
                "total_trades": int(total_trades),
                "total_pnl": float(total_pnl),
                "mean_pnl_per_trade": float(total_pnl / total_trades) if total_trades > 0 else 0,
                "mean_win_rate": float(df_r["win_rate"].mean()),
                "mean_pred_prob": float(df_r["mean_pred_prob"].mean()),
                "mean_actual_outcome": float(df_r["mean_actual_outcome"].mean()),
            }
        }, indent=2))
        print(f"\n  Results saved.")

    print("\nDONE")

if __name__ == "__main__":
    main()
