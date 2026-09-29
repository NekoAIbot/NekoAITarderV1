#!/usr/bin/env python3
"""EXP-097: Independent holdout validation of +0.5R/-1R strategy.

FREEZED STRATEGY — no parameter changes from EXP-093.
Uses the exact same features, target definition, and walk-forward splits,
but evaluates on a completely untouched final holdout period.

Pre-declared holdout: last 300 bars of the dataset.
NO optimization against this holdout.

The +0.5R/-1R strategy:
  Target: 1 if price hits +0.5*ATR before -1.0*ATR within 3 days
  Signal: when RF predicts P(target) > 0.55
  Entry: next bar open
  Exit: +0.5R (take-profit) or -1.0R (stop-loss) or 3 days
  Costs: spread + slippage on both sides

If this holdout produces positive expectancy, the strategy is validated.
If it fails, the EXP-093 result was overfit.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from app.execution_model import ExecutionModel

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features(df_eurusd, df_usdjpy=None):
    close = df_eurusd["close"]; high = df_eurusd["high"]; low = df_eurusd["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    vol_pct = vol.rolling(120).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)
    ret1 = close.pct_change(1); ret5 = close.pct_change(5)
    if df_usdjpy is not None:
        common = df_eurusd.index.intersection(df_usdjpy.index)
        e = df_eurusd.loc[common, "close"]; u = df_usdjpy.loc[common, "close"]
        spread = np.log(e / u)
        cross = ((spread - spread.rolling(60).mean()) / spread.rolling(60).std()).reindex(df_eurusd.index)
    else:
        cross = pd.Series(0.0, index=df_eurusd.index)
    return pd.DataFrame({"atr_disp": disp, "vol_pct": vol_pct, "trend": trend,
                         "ret1": ret1, "ret5": ret5, "cross_disp": cross})

def build_barrier_target(df, tp_mult=0.5, sl_mult=1.0, hold_bars=3):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().shift(1)
    target = np.full(len(df), np.nan)
    for i in range(len(df) - hold_bars):
        r = atr.iloc[i]
        if np.isnan(r) or r <= 0: continue
        tp = close.iloc[i] + r * tp_mult
        sl = close.iloc[i] - r * sl_mult
        for j in range(i, min(i + hold_bars, len(df))):
            if high.iloc[j] >= tp: target[i] = 1; break
            elif low.iloc[j] <= sl: target[i] = 0; break
    return pd.Series(target, index=df.index)

def run_holdout_validation(model, X_holdout, y_holdout, df_holdout, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    close = df_holdout["close"]; high = df_holdout["high"]; low = df_holdout["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    em = ExecutionModel(spread=0.00006, slippage=0.00003)
    cap = 100000.0; trades = []; preds = []; acts = []; directions = []
    for i in range(len(X_holdout) - 5):
        if np.isnan(y_holdout.iloc[i]): continue
        x_row = X_holdout.iloc[i].values.reshape(1, -1)
        if np.any(np.isnan(x_row)): continue
        pp = model.predict_proba(x_row)[0][1]
        if pp < prob_threshold: continue
        direction = 1 if pp >= 0.5 else -1
        ep = close.iloc[i + 1]; ea = atr.iloc[i + 1]
        if np.isnan(ea) or ea <= 0: continue
        tp = ep + ea * tp_mult; sl = ep - ea * sl_mult
        xp = None
        for j in range(i + 1, min(i + 4, len(df_holdout))):
            if high.iloc[j] >= tp: xp = tp; break
            elif low.iloc[j] <= sl: xp = sl; break
        if xp is None: xp = close.iloc[min(i + 3, len(df_holdout) - 1)]
        ef = ep + 0.00009; xf = xp - 0.00009
        pnl = (xf - ef) * 100000 * direction
        cap += pnl; trades.append(pnl); preds.append(pp); acts.append(y_holdout.iloc[i]); directions.append(direction)
    if not trades: return None
    pnls = np.array(trades)
    return {
        "n_trades": len(trades), "total_pnl": float(pnls.sum()),
        "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
        "profit_factor": float(pnls[pnls > 0].sum() / abs(pnls[pnls <= 0].sum())) if len(pnls[pnls <= 0]) > 0 else float('inf'),
        "mean_pred": float(np.mean(preds)), "mean_actual": float(np.mean(acts)),
        "final_equity": float(cap), "return_pct": float((cap - 100000) / 100000 * 100),
    }

def main():
    print("=" * 70)
    print("EXP-097: Independent Holdout Validation +0.5R/-1R Strategy")
    print("=" * 70)
    print("\nFREEZED STRATEGY — no parameter changes from EXP-093")
    print("Holdout: last 300 bars (untouched during development)")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    usdjpy = load_fx_daily("USDJPY")
    X = build_features(eurusd, usdjpy)
    y = build_barrier_target(eurusd, tp_mult=0.5, sl_mult=1.0)

    n = len(X); holdout_size = 300
    train_end = n - holdout_size

    # Train on all data before holdout
    train_df = pd.concat([X.iloc[:train_end], y.iloc[:train_end]], axis=1).dropna()
    X_tr = train_df.iloc[:, :-1]; y_tr = train_df.iloc[:, -1].astype(int)

    # Holdout data
    holdout_df = pd.concat([X.iloc[train_end:], y.iloc[train_end:]], axis=1).dropna()
    X_ho = holdout_df.iloc[:, :-1]; y_ho = holdout_df.iloc[:, -1].astype(int)

    print(f"\nTraining: {len(X_tr)} bars | Holdout: {len(X_ho)} bars")
    print(f"Holdout period: {eurusd.index[train_end].date()} to {eurusd.index[-1].date()}")

    rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                 min_samples_leaf=10, random_state=42, n_jobs=2)
    rf.fit(X_tr.values, y_tr.values)

    df_holdout = eurusd.iloc[train_end:]
    result = run_holdout_validation(rf, X_ho, y_ho, df_holdout)

    if result:
        print(f"\nHOLDOUT RESULTS:")
        print(f"  Trades: {result['n_trades']}")
        print(f"  Total PnL: ${result['total_pnl']:.2f}")
        print(f"  Mean PnL/trade: ${result['mean_pnl']:.2f}")
        print(f"  Win rate: {result['win_rate']:.3f}")
        print(f"  Profit factor: {result['profit_factor']:.4f}")
        print(f"  Return: {result['return_pct']:.2f}%")
        print(f"  Mean predicted prob: {result['mean_pred']:.3f}")
        print(f"  Mean actual outcome: {result['mean_actual']:.3f}")

        if result['total_pnl'] > 0:
            print(f"\n  *** HOLDOUT POSITIVE — STRATEGY VALIDATED ***")
        else:
            print(f"\n  Holdout negative — strategy not validated")

        Path("models/exp097_holdout.json").write_text(json.dumps({
            "experiment_id": "EXP-097",
            "strategy": "+0.5R/-1R with P>0.55 threshold",
            "holdout_size": holdout_size,
            "holdout_period": f"{eurusd.index[train_end].date()} to {eurusd.index[-1].date()}",
            "result": result,
            "validated": result['total_pnl'] > 0,
        }, indent=2))
        print(f"\n  Results saved.")
    else:
        print("\n  No trades generated in holdout")

    print("\nDONE")

if __name__ == "__main__":
    main()
