#!/usr/bin/env python3
"""EXP-100: Cross-symbol validation of +0.5R/-1R barrier strategy.

Tests whether the validated EURUSD strategy generalizes to other
major FX pairs. Same frozen methodology from EXP-093/097.

Pre-declared symbols: GBPUSD, USDJPY
Same features, same RF model, same +0.5R/-1R barrier, same costs.

This tests whether the predictive model captures a general FX
phenomenon or is specific to EURUSD.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from app.execution_model import ExecutionModel

JPY_SYMBOLS = {"USDJPY", "EURJPY", "GBPJPY"}
def get_exec(symbol):
    if symbol in JPY_SYMBOLS:
        return ExecutionModel(spread=0.006, slippage=0.003)
    return ExecutionModel(spread=0.00006, slippage=0.00003)

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features(df_sym, df_eurusd=None):
    close = df_sym["close"]; high = df_sym["high"]; low = df_sym["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    vol_pct = vol.rolling(120).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)
    ret1 = close.pct_change(1); ret5 = close.pct_change(5)
    if df_eurusd is not None:
        common = df_sym.index.intersection(df_eurusd.index)
        e = df_eurusd.loc[common, "close"]; s = df_sym.loc[common, "close"]
        spread = np.log(e / s)
        cross = ((spread - spread.rolling(60).mean()) / spread.rolling(60).std()).reindex(df_sym.index)
    else:
        cross = pd.Series(0.0, index=df_sym.index)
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
        tp = close.iloc[i] + r * tp_mult; sl = close.iloc[i] - r * sl_mult
        for j in range(i, min(i + hold_bars, len(df))):
            if high.iloc[j] >= tp: target[i] = 1; break
            elif low.iloc[j] <= sl: target[i] = 0; break
    return pd.Series(target, index=df.index)

def eval_symbol(model, X, y, df, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    cap = 100000.0; trades = []; preds = []; acts = []
    for i in range(len(X) - 5):
        if np.isnan(y.iloc[i]): continue
        x_row = X.iloc[i].values.reshape(1, -1)
        if np.any(np.isnan(x_row)): continue
        pp = model.predict_proba(x_row)[0][1]
        if pp < prob_threshold: continue
        direction = 1 if pp >= 0.5 else -1
        ep = close.iloc[i + 1]; ea = atr.iloc[i + 1]
        if np.isnan(ea) or ea <= 0: continue
        tp = ep + ea * tp_mult; sl = ep - ea * sl_mult
        xp = None
        for j in range(i + 1, min(i + 4, len(df))):
            if high.iloc[j] >= tp: xp = tp; break
            elif low.iloc[j] <= sl: xp = sl; break
        if xp is None: xp = close.iloc[min(i + 3, len(df) - 1)]
        ef = ep + 0.00009; xf = xp - 0.00009
        pnl = (xf - ef) * 100000 * direction
        cap += pnl; trades.append(pnl); preds.append(pp); acts.append(y.iloc[i])
    if not trades: return None
    pnls = np.array(trades)
    return {"n_trades": len(trades), "total_pnl": float(pnls.sum()),
            "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
            "mean_pred": float(np.mean(preds)), "mean_actual": float(np.mean(acts))}

def main():
    print("=" * 70)
    print("EXP-100: Cross-Symbol Validation +0.5R/-1R Strategy")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    symbols = ["GBPUSD", "USDJPY"]
    results = {}

    for sym in symbols:
        print(f"\n{'='*60}")
        print(f"{sym}")
        print(f"{'='*60}")
        df_sym = load_fx_daily(sym)
        X = build_features(df_sym, eurusd)
        y = build_barrier_target(df_sym)
        n = len(X); min_train = 200; period_size = (n - min_train) // 6

        all_trades = []; all_preds = []; all_acts = []
        for p in range(6):
            te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
            if te2 <= ts: continue
            train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
            test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
            if len(train_df) < 50 or len(test_df) < 15: continue
            rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                         min_samples_leaf=10, random_state=42, n_jobs=2)
            rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
            test_df_sym = df_sym.iloc[ts:te2]
            r = eval_symbol(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym)
            if r:
                all_trades.extend([r["n_trades"]])
                all_preds.extend([r["mean_pred"]])
                all_acts.extend([r["mean_actual"]])
                print(f"  P{p+1}: trades={r['n_trades']} pnl=${r['total_pnl']:.2f} wr={r['win_rate']:.3f}")

        if all_trades:
            total_trades = sum(all_trades)
            results[sym] = {"total_trades": total_trades, "mean_pred": float(np.mean(all_preds)),
                            "mean_actual": float(np.mean(all_acts))}
            print(f"\n  {sym} Summary: {total_trades} trades, pred={np.mean(all_preds):.3f}, actual={np.mean(all_acts):.3f}")

    Path("models/exp100_crosssymbol.json").write_text(json.dumps({
        "experiment_id": "EXP-100", "results": results,
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
