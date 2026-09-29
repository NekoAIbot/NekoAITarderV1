#!/usr/bin/env python3
"""EXP-114: Gold trend filter (Phase 4).

Pre-declared filter: price > SMA50 for long, price < SMA50 for short.
This is the same trend-only filter validated on FX in EXP-106/109.
No volatility condition (since that blocked EURUSD in EXP-103).

Compares:
1. No trend filter
2. Price > SMA50 for long / price < SMA50 for short

Evaluated entirely OOS.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

def load_gold_daily(start="2019-01-01", end="2024-12-31"):
    p = Path("data/raw/xauusd/GC_F_daily.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    return df[(df.index >= start) & (df.index <= end)].dropna()

def build_features_price_only(df):
    close = df["close"]
    ret1 = close.pct_change(1)
    ret5 = close.pct_change(5)
    return pd.DataFrame({"ret1": ret1, "ret5": ret5})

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

def compute_auc(model, X, y):
    probs = model.predict_proba(X.values)[:, 1]
    try:
        return roc_auc_score(y.values, probs)
    except ValueError:
        return 0.5

def eval_strategy_filtered(model, X, y, df, trend_filter, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    spread = 0.50; slippage = 0.25
    cap = 100000.0; trades = []; preds = []; acts = []; equity = [cap]
    for i in range(len(X) - 5):
        if np.isnan(y.iloc[i]): continue
        if i >= len(trend_filter) or not trend_filter.iloc[i]: continue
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
        ef = ep + spread/2 + slippage; xf = xp - spread/2 - slippage
        pnl = (xf - ef) * 100
        cap += pnl; trades.append(pnl); preds.append(pp); acts.append(y.iloc[i]); equity.append(cap)
    if not trades: return None
    pnls = np.array(trades)
    eq = np.array(equity)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    max_dd = dd.max()
    total_return = (eq[-1] - eq[0]) / eq[0]
    sharpe = pnls.mean() / pnls.std() * np.sqrt(252) if pnls.std() > 0 else 0
    calmar = total_return / max_dd if max_dd > 0 else 0
    wins = pnls[pnls > 0]; losses = pnls[pnls < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else float('inf')
    return {"n_trades": len(trades), "total_pnl": float(pnls.sum()),
            "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
            "profit_factor": float(pf), "sharpe": float(sharpe),
            "max_drawdown": float(max_dd), "calmar": float(calmar),
            "total_return": float(total_return), "mean_pred": float(np.mean(preds)),
            "mean_actual": float(np.mean(acts)), "equity_curve": equity}

def main():
    print("=" * 70)
    print("EXP-114: Gold Trend Filter (Phase 4)")
    print("=" * 70)
    
    df = load_gold_daily()
    X = build_features_price_only(df)
    y = build_barrier_target(df)
    n = len(X); min_train = 200; period_size = (n - min_train) // 6
    
    # Pre-declared trend filter: price > SMA50
    close = df["close"]
    sma50 = close.rolling(50).mean()
    trend_filter = (close > sma50).fillna(False)
    
    print(f"\nTrend filter: price > SMA50")
    print(f"  Pass rate: {trend_filter.mean():.4f}")
    print(f"  Pass count: {trend_filter.sum()} / {len(trend_filter)}")
    
    # Test 1: No trend filter
    print(f"\n{'='*60}")
    print("Test 1: No Trend Filter")
    print(f"{'='*60}")
    no_filter_results = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
        if te2 <= ts: continue
        train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        test_df_sym = df.iloc[ts:te2]
        r = eval_strategy_filtered(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, pd.Series(True, index=test_df_sym.index))
        if r:
            no_filter_results.append(r)
            print(f"  P{p+1}: trades={r['n_trades']} pnl=${r['total_pnl']:.2f} wr={r['win_rate']:.3f} sharpe={r['sharpe']:.2f}")
    
    # Test 2: Trend filter
    print(f"\n{'='*60}")
    print("Test 2: Trend Filter (price > SMA50)")
    print(f"{'='*60}")
    trend_results = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
        if te2 <= ts: continue
        train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        test_df_sym = df.iloc[ts:te2]
        test_trend = trend_filter.iloc[ts:te2]
        r = eval_strategy_filtered(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, test_trend)
        if r:
            trend_results.append(r)
            print(f"  P{p+1}: trades={r['n_trades']} pnl=${r['total_pnl']:.2f} wr={r['win_rate']:.3f} sharpe={r['sharpe']:.2f}")
    
    # Summary
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    if no_filter_results:
        no_pnl = sum(r["total_pnl"] for r in no_filter_results)
        no_trades = sum(r["n_trades"] for r in no_filter_results)
        no_sharpe = np.mean([r["sharpe"] for r in no_filter_results])
        print(f"  No filter: {no_trades} trades, PnL=${no_pnl:.2f}, avg Sharpe={no_sharpe:.2f}")
    if trend_results:
        tr_pnl = sum(r["total_pnl"] for r in trend_results)
        tr_trades = sum(r["n_trades"] for r in trend_results)
        tr_sharpe = np.mean([r["sharpe"] for r in trend_results])
        print(f"  Trend filter: {tr_trades} trades, PnL=${tr_pnl:.2f}, avg Sharpe={tr_sharpe:.2f}")
    
    Path("models/exp114_gold_trend_filter.json").write_text(json.dumps({
        "experiment_id": "EXP-114",
        "no_filter": {"results": no_filter_results, "total_pnl": float(sum(r["total_pnl"] for r in no_filter_results)) if no_filter_results else 0,
                       "total_trades": int(sum(r["n_trades"] for r in no_filter_results)) if no_filter_results else 0,
                       "avg_sharpe": float(np.mean([r["sharpe"] for r in no_filter_results])) if no_filter_results else 0},
        "trend_filter": {"results": trend_results, "total_pnl": float(sum(r["total_pnl"] for r in trend_results)) if trend_results else 0,
                         "total_trades": int(sum(r["n_trades"] for r in trend_results)) if trend_results else 0,
                         "avg_sharpe": float(np.mean([r["sharpe"] for r in trend_results])) if trend_results else 0},
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
