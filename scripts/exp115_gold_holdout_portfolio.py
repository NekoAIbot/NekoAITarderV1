#!/usr/bin/env python3
"""EXP-115: Gold holdout validation + FX+Gold portfolio.

Phase 6: Reserve untouched Gold holdout (last 300 bars).
Phase 7: Evaluate FX+Gold combined portfolio.

Uses trend-only filter (validated in EXP-114).
Same methodology as EXP-097 FX holdout.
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

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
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

def eval_with_trend_filter(model, X, y, df, trend_filter, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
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
    sharpe = pnls.mean() / pnls.std() * np.sqrt(252) if pnls.std() > 0 else 0
    wins = pnls[pnls > 0]; losses = pnls[pnls < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else float('inf')
    return {"n_trades": len(trades), "total_pnl": float(pnls.sum()),
            "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
            "profit_factor": float(pf), "sharpe": float(sharpe),
            "max_drawdown": float(dd.max()), "mean_pred": float(np.mean(preds)),
            "mean_actual": float(np.mean(acts)), "equity_curve": equity,
            "daily_returns": np.diff(eq) / eq[:-1]}

def main():
    print("=" * 70)
    print("EXP-115: Gold Holdout + FX+Gold Portfolio")
    print("=" * 70)

    # Gold holdout: last 300 bars untouched
    df_gold = load_gold_daily()
    X_gold = build_features_price_only(df_gold)
    y_gold = build_barrier_target(df_gold)
    n_gold = len(X_gold); holdout_size = 300
    train_end = n_gold - holdout_size

    close_gold = df_gold["close"]; sma50_gold = close_gold.rolling(50).mean()
    trend_filter_gold = (close_gold > sma50_gold).fillna(False)

    # Train on all data before holdout
    train_df = pd.concat([X_gold.iloc[:train_end], y_gold.iloc[:train_end]], axis=1).dropna()
    test_df = pd.concat([X_gold.iloc[train_end:], y_gold.iloc[train_end:]], axis=1).dropna()
    test_sym = df_gold.iloc[train_end:]
    test_trend = trend_filter_gold.iloc[train_end:]

    rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                 min_samples_leaf=10, random_state=42, n_jobs=2)
    rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
    auc = compute_auc(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1])
    holdout_result = eval_with_trend_filter(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_sym, test_trend)

    print(f"\n{'='*60}")
    print("Gold Holdout Results (Trend Filter)")
    print(f"{'='*60}")
    print(f"  Holdout period: {df_gold.index[train_end]} to {df_gold.index[-1]}")
    print(f"  AUC: {auc:.4f}")
    if holdout_result:
        print(f"  Trades: {holdout_result['n_trades']}")
        print(f"  Total PnL: ${holdout_result['total_pnl']:.2f}")
        print(f"  Mean PnL/trade: ${holdout_result['mean_pnl']:.2f}")
        print(f"  Win rate: {holdout_result['win_rate']:.3f}")
        print(f"  Sharpe: {holdout_result['sharpe']:.2f}")
        print(f"  Max drawdown: {holdout_result['max_drawdown']:.4f}")
        print(f"  Profit factor: {holdout_result['profit_factor']:.2f}")

    # FX+Gold portfolio
    print(f"\n{'='*60}")
    print("FX+Gold Portfolio Analysis")
    print(f"{'='*60}")
    eurusd = load_fx_daily("EURUSD")
    X_eur = build_features_price_only(eurusd)
    y_eur = build_barrier_target(eurusd)
    n_eur = len(X_eur); min_train = 200; period_size = (n_eur - min_train) // 6

    close_eur = eurusd["close"]; sma50_eur = close_eur.rolling(50).mean()
    trend_eur = (close_eur > sma50_eur).fillna(False)

    fx_daily_returns = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n_eur)
        if te2 <= ts: continue
        train_df_fx = pd.concat([X_eur.iloc[:te], y_eur.iloc[:te]], axis=1).dropna()
        test_df_fx = pd.concat([X_eur.iloc[ts:te2], y_eur.iloc[ts:te2]], axis=1).dropna()
        if len(train_df_fx) < 50 or len(test_df_fx) < 15: continue
        rf_fx = RandomForestClassifier(n_estimators=100, max_depth=6,
                                        min_samples_leaf=10, random_state=42, n_jobs=2)
        rf_fx.fit(train_df_fx.iloc[:, :-1].values, train_df_fx.iloc[:, -1].values.astype(int))
        test_sym_fx = eurusd.iloc[ts:te2]
        test_trend_fx = trend_eur.iloc[ts:te2]
        r = eval_with_trend_filter(rf_fx, test_df_fx.iloc[:, :-1], test_df_fx.iloc[:, -1], test_sym_fx, test_trend_fx)
        if r:
            fx_daily_returns.extend(r["daily_returns"].tolist())

    if holdout_result and fx_daily_returns:
        gold_rets = holdout_result["daily_returns"]
        min_len = min(len(fx_daily_returns), len(gold_rets))
        fx_rets = np.array(fx_daily_returns[:min_len])
        gold_rets = np.array(gold_rets[:min_len])
        corr = float(np.corrcoef(fx_rets, gold_rets)[0, 1])
        print(f"\n  FX daily returns: {len(fx_rets)} days")
        print(f"  Gold daily returns: {len(gold_rets)} days")
        print(f"  FX/Gold correlation: {corr:.4f}")
        combined = (fx_rets + gold_rets) / 2
        combined_sharpe = combined.mean() / combined.std() * np.sqrt(252) if combined.std() > 0 else 0
        fx_sharpe = fx_rets.mean() / fx_rets.std() * np.sqrt(252) if fx_rets.std() > 0 else 0
        gold_sharpe = gold_rets.mean() / gold_rets.std() * np.sqrt(252) if gold_rets.std() > 0 else 0
        print(f"  FX-only Sharpe: {fx_sharpe:.4f}")
        print(f"  Gold-only Sharpe: {gold_sharpe:.4f}")
        print(f"  Combined Sharpe: {combined_sharpe:.4f}")

    Path("models/exp115_gold_holdout_portfolio.json").write_text(json.dumps({
        "experiment_id": "EXP-115",
        "gold_holdout": holdout_result,
        "gold_holdout_auc": float(auc),
        "portfolio": {
            "fx_gold_correlation": corr if holdout_result and fx_daily_returns else None,
            "fx_sharpe": float(fx_sharpe) if holdout_result and fx_daily_returns else None,
            "gold_sharpe": float(gold_sharpe) if holdout_result and fx_daily_returns else None,
            "combined_sharpe": float(combined_sharpe) if holdout_result and fx_daily_returns else None,
        }
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
