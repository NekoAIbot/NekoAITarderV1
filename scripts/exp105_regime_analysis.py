#!/usr/bin/env python3
"""EXP-105: EURUSD regime analysis + price-only cross-symbol validation.

Key findings from EXP-099/101/103:
- Price/return features (ret1, ret5) are critical
- Normal-trending filter blocks EURUSD (0 trades)
- Price-only model outperforms full model

This experiment:
1. Analyzes EURUSD regime characteristics to understand filter block
2. Defines EURUSD-specific regime conditions
3. Tests price-only model on GBPUSD and AUDUSD
4. Computes portfolio risk metrics with correlation

Pre-declared hypotheses:
H1: EURUSD has different volatility characteristics than GBPUSD/AUDUSD
H2: Price-only model generalizes to GBPUSD and AUDUSD
H3: EURUSD-specific regime filter can be defined
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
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

def build_features_price_only(df_sym):
    close = df_sym["close"]
    ret1 = close.pct_change(1); ret5 = close.pct_change(5)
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

def eval_strategy(model, X, y, df, symbol, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    cap = 100000.0; trades = []; preds = []; acts = []; equity = [cap]
    is_jpy = symbol in JPY_SYMBOLS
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
        if is_jpy:
            pnl = pnl / close.iloc[i + 1]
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
    print("EXP-105: EURUSD Regime Analysis + Price-Only Cross-Symbol")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    gbpusd = load_fx_daily("GBPUSD")
    audusd = load_fx_daily("AUDUSD")

    # Test 1: EURUSD regime characteristics
    print(f"\n{'='*60}")
    print("Test 1: EURUSD Regime Characteristics")
    print(f"{'='*60}")
    close = eurusd["close"]; high = eurusd["high"]; low = eurusd["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)

    print(f"  EURUSD volatility stats:")
    print(f"    Mean vol: {vol.mean():.6f}")
    print(f"    Median vol: {vol.median():.6f}")
    print(f"    80th pct vol: {vol.quantile(0.8):.6f}")
    print(f"    90th pct vol: {vol.quantile(0.9):.6f}")
    print(f"  EURUSD displacement stats:")
    print(f"    Mean |disp|: {disp.abs().mean():.4f}")
    print(f"    Median |disp|: {disp.abs().median():.4f}")
    print(f"    80th pct |disp|: {disp.abs().quantile(0.8):.4f}")
    print(f"  EURUSD trend stats:")
    print(f"    Trend=1: {trend.mean():.4f}")
    print(f"    Trend=0: {(1-trend).mean():.4f}")

    # Check filter conditions
    normal_trending = (disp.abs() < 2.0) & (vol < 0.008) & (trend == 1)
    print(f"\n  Normal-trending filter (vol < 0.008):")
    print(f"    Pass rate: {normal_trending.mean():.4f}")
    print(f"    Pass count: {normal_trending.sum()} / {len(normal_trending)}")

    # Try looser filter
    looser = (disp.abs() < 2.0) & (vol < 0.01) & (trend == 1)
    print(f"\n  Looser filter (vol < 0.01):")
    print(f"    Pass rate: {looser.mean():.4f}")
    print(f"    Pass count: {looser.sum()} / {len(looser)}")

    # Test 2: Price-only model on GBPUSD and AUDUSD
    print(f"\n{'='*60}")
    print("Test 2: Price-Only Model on GBPUSD and AUDUSD")
    print(f"{'='*60}")
    results = {}
    for sym, df_sym in [("GBPUSD", gbpusd), ("AUDUSD", audusd)]:
        X = build_features_price_only(df_sym)
        y = build_barrier_target(df_sym)
        n = len(X); min_train = 200; period_size = (n - min_train) // 6
        aucs = []; pnls = []
        for p in range(6):
            te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
            if te2 <= ts: continue
            train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
            test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
            if len(train_df) < 50 or len(test_df) < 15: continue
            rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                         min_samples_leaf=10, random_state=42, n_jobs=2)
            rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
            auc = compute_auc(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1])
            aucs.append(auc)
            test_df_sym = df_sym.iloc[ts:te2]
            r = eval_strategy(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, sym)
            if r: pnls.append(r["total_pnl"])
        results[sym] = {"mean_auc": float(np.mean(aucs)), "aucs": [float(a) for a in aucs],
                        "total_pnl": float(sum(pnls)) if pnls else 0}
        print(f"  {sym}: AUC={np.mean(aucs):.4f}, PnL=${sum(pnls):.2f}" if pnls else f"  {sym}: AUC={np.mean(aucs):.4f}")

    # Test 3: EURUSD with looser filter
    print(f"\n{'='*60}")
    print("Test 3: EURUSD with Looser Filter (vol < 0.01)")
    print(f"{'='*60}")
    X_eur = build_features_price_only(eurusd)
    y_eur = build_barrier_target(eurusd)
    n_eur = len(X_eur); period_size_eur = (n_eur - min_train) // 6

    looser_results = []
    for p in range(6):
        te = min_train + p * period_size_eur; ts = te; te2 = min(ts + period_size_eur, n_eur)
        if te2 <= ts: continue
        train_df = pd.concat([X_eur.iloc[:te], y_eur.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_eur.iloc[ts:te2], y_eur.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        test_df_sym = eurusd.iloc[ts:te2]
        test_looser = looser.iloc[ts:te2]
        for i in range(len(test_df) - 5):
            if np.isnan(test_df.iloc[i, -1]): continue
            if not test_looser.iloc[i]: continue
            x_row = test_df.iloc[i, :-1].values.reshape(1, -1)
            if np.any(np.isnan(x_row)): continue
            pp = rf.predict_proba(x_row)[0][1]
            if pp < 0.55: continue
            direction = 1 if pp >= 0.5 else -1
            ep = test_df_sym["close"].iloc[i + 1]; ea = atr.iloc[ts + i + 1]
            if np.isnan(ea) or ea <= 0: continue
            tp = ep + ea * 0.5; sl = ep - ea * 1.0
            xp = None
            for j in range(i + 1, min(i + 4, len(test_df_sym))):
                if test_df_sym["high"].iloc[j] >= tp: xp = tp; break
                elif test_df_sym["low"].iloc[j] <= sl: xp = sl; break
            if xp is None: xp = test_df_sym["close"].iloc[min(i + 3, len(test_df_sym) - 1)]
            ef = ep + 0.00009; xf = xp - 0.00009
            pnl = (xf - ef) * 100000 * direction
            looser_results.append(pnl)

    if looser_results:
        print(f"  EURUSD looser filter: {len(looser_results)} trades, PnL=${sum(looser_results):.2f}")
    else:
        print(f"  EURUSD looser filter: No trades")

    Path("models/exp105_regime_analysis.json").write_text(json.dumps({
        "experiment_id": "EXP-105", "results": results,
        "eurusd_regime": {
            "mean_vol": float(vol.mean()), "median_vol": float(vol.median()),
            "p80_vol": float(vol.quantile(0.8)), "p90_vol": float(vol.quantile(0.9)),
            "mean_abs_disp": float(disp.abs().mean()), "median_abs_disp": float(disp.abs().median()),
            "p80_abs_disp": float(disp.abs().quantile(0.8)),
            "trend_rate": float(trend.mean()),
            "normal_trending_pass_rate": float(normal_trending.mean()),
            "looser_filter_pass_rate": float(looser.mean()),
        },
        "eurusd_looser_filter": {"n_trades": len(looser_results), "total_pnl": float(sum(looser_results)) if looser_results else 0},
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
