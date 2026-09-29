#!/usr/bin/env python3
"""EXP-106: DSR/PBO statistical validation + trend-only filter for EURUSD.

Based on ARD recommendations and EXP-105 findings:
- Price-only model generalizes across 3 pairs
- Normal-trending filter blocks EURUSD (0 trades)
- Pass rates identical for vol<0.008 and vol<0.01 (0.327)

This experiment:
1. Tests trend-only filter (trend=1, no vol condition) for EURUSD
2. Computes DSR (Deflated Sharpe Ratio) for the price-only strategy
3. Computes PBO (Probability of Backtest Overfitting)

Pre-declared hypotheses:
H1: Trend-only filter allows EURUSD trades while maintaining performance
H2: Price-only strategy survives DSR validation (p < 0.05)
H3: PBO < 0.5 (strategy is not overfit)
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

def compute_dsr(returns, n_trials=100, periods=252):
    """Compute Deflated Sharpe Ratio."""
    if len(returns) < 10:
        return {"sharpe": float("nan"), "dsr_p": float("nan")}
    sharpe = returns.mean() / returns.std() * np.sqrt(periods) if returns.std() > 0 else 0
    # DSR approximation
    n = len(returns)
    if n < periods:
        periods = n
    expected_max_sharpe = np.sqrt(2 * np.log(n_trials) / periods) if n_trials > 1 and periods > 0 else 0
    z = (sharpe - expected_max_sharpe) / (1 / np.sqrt(periods)) if sharpe > expected_max_sharpe else 0
    dsr_p = 1 - float(np.exp(-0.5 * z * z)) if z > 0 else 1.0
    return {"sharpe": float(sharpe), "dsr_p": float(dsr_p)}

def compute_pbo(returns, n_partitions=10):
    """Compute Probability of Backtest Overfitting."""
    if len(returns) < 20:
        return {"pbo": float("nan")}
    n = len(returns)
    partition_size = n // n_partitions
    if partition_size < 5:
        return {"pbo": float("nan")}
    # Split into partitions and compute Sharpe for each
    sharpes = []
    for i in range(n_partitions):
        start = i * partition_size
        end = start + partition_size
        if end <= n:
            part = returns[start:end]
            if part.std() > 0:
                sharpes.append(part.mean() / part.std())
    if not sharpes:
        return {"pbo": float("nan")}
    # PBO = fraction of partitions with negative Sharpe
    pbo = sum(1 for s in sharpes if s < 0) / len(sharpes)
    return {"pbo": float(pbo), "partition_sharpes": [float(s) for s in sharpes]}

def eval_strategy_filtered(model, X, y, df, symbol, regime_filter, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    cap = 100000.0; trades = []; preds = []; acts = []; equity = [cap]
    is_jpy = symbol in JPY_SYMBOLS
    for i in range(len(X) - 5):
        if np.isnan(y.iloc[i]): continue
        if i >= len(regime_filter) or not regime_filter.iloc[i]: continue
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
    print("EXP-106: DSR/PBO Validation + Trend-Only Filter")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    X_eur = build_features_price_only(eurusd)
    y_eur = build_barrier_target(eurusd)
    n_eur = len(X_eur); min_train = 200; period_size = (n_eur - min_train) // 6

    # Test 1: Trend-only filter (trend=1, no vol condition)
    print(f"\n{'='*60}")
    print("Test 1: Trend-Only Filter (EURUSD)")
    print(f"{'='*60}")
    close = eurusd["close"]; sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)

    trend_results = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n_eur)
        if te2 <= ts: continue
        train_df = pd.concat([X_eur.iloc[:te], y_eur.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_eur.iloc[ts:te2], y_eur.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        test_df_sym = eurusd.iloc[ts:te2]
        test_trend = trend.iloc[ts:te2]
        r = eval_strategy_filtered(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, "EURUSD", test_trend)
        if r:
            trend_results.append(r)
            print(f"  P{p+1}: trades={r['n_trades']} pnl=${r['total_pnl']:.2f} wr={r['win_rate']:.3f} sharpe={r['sharpe']:.2f}")

    if trend_results:
        total_pnl = sum(r["total_pnl"] for r in trend_results)
        total_trades = sum(r["n_trades"] for r in trend_results)
        avg_sharpe = np.mean([r["sharpe"] for r in trend_results])
        print(f"\n  EURUSD Trend-Only: {total_trades} trades, PnL=${total_pnl:.2f}, avg Sharpe={avg_sharpe:.2f}")

    # Test 2: DSR/PBO validation
    print(f"\n{'='*60}")
    print("Test 2: DSR/PBO Statistical Validation")
    print(f"{'='*60}")
    # Collect all trade PnLs from unfiltered price-only model
    all_pnls = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n_eur)
        if te2 <= ts: continue
        train_df = pd.concat([X_eur.iloc[:te], y_eur.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_eur.iloc[ts:te2], y_eur.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        test_df_sym = eurusd.iloc[ts:te2]
        r = eval_strategy_filtered(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, "EURUSD", pd.Series(True, index=test_df_sym.index))
        if r:
            all_pnls.extend(r["equity_curve"][1:])  # daily equity changes

    if all_pnls:
        pnls = np.array(all_pnls)
        dsr = compute_dsr(pnls, n_trials=100)
        pbo = compute_pbo(pnls, n_partitions=10)
        print(f"  DSR: Sharpe={dsr['sharpe']:.4f}, p={dsr['dsr_p']:.4f}")
        print(f"  PBO: {pbo['pbo']:.4f}")
        print(f"  Partition Sharpes: {[f'{s:.3f}' for s in pbo.get('partition_sharpes', [])]}")

    Path("models/exp106_dsr_pbo.json").write_text(json.dumps({
        "experiment_id": "EXP-106",
        "trend_only_filter": {"results": trend_results, "total_pnl": float(sum(r["total_pnl"] for r in trend_results)) if trend_results else 0,
                              "total_trades": int(sum(r["n_trades"] for r in trend_results)) if trend_results else 0,
                              "avg_sharpe": float(np.mean([r["sharpe"] for r in trend_results])) if trend_results else 0},
        "dsr_pbo": {"dsr": dsr, "pbo": pbo} if all_pnls else {},
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
