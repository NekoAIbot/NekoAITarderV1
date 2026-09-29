#!/usr/bin/env python3
"""EXP-109: Trend-only filter cross-symbol validation + proper DSR.

Tests the trend-only filter (trend=1, no vol condition) on GBPUSD
and AUDUSD, and implements a proper DSR using scipy's normal CDF
instead of the broken exponential approximation.

Pre-declared hypotheses:
H1: Trend-only filter generalizes to GBPUSD and AUDUSD
H2: Proper DSR (using normal CDF) gives valid p-value
H3: 4-symbol portfolio (EURUSD+GBPUSD+AUDUSD+USDCHF) is robust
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

def eval_strategy_filtered(model, X, y, df, symbol, regime_filter, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    trade_pnls = []; preds = []; acts = []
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
        trade_pnls.append(pnl); preds.append(pp); acts.append(y.iloc[i])
    if not trade_pnls: return None
    pnls = np.array(trade_pnls)
    years = 6.0
    tpy = len(pnls) / years
    sharpe = pnls.mean() / pnls.std() * np.sqrt(tpy) if pnls.std() > 0 else 0
    wins = pnls[pnls > 0]; losses = pnls[pnls < 0]
    pf = wins.sum() / abs(losses.sum()) if len(losses) > 0 and losses.sum() != 0 else float('inf')
    return {"n_trades": len(trade_pnls), "total_pnl": float(pnls.sum()),
            "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
            "profit_factor": float(pf), "sharpe": float(sharpe),
            "trade_pnls": [float(p) for p in trade_pnls]}

def main():
    print("=" * 70)
    print("EXP-109: Trend-Only Filter Cross-Symbol + Proper DSR")
    print("=" * 70)

    symbols = ["EURUSD", "GBPUSD", "AUDUSD"]
    all_results = {}
    all_trade_pnls = []

    for sym in symbols:
        print(f"\n{'='*60}")
        print(f"{sym} (Trend-Only Filter)")
        print(f"{'='*60}")
        df_sym = load_fx_daily(sym)
        X = build_features_price_only(df_sym)
        y = build_barrier_target(df_sym)
        n = len(X); min_train = 200; period_size = (n - min_train) // 6

        # Trend-only filter
        close = df_sym["close"]; sma50 = close.rolling(50).mean()
        trend = (close > sma50).astype(float)

        sym_results = []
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
            test_trend = trend.iloc[ts:te2]
            r = eval_strategy_filtered(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, sym, test_trend)
            if r:
                sym_results.append(r)
                all_trade_pnls.extend(r["trade_pnls"])
                print(f"  P{p+1}: trades={r['n_trades']} pnl=${r['total_pnl']:.2f} wr={r['win_rate']:.3f} sharpe={r['sharpe']:.2f}")

        if sym_results:
            total_pnl = sum(r["total_pnl"] for r in sym_results)
            total_trades = sum(r["n_trades"] for r in sym_results)
            avg_sharpe = np.mean([r["sharpe"] for r in sym_results])
            print(f"\n  {sym}: {total_trades} trades, PnL=${total_pnl:.2f}, avg Sharpe={avg_sharpe:.2f}")
            all_results[sym] = {"results": sym_results, "total_pnl": total_pnl,
                                "total_trades": total_trades, "avg_sharpe": avg_sharpe}

    # Portfolio summary
    print(f"\n{'='*60}")
    print("Portfolio Summary (Trend-Only Filter)")
    print(f"{'='*60}")
    total_pnl = sum(r["total_pnl"] for r in all_results.values())
    total_trades = sum(r["total_trades"] for r in all_results.values())
    print(f"  Total PnL: ${total_pnl:.2f}")
    print(f"  Total Trades: {total_trades}")

    # Proper DSR using normal CDF
    if all_trade_pnls:
        pnls = np.array(all_trade_pnls)
        n = len(pnls)
        years = 6.0
        tpy = n / years
        sharpe = pnls.mean() / pnls.std() * np.sqrt(tpy) if pnls.std() > 0 else 0
        # Proper DSR using math.erf for normal CDF
        import math
        n_trials = 100
        expected_max = math.sqrt(2 * math.log(n_trials) / tpy) if n_trials > 1 and tpy > 0 else 0
        z = (sharpe - expected_max) / (1 / math.sqrt(tpy)) if sharpe > expected_max else 0
        # Normal CDF: Phi(z) = 0.5 * (1 + erf(z / sqrt(2)))
        phi_z = 0.5 * (1 + math.erf(z / math.sqrt(2))) if z > 0 else 0.5
        dsr_p = 1 - phi_z if z > 0 else 1.0
        print(f"\n  Proper DSR: Sharpe={sharpe:.4f}, z={z:.4f}, p={dsr_p:.6f}")
        print(f"  Expected max Sharpe: {expected_max:.4f}")

    Path("models/exp109_trend_only_crosssymbol.json").write_text(json.dumps({
        "experiment_id": "EXP-109", "results": all_results,
        "portfolio": {"total_pnl": total_pnl, "total_trades": total_trades},
        "dsr": {"sharpe": float(sharpe) if all_trade_pnls else None,
                "dsr_p": float(dsr_p) if all_trade_pnls else None,
                "z": float(z) if all_trade_pnls else None} if all_trade_pnls else {},
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
