#!/usr/bin/env python3
"""EXP-107: Portfolio optimization + USDCHF 4th-symbol validation.

Tests:
1. USDCHF validation of price-only +0.5R/-1R strategy (4th major pair)
2. Equal-weight vs inverse-volatility portfolio construction
3. Correlation analysis between pair returns

Pre-declared hypotheses:
H1: USDCHF validates the strategy (positive AUC and PnL)
H2: Equal-weight portfolio is near-optimal given low correlation
H3: Inverse-volatility weighting does not significantly improve Sharpe
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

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

def eval_strategy(model, X, y, df, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    cap = 100000.0; trades = []; equity = [cap]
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
        cap += pnl; trades.append(pnl); equity.append(cap)
    if not trades: return None
    pnls = np.array(trades)
    eq = np.array(equity)
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    sharpe = pnls.mean() / pnls.std() * np.sqrt(252) if pnls.std() > 0 else 0
    return {"n_trades": len(trades), "total_pnl": float(pnls.sum()),
            "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
            "sharpe": float(sharpe), "max_drawdown": float(dd.max()),
            "total_return": float((eq[-1] - eq[0]) / eq[0]),
            "daily_returns": np.diff(eq) / eq[:-1]}

def main():
    print("=" * 70)
    print("EXP-107: Portfolio Optimization + USDCHF Validation")
    print("=" * 70)

    # Test 1: USDCHF validation
    print(f"\n{'='*60}")
    print("Test 1: USDCHF Validation")
    print(f"{'='*60}")
    usdchf = load_fx_daily("USDCHF")
    X_chf = build_features_price_only(usdchf)
    y_chf = build_barrier_target(usdchf)
    n_chf = len(X_chf); min_train = 200; period_size = (n_chf - min_train) // 6

    chf_results = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n_chf)
        if te2 <= ts: continue
        train_df = pd.concat([X_chf.iloc[:te], y_chf.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_chf.iloc[ts:te2], y_chf.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        auc = compute_auc(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1])
        test_df_sym = usdchf.iloc[ts:te2]
        r = eval_strategy(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym)
        if r:
            chf_results.append(r)
            print(f"  P{p+1}: trades={r['n_trades']} pnl=${r['total_pnl']:.2f} wr={r['win_rate']:.3f} sharpe={r['sharpe']:.2f}")

    if chf_results:
        total_pnl = sum(r["total_pnl"] for r in chf_results)
        total_trades = sum(r["n_trades"] for r in chf_results)
        avg_sharpe = np.mean([r["sharpe"] for r in chf_results])
        print(f"\n  USDCHF: {total_trades} trades, PnL=${total_pnl:.2f}, avg Sharpe={avg_sharpe:.2f}")

    # Test 2: Portfolio construction with 4 pairs
    print(f"\n{'='*60}")
    print("Test 2: Portfolio Construction (4 Pairs)")
    print(f"{'='*60}")
    # Collect daily returns from all 4 pairs
    symbols = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF"]
    all_returns = {}
    for sym in symbols:
        df_sym = load_fx_daily(sym)
        X = build_features_price_only(df_sym)
        y = build_barrier_target(df_sym)
        n = len(X); period_size = (n - min_train) // 6
        daily_rets = []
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
            r = eval_strategy(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym)
            if r:
                daily_rets.extend(r["daily_returns"].tolist())
        all_returns[sym] = daily_rets

    # Compute correlation matrix
    min_len = min(len(v) for v in all_returns.values())
    if min_len > 10:
        rets_df = pd.DataFrame({k: v[:min_len] for k, v in all_returns.items()})
        corr = rets_df.corr()
        print(f"\n  Correlation matrix:")
        print(corr.to_string())

        # Equal-weight portfolio
        ew_pnls = np.zeros(min_len)
        for sym in symbols:
            ew_pnls += np.array(all_returns[sym][:min_len])
        ew_pnls /= len(symbols)
        ew_sharpe = ew_pnls.mean() / ew_pnls.std() * np.sqrt(252) if ew_pnls.std() > 0 else 0
        ew_max_dd = (np.maximum.accumulate(np.cumsum(ew_pnls)) - np.cumsum(ew_pnls)).max()
        print(f"\n  Equal-weight portfolio: Sharpe={ew_sharpe:.4f}, MaxDD={ew_max_dd:.6f}")

        # Inverse-volatility portfolio
        vols = {sym: np.std(all_returns[sym][:min_len]) for sym in symbols}
        inv_vol = {sym: 1/vols[sym] for sym in symbols}
        total_inv_vol = sum(inv_vol.values())
        ivw_pnls = np.zeros(min_len)
        for sym in symbols:
            ivw_pnls += np.array(all_returns[sym][:min_len]) * inv_vol[sym] / total_inv_vol
        ivw_sharpe = ivw_pnls.mean() / ivw_pnls.std() * np.sqrt(252) if ivw_pnls.std() > 0 else 0
        ivw_max_dd = (np.maximum.accumulate(np.cumsum(ivw_pnls)) - np.cumsum(ivw_pnls)).max()
        print(f"  Inverse-vol portfolio: Sharpe={ivw_sharpe:.4f}, MaxDD={ivw_max_dd:.6f}")

    Path("models/exp107_portfolio_usdchf.json").write_text(json.dumps({
        "experiment_id": "EXP-107",
        "usdchf_results": chf_results,
        "usdchf_summary": {"total_pnl": float(sum(r["total_pnl"] for r in chf_results)) if chf_results else 0,
                            "total_trades": int(sum(r["n_trades"] for r in chf_results)) if chf_results else 0,
                            "avg_sharpe": float(np.mean([r["sharpe"] for r in chf_results])) if chf_results else 0},
        "portfolio": {"ew_sharpe": float(ew_sharpe) if min_len > 10 else None,
                      "ivw_sharpe": float(ivw_sharpe) if min_len > 10 else None,
                      "ew_max_dd": float(ew_max_dd) if min_len > 10 else None,
                      "ivw_max_dd": float(ivw_max_dd) if min_len > 10 else None,
                      "correlation": corr.to_dict() if min_len > 10 else {}},
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
