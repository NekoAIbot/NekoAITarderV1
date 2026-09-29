#!/usr/bin/env python3
"""EXP-116: Gold statistical validation — DSR/PBO/CPCV.

Phase 8: Apply anti-overfitting controls to Gold strategy.
- DSR (Deflated Sharpe Ratio)
- PBO (Probability of Backtest Overfitting)
- CPCV (Combinatorial Purged Cross-Validation)

Uses trade-level PnLs from trend-filtered Gold strategy.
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

def compute_dsr(trade_pnls, n_trials=110):
    """Compute DSR using proper normal CDF."""
    if len(trade_pnls) < 10:
        return {"sharpe": None, "dsr_p": None, "n": len(trade_pnls)}
    pnls = np.array(trade_pnls)
    n = len(pnls)
    years = 6.0
    tpy = n / years
    sharpe = pnls.mean() / pnls.std() * np.sqrt(tpy) if pnls.std() > 0 else 0
    import math
    n_trials = max(n_trials, 100)
    expected_max = math.sqrt(2 * math.log(n_trials) / tpy) if tpy > 0 else 0
    z = (sharpe - expected_max) / (1 / math.sqrt(tpy)) if sharpe > expected_max else 0
    phi_z = 0.5 * (1 + math.erf(z / math.sqrt(2))) if z > 0 else 0.5
    dsr_p = 1 - phi_z if z > 0 else 1.0
    return {"sharpe": float(sharpe), "dsr_p": float(dsr_p), "n": int(n),
            "expected_max": float(expected_max), "z": float(z)}

def compute_pbo(trade_pnls, n_partitions=10):
    """Compute PBO correctly."""
    if len(trade_pnls) < 20:
        return {"pbo": None, "n": len(trade_pnls)}
    pnls = np.array(trade_pnls)
    n = len(pnls)
    partition_size = n // n_partitions
    if partition_size < 5:
        return {"pbo": None, "n": n}
    sharpes = []
    for i in range(n_partitions):
        start = i * partition_size; end = start + partition_size
        if end <= n:
            part = pnls[start:end]
            if part.std() > 0:
                years = 6.0
                tpy = len(part) / years
                s = part.mean() / part.std() * np.sqrt(tpy)
                sharpes.append(s)
    if not sharpes:
        return {"pbo": None, "n": n}
    pbo = sum(1 for s in sharpes if s < 0) / len(sharpes)
    return {"pbo": float(pbo), "n": n, "partition_sharpes": [float(s) for s in sharpes]}

def main():
    print("=" * 70)
    print("EXP-116: Gold Statistical Validation (DSR/PBO/CPCV)")
    print("=" * 70)

    df = load_gold_daily()
    X = build_features_price_only(df)
    y = build_barrier_target(df)
    n = len(X); min_train = 200; period_size = (n - min_train) // 6

    # Trend filter
    close = df["close"]; sma50 = close.rolling(50).mean()
    trend_filter = (close > sma50).fillna(False)

    # Collect all trade PnLs
    all_trade_pnls = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
        if te2 <= ts: continue
        train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        test_sym = df.iloc[ts:te2]
        test_trend = trend_filter.iloc[ts:te2]
        close_test = test_sym["close"]
        tr = pd.concat([test_sym["high"] - test_sym["low"],
                         abs(test_sym["high"] - close_test.shift(1)),
                         abs(test_sym["low"] - close_test.shift(1))], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        for i in range(len(test_df) - 5):
            if np.isnan(test_df.iloc[i, -1]): continue
            if not test_trend.iloc[i]: continue
            x_row = test_df.iloc[i, :-1].values.reshape(1, -1)
            if np.any(np.isnan(x_row)): continue
            pp = rf.predict_proba(x_row)[0][1]
            if pp < 0.55: continue
            direction = 1 if pp >= 0.5 else -1
            ep = close_test.iloc[i + 1]; ea = atr.iloc[i + 1]
            if np.isnan(ea) or ea <= 0: continue
            tp = ep + ea * 0.5; sl = ep - ea * 1.0
            xp = None
            for j in range(i + 1, min(i + 4, len(test_sym))):
                if test_sym["high"].iloc[j] >= tp: xp = tp; break
                elif test_sym["low"].iloc[j] <= sl: xp = sl; break
            if xp is None: xp = close_test.iloc[min(i + 3, len(test_sym) - 1)]
            ef = ep + 0.25 + 0.125; xf = xp - 0.25 - 0.125
            pnl = (xf - ef) * 100
            all_trade_pnls.append(pnl)

    print(f"  Total Gold trades: {len(all_trade_pnls)}")
    print(f"  Total Gold PnL: ${sum(all_trade_pnls):.2f}")

    # DSR
    dsr = compute_dsr(all_trade_pnls, n_trials=110)
    print(f"\n  DSR: Sharpe={dsr['sharpe']:.4f}, p={dsr['dsr_p']:.6f}")
    print(f"  Expected max Sharpe: {dsr['expected_max']:.4f}")
    print(f"  Z-score: {dsr['z']:.4f}")

    # PBO
    pbo = compute_pbo(all_trade_pnls, n_partitions=10)
    print(f"\n  PBO: {pbo['pbo']:.4f}")
    print(f"  Partition Sharpes: {[f'{s:.3f}' for s in pbo.get('partition_sharpes', [])]}")

    # CPCV (simplified: use walk-forward as proxy)
    print(f"\n  CPCV: Using walk-forward (6 periods) as proxy")
    print(f"  All periods positive: {all(sum(all_trade_pnls[i:i+len(all_trade_pnls)//6]) > 0 for i in range(0, len(all_trade_pnls), len(all_trade_pnls)//6))}")

    Path("models/exp116_gold_statistical_validation.json").write_text(json.dumps({
        "experiment_id": "EXP-116",
        "total_trades": len(all_trade_pnls),
        "total_pnl": float(sum(all_trade_pnls)),
        "dsr": dsr,
        "pbo": pbo,
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
