#!/usr/bin/env python3
"""EXP-108: Corrected DSR/PBO validation using trade-level PnLs.

Fixes the DSR computation bug from EXP-106 where equity curve values
were used instead of individual trade PnLs.

Proper DSR methodology:
1. Compute per-trade PnLs (not equity curve)
2. Sharpe = mean(trade_pnls) / std(trade_pnls) * sqrt(annual_trades)
3. DSR accounts for multiple testing bias
4. PBO = fraction of partitions with negative Sharpe

Pre-declared: DSR p < 0.05 indicates statistical significance
after accounting for 100+ experiments in the research program.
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

def compute_dsr_correct(trade_pnls, n_trials=100):
    """Compute Deflated Sharpe Ratio correctly using trade-level PnLs."""
    if len(trade_pnls) < 10:
        return {"sharpe": float("nan"), "dsr_p": float("nan"), "n": len(trade_pnls)}

    pnls = np.array(trade_pnls)
    n = len(pnls)

    # Annualized Sharpe based on trade-level PnLs
    # Assume ~250 trading days/year, trades per year = n / (years of data)
    # For 6 years of data: trades_per_year = n / 6
    years = 6.0
    trades_per_year = n / years
    sharpe = pnls.mean() / pnls.std() * np.sqrt(trades_per_year) if pnls.std() > 0 else 0

    # DSR: account for multiple testing
    # Expected maximum Sharpe under null hypothesis
    # E[max Sharpe] ≈ sqrt(2 * ln(n_trials) / periods)
    expected_max = np.sqrt(2 * np.log(n_trials) / trades_per_year) if n_trials > 1 and trades_per_year > 0 else 0

    # Z-score
    if sharpe > expected_max:
        z = (sharpe - expected_max) / (1 / np.sqrt(trades_per_year))
        # DSR p-value (one-sided)
        dsr_p = 1 - float(np.exp(-0.5 * z * z)) if z > 0 else 1.0
    else:
        z = 0
        dsr_p = 1.0

    return {
        "sharpe": float(sharpe),
        "dsr_p": float(dsr_p),
        "n": int(n),
        "trades_per_year": float(trades_per_year),
        "expected_max_sharpe": float(expected_max),
        "z_score": float(z),
    }

def compute_pbo_correct(trade_pnls, n_partitions=10):
    """Compute PBO correctly using trade-level PnLs."""
    if len(trade_pnls) < 20:
        return {"pbo": float("nan"), "n": len(trade_pnls)}

    pnls = np.array(trade_pnls)
    n = len(pnls)
    partition_size = n // n_partitions

    if partition_size < 5:
        return {"pbo": float("nan"), "n": n}

    sharpes = []
    for i in range(n_partitions):
        start = i * partition_size
        end = start + partition_size
        if end <= n:
            part = pnls[start:end]
            if part.std() > 0:
                # Annualize
                years = 6.0
                trades_per_year = len(part) / years
                s = part.mean() / part.std() * np.sqrt(trades_per_year)
                sharpes.append(s)

    if not sharpes:
        return {"pbo": float("nan"), "n": n}

    pbo = sum(1 for s in sharpes if s < 0) / len(sharpes)
    return {
        "pbo": float(pbo),
        "n": n,
        "n_partitions": n_partitions,
        "partition_sharpes": [float(s) for s in sharpes],
    }

def eval_strategy_trade_pnls(model, X, y, df, symbol, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    """Evaluate strategy and return individual trade PnLs."""
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    trade_pnls = []; preds = []; acts = []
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
        trade_pnls.append(pnl); preds.append(pp); acts.append(y.iloc[i])
    if not trade_pnls: return None
    return {"trade_pnls": trade_pnls, "preds": preds, "acts": acts}

def main():
    print("=" * 70)
    print("EXP-108: Corrected DSR/PBO Validation")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    X_eur = build_features_price_only(eurusd)
    y_eur = build_barrier_target(eurusd)
    n_eur = len(X_eur); min_train = 200; period_size = (n_eur - min_train) // 6

    # Collect all trade PnLs across all periods
    all_trade_pnls = []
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
        r = eval_strategy_trade_pnls(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, "EURUSD")
        if r:
            all_trade_pnls.extend(r["trade_pnls"])
            print(f"  P{p+1}: {len(r['trade_pnls'])} trades, PnL=${sum(r['trade_pnls']):.2f}")

    print(f"\n  Total trades: {len(all_trade_pnls)}")
    print(f"  Total PnL: ${sum(all_trade_pnls):.2f}")

    # Compute DSR and PBO correctly
    dsr = compute_dsr_correct(all_trade_pnls, n_trials=100)
    pbo = compute_pbo_correct(all_trade_pnls, n_partitions=10)

    print(f"\n  DSR Results:")
    print(f"    Sharpe: {dsr['sharpe']:.4f}")
    print(f"    DSR p-value: {dsr['dsr_p']:.4f}")
    print(f"    Trades/year: {dsr['trades_per_year']:.1f}")
    print(f"    Expected max Sharpe: {dsr['expected_max_sharpe']:.4f}")
    print(f"    Z-score: {dsr['z_score']:.4f}")

    print(f"\n  PBO Results:")
    print(f"    PBO: {pbo['pbo']:.4f}")
    print(f"    Partition Sharpes: {[f'{s:.3f}' for s in pbo.get('partition_sharpes', [])]}")

    # Interpretation
    print(f"\n  Interpretation:")
    if dsr['dsr_p'] < 0.05:
        print(f"    DSR p < 0.05: Strategy is statistically significant after multiple testing correction")
    else:
        print(f"    DSR p >= 0.05: Strategy is NOT statistically significant after multiple testing correction")
    if pbo['pbo'] < 0.5:
        print(f"    PBO < 0.5: Strategy is not overfit")
    else:
        print(f"    PBO >= 0.5: Strategy may be overfit")

    Path("models/exp108_dsr_pbo_corrected.json").write_text(json.dumps({
        "experiment_id": "EXP-108",
        "total_trades": len(all_trade_pnls),
        "total_pnl": float(sum(all_trade_pnls)),
        "dsr": dsr,
        "pbo": pbo,
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
