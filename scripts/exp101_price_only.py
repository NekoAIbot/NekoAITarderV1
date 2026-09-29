#!/usr/bin/env python3
"""EXP-101: Price-only model + USDJPY verification + regime filter.

Based on EXP-099 findings:
- Price/return features (ret1, ret5) are critical
- Other features contribute ~0 to AUC

Tests:
1. Price-only model (ret1, ret5) vs full model
2. USDJPY PnL verification with proper JPY conversion
3. Normal-trending regime filter (from EXP-094)

Pre-declared hypotheses:
H1: Price-only model performs equally well as full model
H2: USDJPY PnL is inflated due to missing JPY conversion
H3: Normal-trending filter improves strategy performance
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

def build_features_full(df_sym, df_eurusd=None):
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
    cap = 100000.0; trades = []; preds = []; acts = []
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
        cap += pnl; trades.append(pnl); preds.append(pp); acts.append(y.iloc[i])
    if not trades: return None
    pnls = np.array(trades)
    return {"n_trades": len(trades), "total_pnl": float(pnls.sum()),
            "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
            "mean_pred": float(np.mean(preds)), "mean_actual": float(np.mean(acts))}

def main():
    print("=" * 70)
    print("EXP-101: Price-Only Model + USDJPY Verification + Regime Filter")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    results = {}

    # Test 1: Price-only model vs full model (EURUSD)
    print(f"\n{'='*60}")
    print("Test 1: Price-Only Model vs Full Model (EURUSD)")
    print(f"{'='*60}")
    X_full = build_features_full(eurusd, eurusd)
    X_price = build_features_price_only(eurusd)
    y = build_barrier_target(eurusd)
    n = len(X_full); min_train = 200; period_size = (n - min_train) // 6

    for name, X in [("full", X_full), ("price_only", X_price)]:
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
            test_df_sym = eurusd.iloc[ts:te2]
            r = eval_strategy(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, "EURUSD")
            if r: pnls.append(r["total_pnl"])
        results[name] = {"mean_auc": float(np.mean(aucs)), "aucs": [float(a) for a in aucs],
                         "total_pnl": float(sum(pnls)) if pnls else 0}
        print(f"  {name:>12}: AUC={np.mean(aucs):.4f}, PnL=${sum(pnls):.2f}" if pnls else f"  {name:>12}: AUC={np.mean(aucs):.4f}")

    # Test 2: USDJPY verification with proper JPY conversion
    print(f"\n{'='*60}")
    print("Test 2: USDJPY PnL Verification")
    print(f"{'='*60}")
    usdjpy = load_fx_daily("USDJPY")
    X_jpy = build_features_full(usdjpy, eurusd)
    y_jpy = build_barrier_target(usdjpy)
    n_jpy = len(X_jpy); period_size_jpy = (n_jpy - min_train) // 6

    jpy_pnls = []
    for p in range(6):
        te = min_train + p * period_size_jpy; ts = te; te2 = min(ts + period_size_jpy, n_jpy)
        if te2 <= ts: continue
        train_df = pd.concat([X_jpy.iloc[:te], y_jpy.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X_jpy.iloc[ts:te2], y_jpy.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        test_df_sym = usdjpy.iloc[ts:te2]
        r = eval_strategy(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym, "USDJPY")
        if r:
            jpy_pnls.append(r["total_pnl"])
            print(f"  P{p+1}: trades={r['n_trades']} pnl=${r['total_pnl']:.2f} wr={r['win_rate']:.3f}")

    results["usdjpy_verified"] = {"total_pnl": float(sum(jpy_pnls)) if jpy_pnls else 0,
                                   "n_periods": len(jpy_pnls)}
    print(f"\n  USDJPY Total PnL (verified): ${sum(jpy_pnls):.2f}" if jpy_pnls else "\n  USDJPY: No trades")

    # Test 3: Normal-trending regime filter
    print(f"\n{'='*60}")
    print("Test 3: Normal-Trending Regime Filter (EURUSD)")
    print(f"{'='*60}")
    X_eur = build_features_full(eurusd, eurusd)
    y_eur = build_barrier_target(eurusd)
    n_eur = len(X_eur); period_size_eur = (n_eur - min_train) // 6

    # Define normal-trending: not extreme dislocation, not high vol, trending
    close = eurusd["close"]; high = eurusd["high"]; low = eurusd["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    sma20 = close.rolling(20).mean()
    disp = (close - sma20) / atr
    vol = close.pct_change().rolling(60).std()
    sma50 = close.rolling(50).mean()
    trend = (close > sma50).astype(float)

    # Normal-trending: |disp| < 2.0, vol < 0.008, trend = 1
    normal_trending = (disp.abs() < 2.0) & (vol < 0.008) & (trend == 1)

    nt_pnls = []; nt_trades = 0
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
        test_nt = normal_trending.iloc[ts:te2]
        for i in range(len(test_df) - 5):
            if np.isnan(test_df.iloc[i, -1]): continue
            if not test_nt.iloc[i]: continue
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
            nt_pnls.append(pnl); nt_trades += 1

    results["normal_trending_filter"] = {"total_pnl": float(sum(nt_pnls)) if nt_pnls else 0,
                                          "n_trades": nt_trades}
    print(f"  Normal-trending: {nt_trades} trades, PnL=${sum(nt_pnls):.2f}" if nt_pnls else "\n  Normal-trending: No trades")

    Path("models/exp101_price_only_results.json").write_text(json.dumps({
        "experiment_id": "EXP-101", "results": results,
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
