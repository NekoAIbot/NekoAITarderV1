#!/usr/bin/env python3
"""EXP-110: Post-trade learning loop — analyze what makes trades win/lose.

This experiment analyzes the 1104 trades from EXP-093/097 to understand:
1. What features distinguish winning trades from losing trades?
2. Can we filter losing trades to improve performance?
3. Is there a confidence threshold that separates winners from losers?

This is the "post-trade learning" layer of the Flux research loop.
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

def main():
    print("=" * 70)
    print("EXP-110: Post-Trade Learning Loop")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    X = build_features_price_only(eurusd)
    y = build_barrier_target(eurusd)
    n = len(X); min_train = 200; period_size = (n - min_train) // 6

    # Collect all trades with features
    all_trades = []
    for p in range(6):
        te = min_train + p * period_size; ts = te; te2 = min(ts + period_size, n)
        if te2 <= ts: continue
        train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
        if len(train_df) < 50 or len(test_df) < 15: continue
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        test_df_sym = eurusd.iloc[ts:te2]
        close = test_df_sym["close"]; high = test_df_sym["high"]; low = test_df_sym["low"]
        tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        for i in range(len(test_df) - 5):
            if np.isnan(test_df.iloc[i, -1]): continue
            x_row = test_df.iloc[i, :-1].values.reshape(1, -1)
            if np.any(np.isnan(x_row)): continue
            pp = rf.predict_proba(x_row)[0][1]
            if pp < 0.55: continue
            direction = 1 if pp >= 0.5 else -1
            ep = close.iloc[i + 1]; ea = atr.iloc[i + 1]
            if np.isnan(ea) or ea <= 0: continue
            tp = ep + ea * 0.5; sl = ep - ea * 1.0
            xp = None
            for j in range(i + 1, min(i + 4, len(test_df_sym))):
                if high.iloc[j] >= tp: xp = tp; break
                elif low.iloc[j] <= sl: xp = sl; break
            if xp is None: xp = close.iloc[min(i + 3, len(test_df_sym) - 1)]
            ef = ep + 0.00009; xf = xp - 0.00009
            pnl = (xf - ef) * 100000 * direction
            # Store trade with features
            all_trades.append({
                "pred_prob": pp,
                "ret1": test_df.iloc[i, 0],
                "ret5": test_df.iloc[i, 1],
                "pnl": pnl,
                "win": pnl > 0,
                "period": p,
            })

    print(f"  Total trades: {len(all_trades)}")

    # Analyze winning vs losing trades
    trades_df = pd.DataFrame(all_trades)
    winners = trades_df[trades_df["win"]]
    losers = trades_df[~trades_df["win"]]

    print(f"\n  Winners: {len(winners)} ({len(winners)/len(trades_df)*100:.1f}%)")
    print(f"  Losers: {len(losers)} ({len(losers)/len(trades_df)*100:.1f}%)")

    print(f"\n  Feature comparison (winners vs losers):")
    for col in ["pred_prob", "ret1", "ret5"]:
        w_mean = winners[col].mean()
        l_mean = losers[col].mean()
        print(f"    {col}: winners={w_mean:.4f}, losers={l_mean:.4f}, diff={w_mean-l_mean:.4f}")

    # Confidence threshold analysis
    print(f"\n  Confidence threshold analysis:")
    for threshold in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        filtered = trades_df[trades_df["pred_prob"] >= threshold]
        if len(filtered) > 0:
            wr = filtered["win"].mean()
            avg_pnl = filtered["pnl"].mean()
            total_pnl = filtered["pnl"].sum()
            print(f"    P>={threshold:.2f}: {len(filtered)} trades, WR={wr:.3f}, avg_pnl=${avg_pnl:.2f}, total=${total_pnl:.2f}")

    # Save results
    Path("models/exp110_post_trade_learning.json").write_text(json.dumps({
        "experiment_id": "EXP-110",
        "total_trades": len(all_trades),
        "winners": len(winners),
        "losers": len(losers),
        "feature_comparison": {
            "pred_prob": {"winners": float(winners["pred_prob"].mean()), "losers": float(losers["pred_prob"].mean())},
            "ret1": {"winners": float(winners["ret1"].mean()), "losers": float(losers["ret1"].mean())},
            "ret5": {"winners": float(winners["ret5"].mean()), "losers": float(losers["ret5"].mean())},
        },
        "threshold_analysis": [
            {"threshold": t, "n_trades": len(trades_df[trades_df["pred_prob"] >= t]),
             "win_rate": float(trades_df[trades_df["pred_prob"] >= t]["win"].mean()),
             "avg_pnl": float(trades_df[trades_df["pred_prob"] >= t]["pnl"].mean()),
             "total_pnl": float(trades_df[trades_df["pred_prob"] >= t]["pnl"].sum())}
            for t in [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
            if len(trades_df[trades_df["pred_prob"] >= t]) > 0
        ],
    }, indent=2))
    print("\nDONE")

if __name__ == "__main__":
    main()
