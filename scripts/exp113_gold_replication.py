#!/usr/bin/env python3
"""EXP-113: Gold direct replication of validated FX +0.5R/-1R strategy.

Phase 2 — direct replication without optimization.
Uses the same methodology as EXP-093 through EXP-109:
- Price-only features (ret1, ret5)
- +0.5R/-1R barrier target
- RF model (n_estimators=100, max_depth=6, min_samples_leaf=10)
- Walk-forward validation
- Probability threshold 0.55

Gold-specific execution costs:
- Spread: $0.50 (typical for XAUUSD)
- Slippage: $0.25
- Commission: $0 (typical for XAUUSD CFDs)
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

def eval_strategy(model, X, y, df, tp_mult=0.5, sl_mult=1.0, prob_threshold=0.55):
    close = df["close"]; high = df["high"]; low = df["low"]
    tr = pd.concat([high - low, abs(high - close.shift(1)), abs(low - close.shift(1))], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    
    # Gold execution costs
    spread = 0.50  # $0.50 spread for XAUUSD
    slippage = 0.25  # $0.25 slippage
    
    cap = 100000.0
    trades = []; preds = []; acts = []; equity = [cap]
    
    for i in range(len(X) - 5):
        if np.isnan(y.iloc[i]): continue
        x_row = X.iloc[i].values.reshape(1, -1)
        if np.any(np.isnan(x_row)): continue
        pp = model.predict_proba(x_row)[0][1]
        if pp < prob_threshold: continue
        
        direction = 1 if pp >= 0.5 else -1
        ep = close.iloc[i + 1]
        ea = atr.iloc[i + 1]
        if np.isnan(ea) or ea <= 0: continue
        
        tp = ep + ea * tp_mult
        sl = ep - ea * sl_mult
        
        xp = None
        for j in range(i + 1, min(i + 4, len(df))):
            if high.iloc[j] >= tp: xp = tp; break
            elif low.iloc[j] <= sl: xp = sl; break
        if xp is None: xp = close.iloc[min(i + 3, len(df) - 1)]
        
        # Gold execution: spread + slippage on both sides
        ef = ep + spread/2 + slippage  # entry cost
        xf = xp - spread/2 - slippage  # exit cost
        
        # Gold PnL: $1 per $1 price move (standard XAUUSD contract)
        pnl = (xf - ef) * 100  # 100 oz contract
        cap += pnl
        trades.append(pnl)
        preds.append(pp)
        acts.append(y.iloc[i])
        equity.append(cap)
    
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
    
    return {
        "n_trades": len(trades), "total_pnl": float(pnls.sum()),
        "mean_pnl": float(pnls.mean()), "win_rate": float((pnls > 0).mean()),
        "profit_factor": float(pf), "sharpe": float(sharpe),
        "max_drawdown": float(max_dd), "calmar": float(calmar),
        "total_return": float(total_return), "mean_pred": float(np.mean(preds)),
        "mean_actual": float(np.mean(acts)), "equity_curve": equity,
        "avg_win": float(wins.mean()) if len(wins) > 0 else 0,
        "avg_loss": float(losses.mean()) if len(losses) > 0 else 0,
    }

def main():
    print("=" * 70)
    print("EXP-113: Gold Direct Replication +0.5R/-1R Strategy")
    print("=" * 70)
    
    df = load_gold_daily()
    print(f"\nGold data: {len(df)} rows")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    
    X = build_features_price_only(df)
    y = build_barrier_target(df)
    n = len(X); min_train = 200; period_size = (n - min_train) // 6
    
    print(f"\nWalk-forward validation (6 periods):")
    print(f"  Training: {min_train} bars")
    print(f"  Period size: {period_size} bars")
    
    all_results = []
    for p in range(6):
        te = min_train + p * period_size
        ts = te
        te2 = min(ts + period_size, n)
        if te2 <= ts: continue
        
        train_df = pd.concat([X.iloc[:te], y.iloc[:te]], axis=1).dropna()
        test_df = pd.concat([X.iloc[ts:te2], y.iloc[ts:te2]], axis=1).dropna()
        
        if len(train_df) < 50 or len(test_df) < 15: continue
        
        rf = RandomForestClassifier(n_estimators=100, max_depth=6,
                                     min_samples_leaf=10, random_state=42, n_jobs=2)
        rf.fit(train_df.iloc[:, :-1].values, train_df.iloc[:, -1].values.astype(int))
        
        auc = compute_auc(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1])
        test_df_sym = df.iloc[ts:te2]
        r = eval_strategy(rf, test_df.iloc[:, :-1], test_df.iloc[:, -1], test_df_sym)
        
        if r:
            all_results.append(r)
            print(f"  P{p+1}: AUC={auc:.4f}, trades={r['n_trades']}, PnL=${r['total_pnl']:.2f}, WR={r['win_rate']:.3f}, Sharpe={r['sharpe']:.2f}")
    
    if all_results:
        total_pnl = sum(r["total_pnl"] for r in all_results)
        total_trades = sum(r["n_trades"] for r in all_results)
        avg_sharpe = np.mean([r["sharpe"] for r in all_results])
        avg_wr = np.mean([r["win_rate"] for r in all_results])
        avg_pnl = np.mean([r["mean_pnl"] for r in all_results])
        avg_max_dd = np.mean([r["max_drawdown"] for r in all_results])
        avg_pf = np.mean([r["profit_factor"] for r in all_results])
        
        print(f"\n{'='*60}")
        print(f"Gold Replication Summary:")
        print(f"{'='*60}")
        print(f"  Total trades: {total_trades}")
        print(f"  Total PnL: ${total_pnl:.2f}")
        print(f"  Avg PnL/trade: ${avg_pnl:.2f}")
        print(f"  Avg win rate: {avg_wr:.3f}")
        print(f"  Avg Sharpe: {avg_sharpe:.2f}")
        print(f"  Avg max drawdown: {avg_max_dd:.4f}")
        print(f"  Avg profit factor: {avg_pf:.2f}")
        
        # Save results
        Path("models/exp113_gold_replication.json").write_text(json.dumps({
            "experiment_id": "EXP-113",
            "results": all_results,
            "summary": {
                "total_trades": total_trades,
                "total_pnl": float(total_pnl),
                "avg_pnl": float(avg_pnl),
                "avg_win_rate": float(avg_wr),
                "avg_sharpe": float(avg_sharpe),
                "avg_max_dd": float(avg_max_dd),
                "avg_profit_factor": float(avg_pf),
            }
        }, indent=2))
        print("\nResults saved.")
    
    print("\nDONE")

if __name__ == "__main__":
    main()
