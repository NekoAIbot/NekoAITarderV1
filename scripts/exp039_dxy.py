#!/usr/bin/env python3
"""EXP-039: Cross-asset features for FX direction prediction.

Hypothesis: FX direction is partly driven by USD strength. Adding DXY
momentum features to EURUSD prediction should improve OOS performance.

DXY data: UUP ETF (USD strength proxy), daily 2010-2025 from Yahoo Finance
Merged timestamp-safely via daily forward-fill.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.execution_model import ExecutionModel, Side, DEFAULT_FX_EXECUTION


def load_fx_dxy(fx_symbol="EURUSD", dxy_file="DXY"):
    fx = pd.read_parquet(f"data/FX_DATA/PARQUET/{fx_symbol}.parquet")
    fx = fx.resample("1h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    dxy = pd.read_csv(f"data/raw/xauusd/{dxy_file}_daily.csv", index_col=0, parse_dates=True)
    dxy.columns = [c.lower() for c in dxy.columns]
    dxy = dxy.sort_index()["close"]
    # Forward-fill daily DXY onto 1H FX timestamps
    dxy_1h = dxy.reindex(fx.index, method="ffill")
    fx["dxy"] = dxy_1h
    return fx


def create_features(df):
    df = df.copy()
    for h in [1,2,3,5,10,20,50]:
        df[f"r{h}"] = df["close"].pct_change(h)
    for w in [5,10,20,50]:
        df[f"v{w}"] = df["r1"].rolling(w).std()
        df[f"mom{w}"] = df["close"]/df["close"].shift(w) - 1
    delta = df["close"].diff()
    gain = (delta.where(delta>0,0)).rolling(14).mean()
    loss = (-delta.where(delta<0,0)).rolling(14).mean()
    df["rsi"] = 100-(100/(1+gain/loss))
    df["dxy_ret1"] = df["dxy"].pct_change()
    df["dxy_ret5"] = df["dxy"].pct_change(5)
    df["dxy_mom10"] = df["dxy"]/df["dxy"].shift(10)-1
    df["dxy_mom20"] = df["dxy"]/df["dxy"].shift(20)-1
    df["hour"] = df.index.hour
    return df


def run_backtest(df, signals, em=DEFAULT_FX_EXECUTION):
    capital = 100000.0; position=None; entry_price=None
    trades=[]; equity=[capital]
    for i in range(len(df)-1):
        sig = signals[i] if i<len(signals) else 0
        open_price = df.iloc[i]["open"]
        if position is not None:
            xside = Side.SELL if position==Side.BUY else Side.BUY
            xp = em.get_fill_price(df.iloc[i+1]["open"], xside, False)
            pnl = (xp-entry_price) if position==Side.BUY else (entry_price-xp)
            capital+=pnl; trades.append(pnl); position=None
        if sig!=0 and position is None:
            side = Side.BUY if sig==1 else Side.SELL
            entry_price = em.get_fill_price(open_price, side, True); position=side
        equity.append(capital)
    return trades, equity


def metrics(trades, equity):
    p = np.array(trades)
    er = np.diff(equity)/equity[:-1]
    ann = np.sqrt(24*252)
    rets_pos = np.where(p>0, p, 0)
    win = np.sum(p>0); lose = np.sum(p<0)
    win_avg = np.mean(p[p>0]) if win>0 else 0
    lose_avg = np.mean(p[p<0]) if lose>0 else 0
    exp = np.mean(p)
    pf = np.sum(p[p>0])/abs(np.sum(p[p<=0])) if np.sum(p[p<=0])!=0 else float('inf')
    return dict(
        n=len(p), ret=(equity[-1]-equity[0])/equity[0],
        wr=win/len(p), exp=exp, pf=pf,
        sharpe=np.mean(er)/np.std(er)*ann if np.std(er)>0 else 0,
        sortino=np.mean(er)/np.std(er[er<0])*ann if np.std(er[er<0])>0 else 0,
        max_dd=float(np.max((np.maximum.accumulate(equity)-equity)/np.maximum.accumulate(equity))),
        win_avg=win_avg, lose_avg=lose_avg
    )


def main():
    print("="*70)
    print("EXP-039: Cross-asset DXY features for FX prediction")
    print("="*70)
    df = load_fx_dxy("EURUSD","DXY")
    df = df[(df.index>="2019-01-01")&(df.index<="2024-12-31")]
    df = create_features(df)
    n = len(df); te=int(n*0.6); ve=int(n*0.8)
    fc_base = ["r1","r2","r3","r5","r10","r20","v5","v10","v20","mom5","mom10","mom20","rsi","hour"]
    fc_dxy = fc_base + ["dxy_ret1","dxy_ret5","dxy_mom10","dxy_mom20"]
    target = (df["close"].shift(-1)/df["close"]-1>0).astype(int)

    from sklearn.ensemble import RandomForestClassifier
    results = {}
    for name, fc in [("base_rf",fc_base), ("dxy_rf",fc_dxy)]:
        X_tr = df.iloc[:te][fc].dropna()
        y_tr = target.loc[X_tr.index]
        X_oo = df.iloc[ve:][fc].dropna()
        y_oo = target.loc[X_oo.index]
        m = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42, n_jobs=-1)
        m.fit(X_tr, y_tr)
        p = m.predict(X_oo)
        sig = p
        tr, eq = run_backtest(df.iloc[ve:], sig)
        r = metrics(tr, eq)
        results[name] = dict(r, features=name, n_trades=len(tr))
        print(f"\n{name}: ret={r['ret']:.4f} sharpe={r['sharpe']:.4f} wr={r['wr']:.4f} exp={r['exp']:.4f} trades={len(tr)}")

    comparison = results
    Path("models/exp039_dxy_results.json").write_text(pd.Series(comparison).to_json())

if __name__ == "__main__":
    main()
