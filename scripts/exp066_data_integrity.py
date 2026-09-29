#!/usr/bin/env python3
"""EXP-066: Phase 2 — Data Integrity and Economic Validity Analysis.

Determines what EXP-063 is actually measuring and whether the economic
mechanism is defensible.

Tests:
1. Data integrity (alignment, missing data, OHLC validity)
2. Spread stationarity (ADF test approximation)
3. Spread autocorrelation
4. Half-life of mean reversion
5. Correlation with EURGBP cross-rate
6. USD/EUR/GBP exposure decomposition
7. What the spread captures economically
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def load_fx_daily(symbol, start="2019-01-01", end="2024-12-31"):
    p = Path(f"data/FX_DATA/PARQUET/{symbol}.parquet")
    df = pd.read_parquet(p)
    df = df.resample("1D").agg({"open":"first","high":"max","low":"min","close":"last"})
    df = df[(df.index >= start) & (df.index <= end)].dropna()
    return df

def compute_spread(eurusd, gbpusd):
    common_idx = eurusd.index.intersection(gbpusd.index)
    e = eurusd.loc[common_idx]
    g = gbpusd.loc[common_idx]
    return np.log(e["close"] / g["close"]), e, g, common_idx

def adf_statistic(series):
    """Approximate ADF test statistic (simplified)."""
    y = series.values
    dy = np.diff(y)
    x = y[:-1]
    # Add intercept and lagged value
    X = np.column_stack([np.ones(len(x)), x])
    # OLS regression: dy = a + b*y_{t-1} + e
    beta = np.linalg.lstsq(X, dy, rcond=None)[0]
    residuals = dy - X @ beta
    sigma2 = np.sum(residuals**2) / (len(residuals) - 2)
    se_b = np.sqrt(sigma2 * np.linalg.inv(X.T @ X)[1, 1])
    adf_stat = beta[1] / se_b
    return adf_stat

def half_life(series):
    """Estimate half-life of mean reversion using AR(1) model."""
    y = series.values
    dy = np.diff(y)
    x = y[:-1]
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, dy, rcond=None)[0]
    phi = beta[1]
    if phi >= 1 or phi <= 0:
        return np.inf
    return -np.log(2) / np.log(phi)

def autocorrelation(series, lag):
    """Compute autocorrelation at given lag."""
    n = len(series)
    if lag >= n:
        return 0
    y = series.values
    y_lagged = y[:-lag]
    y_current = y[lag:]
    return np.corrcoef(y_current, y_lagged)[0, 1]

def exposure_decomposition(eurusd, gbpusd, spread):
    """Decompose the spread's directional exposure."""
    # When spread is high: EURUSD strong relative to GBPUSD
    # Selling spread = short EURUSD + long GBPUSD
    # This is effectively short EUR/GBP (short EUR, long GBP)

    # USD exposure of each leg:
    # Long EURUSD = long EUR, short USD
    # Short GBPUSD = short GBP, long USD
    # Net USD exposure: -1 (short USD from long EURUSD) + 1 (long USD from short GBPUSD) = 0
    # BUT the sizing is equal notional, not equal USD value

    # For 1 lot each:
    # Long EURUSD = +100,000 EUR, -100,000 EUR/USD ≈ -100,000 USD
    # Short GBPUSD = -100,000 GBP, +100,000 GBP/USD ≈ +100,000 USD
    # Net USD exposure ≈ 0

    # EUR exposure: +100,000 (from long EURUSD)
    # GBP exposure: -100,000 (from short GBPUSD)
    # So the trade is long EUR, short GBP, with USD neutral

    return {
        "EUR_exposure": 100000,
        "GBP_exposure": -100000,
        "USD_exposure": "approximately zero",
        "trade": "Long EUR / Short GBP (effectively short EURGBP)",
    }

def main():
    print("=" * 70)
    print("EXP-066: Data Integrity and Economic Validity Analysis")
    print("=" * 70)

    eurusd = load_fx_daily("EURUSD")
    gbpusd = load_fx_daily("GBPUSD")

    print(f"\nEURUSD: {len(eurusd)} bars | {eurusd.index[0].date()} to {eurusd.index[-1].date()}")
    print(f"GBPUSD: {len(gbpusd)} bars | {gbpusd.index[0].date()} to {gbpusd.index[-1].date()}")

    spread, e, g, common_idx = compute_spread(eurusd, gbpusd)
    print(f"\nCommon bars: {len(spread)} | {common_idx[0].date()} to {common_idx[-1].date()}")

    # Check alignment
    print(f"\n1. DATA INTEGRITY")
    print(f"   Aligned index match: {(e.index == g.index).all()}")
    print(f"   EURUSD NaN count: {int(e.isna().sum().sum())}")
    print(f"   GBPUSD NaN count: {int(g.isna().sum().sum())}")
    invalid_eur = int(((e["high"] < e["low"]) | (e["close"] <= 0) | (e["open"] <= 0)).sum())
    invalid_gbp = int(((g["high"] < g["low"]) | (g["close"] <= 0) | (g["open"] <= 0)).sum())
    print(f"   EURUSD invalid OHLC: {invalid_eur}")
    print(f"   GBPUSD invalid OHLC: {invalid_gbp}")
    print(f"   EURUSD close within [low, high]: {bool(((e['close'] >= e['low']) & (e['close'] <= e['high'])).all())}")
    print(f"   GBPUSD close within [low, high]: {bool(((g['close'] >= g['low']) & (g['close'] <= g['high'])).all())}")

    # Spread statistics
    print(f"\n2. SPREAD STATISTICS")
    print(f"   Mean: {spread.mean():.6f}")
    print(f"   Std: {spread.std():.6f}")
    print(f"   Min: {spread.min():.6f} ({spread.idxmin().date()})")
    print(f"   Max: {spread.max():.6f} ({spread.idxmax().date()})")
    print(f"   Skew: {spread.skew():.4f}")
    print(f"   Kurtosis: {spread.kurtosis():.4f}")

    # Stationarity
    adf = adf_statistic(spread)
    print(f"\n3. STATIONARITY")
    print(f"   ADF statistic (approx): {adf:.4f}")
    print(f"   {'Stationary (likely)' if adf < -1.95 else 'NOT stationary (likely)'}")


    # Autocorrelation
    print(f"\n4. AUTOCORRELATION")
    for lag in [1, 5, 10, 20, 60]:
        ac = autocorrelation(spread, lag)
        print(f"   Lag {lag:2d} days: {ac:.4f}")

    # Half-life
    hl = half_life(spread)
    print(f"\n5. MEAN REVERSION")
    if np.isfinite(hl):
        print(f"   Half-life: {hl:.2f} days")
    else:
        print(f"   Half-life: non-stationary or non-reverting")

    # Exposure decomposition
    print(f"\n6. EXPOSURE DECOMPOSITION")
    exposure = exposure_decomposition(eurusd, gbpusd, spread)
    print(f"   EUR exposure: {exposure['EUR_exposure']:,}")
    print(f"   GBP exposure: {exposure['GBP_exposure']:,}")
    print(f"   USD exposure: {exposure['USD_exposure']}")
    print(f"   Effectively: {exposure['trade']}")

    # EURGBP correlation (computed directly from ALIGNED data)
    eurgbp = e["close"] / g["close"]
    log_eurgbp = np.log(eurgbp)
    print(f"\n7. EURGBP CROSS-RATE")
    print(f"   log(EURUSD/GBPUSD) == log(EURGBP): {np.allclose(spread, log_eurgbp)}")
    print(f"   EURGBP mean: {eurgbp.mean():.6f}")
    print(f"   EURGBP std: {eurgbp.std():.6f}")
    print(f"   EURGBP min: {eurgbp.min():.6f}")
    print(f"   EURGBP max: {eurgbp.max():.6f}")

    # Economic interpretation
    print(f"\n8. ECONOMIC INTERPRETATION")
    print(f"   The spread IS the EURGBP cross-rate (log scale).")
    print(f"   EXP-063 trades EURGBP mean reversion.")
    print(f"   Signal: EURGBP deviates >2 std from 60-day mean")
    print(f"   Trade: Long EUR + Short GBP (or reverse)")
    print(f"   This is NOT a directional USD trade.")
    print(f"   This is NOT a carry or interest-rate trade.")
    print(f"   This IS a relative-value trade on EUR vs GBP.")

    # Volatility regime check
    print(f"\n9. VOLATILITY REGIME")
    eurusd_ret = e["close"].pct_change().dropna()
    gbpusd_ret = g["close"].pct_change().dropna()
    eurusd_vol = eurusd_ret.rolling(60).std() * np.sqrt(252)
    gbpusd_vol = gbpusd_ret.rolling(60).std() * np.sqrt(252)
    print(f"   EURUSD ann. vol (avg): {eurusd_vol.mean():.4f}")
    print(f"   GBPUSD ann. vol (avg): {gbpusd_vol.mean():.4f}")
    print(f"   Spread vol (daily): {spread.diff().std():.6f}")
    print(f"   Spread vol (annualized): {spread.diff().std() * np.sqrt(252):.4f}")

    # Check if spread is more volatile than individual instruments
    print(f"   EURUSD daily vol: {eurusd_ret.std():.6f}")
    print(f"   GBPUSD daily vol: {gbpusd_ret.std():.6f}")
    print(f"   Ratio (spread vol / avg individual vol): {spread.diff().std() / ((eurusd_ret.std() + gbpusd_ret.std()) / 2):.4f}")

    # Period analysis
    print(f"\n10. PERIOD ANALYSIS")
    periods = [
        ("2019", "2019-01-01", "2019-12-31"),
        ("2020", "2020-01-01", "2020-12-31"),
        ("2021", "2021-01-01", "2021-12-31"),
        ("2022", "2022-01-01", "2022-12-31"),
        ("2023", "2023-01-01", "2023-12-31"),
        ("2024", "2024-01-01", "2024-12-31"),
    ]
    for name, start, finish in periods:
        mask = (spread.index >= start) & (spread.index <= finish)
        period_spread = spread[mask]
        if len(period_spread) > 20:
            period_adf = adf_statistic(period_spread)
            period_hl = half_life(period_spread)
            hl_str = f"{period_hl:.1f}" if np.isfinite(period_hl) else "inf"
            print(f"   {name}: n={len(period_spread)} "
                  f"mean={period_spread.mean():.4f} "
                  f"std={period_spread.std():.4f} "
                  f"ADF={period_adf:+.3f} "
                  f"half-life={hl_str}d")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)

if __name__ == "__main__":
    main()
