# Flux Production Model Identity — Truth Record
Generated: 2026-09-27
Project Root: /data/data/com.termux/files/home/NekoAITarderV1

## Active Champion Model

### Path
`models/flux_rf_barrier_v1.0.joblib` (2,595,581 bytes)

### Type
RandomForestClassifier — FLUX-RF-BARRIER-v1.0

### Feature Schema
- Features: `["ret1", "ret5"]` (price-only, 2 columns)
  - ret1 = close.pct_change(1) — 1-day return
  - ret5 = close.pct_change(5) — 5-day return
- NO pipeline, NO scaler — bare RandomForestClassifier per symbol
- Input: raw numpy array of shape (1, 2) with [ret1, ret5]

### Model Identity
- model_id: "FLUX-RF-BARRIER-v1.0"
- model_version: "v1.0"
- model_type: RandomForestClassifier
- frozen_at: 2026-09-20
- Status: ACTIVE CHAMPION (recovered)

### Training
- Symbols: EURUSD, GBPUSD, AUDUSD, USDCHF, XAUUSD (one model per symbol in artifact)
- Timeframe: 1D (daily OHLC)
- Data: 2019-01-01 to 2024-12-31
- Target: barrier_outcome — 1 if +0.5R hit before -1.0R within 3 bars, 0 otherwise
- R definition: ATR(14).shift(1)
- Probability threshold: P(class=1) > 0.55
- Trend filter: close > SMA50

### Inference
- Load artifact → extract per-symbol RandomForestClassifier
- Build ret1, ret5 from daily OHLC (last 2 and 6 bars)
- Compute SMA50, ATR(14).shift(1) for context
- model.predict_proba(X)[0][1] → P(+0.5R barrier)
- Eligible if: trend_pass AND probability > 0.55

### Trade Levels (PAPER/MANUAL)
- Entry: current reference price
- TP = Entry + 0.5 × ATR(14).shift(1)
- SL = Entry - 1.0 × ATR(14).shift(1)

## Preserved Historical Model

### Path
`models/production/fx_regime_models.joblib` (1,470,939 bytes)

### Type
Regime-specific XGBoost bundle. The bundle contains:
- `models`: dict keyed by regime (0, 1, 2) → Pipeline(SimpleImputer → StandardScaler → XGBRegressor)
- `features`: list of 19 feature names

### Status
PRESERVED — historical/research artifact. NOT the active champion.

The XGB regime model is preserved for research comparison. It is NOT loaded by the RF champion runtime.

## Model Adapter

### File
`app/models/rf_barrier.py` — RF Barrier Champion Adapter

### Exposed API
- `predict_symbol(symbol, df)` → RFBarrierPrediction
- `predict_all(df_by_symbol)` → Dict[str, RFBarrierPrediction]
- `compute_trade_levels(current_price, atr)` → RBasedTradeLevels
- `build_features_and_context(df)` → Dict (features + context)
- `get_model_id()`, `get_model_version()`, `get_artifact_path()`
- `get_supported_symbols()`, `is_champion()`

## Loopback Warning

The `trading.py` module still loads `fx_regime_models.joblib` (XGB regime model) for its own feature pipeline.
The RF champion runtime (`app/models/rf_barrier.py`) is a SEPARATE inference path using the frozen RF artifact.
The two model paths are independent — RF champion does NOT use the 19-feature XGB pipeline.

**Fix applied**: The RF champion adapter uses only ret1+ret5 features, matching the frozen model contract exactly.

## TimesFM Status

No TimesFM implementation found in the repository. TimesFM is additive-only per the audit requirements. Do not replace the existing regime XGBoost bundle with TimesFM.

## Recommendation

1. The production model identity should be truthfully documented as "regime XGBoost bundle (fx_regime_models.joblib)"
2. The "FLUX-RF-BARRIER-v1.0" name should NOT be used in production code unless a verified model by that name is created
3. Feature schema validation is now implemented in the trading loop (P4 fix)
