# Flux Production Model Identity — Truth Record
Generated: 2026-09-24
Project Root: /data/data/com.termux/files/home/NekoAITarderV1

## Actual Production Model

### Path
`models/production/fx_regime_models.joblib` (1,470,939 bytes)

### Type
Regime-specific XGBoost bundle. The bundle contains:
- `models`: dict keyed by regime (0, 1, 2) → XGBoost model
- `features`: list of feature names used by all regime models

### Feature Schema
The features used by the production bundle are loaded from bundle metadata (`bundle["features"]`).
The trading loop in `app/trading.py` validates that all required bundle features exist in the DataFrame
before calling `model.predict()` (P4 fix). Missing required features cause trade rejection.

### Model Identity
- NOT "FLUX-RF-BARRIER-v1.0" (this name appears in tests and documentation but the repository does not contain a verified model by that name)
- The actual production model is a regime XGBoost bundle
- The "RF Barrier" models in `models/flux_rf_barrier_v1.0.joblib` and the registry are separate artifacts (RandomForestClassifier) — they are NOT loaded by `trading.py`

## Model Registry

Two records in `app/model_registry.json`:

1. **RF Barrier Outcome +0.5R/-1R_v1_1789839701** (challenger)
   - Type: RandomForestClassifier
   - Features: `["atr_disp", "vol_pct", "trend", "ret1", "ret5", "cross_disp"]`
   - Symbols: EURUSD only
   - Training: 2026-09-17
   - Status: challenger

2. **RF Barrier +0.5R/-1R_v1_1789916370** (candidate)
   - Type: RandomForestClassifier
   - Features: `["ret1", "ret5"]`
   - Symbols: EURUSD, GBPUSD, AUDUSD, USDCHF, XAUUSD
   - Training: 2026-09-20
   - Status: candidate

## Loopback Warning

The `trading.py` module loads `fx_regime_models.joblib` and uses regime-specific XGBoost models.
The `trading.py` `detect_regime()` function uses the same logic as `production_backtest.py` build_features vol_regime.
The production model uses its own feature list from the bundle (`bundle["features"]`).

**Fix applied (P4)**: The trading loop now validates that all required bundle features exist in the DataFrame before calling `model.predict()`. Missing required features cause trade rejection.

## TimesFM Status

No TimesFM implementation found in the repository. TimesFM is additive-only per the audit requirements. Do not replace the existing regime XGBoost bundle with TimesFM.

## Recommendation

1. The production model identity should be truthfully documented as "regime XGBoost bundle (fx_regime_models.joblib)"
2. The "FLUX-RF-BARRIER-v1.0" name should NOT be used in production code unless a verified model by that name is created
3. Feature schema validation is now implemented in the trading loop (P4 fix)
