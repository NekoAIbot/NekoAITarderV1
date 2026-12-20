# FLUX V2.1 — Targeted Enforcement Remediation Report

**Remediation Scope:** Defects 1–3 identified by Independent Adversarial Audit  
**Specification:** `data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` (`FLUX_V2.1_ELIGIBILITY_SPEC_1.1`, **`training_gate_status: LOCKED`**)  
**Test Suite:** **`68 / 68` passing (`0` failures, `0` errors, `0` skipped)**  
**Date:** `2026-11-26`

---

## 1. Exact Changed Files and Functions

| File | Changed / Added Functions & Methods | Remediation Purpose |
| :--- | :--- | :--- |
| `scripts/v2/eligibility_enforcer.py` | `_easter_sunday`, `_nth_weekday`, `_last_weekday`, `_observed_fixed`, `_scheduled_holidays`, `_is_expected_scheduled_closure`, `EligibilityEnforcer.check_spec_gate_status`, `EligibilityEnforcer.assert_training_authorized`, `EligibilityEnforcer.validate_provenance`, `_load_and_cross_check_manifests`, `load_eligible_series` | Session-aware holiday/weekend/pre-2000-D1 discontinuity classifier; dynamic D1 zero-range flat check (`DYNAMIC_FLAT_D1_EXCLUDED`); fail-closed missing manifest check; authoritative disk-backed training-gate & provenance verification. |
| `scripts/v2/feature_pipeline.py` | `CausalFeaturePipeline.compute_features`, `compute_features_from_bundle`, `compute_features_unvalidated_math_only` | `strict_eligibility=True` default requiring UTC timestamps + `eligibility_mask` + `discontinuity_mask`; provenance validation; bridging isolated non-trading holiday exclusions without resetting `SMA200`/`ATR28`; separated low-level math utility. |
| `scripts/v2/label_engine.py` | `CausalLabelEngine.calculate_atr`, `generate_labels`, `generate_labels_from_bundle`, `generate_labels_unvalidated_math_only` | `strict_eligibility=True` default failing closed without masks; O(1) segment-aware `calculate_atr` across isolated holiday exclusions while resetting across genuine discontinuities; complete `SourceProvenance` + `strict_pip_size` validation; separated math utility. |
| `scripts/v2/data_pipeline.py` | `DataQualityEngine.validate_series` | Explicit instrument/timeframe-aware flat-bar handling (`fail_on_flat_bars=None` rejects flat bars on `D1`/unspecified and `vol<=1` on intraday feeds unless explicitly overridden). |
| `scripts/v2/multi_timeframe_engine.py` | `MultiTimeframeEngine.aggregate_m1_to_timeframe` | `completed_only=True` default; replaces rigid `>=1440` M1 quota with session-boundary completion + internal continuity gap limits (`EURUSD 1999-01-04` 734 M1 bars & shortened completed sessions succeed without fabricating minutes; trailing/interrupted sessions rejected). |
| `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb` | Cells `5`, `7`, `11` (`run_walk_forward_benchmark`), `15` (`export_v2_champion`) | Authoritative disk gate check via `EligibilityEnforcer.assert_training_authorized(...)` executed unconditionally at invocation time regardless of `TRAINING_AUTHORIZED`; lazy `joblib` import post-gate check; provenance validation in Cell 7/11/15. |
| `tests/v2/test_eligibility_enforcement.py` | Updated `test_06`; added `test_13`–`test_16` | Regression tests covering Section 4A (holidays/outages/SMA200/ATR), 4B (fail-closed direct callers/provenance/manifests), 4C (`EURUSD` 734-bar D1 & session checks), and 4D (Colab gate bypass proof). |
| `tests/v2/test_feature_pipeline.py`, `test_label_engine.py`, `test_integration_and_stress.py` | Existing fixtures supplied explicit UTC `timestamps` & masks | Satisfies stricter `strict_eligibility=True` default cleanly with zero weakened assertions. |
| `data/v2/v2.1_expanded/forensic_audit/` | Updated `enforcement_coverage_matrix.json`, `IMPLEMENTATION_REPORT.md`; added `TARGETED_REMEDIATION_REPORT.md`, `TARGETED_REMEDIATION_TEST_EVIDENCE.json` | Post-remediation behavioral evidence (`12/12` `ENFORCED`). |

---

## 2. Session-Calendar Assumptions & Sources

Implemented in `_scheduled_holidays` and `_is_expected_scheduled_closure` (`scripts/v2/eligibility_enforcer.py`):
1. **Standard OTC FX & Spot Gold Weekend Rollover (UTC):** Markets trade continuously Sunday evening (`~22:00Z`–`23:00Z`) through Friday evening (`~21:00Z`–`22:00Z`). Saturday (`weekday==5`), Friday `>=20:00Z`, and Sunday before Monday `00:00Z` reopen represent scheduled weekend closures.
2. **Pre-2000 Historical D1 5-Day Convention (`year < 2000`):** Verified directly in `EURUSD D1`, `USDCHF D1`, and `USDJPY D1`: Dukascopy/MT5 pre-2000 daily history stamps the 5 weekly bars as `Sun, Mon, Tue, Wed, Thu` (`Thu 00:00Z -> Sun 00:00Z` = `72h` normal Fri/Sat weekend wrap). Preserved strictly for `prev_dt.year < 2000` and exact `3`-day `Thu -> Sun` wrap.
3. **Global OTC Market Holidays (All 6 Instruments):**
   - **New Year's Day:** `Jan 1` (observed `Dec 31` if Sat, `Jan 2` if Sun) + Dec 31 early close `>=16:00Z` / Jan 2 reopen `<08:00Z`.
   - **Christmas Day:** `Dec 25` (observed `Dec 24` if Sat, `Dec 26` if Sun) + Dec 24 early close `>=16:00Z` / Dec 26 reopen `<08:00Z`.
   - **Good Friday & Easter Sunday:** Computed cleanly via Anonymous Gregorian `_easter_sunday(year)` (`Good Friday = Easter - 2 days`, plus Thu `>=20:00Z` into Good Friday).
4. **Instrument-Specific Precious-Metals Schedule (`XAUUSD` Only):**
   - US Federal / COMEX Spot Metals holidays: MLK Day (3rd Mon Jan, `>=1986`), Presidents' Day (3rd Mon Feb), Memorial Day (last Mon May), Juneteenth (`Jun 19` actual/observed, `>=2021`), US Independence Day (`Jul 4` actual/observed + `Jul 5 <08:00Z` reopen), Labor Day (1st Mon Sep), Thanksgiving (4th Thu Nov), and daily Spot Gold `21:00Z`–`23:00Z` rollover maintenance.
   - Kept scoped strictly to `XAUUSD` (not applied to FX pairs).

---

## 3. Before / After Dataset Diagnostics (`run_causal_replay_and_parity.py`)

| Dataset | Raw / Elig | Before Disc | After Disc | Before `valid_feat` | After `valid_feat` | Before `paired_labels` | After `paired_labels` | Delta `valid_feat` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XAUUSD D1` (`daily`)** | `4,904` / `4,899` | `29` | **`15`** | `2,672` | **`4,084`** | `2,648` | **`4,032`** | **`+1,412` (+52.8%)** |
| **`XAUUSD H4` (`dense_intraday`)** | `25,167` / `25,162` | `62` | **`24`** | `18,064` | **`23,647`** | `17,968` | **`23,626`** | **`+5,583` (+30.9%)** |
| **`EURUSD D1` (`daily`)** | `15,858` / `11,280` | `161` | **`149`** | `7,498` | **`9,118`** | `7,453` | **`9,058`** | **`+1,620` (+21.6%)** |
| **`EURUSD H4` (`dense_intraday`)** | `52,018` / `41,641` | `7,190` | **`7,122`** | `37,951` | **`41,241`** | `37,900` | **`41,235`** | **`+3,290` (+8.7%)** |
| **`GBPUSD H4` (`dense_intraday`)** | `46,319` / `41,635` | `1,497` | **`1,459`** | `38,145` | **`41,035`** | `38,097` | **`41,026`** | **`+2,890`** |
| **`AUDUSD H1` (`dense_intraday`)** | `174,555` / `148,250` | `1,520` | **`1,477`** | `143,377` | **`147,050`** | `143,290` | **`146,997`** | **`+3,673`** |
| **`USDCHF H1` (`dense_intraday`)** | `180,191` / `160,725` | `7,161` | **`7,087`** | `155,346` | **`159,125`** | `155,080` | **`158,898`** | **`+3,779`** |
| **`USDJPY H4` (`dense_intraday`)** | `52,023` / `41,640` | `7,193` | **`7,107`** | `37,950` | **`40,840`** | `37,899` | **`40,828`** | **`+2,890`** |

- **Holiday Continuity Proven (`test_13`, `inspect_holidays.py`):** Every Christmas, New Year, Good Friday, Easter, US July 4th (`XAUUSD`), and weekend closure across `2012–2026` preserves continuous `SMA200` and `ATR` without resets (`EURUSD D1 2020–2023`: `0` breaks, `len(features) == len(bars) - 200`; `XAUUSD H4 2018–2026`: `0` breaks, finite ATR across all eligible bars `>=15`).
- **Real Outages Preserved (`test_06`, `test_13`):** `XAUUSD` `2011-07-01..14`, `2013-06-26..30`, `2017-06..10` outages and `EURUSD` missing Friday `2013-03-01` continue to raise `is_discontinuity=True` and invalidate `200`-bar post-gap feature warmups and crossing forward barrier labels (`FUTURE_LEAK=0`, `zero_leak_check=True` across all 5 walk-forward folds).

---

## 4. Direct-Caller Fail-Closed, 734-Bar D1, & Colab Gate Proofs

1. **Direct-Caller Fail-Closed Verification (`test_14`):**
   - Calling `CausalFeaturePipeline().compute_features(...)` or `CausalLabelEngine(cfg).generate_labels(...)` without masks raises `EligibilityViolationError`.
   - Passing real `XAUUSD July 2011` `timestamps` while omitting `eligibility_mask`/`discontinuity_mask` raises `EligibilityViolationError` on both features and labels (omitted masks cannot leak across outages).
   - Missing or incomplete `SourceProvenance` (`compute_features_from_bundle`, `generate_labels_from_bundle`, malformed SHA256), missing manifest in `spec.manifest_references`, altered Parquet checksums, and uncatalogued flat `D1` bars all raise `EligibilityViolationError` / `status="FAILED"`.
   - Separated low-level pure-math utilities (`compute_features_unvalidated_math_only`, `generate_labels_unvalidated_math_only`) stay isolated from research/training APIs.
2. **EURUSD 734-Bar Daily Session Verification (`test_15`):**
   - Reproducing `EURUSD 1999-01-04` (`734` valid M1 bars, `max_dt_min = 11`, zero fabricated minutes): `MultiTimeframeEngine.aggregate_m1_to_timeframe` yields **`1` completed `D1` candle** (`eval_dt=1999-01-05T00:00Z` or continued stream into `1999-01-05`), as do full `1,440`-bar and holiday-shortened `1,020`-bar closed sessions.
   - Partial right-edge (`AUDUSD` Nov 23 `935` M1 bars) and internally interrupted (`4`-hour mid-day outage) sessions return **`0` completed `D1` candles**.
3. **Colab Gate Hardening Verification (`test_16` & `run_causal_replay_and_parity.py`):**
   - Exact post-Cell-5 bypass attempt (`ns["TRAINING_AUTHORIZED"] = True` before invoking `run_walk_forward_benchmark` or `export_v2_champion`), `TRAINING_AUTHORIZED = False`, missing spec path, and invalid spec JSON all raise `EligibilityViolationError: Training gate is 'LOCKED'`.
   - Gate-locked read-only diagnostics (`build_research_dataset`, `compute_annualized_sharpe`, `evaluate_predictions`, `purged_walk_forward_splits`) continue operating normally while `training_gate_status == "LOCKED"`.

---

## 5. Remaining Limitations

1. **Historical source seams on disk remain untouched (as required):** `USDCHF M1` (`2002-07-01..07`) and `EURUSD` native HTF (`2009-04-01`, currently mitigated via `complete_derived_from_M1`) await explicit seam recovery authorization if pure native completeness is desired.
2. **`MultiTimeframeEngine.generate_causal_multi_timeframe_features` default `strict_missing=False`:** Preserved for backward compatibility with synthetic intraday partial-day tests (`test_multi_timeframe_engine::test_05` at 10:00 UTC before first D1 close); sets `{tf}_has_completed_candle = 0.0` explicitly when a higher TF lacks a completed candle (`strict_missing=True` fails closed on missing completed TFs).
3. **Pre-1999 & Early-1990s D1 Historical Backfill Irregularities:** `EURUSD D1` (`1989–1998`) contains isolated non-holiday weekday skips from historical backfill sources (`disc=149`, down from `161`, with modern `1999–2026` clean except real missing Friday `2013-03-01`).
4. **Local `.venv` Runtime Dependencies & Disk Space:** `lightgbm`, `xgboost`, `catboost`, `scikit-learn`, and `joblib` are Colab runtime dependencies (lazy-imported only after `assert_training_authorized`); training gate remains `LOCKED`.
