# FLUX V2.1 — Final Targeted Enforcement Remediation Report

**Authoritative Specification:** `data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` (`FLUX_V2.1_ELIGIBILITY_SPEC_1.1`, SHA256 `9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863`, **`training_gate_status: LOCKED`**)  
**Test Suite:** **`72 / 72` V2 unit tests passing (`0` failures, `0` errors, `0` skipped)**  
**Calendar Checks:** **`23 / 23` matched (`0` mismatches)**  
**Date:** `2026-11-26`

---

## 1. Defects Remediated & Exact Source Locations

| # | Post-Remediation Finding Fixed | Exact Modified Files & Symbols | Unit & Regression Tests |
| :-: | :--- | :--- | :--- |
| 1 | **Holiday-adjacent intraday `H1` outage over-masking** (`2024-07-05 00:00..07:00Z` `XAUUSD`, `2024-12-26 00:00..07:00Z` `EURUSD`, `2024-11-28 00:00..16:00Z` `XAUUSD`) | `scripts/v2/eligibility_enforcer.py` (`_global_scheduled_holidays`, `_us_metals_holidays`, `_scheduled_holidays`, `_is_expected_scheduled_closure`, `_in_closed_session`) | `test_13_holiday_and_session_calendar_continuity`, `test_17_holiday_adjacent_intraday_outages_and_closures` |
| 2a | **Direct ATR unmasked calls & `strict_eligibility=False` opt-out bypasses** | `scripts/v2/label_engine.py` (`CausalLabelEngine.calculate_atr`, `_calculate_atr_impl`, `calculate_atr_from_bundle`, `calculate_atr_unvalidated_math_only`, `generate_labels`, `_generate_labels_impl`); `scripts/v2/feature_pipeline.py` (`CausalFeaturePipeline.compute_features`, `_compute_features_impl`, `compute_features_unvalidated_math_only`); `tests/v2/test_label_engine.py` (`test_05`) | `test_14_fail_closed_direct_callers_provenance_and_manifests`, `test_18_atr_fail_closed_and_gap_invalidation`, `test_label_engine::test_05` |
| 2b | **`eval_dt >= bucket_end` alone accepting truncated daily snapshots** (`00:00..00:09Z` stub & `AUDUSD` Nov 23 `935`-bar snapshot after midnight) | `scripts/v2/multi_timeframe_engine.py` (`MultiTimeframeEngine.__init__`, `_is_holiday_early_close_day`, `_evaluate_bucket_completion`, `aggregate_m1_to_timeframe` + `self.last_aggregation_decisions`) | `test_15_daily_session_aggregation_and_734_bar_eurusd`, `test_19_daily_session_completion_and_truncated_snapshots` |
| 3 | **Caller/notebook `spec_path` & `repo_root` overrides bypassing disk training gate** | `scripts/v2/eligibility_enforcer.py` (`CANONICAL_REPO_ROOT`, `CANONICAL_GATE_SPEC_PATH`, `PINNED_SPEC_VERSION`, `PINNED_CANONICAL_SPEC_SHA256`, `ALLOWED_GATE_STATES`, `_verify_canonical_gate_spec`, `check_spec_gate_status`, `assert_training_authorized`); `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb` (Cells `5`, `11`: `_fit_model_authorized`, `run_walk_forward_benchmark`; Cell `15`: `_export_artifact_authorized`, `export_v2_champion`) | `test_16_hardened_colab_gate_and_diagnostic_separation`, `test_20_hardened_canonical_training_gate_and_execution_boundaries` |

---

## 2. Expected vs. Actual Outcomes Summary

1. **Instrument-Specific Session Calendar (`23 / 23` matched — see `FINAL_ENFORCEMENT_TEST_EVIDENCE.json`):**
   - `XAUUSD H1` `2024-07-04T23:00Z -> 2024-07-05T07:00Z`: Expected `is_discontinuity=True` (`expected_scheduled=False`) -> **Actual `False` (`is_discontinuity=True`)**. (`Jul 4` is US-only early close, never delayed `Jul 5` morning reopen.)
   - `EURUSD H1` `2024-12-26T00:00Z -> 2024-12-26T07:00Z`: Expected `is_discontinuity=True` (`expected_scheduled=False`) -> **Actual `False` (`is_discontinuity=True`)**. (Delayed `<08:00Z` Dec 26 reopen applies only if `prev_dt.date() < d`, not after live trading already opened at `Dec 26 00:00Z`.)
   - `XAUUSD H1` `2024-11-28T00:00Z -> 2024-11-28T16:00Z`: Expected `is_discontinuity=True` (`expected_scheduled=False`) -> **Actual `False` (`is_discontinuity=True`)**. (US Federal/COMEX metals holidays trade Asian/London sessions and close early only `hr >= 16Z`.)
   - Nearby valid closures preserved: `XAUUSD H1` Thanksgiving `18:00->23:00Z` (`True`), `XAUUSD H1` Jul 4 `17:00->22:00Z` (`True`), `XAUUSD/EURUSD H1` delayed `2018-12-24 18:00 -> 2018-12-26 04:00Z` (`True`), all `20` prior holiday/weekend/pre-2000 `Sun–Thu` cases (`True`). Feature continuity counts remain preserved (`XAUUSD D1`: `4,084`, `XAUUSD H4`: `23,647`, `EURUSD D1`: `9,118`, `EURUSD H4`: `41,241`, `GBPUSD H4`: `41,035`, `AUDUSD H1`: `147,050`, `USDCHF H1`: `159,125`, `USDJPY H4`: `40,840`; real `2017-07-05` morning `XAUUSD H4` gap now also cleanly caught so `XAUUSD H4 disc: 24 -> 25` with `valid_features` unchanged at `23,647`).

2. **ATR Fail-Closed Enforcement:**
   - Calling `CausalLabelEngine.calculate_atr` with omitted `eligibility_mask`, omitted `discontinuity_mask`, omitted both, `strict_eligibility=False`, missing required `SourceProvenance`, or `calculate_atr_from_bundle(None)` raises **`EligibilityViolationError`**.
   - Direct `strict_eligibility=False` calls on `compute_features` and `generate_labels` also raise **`EligibilityViolationError`**.
   - `ATR` resets across `discontinuity_mask=True` gaps (`14`-bar post-gap segment invalidation), bridges isolated holiday exclusions (`disc=False`), validates uninterrupted real `XAUUSD H4` (`calculate_atr_from_bundle`), and retains isolated `calculate_atr_unvalidated_math_only` purely for arithmetic unit utilities.

3. **Daily-Session Completion Without Fabrication (`last_aggregation_decisions`):**
   - `00:00–00:09 UTC` stub (`10` M1 bars) with `eval_dt = next 12:00Z` (or continued stream): **`0` D1 candles**, logged `REJECTED_TRUNCATED_DAILY_SNAPSHOT`.
   - `AUDUSD 2026-11-23` (`935` M1 bars `00:00..15:35Z`) with `eval_dt = 2026-11-24T00:05Z`: **`0` D1 candles**, logged `REJECTED_TRUNCATED_DAILY_SNAPSHOT`.
   - `EURUSD 1999-01-04` (`734` M1 bars `08:22..23:59Z`) with `eval_dt = 1999-01-05T00:00Z` or continued stream: **`1` D1 candle**, logged `ACCEPTED_UNDER_QUOTA_FULL_SESSION_CLOSE` (zero fabricated minutes).
   - Completed shortened holiday eve (`2024-12-24 00:00..17:00Z`) & `XAUUSD` Thanksgiving early close (`2024-11-28 00:00..18:00Z`): **`1` D1 candle**, logged `ACCEPTED_SHORTENED_HOLIDAY_CLOSE`.
   - Genuine internal `4h` outage: **`0` D1 candles**, logged `REJECTED_INTERNAL_INTERRUPTION`.

4. **Canonical Pinned Training-Gate Trust Boundary (see `FINAL_TRAINING_GATE_SECURITY_ASSESSMENT.md`):**
   - Temporary `"UNLOCKED"` `spec_path`, temp `repo_root`, mutable `TRAINING_AUTHORIZED = True`, mutated `enforcer.spec_path`, missing canonical spec, altered canonical spec (SHA256 mismatch), and locked direct calls to `run_walk_forward_benchmark`, `_fit_model_authorized`, `export_v2_champion`, `_export_artifact_authorized`, `assert_training_authorized`, and `check_spec_gate_status` all fail closed with **`EligibilityViolationError`**.
   - Read-only diagnostics (`build_research_dataset`, `purged_walk_forward_splits`, `evaluate_predictions`, `compute_annualized_sharpe`, inference-only `evaluate_cost_sensitivity`, and `check_spec_gate_status()`) remain operational while `LOCKED`.

---

## 3. Remaining Limitations

1. **Local Filesystem / Source-Code Threat Model:** See explicit security boundary in `FINAL_TRAINING_GATE_SECURITY_ASSESSMENT.md` — a local Python & filesystem check prevents accidental and parameter-based bypasses, not an operator with unrestricted control of the machine who can modify local files/code.
2. **Untouched Historical Source Seams:** On-disk Parquet source seams (`USDCHF M1` `2002-07`, `EURUSD` native HTF `2009-04-01`) remain unmodified by design.
3. **Colab Runtime Libraries & Git State:** `lightgbm`, `xgboost`, `catboost`, and `joblib` remain lazy-imported post-gate verification (`training_gate_status: LOCKED`), and V2.1 directories remain uncommitted (`??`) in Git pending user review.
