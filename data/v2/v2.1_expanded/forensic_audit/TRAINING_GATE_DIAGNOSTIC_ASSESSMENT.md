# FLUX V2.1 — Locked Training Gate & Diagnostic Separation Assessment

**Specification:** `data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` (`FLUX_V2.1_ELIGIBILITY_SPEC_1.1`, `training_gate_status="LOCKED"`)  
**Colab Gate Variable:** `TRAINING_AUTHORIZED = False` (`research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb` Cell 5)  
**Assessment Date:** `2026-11-26`

---

## 1. Clear Operational Boundary While Gate Is `LOCKED`

### A. Permitted Read-Only Diagnostics (No Gate Contradiction)

All read-only research-validation operations execute cleanly while `training_gate_status == "LOCKED"` and `TRAINING_AUTHORIZED = False`, because `EligibilityEnforcer.__init__` defaults to `require_unlocked_gate=False` (refusing only when a training-mode caller passes `require_unlocked_gate=True`):

1. **Dataset Integrity & Manifest Verification:** `EligibilityEnforcer(..., verify_manifests_on_init=True)` + `load_eligible_series(..., verify_checksum=True)` verifies 104 manifest hashes and full-file SHA256 digests (`78/78` spec artifacts validated, `0` mismatches) plus FX (`70/70`), Gold (`13/13`), Master (`105/105`), V2 Multi-Asset (`48/48`), and Dukascopy (`5/5`) manifests.
2. **Eligibility & Exclusion Statistics:** Observed full-depth diagnostics in `run_causal_replay_and_parity.py`:
   - `XAUUSD H4 dense_intraday`: `raw=25,167`, `elig=25,162`, `sparse=2`, `disc=62` (`valid_feat=18,064`, `valid_paired_labels=17,968`).
   - `XAUUSD D1 daily`: `raw=4,904`, `elig=4,899`, `sparse=3`, `disc=29` (`valid_feat=2,672`, `valid_paired_labels=2,648`).
   - `EURUSD H4 dense_intraday` (`complete_derived_from_M1`): `raw=52,018`, `elig=41,641`, `sparse=3,216`, `disc=7,190` (`valid_feat=37,951`, `valid_paired_labels=37,900`).
   - `EURUSD D1 daily` (`complete_derived_from_M1`): `raw=15,858`, `elig=11,280`, `disc=161` (`valid_feat=7,498`, `valid_paired_labels=7,453`).
   - `GBPUSD H4 dense_intraday`: `raw=46,319`, `elig=41,635`, `sparse=3,215`, `disc=1,497` (`valid_feat=38,145`, `valid_paired_labels=38,097`).
   - `AUDUSD H1 dense_intraday`: `raw=174,555`, `elig=148,250`, `sparse=24,826`, `disc=1,520` (`valid_feat=143,377`, `valid_paired_labels=143,290`).
   - `USDCHF H1 dense_intraday`: `raw=180,191`, `elig=160,725`, `sparse=12,346`, `disc=7,161` (`valid_feat=155,346`, `valid_paired_labels=155,080`).
   - `USDJPY H4 dense_intraday`: `raw=52,023`, `elig=41,640`, `sparse=3,219`, `disc=7,193` (`valid_feat=37,950`, `valid_paired_labels=37,899`).
3. **Feature & Label Validity Diagnostics:** `CausalFeaturePipeline.compute_features_from_bundle` and `CausalLabelEngine.generate_labels_from_bundle` (plus Colab Cell 7 `build_research_dataset`) execute cleanly with zero model fitting.
4. **Multi-Timeframe Alignment Inspection:** `EligibilityEnforcer.load_multi_timeframe_aligned` and `MultiTimeframeEngine.extract_from_aligned_bundles` / `generate_causal_multi_timeframe_features` execute read-only.
5. **Purged Walk-Forward Split-Boundary Inspection:** `purged_walk_forward_splits` executes directly on `signal_timestamps_utc` / `exit_timestamps_utc` without invoking model training (`5` folds verified with `max(ext_ts[train]) < min(sig_ts[test])` across all 8 core pairs above).
6. **Deterministic Causal Replay:** Verified bit-identical across all 5 representative historical periods (`FUTURE_LEAK = 0`).

### B. Prohibited Operations (Correctly Blocked While `LOCKED`)

- Model fitting (`LGBMClassifier.fit`, `XGBClassifier.fit`, `CatBoostClassifier.fit`, TCN training).
- Hyperparameter optimization.
- GPU training & Colab uploads.
- Training-dependent model benchmarking (`run_walk_forward_benchmark`).
- Model weight artifact export (`export_v2_champion` operating on fitted models).

---

## 2. Assessment of `run_walk_forward_benchmark` & Gate Hardening Finding

### Does `run_walk_forward_benchmark` block diagnostics unnecessarily, or correctly block training?

- **Clean Separation Confirmed:** `run_walk_forward_benchmark` (Notebook Cell 11) **exclusively wraps training-dependent operations** (looping over `folds`, instantiating and `.fit()`-ing `LGBMClassifier`, `XGBClassifier`, and `CatBoostClassifier`, and computing OOS predictions). It does **NOT** block any permitted diagnostic: `build_research_dataset` (Cell 7), `evaluate_predictions` / `compute_annualized_sharpe` (Cell 9), `EligibilityEnforcer` checks, and `purged_walk_forward_splits` all run freely outside Cell 11 with `TRAINING_AUTHORIZED = False`. Therefore, **blocking `run_walk_forward_benchmark` while locked is correct and does not impede non-training diagnostics.**

### Security/Gate Hardening Weakness Identified in Cell 11 & Cell 15

1. **Cell 11 Mutability Gap (Verified Empirically):**
   - Cell 5 creates `EligibilityEnforcer(..., require_unlocked_gate=TRAINING_AUTHORIZED)` — if `TRAINING_AUTHORIZED = True` at Cell 5, `EligibilityEnforcer` immediately raises `EligibilityViolationError: Training gate is 'LOCKED'; training execution refused.`
   - **HOWEVER**, Cell 11 `run_walk_forward_benchmark` only checks the mutable Python variable `if not TRAINING_AUTHORIZED:` (line 362) and does **not** re-check `enforcer.spec.get("training_gate_status") == "UNLOCKED"`. In `colab_section3_audit.py`, setting `ns["TRAINING_AUTHORIZED"] = True` *after* executing Cell 5 bypassed Cell 11's guard and reached `import lightgbm` (throwing `ModuleNotFoundError` in local `.venv` instead of `EligibilityViolationError`).
   - **Recommendation (deferred until source-edit authorization):** Have `run_walk_forward_benchmark` require *both* `TRAINING_AUTHORIZED` and `enforcer.spec.get("training_gate_status") == "UNLOCKED"` (and check `require_unlocked_gate` or spec gate inside `export_v2_champion` as well).
