# FLUX V2.1 — Independent Adversarial Research-Readiness Validation Report

**Validation Mode:** Read-Only Independent Adversarial Audit (Zero source, spec, dataset, manifest, or model edits)  
**Specification:** `data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` (`FLUX_V2.1_ELIGIBILITY_SPEC_1.1`, `training_gate_status="LOCKED"`)  
**Date:** `2026-11-26`  
**Explicit Verdict:** **`CONDITIONALLY READY — with exact remaining blockers`**

---

## 1. Executive Summary & Overall Verdict

The central FLUX V2.1 enforcement pipeline (`scripts/v2/eligibility_enforcer.py` -> `feature_pipeline.py` / `label_engine.py` / `multi_timeframe_engine.py` -> `FLUX_V2_COLAB_GPU_TRAINING.ipynb`) passes the `64/64` V2 unit suite, enforces full cryptographic SHA256 verification across all `78/78` spec dataset files (`42` symbol/timeframe combinations, `0` disk mismatches), executes deterministic bit-identical causal replay (`FUTURE_LEAK = 0` across all 5 representative historical regimes), and enforces Colab feature/label/split parity while keeping `training_gate_status = "LOCKED"`.

However, independent adversarial probing against runtime code paths, defaults, full-history series, and Colab mutability surfaced **three real engineering defects/bypass risks** that require `R10`, `R11`, and `R12` to be classified as **`PARTIALLY_ENFORCED`** (9 `ENFORCED`, 3 `PARTIALLY_ENFORCED`, 0 `NOT_IMPLEMENTED`, 0 `UNVERIFIED` — see [ADVERSARIAL_ENFORCEMENT_EVIDENCE.json](ADVERSARIAL_ENFORCEMENT_EVIDENCE.json)):

> **Verdict: `CONDITIONALLY READY — with exact remaining blockers`**
>
> **Permitted right now under `LOCKED` gate:** Dataset integrity audits, full-depth eligibility/exclusion statistics, MTF point-in-time inspection, purged walk-forward split verification, and bundle-backed causal replay diagnostics.  
> **Exact Remaining Blockers (must be resolved/decided before full research sign-off & before any gate unlock):**
> 1. **High D1/H4 Valid-Data Attrition via Over-Sensitive Holiday Gap Flagging (`R10` / `R05`):** Dynamic calendar gap logic (`eligibility_enforcer.py` L551-569) flags recurring weekday market holidays (`Dec 25`, `Jan 1`, `Good Friday`, `Thanksgiving`, rollover gaps `>16h` on Gold H4) as broken-data discontinuities (`is_discontinuity=True`). Because `CausalFeaturePipeline` resets `SMA200` across every discontinuity, **45.5%** of valid `XAUUSD D1` bars (`2,227 / 4,899`), **33.5%** of valid `EURUSD D1` bars (`3,782 / 11,280`), and **28.2%** of valid `XAUUSD H4` bars (`7,098 / 25,162`) are dropped as unusable features.
> 2. **Permissive Non-Bundle Function Defaults & Rigid `<1,440` M1 Quota (`R10`, `R11`, `R12`):** Direct array entrypoints (`CausalFeaturePipeline.compute_features` `strict_eligibility=False`, `CausalLabelEngine.generate_labels` `strict_eligibility=False`, `MultiTimeframeEngine.aggregate_m1_to_timeframe` `completed_only=False`, `generate_causal_multi_timeframe_features` `strict_missing=False`, `DataQualityEngine.validate_series` `fail_on_flat_bars=False`) bypass gap/completion/flat-bar enforcement when called outside bundle wrappers (empirically leaked `200` features and `[302..306]` labels across the `2011-07` outage in raw calls). In addition, `aggregate_m1_to_timeframe` requires `len(bars) >= 1440` for `D1`, silently dropping genuine closed early FX sessions with `<1,440` M1 bars (e.g., `EURUSD` `1999-01-04` has `734` M1 bars -> `0` D1 candles vs `1` completed D1 candle via Parquet `extract_from_aligned_bundles`).
> 3. **Colab Cell 11 Mutable Gate Guard & Silent Manifest-Missing Skip:** `run_walk_forward_benchmark` (Cell 11) checks only the mutable Python variable `TRAINING_AUTHORIZED` without re-checking `enforcer.spec["training_gate_status"] == "UNLOCKED"` (verified: flipping `TRAINING_AUTHORIZED = True` after Cell 5 bypasses the lock to `import lightgbm`); `_load_and_cross_check_manifests` silently skips missing files in `manifest_references` (`if not mp.exists(): continue`), and `manifest_fx_expanded.json` (105 files) is omitted from `spec.manifest_references` (though all 78 dataset files are covered by the 3 listed manifests).

---

## 2. Execution Path Trace Verified

```
Parquet on Disk + research_eligibility_spec.json (FLUX_V2.1_ELIGIBILITY_SPEC_1.1)
  └─> EligibilityEnforcer.__init__ (scripts/v2/eligibility_enforcer.py:L194-228)
        ├─ Validates schema (_validate_spec_schema L229-265)
        ├─ Cross-checks 104 hashes across manifest_references (_load_and_cross_check_manifests L267-300)
        └─ Enforces require_unlocked_gate vs spec["training_gate_status"] (L220-223)
  └─> EligibilityEnforcer.load_eligible_series (L358-608)
        ├─ select_source (L322-356): track='auto'|'native'|'derived'
        ├─ Full-file compute_file_sha256 check (verify_checksum=True, L393-401)
        ├─ Row-count + strict monotonic UTC epoch + OHLC geometry verification (L415-452)
        ├─ Incomplete right-edge Nov 23 bucket mask/trim (L454-480)
        ├─ excluded_intervals & sparse_liquidity_regimes masking (L490-509)
        └─ Discontinuity tagging: internal_missing_intervals + exclusion seams + dynamic gaps (L510-571)
  └─> Downstream Pipelines (Central & Colab Cell 7 `build_research_dataset`)
        ├─ CausalFeaturePipeline.compute_features_from_bundle (scripts/v2/feature_pipeline.py:L270-286, strict_eligibility=True)
        ├─ CausalLabelEngine.generate_labels_from_bundle (scripts/v2/label_engine.py:L378-398, strict_eligibility=True, strict_pip_size=True)
        ├─ MultiTimeframeEngine.extract_from_aligned_bundles (scripts/v2/multi_timeframe_engine.py:L236-314)
        └─ purged_walk_forward_splits (scripts/v2/label_engine.py:L428-469)
```

---

## 3. Rule-by-Rule Audit Summary (`R01`–`R12`)

Full implementation details, exact callsites, valid/invalid behavior, proving tests, and bypass risks for all 12 rules are recorded in [ADVERSARIAL_ENFORCEMENT_EVIDENCE.json](ADVERSARIAL_ENFORCEMENT_EVIDENCE.json):

- **`ENFORCED` (9/12):** `R01` (Pre-1999 FX backfill), `R02` (`AUDUSD` & 1999–2000 sparse regimes), `R03` (`USDCHF`/`USDJPY` D1 exclusions), `R04` (`EURUSD`/`GBPUSD` D1 exclusions), `R05` (`XAUUSD` outages & flat D1/M1), `R06` (`USDCHF` 2002-07 M1 vs native H1), `R07` (`EURUSD` 2009-04 derived routing), `R08` (Nov 23 incomplete tail trimming), `R09` (`GBPUSD` & `XAUUSD`-anchored Nov 20 synchronization).
- **`PARTIALLY_ENFORCED` (3/12):**
  - `R10` (Feature gap invalidation): Bundle path strictly safe (`0` leaks), **but** direct `compute_features(..., strict_eligibility=False)` leaks `200` bars and over-sensitive D1/H4 holiday discontinuities discard `28%`–`45.5%` of valid history.
  - `R11` (Label horizon gap invalidation): Bundle path strictly safe (`0` crossing signals), **but** direct `generate_labels(..., strict_eligibility=False)` leaks `[302..306]` across July 2011 outage and `short_horizon_intelligence.py` is unwired.
  - `R12` (UTC alignment & completed candles): Enforcer & `extract_from_aligned_bundles` strictly safe, **but** `aggregate_m1_to_timeframe` defaults `completed_only=False` and drops closed `<1,440`-bar early FX days, `generate_causal_multi_timeframe_features` defaults `strict_missing=False`, and Colab Cell 11 relies on mutable `TRAINING_AUTHORIZED`.

---

## 4. Deep Colab Notebook Parity & Bypass Audit (Section 6)

AST parsing and runtime execution of `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb` (`colab_section3_audit.py`) established:
1. **No duplicate feature/label implementations active:** Cells `7`, `9`, `11`, `13`, `15` define only `build_research_dataset`, `compute_annualized_sharpe`, `evaluate_predictions`, `run_walk_forward_benchmark`, `evaluate_cost_sensitivity`, and `export_v2_champion`; duplicate `compute_v2_features` and `compute_v2_labels` are confirmed absent.
2. **No alternate Parquet loader or synthetic fallback:** `direct_pq = False` and `synth_or_random = False` across all 8 code cells (`2, 3, 5, 7, 9, 11, 13, 15`); Cell 7 routes strictly through `EligibilityEnforcer.load_eligible_series`.
3. **Bit-identical outputs & provenance:** `build_research_dataset('EURUSD', 'H4', mode='dense_intraday')` matched `track=complete_derived_from_M1`, `pip_size=0.0001`, `X_shape=(37900, 21)`, `sha256=792FBAF96F4FB4CC21C2F437F14D2367455A263860EA4F87E366809D82C0751A`; `test_12_colab_notebook_to_central_pipeline_parity` confirms exact equivalence on `XAUUSD H4`.
4. **Gate bypass risk found in Cell 11:** Setting `TRAINING_AUTHORIZED = True` in Cell 5 raises `EligibilityViolationError` on `EligibilityEnforcer(require_unlocked_gate=True)`. Setting `TRAINING_AUTHORIZED = True` *after* Cell 5 inside the runtime namespace allows `run_walk_forward_benchmark` to proceed past line 362 to `import lightgbm`.

---

## 5. Companion Deliverables & Supporting Evidence

- [ADVERSARIAL_ENFORCEMENT_EVIDENCE.json](ADVERSARIAL_ENFORCEMENT_EVIDENCE.json) — 17 adversarial test outcomes + rule-by-rule `R01`–`R12` matrix.
- [CAUSAL_REPLAY_VALIDATION_REPORT.md](CAUSAL_REPLAY_VALIDATION_REPORT.md) — 5-period prefix-truncation & MTF point-in-time replay results (`BIT_IDENTICAL=True`, `FUTURE_LEAK=0`).
- [TRAINING_GATE_DIAGNOSTIC_ASSESSMENT.md](TRAINING_GATE_DIAGNOSTIC_ASSESSMENT.md) — Gate-locked permitted diagnostics (8-series statistics + split checks), prohibited operations, and Cell 11 hardening finding.
