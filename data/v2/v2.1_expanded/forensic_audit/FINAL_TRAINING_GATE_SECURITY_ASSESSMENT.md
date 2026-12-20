# FLUX V2.1 — Final Training-Gate Security Assessment

**Hardened Modules & Notebook Cells:**
- `scripts/v2/eligibility_enforcer.py` (`CANONICAL_REPO_ROOT`, `CANONICAL_GATE_SPEC_PATH`, `PINNED_SPEC_VERSION`, `PINNED_CANONICAL_SPEC_SHA256`, `ALLOWED_GATE_STATES`, `EligibilityEnforcer._verify_canonical_gate_spec`, `check_spec_gate_status`, `assert_training_authorized`)
- `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb` (`Cell 5` initialization & informational flag; `Cell 11` `run_walk_forward_benchmark` + `_fit_model_authorized`; `Cell 15` `export_v2_champion` + `_export_artifact_authorized`)

**Canonical Specification State:** `LOCKED` (`FLUX_V2.1_ELIGIBILITY_SPEC_1.1`, SHA256 `9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863`)  
**Date:** `2026-11-26`

---

## 1. Controls Enforced at Execution Boundaries

1. **Canonical Pinned Gate Location & Rejection of Overrides:**
   - Authorization methods (`check_spec_gate_status`, `assert_training_authorized`) resolve exclusively against `CANONICAL_GATE_SPEC_PATH` (`data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` inside `CANONICAL_REPO_ROOT`).
   - Passing any non-canonical `spec_path` or `repo_root`, using a symlink as the authorization source, or mutating notebook variables (`TRAINING_AUTHORIZED = True`, `enforcer.spec_path = ...`, `REPO_ROOT = ...`) raises `EligibilityViolationError`.
2. **Integrity Identity & Strict Schema Verification:**
   - Before consulting `training_gate_status`, `_verify_canonical_gate_spec` verifies regular-file existence, computes live file SHA256 against `PINNED_CANONICAL_SPEC_SHA256`, enforces `spec_version == PINNED_SPEC_VERSION`, verifies full spec schema (`training_gate_status in {"LOCKED", "UNLOCKED"}`, taxonomies, datasets), and cross-checks all manifest references and dataset checksums when `require_unlocked_gate=True`.
   - Any missing, altered, malformed, ambiguous, or hash-mismatched canonical file fails closed (`EligibilityViolationError`).
3. **Dual Execution-Boundary Revalidation & Uncaught Propagation:**
   - Cell 11 (`run_walk_forward_benchmark`) verifies authorization on entry **and** revalidates immediately before every `.fit(...)` call via `_fit_model_authorized`, explicitly re-raising `EligibilityViolationError` ahead of per-model exception handlers so a lock error is never swallowed.
   - Cell 15 (`export_v2_champion`) verifies authorization on entry **and** revalidates immediately before `joblib.dump(...)` via `_export_artifact_authorized`.
4. **Locked Read-Only Diagnostics Preserved:**
   - `EligibilityEnforcer.check_spec_gate_status()`, `build_research_dataset`, `purged_walk_forward_splits`, `evaluate_predictions`, `compute_annualized_sharpe`, and inference-only `evaluate_cost_sensitivity` remain operational while `LOCKED`.

---

## 2. Adversarial Verification Results (`test_20` & `FINAL_ENFORCEMENT_TEST_EVIDENCE.json`)

| Adversarial / Direct Invocation Case | Expected Outcome | Observed Actual Outcome |
| :--- | :--- | :--- |
| Direct `run_walk_forward_benchmark(ds)` while `LOCKED` | Rejected | `EligibilityViolationError` (`Training gate is 'LOCKED'`) |
| Direct `_fit_model_authorized(dummy, X, y)` while `LOCKED` | Rejected | `EligibilityViolationError` |
| Direct `export_v2_champion(...)` & `_export_artifact_authorized(...)` while `LOCKED` | Rejected | `EligibilityViolationError` |
| `TRAINING_AUTHORIZED = True` + mutated `enforcer.spec_path` + mutated `REPO_ROOT` | Rejected | `EligibilityViolationError` on all entry points |
| Temporary `"UNLOCKED"` JSON passed via `spec_path=` or `repo_root=` | Rejected | `EligibilityViolationError` (`Arbitrary caller-supplied specification paths are rejected...`) |
| Missing canonical specification (mocked `CANONICAL_GATE_SPEC_PATH`) | Rejected | `EligibilityViolationError` on both `check_spec_gate_status` and training/export |
| Modified canonical spec (even with bytes edited to `"UNLOCKED"`, mocked) | Rejected | `EligibilityViolationError` (`Canonical eligibility spec integrity mismatch`) |
| Read-only diagnostics (`build_research_dataset`, `purged_walk_forward_splits`, `evaluate_predictions`, `evaluate_cost_sensitivity`) while `LOCKED` | Allowed | Passed (`41,235` rows, `5` folds, inference cost stress test passed) |

---

## 3. Explicit Security Boundary

A local filesystem and source-code check cannot protect against an operator who has unrestricted control of the machine and can modify the implementation itself. Do not claim otherwise. The immediate requirement is to prevent accidental or parameter-based bypasses. A stronger external authorization service or separately controlled signing key would require a separate design and explicit approval.
