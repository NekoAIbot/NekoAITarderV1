# FLUX V2.1 — Training-Gate Trust Boundary Assessment

**Inspected Components:**
- `scripts/v2/eligibility_enforcer.py` (`EligibilityEnforcer.check_spec_gate_status`, `EligibilityEnforcer.assert_training_authorized`)
- `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb` (`Cells 5, 7, 9, 11, 13, 15`)
**Authoritative Spec State:** `"training_gate_status": "LOCKED"` (`FLUX_V2.1_ELIGIBILITY_SPEC_1.1`)  
**Verification Script:** `run_post_remediation_verify.py` (Section 6)  
**Date:** `2026-11-26`

---

## 1. Independent Test Matrix (All 9 Required Adversarial Cases)

| # | Adversarial Scenario Tested | Observed Actual Outcome |
| :-: | :--- | :--- |
| 1 | Locked authoritative spec + `TRAINING_AUTHORIZED = False` (`run_walk_forward_benchmark`) | **REJECTED** (`EligibilityViolationError: Training gate is 'LOCKED'; training execution refused.`) |
| 2 | Locked authoritative spec + `TRAINING_AUTHORIZED = True` (`run_walk_forward_benchmark` & `export_v2_champion`) | **REJECTED** (`EligibilityViolationError: Training gate is 'LOCKED'; training execution refused.`) |
| 3 | Specification file missing (`spec_path=missing.json`) | **REJECTED** (`EligibilityViolationError: Eligibility spec not found...`) |
| 4 | Specification file corrupted (`"{corrupt json"`) | **REJECTED** (`EligibilityViolationError: Failed to parse eligibility spec...`) |
| 5 | Isolated temporary spec manually changed to `"UNLOCKED"` (`assert_training_authorized`) | **ALLOWED** (`ALLOWED:dict` — because disk JSON is trusted as sole authority) |
| 6 | Runtime `enforcer.spec_path` replaced with temp `"UNLOCKED"` spec after Cell 5, before Cell 11 / Cell 15 | **BYPASSED LOCK** (reached `import lightgbm` / `import joblib` -> `ModuleNotFoundError` in local `.venv`, confirming Cell 11 & Cell 15 trusted mutated `enforcer.spec_path`) |
| 7 | Direct invocation of `run_walk_forward_benchmark` | Protected unconditionally by `EligibilityEnforcer.assert_training_authorized` + `validate_provenance` |
| 8 | Direct invocation of `export_v2_champion` | Protected unconditionally by `EligibilityEnforcer.assert_training_authorized` + `validate_provenance` |
| 9 | Alternate Cell 13 `evaluate_cost_sensitivity` invoked with `DummyModel` | **ALLOWED** (inference stress-test using `.predict_proba()` only — no `.fit()`, no HPO, no weight mutation) |
| 10 | Gate-locked read-only diagnostics (`build_research_dataset`, `purged_walk_forward_splits`, `evaluate_predictions`) | **OPERATIONAL** (`X.shape=(41235, 21)`, `5` purged folds verified while gate stays `LOCKED`) |

---

## 2. Trust Boundary Conclusion (Honest Scope)

1. **What Disk-Spec Verification Defeats:**
   - **Accidental / casual runtime bypass:** Setting or mutating `TRAINING_AUTHORIZED = True` in Cell 5 or after Cell 5 in Colab **can no longer authorize** `run_walk_forward_benchmark` (Cell 11) or `export_v2_champion` (Cell 15).
   - **Missing/corrupt/tampered manifests:** When `spec_path` points to the authoritative repo specification and manifests, `assert_training_authorized` fails closed on missing files, malformed JSON, schema violations, or `"LOCKED"` gate state.
2. **Why It Is NOT Cryptographically Immutable:**
   - `research_eligibility_spec.json` is an **unencrypted, unsigned plaintext JSON file** on disk, and both `run_walk_forward_benchmark` and `export_v2_champion` accept `spec_path` (or read mutable `enforcer.spec_path`).
   - Any notebook user with local or Google Drive write permissions can edit `"training_gate_status": "UNLOCKED"` in `research_eligibility_spec.json`, point `enforcer.spec_path` to an edited JSON copy (Case 6), or edit Cell 11 source code directly in Colab before execution.
   - Therefore, this control is **accidental-bypass prevention**, **NOT adversarial tamper immunity**.

---

## 3. Recommended Owner-Controlled Authorization Mechanism (Not Implemented Here)

To achieve cryptographic owner-controlled authorization before production/GPU training if ever required:
1. Pin a **signed authorization token** (e.g., Ed25519 or HMAC-SHA256 signature verified against an owner-controlled public key or protected CI/environment secret *outside* editable Google Drive/Colab files) binding `(spec_sha256, training_gate_status="UNLOCKED", expiry_utc, approved_commit_sha)`.
2. Enforce verification against the fixed canonical `spec_path` without trusting caller-overridable `enforcer.spec_path` attributes in non-test environments, and track all V2.1 enforcement files under version-controlled signed commits.
