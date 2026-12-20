# FLUX V2.1 — Independent Post-Remediation Verification Report

**Audit Mode:** Strictly Read-Only Verification (`0` edits to source code, tests, specs, notebooks, datasets, manifests, or models)  
**Authoritative Spec:** `data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` (`FLUX_V2.1_ELIGIBILITY_SPEC_1.1`, **`training_gate_status: LOCKED`**)  
**Verification Date:** `2026-11-26`  
**Final Verdict:** **`CONDITIONALLY VERIFIED — exact remaining blockers`**

---

## 1. Executive Summary & Final Verdict

Independent runtime probing reproduces the core remediation gains cleanly:
- **68 / 68 V2 tests pass** (`0` failures, `0` errors, `0` skips) with zero weakened assertions across existing tests and 16 behavioral tests in `test_eligibility_enforcement.py`.
- **Full-depth dataset feature preservation verified:** Session-aware holiday/weekend/pre-2000-D1 handling eliminates `SMA200`/`ATR` resets across Christmas, New Year, Good Friday, Easter, weekends, and US July 4th (`XAUUSD`), recovering `+1,412` valid `XAUUSD D1`, `+5,583` valid `XAUUSD H4`, and `+1,620` valid `EURUSD D1` feature bars while preserving real outages (`2011-07`, `2013-03-01`, `2013-06`, `2017-06..10`).
- **Fail-closed direct feature/label callers (`strict_eligibility=True`) & 734-bar `EURUSD 1999-01-04` daily aggregation verified** without fabricating M1 minutes.
- **Post-Cell-5 `TRAINING_AUTHORIZED = True` bypass in Colab Cells 11 & 15 now fails closed** against the locked specification on disk.
- **Accepted manifests & V1 champion (`FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A`) remain 100% intact.**

**Verdict: `CONDITIONALLY VERIFIED — exact remaining blockers`**

Remaining blockers found by independent adversarial probing (`run_post_remediation_verify.py`):
1. **Holiday-Adjacent Intraday Outage Over-Masking (`3 / 23` calendar cases mismatched):** In `scripts/v2/eligibility_enforcer.py`, `_in_closed_session` treats all hours `< 08:00Z` on `Dec 26`, `Jan 2`, and `Jul 5` (`XAUUSD`) and the full 24h day of US holidays (`Thanksgiving`, `MLK`, `Presidents`, `Memorial`, `Labor`, `Juneteenth`) on `XAUUSD` as closed. Consequently, synthetic abnormal `H1` outages at `2024-07-05 00:00..07:00Z` (`XAUUSD`), `2024-12-26 00:00..07:00Z` (`EURUSD`), and `2024-11-28 00:00..16:00Z` (`XAUUSD` Thanksgiving daytime) were misclassified as `expected_scheduled=True` instead of `is_discontinuity=True` (see [SESSION_CALENDAR_VALIDATION.json](SESSION_CALENDAR_VALIDATION.json)).
2. **Residual Direct-Caller & Session-Closure Edge Cases:**
   - `CausalLabelEngine.calculate_atr(high, low, close)` still accepts `eligibility_mask=None, discontinuity_mask=None` without raising `EligibilityViolationError` when called directly, and callers can pass `strict_eligibility=False` directly without using `*_unvalidated_math_only` (note `*_unvalidated_math_only` utilities ARE structurally isolated — `0` external references).
   - `MultiTimeframeEngine.aggregate_m1_to_timeframe` distinguishes stream end (`eval_dt=None`) vs explicit evaluation cutoff (`eval_dt >= bucket_end`), properly returning `0` on `AUDUSD` Nov 23 (`935` M1 bars) when `eval_dt=None`. However, if an explicit `eval_dt >= next 00:00Z` is supplied alongside a partial Nov 23 snapshot or a `10`-minute stub (`00:00..00:09Z`), `eval_dt >= bucket_end` marks the truncated day completed because it does not require reaching an end-of-session close boundary.
3. **Plaintext JSON Gate Trust Boundary & Untracked Repo State:** As documented in [TRAINING_GATE_TRUST_BOUNDARY_REPORT.md](TRAINING_GATE_TRUST_BOUNDARY_REPORT.md), the training gate defeats mutable variable reassignments (`TRAINING_AUTHORIZED = True`), **not** writable JSON spec replacements (`Case 6`/`6b`), and all V2 directories (`app/v2/`, `scripts/v2/`, `tests/v2/`, `research/`, `data/v2/`) are currently untracked in Git (`??`).

---

## 2. Independent Reproduction Highlights Across Sections 2–7

- **Section 2 ([SESSION_CALENDAR_VALIDATION.json](SESSION_CALENDAR_VALIDATION.json)):** `20 / 23` adversarial & historical calendar cases matched expected behavior (incl. instrument specificity: `US Jul 4` & `Thanksgiving` `D1` closed for `XAUUSD`, flagged missing for `EURUSD`; Juneteenth closed `2022`, flagged `2019`; pre-2000 FX 5-day `Sun..Thu` preserved while post-2000 missing Friday flagged; isolated flat tick `Dec 24` adjacent to missing `Dec 23` still raises `disc=True`). `3` holiday-adjacent `H1` daytime/morning edge cases flagged in Blocker #1 above.
- **Section 3 (Before/After Feature & Label Continuity):** Independently confirmed via `run_causal_replay_and_parity.py` (`task-899`): `XAUUSD D1` `2,672 -> 4,084` features, `XAUUSD H4` `18,064 -> 23,647`, `EURUSD D1` `7,498 -> 9,118`, `EURUSD H4` `37,951 -> 41,241`, `GBPUSD H4` `38,145 -> 41,035`, `AUDUSD H1` `143,377 -> 147,050`, `USDCHF H1` `155,346 -> 159,125`, `USDJPY H4` `37,950 -> 40,840`, all with `FUTURE_LEAK = 0` and 5-fold `zero_leak_check = True`.
- **Section 4 (Fail-Closed & Math-Only Isolation):** Direct `compute_features()` and `generate_labels()` without masks, `XAUUSD July 2011` with `timestamps` only, bad `SourceProvenance`, missing manifest files, missing Parquets, and checksum mismatches all raise `EligibilityViolationError`; `unvalidated_math_only` appears only inside `scripts/v2/feature_pipeline.py` and `scripts/v2/label_engine.py`.
- **Section 5 (Session-Aware Daily Aggregation):** `EURUSD 1999-01-04` (`734` M1 bars) -> `1` completed `D1` candle; full `1,440` -> `1`; shortened `1,020` -> `1`; `AUDUSD` Nov 23 (`935` bars, `eval_dt=None`) -> `0`; 4h internal outage -> `0`. Closure nuance when `eval_dt >= next 00:00Z` on right-edge stubs noted in Blocker #2.
- **Section 6 ([TRAINING_GATE_TRUST_BOUNDARY_REPORT.md](TRAINING_GATE_TRUST_BOUNDARY_REPORT.md)):** Locked spec rejects `TRAINING_AUTHORIZED=False`, `TRAINING_AUTHORIZED=True`, missing spec, and corrupt spec cleanly on Cell 11 & Cell 15 while keeping diagnostics operational; temporary `"UNLOCKED"` disk spec / mutated `enforcer.spec_path` succeeds, proving editable-JSON trust boundary.
- **Section 7 ([POST_REMEDIATION_TEST_COVERAGE.json](POST_REMEDIATION_TEST_COVERAGE.json)):** Inspected all `68` tests across all `10` modules in `tests/v2/`: `16` tests exercise real Parquets + live Colab Cells `5, 7, 9, 11, 13, 15` + isolated temp tamper cases; `11` use mock MT5 paging; `41` exercise synthetic math/feed contracts with zero weakened assertions.

---

## 3. Section 8 Integrity, Git & Disk Report

- **Full V2 Test Suite:** `.\.venv\Scripts\python.exe -m unittest discover -s tests/v2 -p "test_*.py" -v` -> **`Ran 68 tests in 39.273s — OK`** (`0` failures, `0` errors, `0` skipped).
- **V1 Champion SHA256 (`models/flux_rf_barrier_v1.0.joblib`):**
  - Actual observed SHA256: **`FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A`** (`Integrity Match: True`; note the user prompt's first bullet contained a 43-char typo `...4DAA7A7C54A`, while its explicit complete expected hash `FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A` matches bit-for-bit).
- **Accepted Manifests:** FX Extensions **`70 / 70`**, Gold Extensions **`13 / 13`**, Master FX Manifest **`105 / 105`** (`0` bad), V2 Baseline **`48 / 48`**, Dukascopy Baselines **`5 / 5`** intact.
- **Git Status:** Tracked modifications (`git diff --name-only`): **empty (`0` modified tracked files)**. Untracked directories (`git status -s`): `?? app/v2/`, `?? data/v2/`, `?? models/v1/`, `?? research/`, `?? scratch/`, `?? scripts/v2/`, `?? tests/v2/` (untracked V2.1 implementation files are **not yet committed to version control**).
- **Available Disk Space (`C:`):** **`5.25 GB` free** (`5,632,839,680` bytes free / `121,517,481,984` bytes used).
