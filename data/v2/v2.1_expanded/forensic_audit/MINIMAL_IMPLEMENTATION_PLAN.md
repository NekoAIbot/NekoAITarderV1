# FLUX V2.1 — Minimal Research Eligibility Enforcement Implementation Plan

- **Status:** **PROPOSAL ONLY (NOT IMPLEMENTED — Read-Only Audit Deliverable)**
- **Training Gate Status:** **LOCKED**
- **Design Principle:** Single-source central enforcement (`EligibilityEnforcer`) consuming `research_eligibility_spec.json`, propagating deterministic masks/provenance downstream with **fail-closed** invariants and **zero** duplicated rule logic across model or feature modules.

---

## 1. Minimal Files Requiring Changes

| File | Role of Change | Duplication Avoided |
|---|---|---|
| **[NEW]** `scripts/v2/eligibility_enforcer.py` | Central spec parser, SHA256 verifier, source selector, UTC normalizer, incomplete-bucket trimmer, discontinuity & regime mask generator. | Single owner of all 42 dataset eligibility rules & exclusions. |
| `scripts/v2/data_pipeline.py` | Retain `gap_indices` and `flat_bar_indices` in `QualityReport`; accept timeframe-aware `max_expected_gap_sec`. | Low-level series validator reports exact discontinuity indices once. |
| `scripts/v2/feature_pipeline.py` | Accept optional `timestamps` + `discontinuity_mask` / `eligibility_mask` in `CausalFeaturePipeline.compute_features`; reset/invalidate lookbacks (`200`-bar SMA, `28`-bar ATR, `21`-bar returns, `gap_atr`) across breaks; fail closed under `strict_eligibility=True` if timestamps/mask omitted. | Feature modules never re-implement date cutoffs or spec lookups. |
| `scripts/v2/label_engine.py` | Wire already-declared `timestamps` + `eligibility_mask` + `discontinuity_mask` in `CausalLabelEngine.generate_labels` & `calculate_atr`; skip/invalidate any entry or forward barrier `[i+1..i+hold_bars]` crossing a gap or uneligible/incomplete bar. | Label engine consumes masks only; contains no per-symbol exclusion tables. |
| `scripts/v2/multi_timeframe_engine.py` | Allow ingestion of pre-validated higher-TF Parquet `Candle` lists alongside `M1`; fix `len(bars) >= required_m1_count` so legitimate historical closed sessions (`1999–2008` `<1440` bars/day or Friday closes) are governed by closed-bucket boundary metadata rather than brittle full-minute counts; fail closed (omit/raise) instead of returning `0.0` fallback when `last_completed_candle is None`. | Reuses central `EligibilityBundle` cutoffs for `GBPUSD` & `XAUUSD` alignment. |
| `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb` | Replace inline duplicate `compute_v2_features` / `compute_v2_labels` with calls to `EligibilityEnforcer` -> `CausalFeaturePipeline` -> `CausalLabelEngine`; enforce UTC chronological splits + `valid_mask` in `run_walk_forward_benchmark`; remove hardcoded `/ 0.0001` & daily `sqrt(252)` assumptions. | Eliminates notebook/module code drift completely. |
| `data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` *(upon authorization)* | Apply the 5 reconciled refinements (`USDCHF` 5 post-87 flat D1 dates, `USDJPY` 9 post-87 flat D1 dates, move Nov 23 D1 note out of `internal_missing_intervals`, add `cross_asset_sync_cutoff_utc`, pick uniform `EURUSD` track policy). | Keeps spec canonical for every loader. |
| **[NEW]** `tests/v2/test_eligibility_enforcement.py` | Dedicated regression suite verifying all 12 rules, fail-closed invariants, provenance metadata, and no-price-fabrication. | Covers spec parity + mask math end-to-end. |

---

## 2. Central Eligibility-Enforcement Interface (`scripts/v2/eligibility_enforcer.py`)

```python
class EligibilityViolationError(RuntimeError):
    """Raised whenever spec verification, SHA256 integrity, UTC order, or eligibility constraints fail."""

@dataclass(frozen=True)
class SourceProvenance:
    symbol: str
    timeframe: str
    track: str                 # "native" | "complete_derived_from_M1" | "processed_native"
    source_path: str
    sha256: str
    spec_version: str
    min_utc: datetime
    max_utc: datetime
    aligned_cutoff_utc: Optional[datetime]

@dataclass
class EligibilityBundle:
    timestamps_utc: np.ndarray        # int64 epoch seconds (strictly ascending, UTC)
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    spreads: np.ndarray
    is_eligible: np.ndarray           # bool: False for backfill, excluded flat D1, missing/incomplete tail
    is_sparse_regime: np.ndarray      # bool: True in 1999-2000 (AUDUSD 1999-2002) or XAUUSD thin feed
    is_discontinuity: np.ndarray      # bool: True at bar i immediately following a gap/seam break
    is_incomplete_bucket: np.ndarray  # bool: trimmed tail or non-completed bar marker
    provenance: SourceProvenance
```

### Key Methods
1. `EligibilityEnforcer(spec_path="data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json")`:
   - Loads spec JSON; **fails closed** (`EligibilityViolationError`) if spec missing, `training_gate_status == "LOCKED"` unless `allow_research_dry_run=True`, or required `(symbol, timeframe)` absent.
2. `load_eligible_series(symbol, timeframe, mode="dense_intraday"|"all_genuine_intraday"|"daily", source_override=None, aligned_cutoff_utc=None, trim_excluded=True) -> EligibilityBundle`:
   - Resolves recommended source (`complete_native`, `complete_derived_from_M1`, or `processed/XAUUSD/native`) per spec policy (`USDCHF M5..H4 -> native`; `EURUSD -> uniform track`).
   - Recomputes **actual SHA256** of target Parquet and verifies exact match against `research_eligibility_spec.json` (**fail closed** on mismatch).
   - Reads Parquet with PyArrow, parses `timestamp_utc` strictly as UTC epoch seconds, verifies strict monotonicity (`ts[i] > ts[i-1]`).
   - Drops trailing `partial_or_incomplete_right_edge_buckets` (`AUDUSD`, `USDJPY`, `USDCHF` Nov 23) and enforces `aligned_cutoff_utc` (e.g., `GBPUSD` `2026-11-20T21:54Z` for multi-TF, `XAUUSD` `2026-11-20` for cross-asset).
   - Marks `DAILY_RESOLUTION_BACKFILL`, flat D1 exclusions (`1971–1986`, `1971–1988`, Saturday `2009-10-31`, single `vol=1` flat D1 dates), and `MISSING_INTERVAL` endpoints (`is_discontinuity[i] = True` wherever `ts[i] - ts[i-1] > gap_threshold_sec` or crossing documented outage / `USDCHF 2002-07` M1 seam). **Never interpolates or fabricates bars.**

---

## 3. How Downstream Consumers Consume Masks & Provenance

1. **Feature Pipeline (`CausalFeaturePipeline.compute_features`):**
   - Receives `opens, highs, lows, closes, timestamps=bundle.timestamps_utc, eligibility_mask=bundle.is_eligible, discontinuity_mask=bundle.is_discontinuity, warmup_bars=200`.
   - Whenever `discontinuity_mask[k]` is `True` or `eligibility_mask[k]` is `False`, resets warmup counter `bars_since_break = 0`: rows with `bars_since_break < warmup_bars` (`200` for `SMA200`, `28` for `ATR28`, `21` for `ret_21`, `1` for `gap_atr` / `TR`) are **excluded** from `valid_indices` (no contaminated cross-gap rolling windows).
2. **Label Engine (`CausalLabelEngine.generate_labels`):**
   - Wires the existing `timestamps` argument plus `eligibility_mask` & `discontinuity_mask`:
   - `calculate_atr` resets TR/ATR warmup across any `discontinuity_mask[i] == True` (`TR[i]` cannot compare `H[i]/L[i]` against pre-gap `C[i-1]`).
   - Forward horizon loop rejects signal `i` whenever **any** bar `k in [i, i + hold_bars]` has `eligibility_mask[k] == False`, **any** step `k in [i+1 .. i+hold_bars]` has `discontinuity_mask[k] == True`, or `(timestamps[i + hold_bars] - timestamps[i]) > max_allowed_horizon_sec` (catches unrecorded holes or multi-day gaps cleanly).
3. **Walk-Forward Generator (`run_walk_forward_benchmark`):**
   - Splits folds strictly by `timestamps_utc` boundaries (preserving contiguous calendar intervals), consumes intersected `feat_valid & label_valid & bundle.is_eligible`, purges overlapping label exit timestamps `[exit_ts]` cleanly across fold cutoffs, and stores full `SourceProvenance` (`spec_version`, `sha256`, `track`, `aligned_cutoff_utc`) inside exported model JSON contracts (`flux_v2_champion_candidate.json`).
4. **Fail-Closed Guarantees:**
   - Unknown symbol/TF -> raises `EligibilityViolationError`.
   - File SHA256 != spec SHA256 -> raises `EligibilityViolationError`.
   - Training gate `LOCKED` without explicit dry-run / authorization flag -> refuses training run.
   - `strict_eligibility=True` (default for historical batch mode) with `timestamps=None` or missing `eligibility_mask` -> raises `EligibilityViolationError` instead of silently running unrestricted positional math.
   - Zero silent fallback from missing native track to unaligned tracks, or from `complete_native` to legacy `processed/` capped files.

---

## 4. Exact Test Suite Required (`tests/v2/test_eligibility_enforcement.py`)

| Test Method | Target Rule / Invariant Verified |
|---|---|
| `test_01_fail_closed_on_missing_spec_or_sha256_mismatch` | Verifies missing spec, tampered Parquet hash, unknown symbol/TF, and missing timestamps raise `EligibilityViolationError` instead of falling back. |
| `test_02_pre1999_backfill_strictly_excluded` | Injects `1998-12-30T22:00Z` D1 backfill + `1999-01-04` M1 bars; asserts pre-1999 rows are rejected from `intraday` bundles, features, and labels. |
| `test_03_sparse_intraday_regime_per_symbol_cutoffs` | Verifies `AUDUSD` flags `1999–2002` as `SPARSE_INTRADAY` and starts `dense_intraday` at `2003-01-01`, whereas `EURUSD` starts `2001-01-01`. |
| `test_04_fx_d1_flat_fix_and_saturday_exclusions` | Verifies `USDCHF` `1971–1986` + `2009-10-31` Sat + post-87 flat `vol=1`, `USDJPY` `1971–1986` + post-87 flat, and `EURUSD` `1971–1988` exclusions. |
| `test_05_xauusd_outage_and_flat_d1_masking` | Verifies `XAUUSD` `2011-07`, `2013-06`, `2017-07`, `2017-09` outages set `is_discontinuity=True` without fabricating/interpolating any synthetic bars, plus exclude 5 flat `vol=1` D1 bars. |
| `test_06_usdchf_2002_m1_seam_and_source_routing` | Verifies `USDCHF M1` flags `2002-06-30..2002-07-08` discontinuity while `USDCHF M5..H4` routes to `native` preserving that week cleanly. |
| `test_07_eurusd_2009_04_01_source_policy` | Verifies `EURUSD` April 1, 2009 missing-interval detection on native vs clean coverage on `complete_derived_from_M1` (or uniform derived track). |
| `test_08_nov23_incomplete_bucket_trimming` | Verifies `AUDUSD` (`M15..D1`), `USDJPY` (`M5..D1`), and `USDCHF` derived tail on `2026-11-23` are trimmed before features/labels. |
| `test_09_gbpusd_and_cross_asset_endpoint_alignment` | Verifies `GBPUSD` multi-TF aligns to `2026-11-20T21:54Z` and cross-asset sync respects `XAUUSD` `2026-11-20` ceiling. |
| `test_10_feature_lookback_reset_across_gap` | Asserts rolling `SMA200`/`ATR28`/`ret_21`/`gap_atr` emit NO valid rows for `warmup_bars` following a timestamp gap (cannot leak pre-gap closes). |
| `test_11_label_horizon_invalidation_across_gap` | Asserts `CausalLabelEngine.generate_labels` rejects any signal `i` whose `entry_bar=i+1` or forward `i+1..i+hold_bars` crosses a gap or hits an incomplete tail bar. |
| `test_12_walk_forward_utc_embargo_and_provenance_retention` | Verifies chronological UTC fold splits consume intersected masks, purge boundary overlaps strictly by UTC timestamps, and embed `SourceProvenance` SHA256 + cutoff metadata. |
