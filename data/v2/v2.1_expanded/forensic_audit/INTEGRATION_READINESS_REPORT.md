# FLUX V2.1 — Research Pipeline Integration-Readiness Report

- **Audit Date (UTC):** `2026-11-25T17:25:00+00:00`
- **Audit Scope:** Strictly **READ-ONLY** end-to-end inspection of `app/v2/`, `scripts/v2/`, `tests/v2/`, `research/v2/`, and V1 isolation (`app/`) against [research_eligibility_spec.json](file:///C:/NekoProjects/NekoAITarderV1/data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json) (`42` symbol/timeframe combinations).
- **Machine-Readable Matrix:** [enforcement_coverage_matrix.json](file:///C:/NekoProjects/NekoAITarderV1/data/v2/v2.1_expanded/forensic_audit/enforcement_coverage_matrix.json)
- **Implementation Proposal:** [MINIMAL_IMPLEMENTATION_PLAN.md](file:///C:/NekoProjects/NekoAITarderV1/data/v2/v2.1_expanded/forensic_audit/MINIMAL_IMPLEMENTATION_PLAN.md)
- **Training Gate Decision:** **LOCKED — Pipeline NOT READY for model training.**

> [!CAUTION]
> **Critical Verdict:** Across 12 mandatory eligibility and causal integrity rules, **0 rules are `ENFORCED`**, **1 rule is `PARTIALLY_ENFORCED`** (`R12`), and **11 rules are `NOT_IMPLEMENTED`**. Currently, no V2 runtime training loader ingests `research_eligibility_spec.json`, verifies dataset SHA256 checksums, filters pre-1999 backfill or flat D1 fixes, trims Nov 23 incomplete buckets, or invalidates rolling feature and triple-barrier horizons across internal broker outages.

---

## 1. End-to-End 12-Stage Data Flow Trace

| Stage | Pipeline Stage | Actual Files & Functions Inspected | Call Path & Runtime Reality | Gap vs. `research_eligibility_spec.json` |
|---|---|---|---|---|
| **1** | **Dataset discovery & loading** | [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb) (Cell 5); [extend_fx_depth.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/extend_fx_depth.py#L70-L72); [extend_gold_depth.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/extend_gold_depth.py#L39-L58) | Acquisition scripts hardcode `data/v2/v2.1_expanded/` paths; Colab Cell 5 only mounts Drive / creates `DATA_DIR` with **zero Parquet discovery or loading code**. | No central loader consumes `research_eligibility_spec.json`. |
| **2** | **Manifest & checksum validation** | [data_pipeline.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/data_pipeline.py#L61-L69); [extend_fx_depth.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/extend_fx_depth.py#L98-L103); [inference.py](file:///C:/NekoProjects/NekoAITarderV1/app/v2/inference.py#L67-L84); `scratch/verify_*.py` | Checksums generated during acquisition and verified only by standalone offline scripts (`scratch/verify_*.py`). `V2InferenceEngine` reads `sha256_checksum` from model JSON without verifying the `.joblib` bytes. | Zero pre-load SHA256 verification before training/feature extraction. |
| **3** | **Instrument / TF selection** | [extend_fx_depth.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/extend_fx_depth.py#L52-L82); [multi_timeframe_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/multi_timeframe_engine.py#L39-L47); [label_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/label_engine.py#L42); [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb) (Cell 13) | Different modules hardcode conflicting defaults (`MultiTimeframeEngine` `pip_size=0.01`, `LabelConfig` `pip_size=0.0001`). Colab `evaluate_cost_sensitivity` hardcodes `/ 0.0001` (breaks `XAUUSD` and `USDJPY`). | No central `(symbol, timeframe)` metadata lookup or eligibility status gate. |
| **4** | **UTC timestamp normalization** | [extend_fx_depth.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/extend_fx_depth.py#L174); [multi_timeframe_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/multi_timeframe_engine.py#L133-L141); [live_feed_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/live_feed_engine.py#L103-L105) | Acquisition serializes epoch ints to UTC ISO-8601 `+00:00`. `MultiTimeframeEngine.get_candle_bounds` normalizes `Candle.start_dt`. `CausalFeaturePipeline`, `CausalLabelEngine`, and Colab Cells 7–11 ignore timestamps entirely. | `CausalLabelEngine.generate_labels` declares `timestamps=None` at `L117` and never references it. |
| **5** | **Historical eligibility filtering** | [data_pipeline.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/data_pipeline.py#L72-L160) (`DataQualityEngine.validate_ohlc_row`, `validate_series`) | Only checks strict monotonicity and OHLC inequality (`H >= max(O,C)`, `L <= min(O,C)`, prices > 0). | Flat bars (`H == L == O == C`, `vol=1`), pre-1999 D1-copied intraday bars, Saturday D1 bars, and sparse regimes all pass `validate_series`. |
| **6** | **Native vs. derived TF selection** | [extend_fx_depth.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/extend_fx_depth.py#L520-L642); [extend_gold_depth.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/extend_gold_depth.py#L455-L580) | Offline parity audit generates `*_full_depth_comparison_report.json`. | Zero runtime policy selector routes `USDCHF M5..H4` to `complete_native` or `EURUSD 2009-04-01` to `complete_derived_from_M1`. |
| **7** | **Completed-candle & partial-bucket handling** | [extend_fx_depth.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/extend_fx_depth.py#L460-L469); [multi_timeframe_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/multi_timeframe_engine.py#L198-L225) | `derive_complete_higher_timeframes` unconditionally flushes EOF `cur_bucket` without completion check (creating Nov 23 `INCOMPLETE_BUCKET` bars). `MultiTimeframeEngine.aggregate_m1_to_timeframe` checks `len(bars) >= required_m1_count` ONLY when `eval_dt != None` (fails on quiet FX days with `< 1440` M1 bars/day). | No Parquet EOF right-edge trimming in research loaders, features, labels, or notebook. |
| **8** | **Missing-interval detection** | [data_pipeline.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/data_pipeline.py#L134-L135) | Checks only `(ts - last_ts) > 3 * 86400`; increments `detected_gaps` counter while keeping all post-gap indices in `valid_indices` and still returning `status="PASSED"`. | Fails to detect `< 3d` gaps (`EURUSD` `2009-04-01` or mid-session drops), outputs no gap mask, and is never called before training. |
| **9** | **Multi-timeframe alignment** | [multi_timeframe_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/multi_timeframe_engine.py#L333-L486) | Re-aggregates in-memory `List[Candle]` M1 bars across 7 TFs; attaches `avail_times` per feature (falling back to `eval_dt` if `last_completed_candle is None`). | Cannot merge pre-built native `M5..D1` Parquets, cannot enforce `GBPUSD` Nov 20 M1 vs Nov 23 HTF cutoff, cannot synchronize cross-asset endpoints (`XAUUSD` Nov 20 vs FX Nov 23). |
| **10** | **Feature construction** | [feature_pipeline.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/feature_pipeline.py#L65-L183); [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb) (Cell 7 `compute_v2_features`) | Duplicated between Python module and notebook; computes 21 features strictly via positional index offsets (`i - 1` .. `i - 200`). | Zero gap-invalidation across discontinuities; `gap_atr`, `ATR28`, `SMA200`, `ret_21` silently span outages and regime seams. |
| **11** | **Label construction** | [label_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/label_engine.py#L77-L281); [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb) (Cell 7 `compute_v2_labels`); [short_horizon_intelligence.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/short_horizon_intelligence.py#L131-L170) | Shifts ATR by 1 index (`L103-107`) and steps forward `j in range(i+1, i+hold_bars+1)` by array index only. Notebook omits `min_volatility_pips`. | Forward holding loops cross `12.45d XAUUSD` outages and `7d USDCHF` M1 gaps unchecked with flat per-bar swap friction. |
| **12** | **Walk-forward dataset generation** | [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb) (Cell 11 `run_walk_forward_benchmark`, Cell 9 `evaluate_predictions`) | Slices raw `X, y, net_pnls` into `n // (n_splits + 1)` index blocks with fixed integer embargo `hold_bars`. `evaluate_predictions` hardcodes `sqrt(252)` Sharpe scaling. | Does not accept `valid_mask` or UTC timestamps; no regime boundary enforcement (`1999`, `2001`/`2003`, `1987`/`1989`); no intraday Sharpe scaling. |

---

## 2. Rule-by-Rule Enforcement Coverage Assessment

- **Counts:** `ENFORCED = 0`, `PARTIALLY_ENFORCED = 1`, `NOT_IMPLEMENTED = 11`, `UNVERIFIED = 0`.

| Rule | Status | Code Evidence & Impact |
|---|---|---|
| 1. Pre-1999 FX `M1..H4` backfill exclusion | `NOT_IMPLEMENTED` | No filter in `data_pipeline.py`, `feature_pipeline.py`, `label_engine.py`, or notebook. Ingests `24,393` D1-copied rows (`EURUSD 7,161`, `GBPUSD 1,469`, `AUDUSD 1,479`, `USDCHF 7,120`, `USDJPY 7,164`) as sub-daily bars. |
| 2. Instrument-specific sparse-intraday regimes (`1999–2000`; `AUDUSD` through `2002`) | `NOT_IMPLEMENTED` | No regime gate flags or filters `1999–2002` thin liquidity (`AUDUSD M1` `44.38%` zero-range in `1999`, `17.51%` in `2002`, `med_vol=2..4`); notebook labels lack `min_volatility_pips`. |
| 3. `USDCHF` & `USDJPY` D1 historical exclusions | `NOT_IMPLEMENTED` | `validate_ohlc_row` permits `O=H=L=C`; passes `4,003` (`USDCHF`) and `4,011/4,038` (`USDJPY`) `1971–1986` flat fixes + `USDCHF` `2009-10-31` Saturday bar. |
| 4. `EURUSD` D1 historical exclusions | `NOT_IMPLEMENTED` | No filter excludes `1971–1988` (`4,568` rows, `1,000` flat `vol=1`) or `1989`/`2006-12-31` flat bars. |
| 5. `XAUUSD` gaps (`>3.5d`) & flat D1 bars | `NOT_IMPLEMENTED` | `validate_series` ignores `<3d` gaps, never excludes `>3d` gaps from `valid_indices`, and passes all 5 flat `vol=1` D1 bars (`2013-06-10/11/12`, `2014-01-12`, `2021-12-24`). |
| 6. `USDCHF` July 2002 M1 gap (`2002-06-30..07-08`) | `NOT_IMPLEMENTED` | No gap detector flags or invalidates across the missing 7-day M1 seam (`6,863` recoverable MT5 bars) or switches to intact native `M5..D1`. |
| 7. `EURUSD` April 2009 higher-TF seam (`2009-04-01`) | `NOT_IMPLEMENTED` | No track router selects `complete_derived_from_M1` (or excludes native `2009-03-31 -> 2009-04-02`); `validate_series` (`>3d` threshold) cannot even detect a 1-day missing session. |
| 8. `AUDUSD`, `USDJPY`, `USDCHF` Nov 23 incomplete buckets | `NOT_IMPLEMENTED` | `extend_fx_depth.py:L460-469` wrote unclosed Nov 23 derived EOF bars to disk; no downstream reader trims partial tail buckets. |
| 9. `GBPUSD` M1 (`Nov 20`) vs higher-TF (`Nov 23`) endpoints | `NOT_IMPLEMENTED` | No cross-TF cutoff alignment truncates native `M5..D1` to `2026-11-20T21:54Z` when joined with `M1`. |
| 10. Feature lookback invalidation across gaps | `NOT_IMPLEMENTED` | Both `CausalFeaturePipeline.compute_features` and notebook `compute_v2_features` lack timestamp awareness and roll `SMA200`/`ATR28`/`ret21`/`gap_atr` blindly across outages. |
| 11. Label & triple-barrier horizon invalidation across gaps | `NOT_IMPLEMENTED` | `CausalLabelEngine.generate_labels` (`L117`) accepts `timestamps=None` unused; forward loop (`L178-229`) and notebook `compute_v2_labels` cross gaps unrestricted. |
| 12. Strict UTC alignment & completed-candle training features | `PARTIALLY_ENFORCED` | `MultiTimeframeEngine` normalizes UTC and checks `available_at <= eval_dt` on in-memory M1 lists (failing on real `<1440`-bar FX days via `len >= required_m1_count`, and returning `0.0` fallback when `last_c is None`); Parquet/notebook training code does not invoke it or check candle completion. |

---

## 3. Dataset vs. `research_eligibility_spec.json` Reconciliation

Six targeted dataset-to-JSON reconciliations were run read-only directly against the Parquet files:

1. **`AUDUSD` sparse-intraday boundary through 2002 — RECONCILED (Matches Data):**
   - Parquet `AUDUSD M1` yearly stats: `1999`: `209,478` bars (`92,966` zero-range = **`44.38%`**, `med_vol=2.0`); `2000`: `262,928` (`34.23%`, `med_vol=3.0`); `2001`: `288,380` (`22.87%`, `med_vol=4.0`); `2002`: `306,781` (`17.51%`, `med_vol=4.0`), normalizing in `2003` (`8.18%`, `med_vol=5.0`) and `2004` (`2.99%`). JSON cleanly places `SPARSE_INTRADAY` across `1999-01-04..2002-12-31` and dense intraday `>= 2003-01-01`.
2. **`USDCHF` flat D1 counts — DISCREPANCY IN JSON (`5` post-1987 flat bars unexcluded):**
   - Parquet (`15,820` rows): **`4,009`** total `H == L` bars (**all `4,009` have `vol == 1`**): `4,003 / 4,003` (`1971–1986`), `4` (`1987–1998`: `1987-01-22`, `1987-05-07`, `1988-06-15`, `1988-11-03`), `2` (`1999–2026`: `1999-06-06` Sunday, `2009-10-31` Saturday).
   - **Discrepancy:** JSON excluded `1971–1986` (`4,003`) and `2009-10-31` (`1`), omitting the **5 remaining post-1987 flat `vol=1` bars** (`1987–1999`), whereas `XAUUSD D1` excluded all 5 of its flat `vol=1` bars. **Policy:** Exclude all isolated post-1987 flat `vol=1` D1 bars uniformly (note `EURUSD` also has `9` in early 1989 + `2006-12-31`, and `GBPUSD` has `2000-12-31`).
3. **`USDJPY` flat D1 counts — DISCREPANCY IN JSON (`9` post-1987 flat bars unexcluded):**
   - Parquet (`15,862` rows): **`4,020`** total `H == L` bars (**all `4,020` have `vol == 1`**): `4,011 / 4,038` (`1971–1986`), `8` (`1987–1998`: `1987-01-22`, `1987-05-07`, `1988-06-15`, `1988-11-03`, `1988-12-25`, `1990-12-24`, `1990-12-31`, `1992-03-24`), `1` (`1999–2026`: `2000-12-31`).
   - **Discrepancy:** JSON excluded the `1971–1986` block (`4,038` rows) but did not list the **`9` isolated post-1987 flat `vol=1` bars** in `excluded_intervals`. **Policy:** Add explicit exclusions for all 9 dates cleanly.
4. **Partial derived D1 buckets on Nov 23 — MINOR SCHEMA DISCREPANCY:**
   - Parquet derived `D1` contains `2026-11-23T00:00Z` on `AUDUSD` (`935/1440`), `USDCHF` (`937/1440`), and `USDJPY` (`1228/1440`) while native `D1` ends `2026-11-22T00:00Z`.
   - **Discrepancy:** JSON correctly tags these in `partial_or_incomplete_right_edge_buckets` (`TRIM_BEFORE_TRAINING`), **but also injected a note object inside `internal_missing_intervals`** on `AUDUSD/USDCHF/USDJPY D1`. **Policy:** Keep `internal_missing_intervals` strictly for internal gaps and keep trailing partial days solely in `partial_or_incomplete_right_edge_buckets`.
5. **`XAUUSD` Nov 20 endpoint vs. later FX endpoints — MISSING CROSS-ASSET SYNC FIELD:**
   - `XAUUSD` & `EURUSD` terminate Friday `2026-11-20` (`XAUUSD M1 21:44Z`, `EURUSD M1 21:54Z`); `GBPUSD` splits (`M1 Nov 20`, `M5..D1 Nov 23`); `AUDUSD/USDCHF/USDJPY` extend into Monday `2026-11-23`.
   - **Policy Recommendation:** Add a top-level synchronized cross-asset cutoff (`<= 2026-11-20T21:44:00+00:00` M1 / `2026-11-20T20:00:00+00:00` H4 / `2026-11-20T00:00:00+00:00` D1) for multi-asset portfolios, and distinguish genuine Friday session closes (`21:00–21:44Z/54Z`) from broken mid-session buckets.
6. **`EURUSD` April 2009 native vs. derived selection — PROVENANCE MIXING NOTE:**
   - JSON currently recommends `native` for `EURUSD M1/M5/M30` and `complete_derived_from_M1` for `M15/H1/H4/D1` (to fill missing native `2009-04-01`).
   - **Policy Recommendation:** Because `complete_derived_from_M1` matches native **100.0000%** across every timeframe of `EURUSD` (`M5..D1`), either (a) perform targeted recovery of the 4 native MT5 `2009-04-01` seams once authorized for uniform 100% native provenance, or (b) uniformly use `complete_derived_from_M1` across `EURUSD M5..D1`.

---

## 4. Preservation, Checksums, Git & Disk Space

Fresh post-audit verification (`task-461`, exit code `0`):
- **FX Extension Manifest (`verify_extensions_complete.py`):** `70 / 70 files VALIDATED (Mismatches: 0)` (`1204.42 MB / 1.18 GB`).
- **Gold Extension Manifest (`verify_gold_manifest.py`):** `13 / 13 VALIDATED! (Mismatches: 0)`.
- **V1 Champion Model (`verify_data_integrity.py`):** `models/flux_rf_barrier_v1.0.joblib` SHA256 `FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A` (`Integrity Match: True`); V2 Multi-Asset `48 / 48` match `True`; all 5 Dukascopy baselines intact.
- **Master FX Manifest (`verify_master_manifest.py`):** `105 / 105 files VALIDATED (Mismatches: 0)`.
- **Git Working Tree (`git status -s`):** Only untracked directories (`?? app/v2/`, `?? data/v2/`, `?? models/v1/`, `?? research/`, `?? scratch/`, `?? scripts/v2/`, `?? tests/v2/`); zero modified tracked files, zero commits/pushes.
- **Disk Space (`C:`):** `115.22 GB` used, **`3.20 GB` free**.
