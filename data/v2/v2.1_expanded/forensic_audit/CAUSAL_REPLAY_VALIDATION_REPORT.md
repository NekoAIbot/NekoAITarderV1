# FLUX V2.1 — Deterministic Causal Replay Validation Report

**Validation Mode:** Read-Only Causal Replay Probe (`run_causal_replay_and_parity.py`)  
**Specification:** `FLUX_V2.1_ELIGIBILITY_SPEC_1.1`  
**Training Gate Status:** `LOCKED`  
**Date:** `2026-11-26`

---

## 1. Methodology & Non-Lookahead Invariants Verified

For each historical period, we evaluated:
1. **Prefix-Truncation Equivalence (`end_utc = T_eval` vs `end_utc = T_future`):** Replay at cutoff `T_eval` must emit **bit-for-bit identical** eligibility masks, discontinuity masks, feature matrices (`np.allclose`), and settled full-horizon labels (`signal_bar + hold_bars < len(prefix)`) compared against the same slice computed on the longer dataset ending at `T_future` (`FUTURE_LEAK = 0`).
2. **Horizon Completion Safety:** Any label whose scheduled horizon `signal_bar + hold_bars >= len(prefix)` is withheld at `T_eval`, even if an early TP/SL bar happens to occur before `T_eval` (`len(bt)=724`, bar `719` with `hold_bars=5` excluded at `T_eval` because `719 + 5 = 724` had not closed).
3. **Replay Determinism:** Repeated calls to `EligibilityEnforcer.load_eligible_series`, `CausalFeaturePipeline.compute_features_from_bundle`, `CausalLabelEngine.generate_labels_from_bundle`, and `MultiTimeframeEngine.generate_causal_multi_timeframe_features` at the same timestamp `T_eval` must produce identical outputs.
4. **Point-in-Time MTF Completion:** Completed higher-timeframe candles require `available_at <= eval_dt`; forming candles track progress strictly up to `eval_dt` (`elapsed_minutes`).

---

## 2. Observed Replay Results Across the 5 Representative Periods

| Period | Instrument & TF | Replay Cutoff `T_eval` | Prefix Rows / Elig / Disc | Features `<= T` / Settled Labels `<= T` | Determinism & Future-Leakage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Historical Exclusion Seam** (`1997-06-01..2000-06-01`) | `EURUSD H4` (`complete_derived_from_M1`) | `1999-03-15T12:00:00+00:00` | `724` / `311` / `413` | `111` / `291` | **BIT_IDENTICAL=True**, **FUTURE_LEAK=0** |
| **A2. Inside Pre-1999 Exclusion** (`1998-01-01..1998-12-31`) | `EURUSD H4` (`all_genuine_intraday`) | `1998-12-31T20:00:00+00:00` | `260` / `0` / `259` | `0` / `0` | Zero features/labels emitted inside backfill |
| **B. Major Market-Data Gap** (`2011-05-01..2011-09-01`) | `XAUUSD H1` (`dense_intraday`) | `2011-07-20T12:00:00+00:00` | `1,168` / `1,168` / `3` | `667` / `1,107` | **BIT_IDENTICAL=True**, **FUTURE_LEAK=0** |
| **C. Normal Uninterrupted Period** (`2024-05-01..2024-07-15`) | `EURUSD H1` (`dense_intraday`) | `2024-06-20T15:00:00+00:00` | `880` / `880` / `0` | `680` / `860` | **BIT_IDENTICAL=True**, **FUTURE_LEAK=0** |
| **D. Incomplete HTF Point-in-Time** (`2024-06-01..2024-06-21`) | `EURUSD M1..D1` (`MTF`) | `2024-06-19T10:23:00+00:00` -> `12:00:00Z` | All 7 TFs loaded via aligned bundles | Identical feature dicts; `max_avail <= eval_dt` | **Deterministic=True**, zero HTF lookahead |
| **E. Nov 20–23, 2026 Endpoints** | `GBPUSD`, `AUDUSD` (`M1..D1`) | `2026-11-20T21:30:00+00:00` & `Nov 23` | `GBPUSD` clamped `<=21:54Z`; Nov 23 trimmed | Completed HTFs strictly `< 21:30Z` | Zero Nov 23 forming leak |

---

## 3. Specific Replay Mechanics Observed

1. **Exclusion Seam (`Period A`):** Pre-1999 daily-resolution backfill rows (`1997-06..1998-12-31`) receive `is_eligible=False` (and `24h > 16h` weekday steps inside backfill flag `disc=413`). At replay strictly inside `1998`, `0` features and `0` labels are produced. At replay crossing into `1999-03-15`, the transition bar (`1999-01-04`) enforces `is_discontinuity=True`, resetting `SMA200` / `TR` cleanly so post-1999 features never contaminate with pre-1999 prices (`111` post-warmup features starting strictly inside `1999`).
2. **Outage Reset (`Period B` — XAUUSD July 2011):** Across the `2011-07-01T20:00Z..2011-07-14T07:00Z` 12.45-day outage (`bar 307` in slice), `[307..507]` produce `0` features (`first_post_gap_valid = 508`), and signals `[302..306]` whose forward horizon reaches bar `307` are absent (`[]`). Replaying `2011-07-20T12:00Z` with future bars removed matches full history identically.
3. **Uninterrupted Continuity (`Period C`):** `880` bars with `0` discontinuities emit `680` (`880 - 200` warmup) valid features and `860` (`880 - 20` warmup/horizon) settled labels with bit-identical prefix equivalence.
4. **Point-in-Time MTF Completion (`Period D`):**
   - At `2024-06-19T10:23:00+00:00`: `H1` `last_completed_candle = 09:00Z` (`available_at=10:00Z`), `H1` forming elapsed = `23.0` minutes; `H4` `last_completed_candle = 04:00Z` (`available_at=08:00Z`); `D1` `last_completed_candle = 2024-06-18T00:00Z` (`available_at=2024-06-19T00:00Z`).
   - Advancing `eval_dt` to `2024-06-19T12:00:00+00:00` promotes the `08:00..12:00` `H4` bar (`available_at=2024-06-19T12:00:00+00:00`) cleanly.
   - **Limitation Observed on `<1,440`-bar Early FX M1 Aggregation (`CASE_17`):** When reconstructing `D1` from `EURUSD M1` on `1999-01-04` (`734` M1 bars) via `MultiTimeframeEngine.aggregate_m1_to_timeframe`, the hard `len(bars) >= 1440` condition suppresses the closed `1999-01-04` `D1` candle (`0` bars returned), whereas `extract_from_aligned_bundles` reading Parquet `D1` retains `1999-01-04T00:00:00+00:00` as completed (`is_completed=True`).
5. **November 20–23 Endpoint Alignment (`Period E`):**
   - At `eval_dt = 2026-11-20T21:30:00+00:00` on `GBPUSD`: `H1` last completed is `20:00Z`, `H4` is `16:00Z`, `D1` is `Nov 19`, and `load_multi_timeframe_aligned("GBPUSD")` clamps higher timeframes from `Nov 23` back to `<= 2026-11-20T21:54:00+00:00`.
   - **Side-effect Observed on `AUDUSD` Aligned Load:** Calling `load_multi_timeframe_aligned("AUDUSD")` with default `timeframes` including `"D1"` uses native `AUDUSD D1` (`last_utc = 2026-11-22T00:00:00+00:00`), which pulls intraday timeframes `M1..H4` back from `Mon Nov 23` to `Fri Nov 20` (`M15_max=2026-11-20T21:45Z`). When calling `load_eligible_series` individually on `AUDUSD M15/D1` `track="derived"`, the unclosed Nov 23 tail bucket (`trimmed=1`) is explicitly stripped without disturbing Nov 23 completed `M5` or prior days.
