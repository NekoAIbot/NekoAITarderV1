# FLUX V2.1 — Historical Authenticity, Aggregation-Boundary Resolution & Research Eligibility Report

- **Generated (UTC):** `2026-11-25T18:44:39.309403+00:00`
- **Training Gate Status:** **LOCKED**
- **Machine-Readable Specification:** `research_eligibility_spec.json`
- **Coverage:** 42 complete datasets (`6 instruments × 7 timeframes`: `XAUUSD`, `EURUSD`, `GBPUSD`, `AUDUSD`, `USDCHF`, `USDJPY` × `M1..D1`).

> [!IMPORTANT]
> **Training Gate Decision: LOCKED.** Two targeted local pagination-seam drops (`USDCHF M1 2002-07-01..07` and `EURUSD M15/H1/H4/D1 2009-04-01`) have been proven recoverable on the Deriv MT5 server and are reported separately below prior to any recovery write, and downstream data loaders must wire the JSON eligibility masks before training begins.

---

## 1. Taxonomy & Usability Definitions

| Label | Meaning |
|---|---|
| `GENUINE_INTRADAY` | Authentic continuous sub-daily observations aggregated from live tick activity. |
| `DAILY_RESOLUTION_BACKFILL` | Pre-1999 FX records stamped once daily (`22:00` UTC / `20:00` H4) containing verbatim D1 OHLCV; **excluded from intraday research**. |
| `GENUINE_DAILY` | Valid D1 OHLC bars representing true daily trading dispersion (excludes 1971–1986 USDCHF/USDJPY & 1971–1988 EURUSD flat close-only/mixed fixes). |
| `SPARSE_INTRADAY` | Authentic early electronic ticks with depressed liquidity/high zero-range rate (FX `1999–2000`; AUDUSD through `2002`) or thin flat maintenance ticks (`XAUUSD` `2013-06-10..12`, 5 flat D1 bars). |
| `INCOMPLETE_BUCKET` | Partial right-edge derived bar built when `M1` ended before bucket close (`AUDUSD`, `USDJPY`, `USDCHF` on `2026-11-23`). Must be trimmed. |
| `MISSING_INTERVAL` | Documented absent trading window (`USDCHF M1 2002-07`, `EURUSD native 2009-04-01`, `XAUUSD` broker outages). |
| `UNRESOLVED` | Reserved for unexplained anomalies. **Zero unexplained discrepancies remain** (root causes proven for 100% of anomalies); two recoverable local seam drops await authorized patch. |

---

## 2. Aggregation-Boundary Discrepancy Resolutions (A–E)

### A. `AUDUSD` — November 23, 2026 (Derived-Only Tail)
- **M1 Cutoff:** `2026-11-23T15:34:00+00:00` (`O=0.66383, H=0.66383, L=0.66351, C=0.66354, V=182`).
- **`M5 15:30`:** **5/5** M1 constituent bars (`15:30..15:34`) — **complete** and matches native `100%` (`[0.66342, 0.66403, 0.66338, 0.66354, 898]`).
- **Derived-only `INCOMPLETE_BUCKET` bars (must trim):**
  - `M15 [15:30..15:45)`: **5/15** M1 bars (`0.66342 / 0.66403 / 0.66338 / 0.66354, vol=898`, `native=absent`).
  - `M30 [15:30..16:00)`: **5/30** M1 bars (`0.66342 / 0.66403 / 0.66338 / 0.66354, vol=898`, `native=absent`).
  - `H1 [15:00..16:00)`: **35/60** M1 bars (`0.66390 / 0.66403 / 0.66231 / 0.66354, vol=6613`, `native=absent`).
  - `H4 [12:00..16:00)`: **215/240** M1 bars (`0.66320 / 0.66584 / 0.65977 / 0.66354, vol=36884`, `native=absent`).
  - `D1 [00:00..24:00)`: **935/1440** M1 bars (`0.66406 / 0.66584 / 0.65977 / 0.66354, vol=88032`, `native=absent`).

### B. `USDJPY` — November 23, 2026 (Derived-Only Tail)
- **M1 Cutoff:** `2026-11-23T20:27:00+00:00` (`O=158.948, H=158.958, L=158.947, C=158.952, V=92`).
- **All 6 derived-only bars (`M5..D1`) are `INCOMPLETE_BUCKET` partial buckets (`native=absent`):**
  - `M5 [20:25..20:30)`: **3/5** M1 bars (`158.956 / 158.962 / 158.941 / 158.952, vol=296`).
  - `M15 [20:15..20:30)`: **13/15** M1 bars (`158.926 / 158.962 / 158.918 / 158.952, vol=1120`).
  - `M30 [20:00..20:30)`: **28/30** M1 bars (`158.948 / 158.976 / 158.872 / 158.952, vol=2911`).
  - `H1 [20:00..21:00)`: **28/60** M1 bars (identical OHLCV `158.948 / 158.976 / 158.872 / 158.952, vol=2911`).
  - `H4 [20:00..24:00)`: **28/240** M1 bars (identical OHLCV `158.948 / 158.976 / 158.872 / 158.952, vol=2911`).
  - `D1 [00:00..24:00)`: **1228/1440** M1 bars (`158.939 / 159.502 / 158.794 / 158.952, vol=162951`).
- **Resolution:** Trim all 6 partial right-edge derived bars before training.

### C. `USDCHF` — November 23, 2026 (5 Native-vs-Derived Discrepancies)
- **Cause:** Snapshot acquisition cutoff asymmetry (`M1` ended `2026-11-23T15:36:00+00:00`; native `M5..H4` continued through `16:00..19:30` UTC). **Zero aggregation errors.**
- Every single one of the 5 disagreeing buckets has identical `open` price between native and derived, with native holding full closed-bucket OHLCV and derived holding partial M1 counts:
  - `M5 15:35`: Derived **2/5** M1 bars `[0.84234, 0.84249, 0.84226, 0.84235, 261]` vs Native `[0.84234, 0.84262, 0.84225, 0.84239, 677]`.
  - `M15 15:30`: Derived **7/15** M1 bars `[0.84278, 0.84278, 0.84207, 0.84235, 1057]` vs Native `[0.84278, 0.84278, 0.84181, 0.84195, 2162]`.
  - `M30 15:30`: Derived **7/30** M1 bars `[0.84278, 0.84278, 0.84207, 0.84235, 1057]` vs Native `[0.84278, 0.84405, 0.84174, 0.84389, 4759]`.
  - `H1 15:00`: Derived **37/60** M1 bars `[0.84192, 0.84361, 0.84170, 0.84235, 5442]` vs Native `[0.84192, 0.84405, 0.84170, 0.84389, 9144]`.
  - `H4 12:00`: Derived **217/240** M1 bars `[0.83876, 0.84361, 0.83777, 0.84235, 31598]` vs Native `[0.83876, 0.84405, 0.83777, 0.84389, 35300]`.
- **Resolution:** Prefer **native** `USDCHF M5..H4` (complete buckets); trim derived at `< 2026-11-23T15:00` if derived is used.

### D. `GBPUSD` — November 20–23, 2026 (Native-Only Tail)
- **Cause:** `M1` ended cleanly at Friday market close `2026-11-20T21:54:00+00:00`; native `M5..D1` ran later after Sunday reopen through Monday `2026-11-23T15:20:00+00:00` (`D1 2026-11-22`).
- **Overlap Parity:** **100.0%** exact match (`discrepant=0`) across every single overlapping bar. Native-only counts (`M5=207, M15=69, M30=34, H1=17, H4=4, D1=1`) reflect valid Sunday/Monday session bars only.
- **Resolution:** Align multi-TF GBPUSD research horizon to `<= 2026-11-20T21:54:00+00:00` whenever M1 alignment is required.

### E. `EURUSD` — April 1, 2009 (Missing Native `M15/H1/H4/D1`)
- **Evidence in Local Parquet:** On Wednesday `2009-04-01`, native `M1` (`1,414` bars, `00:00..23:59`), native `M5` (`285` bars), and native `M30` (`48` bars) are present and 100% continuous (`2009-04-01T00:00` M1 open=`1.32561` -> `2009-04-01T23:59` close=`1.32412`), whereas native `M15`, `H1`, `H4`, and `D1` contain `0` bars (`2009-03-31` jumps directly to `2009-04-02`).
- **Evidence on Deriv MT5 Server (Read-Only Probe):** `mt5.copy_rates_range('EURUSD', ..., 2009-04-01)` returned **`96 M15`, `24 H1`, `6 H4`, and `1 D1` bars** — proving 100% that the market traded normally and native Parquet dropped one day at a pagination chunk seam.
- **Derived Coverage:** `complete_derived_from_M1` already contains exact `96 M15`, `24 H1`, `6 H4`, and `1 D1` (`[1.32561, 1.32855, 1.31661, 1.32412, vol=49208]`) built directly from the `1,414` M1 ticks.
- **Resolution:** Use `complete_derived_from_M1` for continuous `EURUSD` higher-TF pipelines OR perform targeted recovery of the native `2009-04-01` seam bars once authorized.

---

## 3. Genuine Historical Gaps, Recoverability & Invalidation Protocol

### A. Proven-Recoverable Local Seam Drops (Reported Separately Before Acquisition)
1. **`USDCHF M1` (`2002-07-01T00:00` .. `2002-07-07T23:59` UTC):** Missing `7.0d` in `usdchf_m1_complete.parquet` (`2002-06-30T23:59` -> `2002-07-08T00:00`). Native `M5..D1` have full week coverage (`1,423 M5`, `478 M15`, `240 M30`, `120 H1`, `31 H4`, `6 D1` `nat_only` vs derived). Read-only MT5 probe returned **`6,863` live M1 bars** on Deriv server.
2. **`EURUSD` native `M15, H1, H4, D1` (`2009-04-01` UTC):** Missing `96 M15`, `24 H1`, `6 H4`, `1 D1` bars in `complete_native`. Read-only MT5 probe confirmed **`96 / 24 / 6 / 1` bars** on Deriv server (and `complete_derived_from_M1` already matches them from `1,414` native M1 ticks).

### B. Unrecoverable Broker Outages & Thin-Feed Intervals (`XAUUSD`)
- All 5 genuine FX `GENUINE_INTRADAY` M1 histories (except the recoverable `USDCHF` 2002 seam) have **`0` internal gaps `> 3.5 days`** across 27+ years (`1999–2026`), and FX `D1` has only two `4.0d` Christmas holiday weekends (`2017-12-22..26` and `2022-12-23..27`).
- `XAUUSD` (`2011–2026`) has **6 unrecoverable internal broker outages `> 3.5d`** (`MT5 server returns 0 bars` on 2011-07 and 2017-09 probes, plus `3` single-tick bars on 2013-06-10..12):
  1. `2011-07-01T20:59:00Z` -> `2011-07-14T07:43:00Z` (`12.45d`, `0` MT5 bars).
  2. `2013-06-06T22:00:00Z` -> `2013-06-10T22:00:00Z` (`4.00d`), followed by `2013-06-10/11/12` (`1` flat `vol=1` bar/day).
  3. `2013-06-26T20:59:00Z` -> `2013-06-30T22:00:00Z` (`4.04d`).
  4. `2017-07-26T19:00:00Z` -> `2017-07-30T23:01:00Z` (`4.17d`).
  5. `2017-09-20T19:01:00Z` -> `2017-09-24T23:00:00Z` (`4.17d`).
  6. `2017-09-26T17:35:00Z` -> `2017-10-01T23:01:00Z` (`5.23d`, `0` MT5 bars).
- Plus 5 flat `vol=1` `XAUUSD D1` bars (`2013-06-10/11/12`, `2014-01-12`, `2021-12-24`) and 1 Saturday `USDCHF D1` anomaly (`2009-10-31`, `vol=1`).

### C. Mandatory No-Fabrication & Window-Invalidation Rules
1. **No Price Fabrication:** Never forward-fill, interpolate, or synthesize missing OHLCV bars.
2. **Feature-Window Invalidation:** Any rolling feature window intersecting an active-session discontinuity (`>3.5d` calendar or `>60m` mid-session drop) MUST be reset / masked `NaN` until warm-up completes.
3. **Label-Window Invalidation:** Any forward return or triple-barrier horizon `[t, t+H]` crossing a documented `MISSING_INTERVAL` or extending into an `INCOMPLETE_BUCKET` tail MUST be dropped from training/evaluation targets.
4. **Trade Simulation Segmentation:** Split continuous evaluation across multi-day `XAUUSD` broker outages (no simulated limit/SL triggers inside non-existent broker quotes).

---

## 4. Per-Instrument & Timeframe Research Eligibility Summary (All 42 Datasets)

| Symbol | TF | Rows (Nat) | Span (UTC) | Excluded Pre-History / Anomalies | Eligible Intraday / Daily Research Span | Policy & Status |
|---|---|---:|---|---|---|---|
| `XAUUSD` | `M1` | 5,530,422 | `2011-01-02..2026-11-20` | `SPARSE_INTRADAY` (`2013-06-10..2013-06-10`); `SPARSE_INTRADAY` (`2013-06-11..2013-06-11`) (+3 more) | `intraday_research`: `2011-01-02..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `XAUUSD` | `M5` | 1,109,565 | `2011-01-02..2026-11-20` | `SPARSE_INTRADAY` (`2013-06-10..2013-06-10`); `SPARSE_INTRADAY` (`2013-06-11..2013-06-11`) (+3 more) | `intraday_research`: `2011-01-02..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `XAUUSD` | `M15` | 370,593 | `2011-01-02..2026-11-20` | `SPARSE_INTRADAY` (`2013-06-10..2013-06-10`); `SPARSE_INTRADAY` (`2013-06-11..2013-06-11`) (+3 more) | `intraday_research`: `2011-01-02..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=processed_native_or_complete_derived_equivalent`) |
| `XAUUSD` | `M30` | 185,762 | `2011-01-02..2026-11-20` | `SPARSE_INTRADAY` (`2013-06-10..2013-06-10`); `SPARSE_INTRADAY` (`2013-06-11..2013-06-11`) (+3 more) | `intraday_research`: `2011-01-02..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=processed_native_or_complete_derived_equivalent`) |
| `XAUUSD` | `H1` | 93,144 | `2011-01-02..2026-11-20` | `SPARSE_INTRADAY` (`2013-06-10..2013-06-10`); `SPARSE_INTRADAY` (`2013-06-11..2013-06-11`) (+3 more) | `intraday_research`: `2011-01-02..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=processed_native_or_complete_derived_equivalent`) |
| `XAUUSD` | `H4` | 25,167 | `2011-01-02..2026-11-20` | `SPARSE_INTRADAY` (`2013-06-10..2013-06-10`); `SPARSE_INTRADAY` (`2013-06-11..2013-06-11`) (+3 more) | `intraday_research`: `2011-01-02..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=processed_native_or_complete_derived_equivalent`) |
| `XAUUSD` | `D1` | 4,904 | `2011-01-02..2026-11-20` | `SPARSE_INTRADAY` (`2013-06-10..2013-06-10`); `SPARSE_INTRADAY` (`2013-06-11..2013-06-11`) (+3 more) | `daily_research`: `2011-01-02..2026-11-20` | `USABLE_DAILY_HISTORY_ONLY` (`src=processed_native_or_complete_derived_equivalent`) |
| `EURUSD` | `M1` | 10,104,932 | `1971-01-03..2026-11-20` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `EURUSD` | `M5` | 2,074,140 | `1971-01-03..2026-11-20` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=complete_derived_from_M1`) |
| `EURUSD` | `M15` | 698,359 | `1971-01-03..2026-11-20` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-20` | `USABLE_WITH_DERIVED_FILL_OR_GAP_EXCLUSION` (`src=complete_derived_from_M1`) |
| `EURUSD` | `M30` | 353,128 | `1971-01-03..2026-11-20` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=complete_derived_from_M1`) |
| `EURUSD` | `H1` | 180,285 | `1971-01-03..2026-11-20` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-20` | `USABLE_WITH_DERIVED_FILL_OR_GAP_EXCLUSION` (`src=complete_derived_from_M1`) |
| `EURUSD` | `H4` | 52,012 | `1971-01-03..2026-11-20` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-20` | `USABLE_WITH_DERIVED_FILL_OR_GAP_EXCLUSION` (`src=complete_derived_from_M1`) |
| `EURUSD` | `D1` | 15,857 | `1971-01-03..2026-11-20` | `SPARSE_INTRADAY` (`1971-01-03..1988-12-31`); `SPARSE_INTRADAY` (`1989-01-08..1989-01-08`) (+9 more) | `daily_research`: `1989-01-01..2026-11-20` | `USABLE_WITH_DERIVED_FILL_OR_GAP_EXCLUSION` (`src=complete_derived_from_M1`) |
| `GBPUSD` | `M1` | 9,953,617 | `1993-05-11..2026-11-20` | `DAILY_RESOLUTION_BACKFILL` (`1993-05-11..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-20` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `GBPUSD` | `M5` | 2,061,319 | `1993-05-11..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-05-11..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_aligned_to_2026-11-20T21:54:00Z_for_multi_tf_or_native_full_for_single_tf`) |
| `GBPUSD` | `M15` | 691,952 | `1993-05-11..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-05-11..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_aligned_to_2026-11-20T21:54:00Z_for_multi_tf_or_native_full_for_single_tf`) |
| `GBPUSD` | `M30` | 347,201 | `1993-05-11..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-05-11..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_aligned_to_2026-11-20T21:54:00Z_for_multi_tf_or_native_full_for_single_tf`) |
| `GBPUSD` | `H1` | 174,552 | `1993-05-11..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-05-11..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_aligned_to_2026-11-20T21:54:00Z_for_multi_tf_or_native_full_for_single_tf`) |
| `GBPUSD` | `H4` | 46,319 | `1993-05-11..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-05-11..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-20`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_aligned_to_2026-11-20T21:54:00Z_for_multi_tf_or_native_full_for_single_tf`) |
| `GBPUSD` | `D1` | 10,166 | `1993-05-11..2026-11-22` | `SPARSE_INTRADAY` (`2000-12-31..2000-12-31`) | `daily_research`: `1993-05-11..2026-11-22` | `USABLE_DAILY_HISTORY_ONLY` (`src=native_aligned_to_2026-11-20T21:54:00Z_for_multi_tf_or_native_full_for_single_tf`) |
| `AUDUSD` | `M1` | 9,711,016 | `1993-04-26..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-04-26..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2003-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `AUDUSD` | `M5` | 2,055,024 | `1993-04-26..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-04-26..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2003-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `AUDUSD` | `M15` | 691,732 | `1993-04-26..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-04-26..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2003-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `AUDUSD` | `M30` | 347,183 | `1993-04-26..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-04-26..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2003-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `AUDUSD` | `H1` | 174,555 | `1993-04-26..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-04-26..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2003-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `AUDUSD` | `H4` | 46,331 | `1993-04-26..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1993-04-26..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2003-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `AUDUSD` | `D1` | 10,176 | `1993-04-26..2026-11-22` | None | `daily_research`: `1993-04-26..2026-11-22` | `USABLE_DAILY_HISTORY_ONLY` (`src=native_or_trimmed_derived`) |
| `USDCHF` | `M1` | 9,976,382 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `CONDITIONAL_USABLE_WITH_GAP_EXCLUSION_OR_RECOVERY` (`src=native`) |
| `USDCHF` | `M5` | 2,066,988 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `USDCHF` | `M15` | 697,491 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `USDCHF` | `M30` | 352,826 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `USDCHF` | `H1` | 180,191 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `USDCHF` | `H4` | 51,975 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `USDCHF` | `D1` | 15,820 | `1971-01-03..2026-11-22` | `SPARSE_INTRADAY` (`1971-01-03..1986-12-31`); `SPARSE_INTRADAY` (`1987-01-22..1987-01-22`) (+5 more) | `daily_research`: `1987-01-01..2026-11-22` | `USABLE_DAILY_HISTORY_ONLY` (`src=native`) |
| `USDJPY` | `M1` | 10,067,300 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native`) |
| `USDJPY` | `M5` | 2,073,145 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `USDJPY` | `M15` | 698,016 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `USDJPY` | `M30` | 352,931 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `USDJPY` | `H1` | 180,241 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `USDJPY` | `H4` | 52,023 | `1971-01-03..2026-11-23` | `DAILY_RESOLUTION_BACKFILL` (`1971-01-03..1998-12-30`) | `intraday_research_all_genuine`: `1999-01-04..2026-11-23`; `high_liquidity_modern_intraday`: `2001-01-01..2026-11-23` | `USABLE_INTRADAY_HISTORY` (`src=native_or_trimmed_derived`) |
| `USDJPY` | `D1` | 15,862 | `1971-01-03..2026-11-22` | `SPARSE_INTRADAY` (`1971-01-03..1986-12-31`); `SPARSE_INTRADAY` (`1987-01-22..1987-01-22`) (+8 more) | `daily_research`: `1987-01-01..2026-11-22` | `USABLE_DAILY_HISTORY_ONLY` (`src=native_or_trimmed_derived`) |

---

## 5. Regime Breakdown Reference

- **Pre-1999 FX `M1..H4` Backfill (`<= 1998-12-30`):** Exactly `7,161` bars (`EURUSD`), `1,469` (`GBPUSD`), `1,479` (`AUDUSD`), `7,120` (`USDCHF`), `7,164` (`USDJPY`) copied 1-to-1 from `D1` at `22:00` (`20:00` H4). **Strictly excluded from intraday modeling.**
- **Early Intraday Transition (`1999-01-04 .. 2000-12-31`, `AUDUSD` through `2002-12-31`):** Genuine intraday ticks (`SPARSE_INTRADAY`) with M1 median volume `2–6` ticks/bar and `12%–44.4%` zero-range M1 bars (`AUDUSD 1999: 44.4%`, `2000: 34.2%`, `2002: 17.5%`). Recommend `>= 2001-01-01` (or `>= 2003-01-01` for `AUDUSD`) as primary dense intraday baseline, or `>= 1999-01-04` with explicit volatility/liquidity regime normalization.
- **Legacy FX `D1` Eras (`1971–1998`):**
  - `USDCHF D1`: `1971–1986` (`4,003` bars) 100% flat `O=H=L=C, vol=1`; genuine `D1` starts `1987-01-01` (`3,117` bars `1987–1998` Sun–Thu + `8,700` `1999–2026` Sun–Fri; exclude `2009-10-31` Sat).
  - `USDJPY D1`: `1971–1986` (`4,011/4,038` bars) flat `vol=1`; genuine `D1` starts `1987-01-01` (`3,126` `1987–1998` + `8,698` `1999–2026`).
  - `EURUSD D1`: `1971–1972` (`419/496` flat `vol=1`), `1973–1988` (`581/4,072` flat); genuine `D1` starts `1989-01-01` (`2,593` `1989–1998` + `8,696` `1999–2026`; post-Euro launch `>= 1999-01-03`).
  - `GBPUSD D1` & `AUDUSD D1`: Clean genuine `D1` throughout (`1993-05-11` / `1993-04-26` -> `2026-11-22`), with `Sun–Thu` (`1993–1998`) shifting to `Sun–Fri` UTC dates (`1999+`).
