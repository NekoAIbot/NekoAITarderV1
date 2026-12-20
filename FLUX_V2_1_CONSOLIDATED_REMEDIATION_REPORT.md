# FLUX V2.1 — Consolidated Pre-Training Remediation Report (B1–B6)
**Instrument Scope:** `XAUUSD` First (Deriv MT5 Native Datasets `M1..D1`)  
**Completion Date:** `2026-11-28`  
**V1 Champion SHA256 (`models/flux_rf_barrier_v1.0.joblib`):** `FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A` (Unchanged)  
**Canonical Spec (`data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json`):** `FLUX_V2.1_ELIGIBILITY_SPEC_1.1` | SHA256 `9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863` | **`training_gate_status: LOCKED`**  
**`models/v2/` Contents:** `0` files (zero models trained or exported; zero packages installed; MT5/execution disabled)

---

## FINAL VERDICT: **`REMEDIATION PASS`**

All six verified defects (**B1–B6**) from [FLUX_V2_1_PRETRAINING_ADVERSARIAL_REVIEW.md](file:///C:/NekoProjects/NekoAITarderV1/FLUX_V2_1_PRETRAINING_ADVERSARIAL_REVIEW.md) have been resolved cleanly in source, notebook wiring, and regression tests (`90/90` V2 tests passing).  
**Important Gate Notice:** A `REMEDIATION PASS` confirms remediation and test readiness to request a separate training authorization only; it does **not** unlock `training_gate_status`, authorize training, fit models, or authorize live/demo/paper trading.

---

## 1. Blocker Resolution Matrix (B1–B6)

| Blocker | Severity | Status | Key Source Paths & Line References | New / Verified Regression Tests |
| :--- | :---: | :---: | :--- | :--- |
| **B1** — Target Semantics & MFE/MAE Contamination | **CRITICAL** | **RESOLVED** | [trading_styles.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/trading_styles.py#L240-L532), [label_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/label_engine.py#L63-L87), [label_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/label_engine.py#L549-L600) | `TestB1TargetSemanticsAndMfeBounds` (`test_b1_sub_cost_profitable_trades_preserve_direction_and_mask_opportunity`, `test_b1_mfe_and_mae_strictly_exit_bounded_plus_timeouts_and_gaps`), `test_scalping_rejects_sub_cost_expected_moves` |
| **B2** — Disconnected Training Pipeline & Notebook | **HIGH** | **RESOLVED** | [xauusd_experiment.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/xauusd_experiment.py#L269-L431), [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb) (Cells `0`, `5`, `7`, `11`, `16–17`) | `TestB2PipelineAndNotebookWiring` (`test_b2_dataset_fuses_mtf_conflict_missing_state_and_separated_targets`, `test_b2_colab_notebook_static_wiring_without_training`), `test_real_xauusd_h4_readiness_and_mtf_no_future_leakage` |
| **B3** — Unsafe `embargo_seconds=0` & 2,500-Bar Tail Evaluation | **HIGH** | **RESOLVED** | [strategy_tournament.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/strategy_tournament.py#L211-L260), [strategy_tournament.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/strategy_tournament.py#L427-L468), [xauusd_experiment.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/xauusd_experiment.py#L434-L633) | `test_b3_default_horizon_embargo_and_holdout_untouched` + full/extended `run_xauusd_readiness_diagnostics()` verification (`task-1553`) |
| **B4** — M1 Timeframe Mismatch, Discontinuity Regime & Dead Strategy | **HIGH** | **RESOLVED** | [strategies.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/strategies.py#L130-L434), [strategies.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/strategies.py#L634-L678), [trading_styles.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/trading_styles.py#L334-L382) | `test_b4_m1_short_horizon_discontinuity_reset_and_failed_breakout_trap` |
| **B5** — Static Spread Scalar & Cost Attribution | **MEDIUM** | **RESOLVED** | [label_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/label_engine.py#L44-L87), [label_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/label_engine.py#L448-L600), [trading_styles.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/trading_styles.py#L77-L162) | `test_b5_native_spread_fallback_cost_components_and_m5_extreme_spike` |
| **B6** — `V2InferenceEngine` `HOLD -> NO_TRADE` & PnL Consistency | **MEDIUM** | **RESOLVED** | [inference.py](file:///C:/NekoProjects/NekoAITarderV1/app/v2/inference.py#L145-L242) | `test_b6_inference_consistency_hold_no_trade_conflict_cost_and_valid_shadow`, plus all `tests/v2/test_inference.py` checks |

---

## 2. Before / After Defect Behaviour

### B1 — Target Semantics & Exit-Bounded MFE/MAE
- **Before:** `StyleTargetBuilder` set `direction_target = out.target if passes_hurdle else 0`, turning profitable sub-cost `TAKE_PROFIT` bars into class `0` identically to `STOP_LOSS` bars. Meanwhile `mfe_pips` and `mae_pips` scanned `[out.entry_bar : horizon_end + 1]` past early exits, attributing `+567.0` pips MFE to a bar-21 `STOP_LOSS`.
- **After:** `ModeTargetRecord` (`scripts/v2/trading_styles.py:240-332`) strictly separates:
  - `raw_direction` (`+1`/`-1`/`0`) and `direction_target` (`out.raw_direction_target`, unmasked market direction independent of costs/ATR hurdle),
  - `barrier_win_target` (`out.target`, cost-aware barrier win),
  - `passes_cost_hurdle` (`cost_eligibility_mask` bool),
  - `opportunity_state` (`OpportunityState`: `ELIGIBLE_WIN`, `ELIGIBLE_LOSS`, `SUB_COST_UNECONOMIC`, `UNAVAILABLE`), and `opportunity_target` (`Optional[int]`: `None` when `SUB_COST_UNECONOMIC`; `-1` in NumPy `y_opportunity` array so learners must filter by `cost_eligibility_mask`).
  - `mfe_pips` / `mae_pips` now scan strictly `[out.entry_bar : out.exit_bar + 1]` (`L451-L459`), completely isolated from post-exit prices while keeping `future_volatility_pips` over `[out.entry_bar : horizon_end + 1]`.

### B2 — Connected Training Pipeline & Notebook Wiring
- **Before:** `FLUX_V2_COLAB_GPU_TRAINING.ipynb` executed only legacy single-task `LONG` binary `build_research_dataset`. `prepare_xauusd_style_dataset` omitted `MultiTimeframeEngine` features, `xauusd_experiment.py` hardcoded `mtf_has_conflict=False`, and `RandomForest` / style-specific targets were disconnected.
- **After:**
  - `prepare_xauusd_style_dataset` (`scripts/v2/xauusd_experiment.py:269-407`) fuses `21` causal base features with `23` `MultiTimeframeEngine` point-in-time features (`44` total columns), computing `mtf_has_conflict` & `mtf_missing_mask` causally via `_compute_causal_mtf_matrix` (`L111-L243`) and keeping decoupled `strategy_signals` (`14–32` columns) separate from predictive `X`.
  - `_extract_latest_mtf_conflict` (`L410-L431`) replaces hardcoded `mtf_has_conflict=False` using `MultiTimeframeEngine.extract_from_aligned_bundles`.
  - [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb) wires `TradingStyle`, `build_v21_style_dataset`, `prepare_xauusd_style_dataset`, `run_v21_style_benchmark`, and `RandomForestClassifier`, preserves legacy `test_12`/`test_20` parity hooks, retains canonical pinned gate guards (`EligibilityEnforcer.assert_training_authorized`), and explicitly warns that **wiring != trained** while `LOCKED`.

### B3 — Full-History Walk-Forward Validation, Embargo & Untouched Holdout
- **Before:** `StrategyTournamentEvaluator.evaluate_style_tournament` defaulted `embargo_seconds=0`, `run_xauusd_readiness_diagnostics` inspected only trailing `2,500`-bar slices, and `test_idx` had no separated reporting.
- **After:**
  - `evaluate_style_tournament` (`scripts/v2/strategy_tournament.py:211-260`) sets `embargo_seconds: Optional[int] = None`, automatically resolving to `TF_SECONDS[primary_timeframe] * target_hold_bars` (`900s`, `7200s`, `21600s`, `86400s`) across every split boundary.
  - Reports explicitly distinguish **`walk_forward_validation`** (only source for strategy eligibility & OOS weights), **`test_split_evaluation`** (`used_for_selection=False`, evaluating frozen WF selections on purged `test_idx`), and **`untouched_holdout_metadata`** (`evaluated_for_selection_or_tuning=False`).
  - `run_xauusd_readiness_diagnostics` (`scripts/v2/xauusd_experiment.py:434-633`) evaluates **full `2011–2026` history** on `H1` (`93,144` bars) and `H4` (`25,167` bars) plus `50,000`-bar multi-month/multi-year spans on `M5` and `M15` alongside side-by-side `recent_2500_comparison`. Weak extended results remain visible with zero threshold manipulation.

### B4 — Short-Horizon M1 Alignment, Discontinuity Resets & `FAILED_BREAKOUT_REVERSAL`
- **Before:** `build_causal_market_arrays` fed `M5`/`M15` bars into `ShortHorizonIntelligenceEngine.compute_5min_retrospective_context`; `_classify_causal_regime` crossed discontinuities via raw indexing; rolling buffers did not reset after `!elig[i]`; and `FAILED_BREAKOUT_REVERSAL` checked `closes[i-1] > max(highs[i-20..i-1])` (impossible, producing `0` trades).
- **After:**
  - `_compute_m1_5min_context_array` (`scripts/v2/strategies.py:130-198`) strictly aligns trailing 5 completed 1-minute `M1` bars `[eval_ts - 300 .. eval_ts)` when `m1_bundle` is supplied (setting `short_horizon_source_tf="UNAVAILABLE"` and `0` signal otherwise; never feeding M5/M15 as M1!). Added `align_10min_prospective_targets_from_m1` (`L201-L254`) for exact `[eval_ts, eval_ts + 600)` M1 prospective alignment.
  - `_classify_causal_regime` (`scripts/v2/trading_styles.py:334-382`) and `build_causal_market_arrays` (`scripts/v2/strategies.py:257-434`) reset all rolling state on every `discontinuity` or `!eligible` boundary.
  - `_eval_failed_breakout_reversal` (`scripts/v2/strategies.py:634-678`) uses pre-`i-1` channel `swing_high_20_prev2` / `swing_low_20_prev2` (`[i-21..i-2]`) so both Long and Short traps trigger cleanly on synthetic controls and generate genuine OOS trades (`881` on M5, `1,122` on H1).

### B5 — Native Per-Bar Spreads, Conservative Fallback & Execution Realism Boundary
- **Before:** `StyleTargetBuilder` and `CausalLabelEngine` applied constant `spread_pips=25.0`, ignoring `bundle.spreads` (which reaches `2,143` pips on real `M5`), and blended slippage/commission cleanly less visibly.
- **After:**
  - `CausalLabelEngine` (`scripts/v2/label_engine.py:44-87, 448-600`) consumes native entry-bar `bundle.spreads[i+1]` when `use_native_spreads=True` and falls back explicitly to conservative `fallback_spread_pips=35.0` (>= `25.0` baseline) when missing/non-positive/NaN (`used_fallback_spread=True`).
  - Separates `spread_cost_pips`, `slippage_cost_pips`, `commission_cost_pips`, `financing_cost_pips`, and `assumed_latency_ms` on `TradeOutcome` & `ModeTargetRecord`.
  - Preserves explicit `OHLC_CANDLE_RESEARCH_NOT_TICK_VALIDATED` status and the `~2h 01m` (`50,000` ticks on `2026-11-13`) `xauusd_ticks_raw.parquet` limitation (`scripts/v2/trading_styles.py:104-108`). Extreme `M5` spread outliers (`2,143` pips) force scalping `passes_cost_hurdle=False` -> `NO_TRADE`.

### B6 — Inference Output Consistency (`app/v2/inference.py`)
- **Before:** `predict()` attached non-zero heuristic `expected_pnl_pips` on `HOLD`; `predict_with_style_decision()` returned `action="NO_TRADE"` with `expected_pnl_pips=+50.0` when `base.action == "HOLD"` vs a `BUY` strategy decision.
- **After (`app/v2/inference.py:145-242`):**
  - `predict()` outputs `expected_pnl_pips=0.0` on `HOLD`.
  - `predict_with_style_decision()` routes all rejection paths (`FEATURE_ERROR`, `REJECTED_COST_HURDLE`, `REJECTED_MULTI_STRATEGY_GATE`, `HOLD -> REJECTED_LOW_PROB`, `REJECTED_DIRECTION_CONFLICT`) through `_rejected(...)` enforcing `expected_pnl_pips=0.0`, `confidence_score=0.0`, and `action="NO_TRADE"`. `allow_mt5_execution` remains `False`.

---

## 3. Full-History / Extended-Span vs. Recent `2,500`-Bar XAUUSD Evidence (Read-Only, `task-1553`)

Command executed: `.\.venv\Scripts\python.exe -u -c "... run_xauusd_readiness_diagnostics(verify_checksum=True)"` (`LOCKED` gate, `native` verified tracks):

| Trading Style (TF) | Span Audited | Emp. Costs (`mean_total`, `med_sp`, `max_sp`, `fallback_cnt`) | Recent `2,500`-Bar Tail (WF) | Extended / Full Span Walk-Forward Validation | Separate `Test` Split (`used_for_selection=False`) | Untouched Holdout Quarantined |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| **SCALPING** (`M5`, `900s` embargo) | `50,000` bars (`2026-03-10`–`2026-11-20`) | `32.53`p, `15.0`p med, `310.0`p max, `0` fallback (`150ms`) | **`3`** eligible (`RANGE_BOUNDARY_REJECTION` `+117.22`p, `PF 2.48`; `INDEP_SHORT` `PF 1.842`) | **`0` eligible (`NO_TRADE`)**. `XAUUSD_ASIAN_SWEEP`: `n=366`, `-11.70`p (`cost=23.18`), `PF 0.948`, `WF 0.25`; `FAILED_BREAKOUT_REVERSAL`: `n=881`, `-33.69`p (`PF 0.846`) | `7,492` bars. `STRUCTURE_BOS`: `n=22`, `+60.26`p (`PF 1.32`); `XAUUSD_ASIAN_SWEEP`: `n=56`, `-4.04`p (`PF 0.981`) | `7,498` bars (`2026-10-14`–`2026-11-20`), untouched |
| **INTRADAY** (`M15`, `7200s` embargo) | `50,000` bars (`2024-10-08`–`2026-11-20`) | `27.36`p, `14.0`p med, `480.0`p max, `371` fallback (`250ms`) | **`4`** eligible (`VOL_EXPANSION_BREAK` `+350.95`p, `PF 1.961`, `WF 0.75`) | **`5`** eligible: `COMPRESSION_BREAKOUT` (`n=611`, `+106.72`p, `PF 1.278`, `WF 0.50`), `SMC_SWEEP_LONG` (`n=394`, `+102.23`p, `PF 1.26`), `STRUCTURE_CHOCH_SHORT` (`n=798`, `+81.00`p, `PF 1.182`), `XAUUSD_ASIAN_SWEEP` (`n=386`, `+46.49`p), `STRUCTURE_BOS_LONG` (`n=1,742`, `+15.08`p) | `7,476` bars. `COMPRESSION_BREAKOUT` held positive (`n=129`, `+47.53`p, `PF 1.11`, `cost=33.03`); `SMC_SWEEP_LONG` (`-153.84`p, `PF 0.738`) & `CHOCH_SHORT` (`-96.92`p, `PF 0.823`) failed Test | `7,490` bars (`2026-07-30`–`2026-11-20`), untouched |
| **SHORT_HOLD** (`H1`, `21600s` embargo) | **FULL `93,144` bars** (`2011-01-02`–`2026-11-20`) | `43.52`p, `24.0`p med, `450.0`p max, `16,546` fallback (`300ms`) | **`2`** eligible (`VOL_EXPANSION_BREAK` `+386.63`p, `PF 1.501`) | **`0` eligible (`NO_TRADE`)**. `INDEP_SHORT`: `n=1,196`, `-22.26`p (`cost=36.03`), `PF 0.897`, `WF 0.25`; `COMPRESSION_BREAKOUT`: `n=1,249`, `-25.00`p (`PF 0.885`); `FAILED_BREAKOUT_REVERSAL`: `n=1,122`, `-36.71`p | `13,392` bars. `INDEP_SHORT`: `n=18`, `-100.42`p (`PF 0.693`); others `0` trades (disabled by WF regimes) | `13,400` bars (`2024-09-17`–`2026-11-20`), untouched |
| **LONG_HOLD** (`H4`, `86400s` embargo) | **FULL `25,167` bars** (`2011-01-02`–`2026-11-20`) | `57.87`p, `24.0`p med, `220.0`p max, `5,363` fallback (`300ms`) | **`3`** eligible (`COMPRESSION_BREAKOUT` `+1312.14`p, `PF 1.85`, `WF 1.0`) | **`1`** eligible: `COMPRESSION_BREAKOUT` (`n=316`, `+46.28`p, `cost=51.14`, `PF 1.111`, `dd=16,925.68`p, `WF 0.50`). `VOL_EXPANSION_BREAK` (`-3.45`p) & `BOS_LONG` (`-10.83`p) failed. | `3,654` bars. `COMPRESSION_BREAKOUT` held positive (`n=40`, `+68.71`p, `PF 1.148`, `WR 0.375`, `dd=8,095.6`p); `INDEP_SHORT`: `n=102`, `-300.48`p (`PF 0.531`) | `3,664` bars (`2024-09-13`–`2026-11-19`), untouched |

- **`AUTO` Latest Recommendation (`2026-11-20`):** `NO_TRADE` (`AUTO NO_TRADE: no trading style met OOS stability, expectancy, and cost criteria`).
- **`MultiTimeframeEngine` Latest Snapshot (`2026-11-20`):** `has_conflict=True`, `conflict_type=COUNTER_TREND_PULLBACK`, `alignment_score=-0.1429`, `missing_timeframes=[]`.

---

## 4. Test Execution & Integrity Verification

### Complete V2 Test Suite (`task-1537`)
- **Command:** `.\.venv\Scripts\python.exe -m unittest discover -s tests/v2 -p "test_*.py"`
- **Result:** **`Ran 90 tests in 76.024s — OK`** (`72` original V2 tests + `18` tests in [test_multi_strategy_and_styles.py](file:///C:/NekoProjects/NekoAITarderV1/tests/v2/test_multi_strategy_and_styles.py) passing with zero skipped or weakened assertions).
- **Focused B1–B6 Verification Run (`task-1525` re-run after final test edit):** `.\.venv\Scripts\python.exe -m unittest tests/v2/test_multi_strategy_and_styles.py tests/v2/test_inference.py tests/v2/test_label_engine.py -v` -> **`Ran 31 tests in 4.156s — OK`**.

### V1, Gate & Repository Invariant Checks
- **V1 Tracked Files Modified (`git diff --name-only`):** `[]` (`0` tracked V1/repo files changed).
- **V1 Champion SHA256 (`models/flux_rf_barrier_v1.0.joblib`):** `FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A` (verified unchanged).
- **Canonical Spec SHA256 (`data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json`):** `9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863`, `training_gate_status: LOCKED`.
- **`models/v2/` Files Count:** `0` (no trained/exported V2 artifacts).

---

## 5. Complete Change Inventory (Modified & New V2 Files in Working Tree)

Using `git status -uall --short` alongside `git diff --name-only`:
- **Modified / Created During This Remediation (All Untracked V2 / Root Report Paths; `0` Tracked Files Altered):**
  - `scripts/v2/label_engine.py` — per-bar native spread + conservative fallback, separated cost components, pure raw directional attribution.
  - `scripts/v2/trading_styles.py` — B1 unmasked target separation, exit-bounded `[entry_bar : exit_bar + 1]` MFE/MAE, contiguous `_classify_causal_regime`, native spread & tick disclaimer integration.
  - `scripts/v2/strategies.py` — B4 real-`M1` 5m/10m short-horizon alignment (`align_10min_prospective_targets_from_m1`), discontinuity/ineligibility rolling resets, reachable `FAILED_BREAKOUT_REVERSAL`.
  - `scripts/v2/strategy_tournament.py` — B3 horizon-derived default embargo, separate frozen-selection `test_split_evaluation` & quarantined `untouched_holdout_metadata`.
  - `scripts/v2/xauusd_experiment.py` — B2/B3 causal MTF feature fusion, separated strategy signals & target arrays, full `H1`/`H4` & `50k` `M5`/`M15` + `2,500`-bar tail comparison harness.
  - `app/v2/inference.py` — B6 consistent `expected_pnl_pips=0.0` on `HOLD` & all `NO_TRADE` gates, `allow_mt5_execution=False`.
  - `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb` — B2 workflow wired to `TradingStyle`, `build_v21_style_dataset`, `MultiTimeframeEngine`, `StrategyRegistry`, and gated benchmark while preserving gate/parity test compatibility.
  - `tests/v2/test_multi_strategy_and_styles.py` — 18 total unit & adversarial B1–B6 regression tests.
  - `FLUX_V2_1_PRETRAINING_ADVERSARIAL_REVIEW.md` *(prior audit report)* & `FLUX_V2_1_CONSOLIDATED_REMEDIATION_REPORT.md` *(this report)*.
- **Unmodified V2 Working-Tree Modules Present Alongside:** `app/v2/user_control.py`, remaining `scripts/v2/*` (`11` acquisition/enforcer/pipeline/MTF/short-horizon files), remaining `tests/v2/*` (`9` test files), `data/v2/`, `models/v1/`, `scratch/`.

---

## 6. Remaining Limitations & Open Constraints

1. **Unverified Predictive ML Training:** Local `.venv` only contains `numpy 2.5.5` and `pyarrow 18.1.0` (`pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `torch` are not installed locally), and `training_gate_status` remains `LOCKED`. Thus `LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, and PyTorch `TCN` predictive AUC/expectancy have **not** been trained yet.
2. **Candle-Based Cost Realism vs. Tick Validation:** Historical tick sample (`data/v2/raw/xauusd_ticks_raw.parquet`) covers only `50,000` ticks (`~2h 01m` on `2026-11-13`). High-frequency latency, intrabar TP/SL sequence on ticks, and slippage remain modeled approximations on OHLC bars rather than tick-replayed fills.
3. **Full `M5`/`M15` 15-Year Strategy Coverage & Weak Baseline Strategy Edge:** Extended runs covered `50,000` bars for `M5` (~8 months) and `M15` (~2 years) and full `2011–2026` history for `H1` and `H4`. Raw rule-based strategies alone show weak/zero standalone OOS edge on `SCALPING` (`0` passing), `SHORT_HOLD` (`0` passing), and mixed `INTRADAY` Test generalization (`1` of `5` WF-selected strategies stayed positive in Test), confirming why **trained ML filtering / regime selection must be validated chronologically once training is authorized**.
