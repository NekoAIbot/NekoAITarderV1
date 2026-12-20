# FLUX V2.1 — Pre-Training Adversarial Review
**Scope:** XAUUSD First | Strictly Read-Only Audit | No Training or Execution Authorization  
**Review Date:** `2026-11-27`  
**Canonical Spec:** `data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` (`FLUX_V2.1_ELIGIBILITY_SPEC_1.1`, SHA256 `9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863`, `training_gate_status: LOCKED`)  
**V1 Champion Artifact:** `models/flux_rf_barrier_v1.0.joblib` (SHA256 `FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A`, untouched)

---

## FINAL VERDICT: `FAIL`

**Do not request explicit authorization to unlock `training_gate_status`, and do not start model training yet.**

While safety boundaries (`LOCKED` training gate, V1 immutability, empty `models/v2/`, `allow_mt5_execution = False`, disjoint purged split math, and `82/82` passing unit/adversarial tests) verified cleanly, adversarial inspection and reproduction runs uncovered **fundamental correctness defects** in target construction, causal/timeframe alignment, strategy reachability, full-history empirical generalization, scalping cost realism, and training-notebook wiring that would invalidate trained models if left unresolved.

A remediation pass resolving Blockers **B1–B4** is required before requesting authorization for the first controlled XAUUSD experiment.

---

## Ranked Blockers by Severity

| Rank | Severity | Blocker | Exact Location | Reproducible Impact |
| :---: | :---: | :--- | :--- | :--- |
| **B1** | **CRITICAL** | **Target Semantic Conflation & Post-Exit MFE Contamination** | `scripts/v2/trading_styles.py:364-383` | Winning `TAKE_PROFIT` bars below the cost hurdle (`+66.4` pips net) are relabeled `direction_target = 0` identically to losing `STOP_LOSS` bars; stopped-out trades scan post-exit bars up to `horizon_end` and record false `+567.0`-pip MFE on `-116.0`-pip `SL` losses. |
| **B2** | **HIGH** | **Training Pipeline Disconnection (`Colab Notebook` & `xauusd_experiment.py`)** | `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb:177-241, 372-460`; `scripts/v2/xauusd_experiment.py:38, 125-193, 288, 343-375` | Colab notebook is still wired only to legacy single-task `LONG` binary `build_research_dataset` (21 single-TF features, no style separation, no Random Forest/TCN execution). `prepare_xauusd_style_dataset` omits `MultiTimeframeEngine` features, `xauusd_experiment.py` hardcodes `mtf_has_conflict=False`, and `run_xauusd_authorized_model_benchmark` trains only `y_direction`. |
| **B3** | **HIGH** | **2,500-Bar Tail Optimism Fails Larger/Full History Checks (`SCALPING = 0` Eligible OOS)** | `scripts/v2/xauusd_experiment.py:198, 242`; `scripts/v2/strategy_tournament.py:215` | Trailing `2,500`-bar tail checks showed 4 winning `SCALPING` strategies (`PF 2.393`) and 3 winning `LONG_HOLD` strategies (`PF 1.848`). Over `25,000` M5 bars, **`0` `SCALPING` strategies pass** (`RANGE_BOUNDARY_REJECTION` drops to `-40.54` pips, `PF 0.773`); over full 2011–2026 H4 (`24,424` bars), only 1 marginal strategy survives (`+43.75` pips, `PF 1.105`). Also `evaluate_style_tournament` defaults to `embargo_seconds=0` when called from `run_xauusd_readiness_diagnostics:267`. |
| **B4** | **HIGH** | **Timeframe Mismatch in Short-Horizon Context & Unreachable Breakout Trap Strategy** | `scripts/v2/strategies.py:240-248, 456-468`; `scripts/v2/trading_styles.py:273-299` | `build_causal_market_arrays` feeds `M5`/`M15` bars into `ShortHorizonIntelligenceEngine.compute_5min_retrospective_context` (which treats inputs as `M1` bars); `_classify_causal_regime` reads raw `[signal_bar-20..signal_bar]` across discontinuities; `FAILED_BREAKOUT_REVERSAL` compares `closes[i-1]` against `swing_high_20_prev[i]`/`swing_low_20_prev[i]` (`[i-20..i-1]`), which is mathematically impossible (`0` trades across all runs). |
| **B5** | **MEDIUM** | **Static Spread Scalar & Minimal Tick Coverage for Scalping** | `scripts/v2/trading_styles.py:146-148`; `scripts/v2/label_engine.py:410`; `data/v2/raw/xauusd_ticks_raw.parquet` | `SCALPING` fixes `spread_pips=25.0`, ignoring `bundle.spreads` from native `xauusd_m5_complete.parquet` (observed `p50=15`, `p90=40`, `max=2,143` pips) and `xauusd_m1_complete.parquet` (`max=3,930` pips). Available historical tick data is only `50,000` ticks across `2h 00m 44s` on `2026-11-13`. |
| **B6** | **MEDIUM** | **`V2InferenceEngine` Residual Shadow Output Inconsistency** | `app/v2/inference.py:111-170, 220-233` | Direct `predict()` exposes a dry-run heuristic unconnected to styles/`LOCKED` gate; `predict_with_style_decision()` forces `action="NO_TRADE"` on `base.action=="HOLD"` (`L220`) yet leaves `expected_pnl_pips=round(strat_ev, 2)` (`+50.0`) instead of `0.0` (`L226`). *(MT5 execution remains `False` at `L57`.)* |

---

## Detailed Verification of the 10 High-Risk Areas

### 1. Target Correctness (`scripts/v2/trading_styles.py`)
- **Verified Fact — False Directional Class Encoding (`L381-382`):**
  `StyleTargetBuilder.build_targets_from_bundle` computes `passes_hurdle = exp_cost_ratio >= self.profile.min_expected_move_to_cost_ratio` (`L379`) and assigns:
  ```python
  dir_target = out.target if passes_hurdle else 0
  ```
  - **Reproduced Evidence (`task-1397`):** Synthetic `XAUUSD M5` bar `40` with ATR `~62` pips (`>= min_volatility_pips=55`, `< cost_hurdle ~68.3`) produced:
    `AREA1_CONFLATION bar40: barrier= TP net_pnl_pips= 66.4 passes_hurdle= False direction_target= 0`
  - **Why this fails:** `direction_target = 0` conflates *directionally profitable TP moves* with *losses/timeouts (`SL`/`AMBIGUOUS`/negative `TIME`)*. `ModeTargetRecord` (`L247-270`) lacks independent `barrier_win_target`, raw directional sign (`+1`/`-1`/`0`), and `tradable_opportunity_target` fields.
- **Verified Fact — Post-Exit Excursion Contamination (`L364-374`):**
  `mfe_pips` and `mae_pips` scan `[out.entry_bar : horizon_end + 1]` where `horizon_end = min(len(closes) - 1, i + self.profile.target_hold_bars)`, instead of `[out.entry_bar : out.exit_bar + 1]`.
  - **Reproduced Evidence (`task-1397`):** Bar `20` triggered `STOP_LOSS` on `bar 21` (`hold_bars=1`, `net_pnl= -116.0` pips), followed by a bar-22 rally:
    `AREA1_POST_EXIT_MFE bar20: barrier= SL exit_bar= 21 hold_bars= 1 reported_mfe_pips= 567.0 net_pnl= -116.0`
  - A model regressing on `y_mfe_pips` from `ModeTargetRecord` would receive `+567.0` pips on a trade stopped out immediately on bar 21.
- **Verified Fact — Target Independence Between Long & Short:**
  Long and short targets require separate calls (`direction=TradeDirection.LONG` / `TradeDirection.SHORT`) using `Open[i+1]` executable entry plus direction-specific spread/slippage (`scripts/v2/label_engine.py:435-445`). No label leakage from `Close[i]` into barrier thresholds was found.

### 2. Causal Correctness
- **Verified Facts (Passing Controls):**
  - `CausalFeaturePipeline.compute_features_from_bundle` (`scripts/v2/feature_pipeline.py:246-329`) clears rolling segments at discontinuities, shifts trailing ATR cleanly (`atr_7_raw[i_prev1]`), and requires `contiguous_run > warmup_bars`.
  - `CausalLabelEngine.calculate_atr` (`scripts/v2/label_engine.py:216-253`) and `generate_labels` (`L413-553`) reject horizons crossing discontinuities/ineligible bars and execute strictly at `Open[i+1]`.
  - `StrategyRegistry` causal mutation test (`tests/v2/test_multi_strategy_and_styles.py:182-198`) verified mutating future bars `[181..259]` left every strategy signal at bars `[0..180]` bit-identical.
  - `MultiTimeframeEngine.generate_causal_multi_timeframe_features` on aligned XAUUSD `H4/D1` (`tests/v2/test_multi_strategy_and_styles.py:381-395`) verified `all(at <= eval_dt)` with zero forming higher-TF leakage.
  - XAUUSD rollover blackout `_is_xauusd_rollover_hour` (`scripts/v2/strategies.py:291-293, 562, 575`) blocks `21:00–22:59 UTC` on gold-specific/short exhaustion strategies.
- **Verified Causal / Semantic Defects Found:**
  1. **Short-Horizon Timeframe Mismatch (`scripts/v2/strategies.py:240-248`):** When `short_horizon_enabled=True` (`SCALPING` on `M5`, `INTRADAY` on `M15`), `build_causal_market_arrays` passes `o[idx5]..sp[idx5]` from `M5`/`M15` into `ShortHorizonIntelligenceEngine.compute_5min_retrospective_context(m1_opens=..., ...)` (`scripts/v2/short_horizon_intelligence.py:66-129`), which assumes 1-minute spacing (`/ 5.0` pips/min velocity over 5 bars = 25m on M5 or 75m on M15). There is no future leakage (`idx5 <= i`), only wrong bar granularity.
  2. **Discontinuity Blindness in `_classify_causal_regime` (`scripts/v2/trading_styles.py:273-299`):** Reads `closes[signal_bar - 20]` and iterates `range(signal_bar - 19, signal_bar + 1)` without checking `is_discontinuity` or `is_eligible` masks (`task-1397` `AREA2_REGIME_ACROSS_DISC bar40: RANGE_COMPRESSION` with a discontinuity at index `35` and `150`-USD jump at index `34`).
  3. **Unreachable Strategy Logic (`scripts/v2/strategies.py:456-468`):** `FAILED_BREAKOUT_REVERSAL` checks `c_prev > sh_prev` (`L464`) and `c_prev < sl_prev` (`L466`), where `c_prev = closes[i-1]` and `sh_prev = max(highs[i-20..i-1])`, `sl_prev = min(lows[i-20..i-1])`. Since `lows[i-1] <= closes[i-1] <= highs[i-1]`, both comparisons are always `False` (`n_trades = 0` in every run).
  4. **Missing MTF Wiring (`scripts/v2/xauusd_experiment.py:38, 125-193, 288`):** `MultiTimeframeEngine` is imported at `L38` but never fused into `prepare_xauusd_style_dataset`'s `21`-column feature matrix `X`, and `run_xauusd_readiness_diagnostics` hardcodes `mtf_has_conflict=False` at `L288`.

### 3. Holdout Integrity (`scripts/v2/strategy_tournament.py` & `scripts/v2/xauusd_experiment.py`)
- **Verified Facts (Split & Purging Mechanics):**
  - `build_chronological_split_plan` (`strategy_tournament.py:64-122`) strictly separates Train/Val (`0..70%`), Test (`70..85%`), and Untouched Holdout (`85..100%`) chronologically, applying:
    - `tv_idx`: `idx < raw_tv_end` AND `ext_ts < (test_start_ts - embargo_seconds)` (`L95`)
    - `test_idx`: `raw_tv_end <= idx < raw_test_end` AND `ext_ts < (holdout_start_ts - embargo_seconds)` (`L96`)
    - `holdout_idx`: `idx >= raw_test_end` (`L97`)
  - Within `tv_idx`, `purged_walk_forward_splits` (`L102-107`, `label_engine.py:636-677`) purges every training sample whose `exit_timestamps_utc >= test_start_ts - embargo_seconds`.
  - `StrategyTournamentEvaluator.evaluate_style_tournament` (`strategy_tournament.py:240-266`) evaluates strategies **solely on walk-forward validation folds (`walk_forward_folds` inside `train_val_idx`)**; neither `test_idx` nor `untouched_holdout_idx` is read by strategy ranking, regime disabling, or `select_auto_style`.
- **Verified Holdout / Split Deficiencies:**
  1. **Zero Default Embargo in Tournament Evaluation (`strategy_tournament.py:215`, `xauusd_experiment.py:267`):** `run_xauusd_readiness_diagnostics` calls `tournament_eval.evaluate_style_tournament(tail_bundle, prof, n_wf_splits=4)` without passing `embargo_seconds`, so the tournament runs with `embargo_seconds=0` (even though `prepare_xauusd_style_dataset:166` enforces `TF_SECONDS[tf] * target_hold_bars`).
  2. **2,500-Bar Diagnostic Slicing (`xauusd_experiment.py:198, 242-261`):** `run_xauusd_readiness_diagnostics(tail_bars_per_tf=2500)` only evaluates the last ~`2,500` bars of 2026 (`~1,600` train/val, `~332–340` test, `344–345` holdout), leaving `2011–2025` untested by default and mutating `tail_disc[0] = False` while keeping full-history `provenance`.
  3. **Test Set (`test_idx`) Unused:** Neither `strategy_tournament.py` nor `xauusd_experiment.py` contains a `test_idx` evaluation step yet.

### 4. Strategy Evidence (Exact Walk-Forward Reproduction & Full/Larger-History Audit)
- **Provenance of Reported Numbers (`task-1319`, `steps/1319/output.txt`):**
  All reported strategy metrics came exclusively from the **4 purged walk-forward validation folds inside the `70%` `train_val` partition of the trailing `2,500` bars** (`~1,592–1,602` bars evaluated; `0` trades from `test_idx` or `untouched_holdout_idx`).
- **Independent Reproduction Over Larger Windows (`task-1365`, `task-1413`) Exposes Regime Fragility:**

| Style (TF) | Trailing `2,500`-Bar Window (`task-1319`) | Larger / Full-History OOS Check (`task-1365`, `task-1413`) | Stability Assessment |
| :--- | :--- | :--- | :--- |
| **SCALPING (`M5`)** | `4` eligible (`RANGE_BOUNDARY_REJECTION`: `n=40`, `+113.36` pips, `PF 2.393`, `WF 1.0`; `INDEPENDENT_EXHAUSTION_SHORT`: `n=50`, `+120.25` pips, `PF 1.816`) | `25,000` bars (~3 mo): **`0` eligible!** `RANGE_BOUNDARY_REJECTION` = `n=460`, `-40.54` pips, `PF 0.773`, `WF 0.25`; `XAUUSD_ASIAN_SWEEP_LONDON_RECLAIM` = `n=200`, `-8.58` pips, `PF 0.96`. Full `1.1M` M5 unverified. | **UNVALIDATED / FAILS OOS** |
| **INTRADAY (`M15`)** | `4` eligible (`VOLATILITY_EXPANSION_BREAK`: `n=62`, `+293.41` pips, `PF 1.746`, `WF 0.75`) | `25,000` bars (~1 yr): `6` eligible (`XAUUSD_ASIAN_SWEEP_LONDON_RECLAIM`: `n=185`, `+159.40` pips, `PF 1.294`, `WF 1.0`; `COMPRESSION_BREAKOUT`: `n=311`, `+166.91` pips, `PF 1.29`, `WF 0.75`). Full `370k` M15 unverified. | **PARTIAL (1 yr only; full 15 yr unverified)** |
| **SHORT_HOLD (`H1`)** | `1` eligible (`VOLATILITY_EXPANSION_BREAK`: `n=38`, `+381.10` pips, `PF 1.492`, `WF 0.50`) | `25,000` bars (~4 yr): `1` eligible (`TREND_PULLBACK_LONG`: `n=225`, `+57.39` pips, `PF 1.182`, `WF 0.50`). `VOLATILITY_EXPANSION_BREAK` failed (`n=570`, `-32.16` pips, `PF 0.906`). Full `93k` H1 unverified. | **INSUFFICIENT / UNSTABLE** |
| **LONG_HOLD (`H4`)** | `3` eligible (`COMPRESSION_BREAKOUT`: `n=49`, `+1308.67` pips, `PF 1.848`, `WF 1.0`; `STRUCTURE_BOS_BREAKOUT_LONG`: `n=130`, `+1047.11` pips) | **Full `2011–2026` (`24,424` bars):** `1` eligible (`COMPRESSION_BREAKOUT`: `n=318`, `+43.75` pips, `PF 1.105`, `WF 0.50`). `STRUCTURE_BOS_BREAKOUT_LONG` (`n=667`, `-13.21` pips) and `VOLATILITY_EXPANSION_BREAK` (`n=425`, `-2.88` pips) failed. | **MARGINAL (`WF 0.50`, `PF 1.105`)** |

- **Uncertainties & Limitations:** Small trade counts (`n=38..62`) in the 2,500-bar tail overstated performance during the recent gold trend; strategies with `WF <= 0.50` or unverified over full 2011–2026 `M5`/`M15`/`H1` history are **not validated**.

### 5. Scalping Realism (`scripts/v2/trading_styles.py`, `data/v2/`)
- **Verified Fact — Candle-Only Research vs Minimal Tick Coverage (`task-1381` + tick check):**
  - Historical tick file `data/v2/raw/xauusd_ticks_raw.parquet` contains exactly **`50,000` ticks** spanning **`2026-11-13T05:37:28.198000+00:00` -> `2026-11-13T07:38:12.302000+00:00`** (`2 hours 0 minutes 44 seconds`).
  - There is **zero multi-year historical tick data** for fill queue simulation, millisecond latency replay, or bid-ask tick-by-tick stop/TP ordering. All XAUUSD evaluations are **OHLC candle-based research**.
- **Verified Fact — Ignored Historical Dynamic Spread (`task-1381`):**
  - On-disk `spread` column in native `xauusd_m5_complete.parquet` (`1,109,565` rows) measures (in price units, `1 USD = 100 pips`): `p10 = 1.0` pip (`0.01`), `p50 = 15.0` pips (`0.15`), `p90 = 40.0` pips (`0.40`), `max = 2,143.0` pips (`21.43`). Native `xauusd_m1_complete.parquet` reaches `max = 3,930.0` pips (`39.30`).
  - `StyleHorizonProfile.SCALPING` (`trading_styles.py:146-149`) hardcodes constant `spread_pips=25.0`, `slippage_pips=6.0`, `commission_per_trade_pips=4.0`, `swap_per_bar_pips=0.0` (total `41.0` pips per trade) and **never reads `bundle.spreads`**. Thus dynamic spread spikes during news/session transitions are under-penalized in M5/M1 scalping barriers.
- **Verified Cost Sensitivity Monotonicity:**
  - `StrategyTournamentMetrics.cost_sensitivity` (`strategy_tournament.py:168-184, 354-358`) sweeps `0.5x..3.0x` cost multipliers monotonically (`test_multi_strategy_and_styles.py:362-379`), but `eligible_to_route` (`L361-372`) only checks `1.0x` baseline costs, not `1.5x/2.0x` stress survival.

### 6. Trading-Style Isolation (`scripts/v2/trading_styles.py`, `app/v2/user_control.py`)
- **Verified Facts:**
  - Explicit styles map deterministically (`trading_styles.py:128-244`):
    - `SCALPING`: `M5`, `3` bars (`15m`), `tp=1.2 ATR`, `sl=0.9 ATR`, `swap=0.0`, `session_close_flat=True`, `overnight_exposure_allowed=False`, `max_risk=0.25%`.
    - `INTRADAY`: `M15`, `8` bars (`120m`), `tp=1.5 ATR`, `sl=1.0 ATR`, `swap=0.0`, `session_close_flat=True`, `max_risk=0.50%`.
    - `SHORT_HOLD`: `H1`, `6` bars (`360m`), `tp=1.8 ATR`, `sl=1.1 ATR`, `swap=1.2/bar`, `overnight_exposure_allowed=True`, `max_risk=0.75%`.
    - `LONG_HOLD`: `H4`, `6` bars (`1440m`), `tp=2.2 ATR`, `sl=1.2 ATR`, `swap=4.5/bar`, `overnight_exposure_allowed=True`, `max_risk=1.00%`.
    - `AUTO`: evaluates validated explicit candidate styles via OOS `expected_net_value_pips * avg_stability * confidence`, ignoring trade count/frequency (`strategy_tournament.py:616-685`), falling back to `NO_TRADE`.
  - User control isolation (`app/v2/user_control.py:77-111, 146-166`): `select_style` updates `trading_style` and logs `StyleChangeAuditEvent` without touching `operational_mode`; `set_operational_mode` raises `PermissionError`; `get_risk_configuration` strictly caps per-trade risk by `account_risk_cap_pct`.
- **Assumptions / Gaps Noted:** `StyleHorizonProfile.empirically_validated` is `False` (`trading_styles.py:93`) across all profiles; `D1` is used only as HTF context, not a primary trading-style timeframe.

### 7. `NO_TRADE` Enforcement (`scripts/v2/strategy_tournament.py`, `app/v2/inference.py`)
- **Verified Facts:**
  - `MultiStrategyDecisionEngine.decide` (`strategy_tournament.py:455-614`) returns `action="NO_TRADE"` on: failed cost hurdle (`L465-483`), zero OOS-validated active signals or disabled regime (`L493-531`), opposing LONG/SHORT conflict (`conflict_ratio > 0.45`, `L533-550`), insufficient net weight (`< 0.25`, `L552-568`), or low net EV (`< 1.0` pip after conflict penalty, `L579-597`).
  - `V2InferenceEngine.predict_with_style_decision` (`app/v2/inference.py:172-233`) refuses trades (`action="NO_TRADE"`) whenever `FEATURE_ERROR`, `strat_action == "NO_TRADE"`, model/strategy disagreement (`L204`), or `base.action == "HOLD"` (`L220`). `allow_mt5_execution` is hardcoded `False` (`L57`).
- **Verified Defects Found:**
  1. **`expected_pnl_pips` Leakage on `NO_TRADE` (`app/v2/inference.py:220-226`):** Reproduced (`task-1397` `AREA7_BASE_HOLD_VS_BUY`): when `base.action == "HOLD"` and `style_decision.action == "BUY"`, `predict_with_style_decision` skips `L204`, sets `final_action="NO_TRADE"` at `L220`, and outputs `expected_pnl_pips=50.0` at `L226` instead of `0.0`.
  2. **Ungated `V2InferenceEngine.predict()` (`app/v2/inference.py:111-170`):** Direct calls to `predict()` still execute the dry-run heuristic (`action='BUY'`, `risk_status='PASS'` in `task-1397` `AREA7_DIRECT_PREDICT`) without consulting `FluxUserControlState`, `MultiStrategyDecisionEngine`, or `LOCKED` gate status (cannot place MT5 orders, but permits contradictory shadow predictions).

### 8. Training Authorization & Export Boundary
- **Verified Guarded Entry Points (`task-1422` + source trace):**
  - `scripts/v2/strategy_tournament.py:688-699` (`fit_predictive_model_authorized`): calls `EligibilityEnforcer.assert_training_authorized(spec_path=spec_path)` immediately before `model.fit(...)`. Blocked in runtime check with `EligibilityViolationError: Training gate is 'LOCKED'; training execution refused.`
  - `scripts/v2/xauusd_experiment.py:343-375` (`run_xauusd_authorized_model_benchmark`): calls `EligibilityEnforcer.assert_training_authorized(spec_path=spec_path)` at entry (`L351`) and via `fit_predictive_model_authorized` (`L371`). Blocked in runtime check.
  - `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb:366-590`: `_fit_model_authorized` (`L366-369`), `run_walk_forward_benchmark` (`L372-459`), `_export_artifact_authorized` (`L535-539`), and `export_v2_champion` (`L542-586`) all invoke `EligibilityEnforcer.assert_training_authorized(spec_path=spec_path)` immediately prior to `.fit()` / `joblib.dump(...)`. Mutable notebook variable `TRAINING_AUTHORIZED = False` (`L141`) cannot grant authorization.
  - `EligibilityEnforcer._verify_canonical_gate_spec` (`scripts/v2/eligibility_enforcer.py:470-528`) pins `CANONICAL_GATE_SPEC_PATH`, `PINNED_CANONICAL_SPEC_SHA256`, and `PINNED_SPEC_VERSION`; rejects arbitrary `spec_path`, alternate `repo_root`, symlinks, altered spec bytes, or `LOCKED` gate state (`fake.json` blocked in `task-1422`).
- **Documented Trust-Boundary Limit & Unwired Paths:**
  - A local Python check cannot intercept direct third-party library calls (e.g., `LGBMClassifier().fit(...)` outside FLUX V2 wrappers) or legacy V1 modules (`app/trainer.py`, `app/models/rf_runner.py`).
  - `FLUX_V2_COLAB_GPU_TRAINING.ipynb` has **not yet integrated** `scripts/v2/xauusd_experiment.py`, `trading_styles.py`, `strategies.py`, or `strategy_tournament.py`. Local `.venv` contains `numpy 2.5.5` and `pyarrow 18.1.0`; `pandas`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, and `torch` are not installed locally (`NOT_INSTALLED`).

### 9. Change Inventory (`git status --short` — Untouched Repo State)
- Tracked modifications (`git diff --name-only`): **`0` files** (`[]`).
- Untracked top-level directories (`git status --short`): `?? app/v2/`, `?? data/v2/`, `?? models/v1/`, `?? research/`, `?? scratch/`, `?? scripts/v2/`, `?? tests/v2/`.
- Verified working-tree implementation files (`git status -uall --short app/v2 scripts/v2 tests/v2 research/v2`, `task-1397`):
  - `app/v2/inference.py`, `app/v2/user_control.py`
  - `scripts/v2/trading_styles.py`, `scripts/v2/strategies.py`, `scripts/v2/strategy_tournament.py`, `scripts/v2/xauusd_experiment.py` (alongside 11 existing V2 acquisition/enforcer/pipeline/MTF/short-horizon modules)
  - `tests/v2/test_multi_strategy_and_styles.py` (alongside 9 existing V2 test suites)
  - `research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb`

### 10. Regression & V1 Integrity
- **Full V2 Unit/Adversarial Suite (`task-1342`):**
  - Command: `.\.venv\Scripts\python.exe -m unittest discover -s tests/v2 -p "test_*.py"`
  - Result: **`Ran 82 tests in 41.584s — OK`** (`72` pre-existing V2 tests + `10` new tests in `tests/v2/test_multi_strategy_and_styles.py`; zero source/test edits made during this review).
- **V1 & Gate Invariants (`task-1422`):**
  - `models/flux_rf_barrier_v1.0.joblib` SHA256: **`FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A`** (unchanged).
  - `data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json` SHA256: **`9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863`**, `training_gate_status: LOCKED`.
  - `models/v2/` file count: **`0`**.

---

## Verified Facts vs. Assumptions & Unverified Claims

- **Verified Facts (Directly Observed in Code & Tool Outputs):**
  - All `7` native XAUUSD tracks verify cleanly against `research_eligibility_spec.json` (`M1` `5,530,417` eligible down to `D1` `4,899` eligible; `2011-01-02` through `2026-11-20`).
  - Target conflation (`direction_target=0` on `+66.4`-pip `TP`), post-exit MFE scan (`+567.0` pips on `bar 21` `SL`), regime jump across discontinuities, unreachable `FAILED_BREAKOUT_REVERSAL`, `50k`/`2h` tick limit, `2,143`-pip M5 spread spike, and `SCALPING` `0/16` OOS pass rate over `25,000` M5 bars are directly reproduced.
  - `82/82` V2 tests pass cleanly, `training_gate_status` is `LOCKED`, `models/v2/` has `0` files, and V1 champion SHA256 is unchanged.
- **Assumptions & Unverified Claims (Not Proven Before Training):**
  - **Unverified ML Model Performance:** `LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, and `PyTorch TCN` predictive AUC/Brier/Sharpe on style-specific multi-task XAUUSD targets have never been run (`LOCKED` + packages absent locally).
  - **Unverified Full-History M5/M15/H1 Behavior:** Full `2011–2026` native sweeps on `M5` (`1.11M`), `M15` (`371k`), and `H1` (`93k`) did not complete during this read-only audit; the `25k`-bar tests prove tail `2,500`-bar results cannot be extrapolated.
  - **Unverified Live Scalping Feasibility:** Without historical multi-month bid/ask tick data or per-bar dynamic spread integration inside barrier simulation, scalping cost assumptions (`41.0` pips fixed) remain an unverified heuristic.

---

## Single Most Important Next Action

**Fix Blocker B1 (`scripts/v2/trading_styles.py:364-383`) first** — separate `ModeTargetRecord`'s unmasked directional/barrier target from `passes_cost_hurdle` (so profitable sub-cost bars are never mislabeled as directional failures `0`) and clamp `mfe_pips` / `mae_pips` strictly to `[out.entry_bar : out.exit_bar + 1]` (instead of `horizon_end`) — **while resolving B2–B4 before requesting training-gate authorization**.
