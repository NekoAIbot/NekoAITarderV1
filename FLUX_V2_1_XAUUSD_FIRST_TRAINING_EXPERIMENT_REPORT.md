# FLUX V2.1 — First Controlled XAUUSD Training Experiment & Multi-Task Intelligence Programme Report

**Experiment Target:** Native Deriv MT5 `XAUUSD` (`INTRADAY` & `LONG_HOLD`, independent style-separated experiments; multi-task, multi-strategy, bidirectional architecture foundation)  
**Date:** `2026-11-28`  
**V1 Champion SHA256 (`models/flux_rf_barrier_v1.0.joblib`):** `FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A` (Untouched)  
**Canonical Spec (`data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json`):** `FLUX_V2.1_ELIGIBILITY_SPEC_1.1` | SHA256 `9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863` | **`training_gate_status: LOCKED`**  
**Trained / Exported Models (`models/v2/`):** `0` files (`0` `.fit()` calls, `0` model exports executed)  
**V2 Test Suite (`tests/v2`):** **`92 / 92` PASS** (`111.969s`, `0` failures, `0` skipped, `task-1689`)

---

## FINAL VERDICT: **`FOUNDATION COMPLETED`** | **`TRAINING BLOCKED`**

- **Multi-Task, Multi-Strategy & Bidirectional Foundation (`FOUNDATION COMPLETED`):** Before any model `.fit()` occurred, the V2.1 experiment architecture in [xauusd_experiment.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/xauusd_experiment.py) and [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb) was upgraded from a single binary directional benchmark (`y_direction` on `LONG`) into a general multi-task, bidirectional (`LONG` + `SHORT`), multi-strategy market-intelligence foundation, verified on full real `XAUUSD` `M15` (`50k` trailing) and `H4` (`25,167` full history) datasets (`task-1693`) and `92/92` V2 unit tests (`task-1689`).
- **Model Training Execution (`TRAINING BLOCKED`):** Zero `.fit()` calls or model exports were executed because two hard pre-authorized boundaries remain active:
  1. **Canonical Gate & SHA Lock Boundary:** `EligibilityEnforcer.assert_training_authorized()` ([eligibility_enforcer.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/eligibility_enforcer.py#L470-L569)) requires `research_eligibility_spec.json` to match pinned SHA256 `9717F2F6...863` AND have `training_gate_status == "UNLOCKED"`. Under the active restriction *"Do not change the canonical eligibility specification or its SHA"* and *"Do not introduce an unrestricted training bypass"*, no training path can legally invoke `.fit()`. Calling `run_xauusd_authorized_model_benchmark(...)` deterministically raised `EligibilityViolationError: Training gate is 'LOCKED'; training execution refused.` (`task-1693`).
  2. **Missing ML Dependencies Boundary:** Local `.venv` (`Python 3.12.10`) has only `numpy 2.5.5` and `pyarrow 18.1.0`; **`sklearn`, `joblib`, `pandas`, `scipy`, `lightgbm`, `xgboost`, `catboost`, and `torch` are all `NOT_INSTALLED`** (`task-1594`), and package installation was withheld pending explicit approval.

---

## 1. Work Completed Before Clarification (Preserved Intact)

All pre-clarification engineering remediation and read-only validation work was preserved without discarding or overwriting any completed results:
- **Consolidated B1–B6 Remediation:** Target semantics separation (B1), causal `MultiTimeframeEngine` point-in-time feature extraction (B2), `FAILED_BREAKOUT_REVERSAL` / discontinuity regime isolation & M1 context wiring (B3/B4), native per-bar spread & `35.0`-pip conservative fallback with separated cost accounting (B5), and strict `NO_TRADE` / `HOLD` PnL consistency in [inference.py](file:///C:/NekoProjects/NekoAITarderV1/app/v2/inference.py) (B6). Documented in [FLUX_V2_1_CONSOLIDATED_REMEDIATION_REPORT.md](file:///C:/NekoProjects/NekoAITarderV1/FLUX_V2_1_CONSOLIDATED_REMEDIATION_REPORT.md).
- **Initial Read-Only XAUUSD Coverage, Preparation & Strategy Tournament Baseline:** Verified native XAUUSD `M5`, `M15`, `H1`, `H4`, `D1` dataset construction (`X.shape = (49,376, 44)` on `M15` and `(23,272, 44)` on `H4`), purged walk-forward splits with isolated `Test` and quarantined `Untouched Holdout`, and read-only strategy tournament evaluations across `SCALPING`, `INTRADAY`, `SHORT_HOLD`, `LONG_HOLD`, and `AUTO` (`task-1553`, `task-1600`, `task-1620`).
- **Execution State Verified Before Upgrade:** Confirmed `0` `.fit()` calls started, `models/v2/` empty (`0` files), and V1 champion SHA256 untouched.

---

## 2. Work Completed After Clarification

Before any model fitting started, the experiment pipeline in [xauusd_experiment.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/xauusd_experiment.py), [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb), and [test_multi_strategy_and_styles.py](file:///C:/NekoProjects/NekoAITarderV1/tests/v2/test_multi_strategy_and_styles.py) was upgraded with:
1. **Direction-Invariant & Bidirectional Multi-Task Targets (`_build_multitask_market_arrays`, `prepare_xauusd_style_dataset`):**
   - Added symmetrical 3-class directional intelligence (`y_direction_3class`: `-1` `BEARISH`, `0` `NEUTRAL` within `±0.25 * ATR` noise band, `+1` `BULLISH`; plus `y_direction_3class_idx` `{0, 1, 2}`), independent of trade side and transaction costs.
   - Added causal market-state targets: `y_regime_id` (`0=RANGE_COMPRESSION`, `1=BALANCED`, `2=TRENDING_EXPANSION`, `3=TRANSITIONAL_REVERSAL`, `-1=UNKNOWN` masked), `y_vol_expansion_ratio`, `y_vol_expansion_label`, and `y_expected_move_pips`.
   - Generalized provenance symbol lookup via `PIP_SIZES.get(sym, ...)` so `prepare_xauusd_style_dataset` supports all 6 planned instruments cleanly without pooling instruments into one dataset.
2. **Paired Bidirectional (`LONG` + `SHORT`) Constructor (`prepare_bilateral_style_datasets`):**
   - Aligns `LONG` and `SHORT` barrier outcomes (`y_barrier_win`), masked cost-gated opportunities (`y_opportunity`), net PnLs (`y_net_pnl_pips`), exit-bounded `MFE/MAE`, and shared market-intelligence targets on identical `signal_bars` without duplicating causal MTF extraction.
3. **Modular Multi-Task Benchmark Suite & Lazy Model Loaders (`PREDICTIVE_TASK_SPECS`, `_resolve_available_model_builders`, `run_xauusd_authorized_model_benchmark`):**
   - Replaced the single binary `y_direction` loop and hard top-level `lightgbm`/`xgboost`/`catboost` imports with lazy per-family resolution (`RandomForest`, optional `LightGBM`/`XGBoost`/`CatBoost`) across `DEFAULT_MULTI_TASK_BENCHMARK` (`8` core tasks out of `10` defined in `PREDICTIVE_TASK_SPECS`), evaluating accuracy, balanced accuracy, macro F1, ROC-AUC, Brier calibration, MAE, RMSE, Pearson `R`, and sign agreement, while still calling `EligibilityEnforcer.assert_training_authorized(...)` first.
4. **Strategy vs. Model Complementarity Harness (`evaluate_strategy_model_complementarity`):**
   - Compares on identical out-of-sample bars after full costs: (a) `rule_baseline`, (b) `model_assisted_filter` (turning uncertain/conflicting rule signals into `NO_TRADE`), and (c) `model_standalone`, plus `calibration` (Brier score), `regime_breakdown`, and an explicit verdict (`MODEL_FILTER_IMPROVES_RULE_ECONOMICS` vs `MODEL_FILTER_DEGRADES_RULE_ECONOMICS` vs `MODEL_OVERFILTERED_TO_NO_TRADE`).
5. **Regression Coverage (`tests/v2/test_multi_strategy_and_styles.py`):**
   - Added `test_multitask_bilateral_targets_and_locked_benchmark` and `test_strategy_model_complementarity_improves_vs_hurts`; full V2 suite expanded from `90` to **`92` passing tests** (`task-1689`).

---

## 3. Predictive Tasks Implemented vs. Trained

| Task ID (`PREDICTIVE_TASK_SPECS`) | Target Key | Type & Masking | Target Definition | Status |
| :--- | :--- | :--- | :--- | :--- |
| `direction_3class` | `y_direction_3class_idx` | Multiclass (`0=BEARISH`, `1=NEUTRAL`, `2=BULLISH`), unmasked | Symmetric `±0.25 * ATR` band over scheduled horizon | **Implemented & Verified; Training Blocked** |
| `regime_state` | `y_regime_id` | Multiclass (`0..3`), `mask=-1` (`UNKNOWN`) | Causal market regime (`RANGE_COMPRESSION`, `BALANCED`, `TRENDING_EXPANSION`, `TRANSITIONAL_REVERSAL`) | **Implemented & Verified; Training Blocked** |
| `volatility_expansion` | `y_vol_expansion_label` | Binary (`0/1`), unmasked | Realized range `>= 1.25 * ATR * sqrt(horizon)` | **Implemented & Verified; Training Blocked** |
| `future_volatility_regression` | `y_future_vol_pips` | Regression, unmasked | Fixed-horizon forward High–Low range (pips) | **Implemented & Verified; Training Blocked** |
| `barrier_tp_win` | `y_barrier_win` | Binary (`0/1`), unmasked | Pure TP-before-SL outcome probability (separately for `LONG` & `SHORT`) | **Implemented & Verified; Training Blocked** |
| `opportunity_cost_eligible` | `y_opportunity` | Binary (`0/1`), `mask=-1` (`SUB_COST_UNECONOMIC`) | Post-hurdle executable trade quality | **Implemented & Verified; Training Blocked** |
| `mfe_regression` | `y_mfe_pips` | Regression, unmasked | Exit-bounded Maximum Favorable Excursion (`[entry_bar..exit_bar]`) | **Implemented & Verified; Training Blocked** |
| `mae_regression` | `y_mae_pips` | Regression, unmasked | Exit-bounded Maximum Adverse Excursion (`[entry_bar..exit_bar]`) | **Implemented & Verified; Training Blocked** |
| `expected_move_regression` | `y_expected_move_pips` | Regression, unmasked | Signed pre-cost underlying displacement (pips) | **Implemented & Verified; Training Blocked** |
| `hold_duration_regression` | `y_hold_bars` | Regression, unmasked | Trade exit holding duration (bars) | **Implemented & Verified; Training Blocked** |

---

## 4. Strategies Independently Evaluated & Complementarity Evidence

All **`16` registered strategies** in `StrategyRegistry` ([strategies.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/strategies.py), verified count = `16`, `task-1693`) were preserved independently without merging their rules into one pooled strategy:
- `COMPRESSION_BREAKOUT`, `FAILED_BREAKOUT_REVERSAL`, `INDEPENDENT_EXHAUSTION_SHORT`, `LONDON_NY_SESSION_IMPULSE`, `MEAN_REVERSION_EXTREME`, `MOMENTUM_ACCELERATION`, `MOMENTUM_EXHAUSTION_REVERSAL`, `RANGE_BOUNDARY_REJECTION`, `SMC_LIQUIDITY_SWEEP_LONG`, `SMC_LIQUIDITY_SWEEP_SHORT`, `STRUCTURE_BOS_BREAKOUT_LONG`, `STRUCTURE_CHOCH_RETEST_SHORT`, `TREND_CONTINUATION_SHORT`, `TREND_PULLBACK_LONG`, `VOLATILITY_EXPANSION_BREAK`, `XAUUSD_ASIAN_SWEEP_LONDON_RECLAIM`.

### Read-Only Out-of-Sample Strategy Economics (`COMPRESSION_BREAKOUT`, Aligned `Test` Split, `task-1693`)
Using the new `evaluate_strategy_model_complementarity` harness in pure rule-baseline mode (without fitted model probabilities):
- **`INTRADAY` (`M15`, `7,395` test bars):** `160` trades (`67` LONG, `93` SHORT, `no_trade_rate = 0.9784`), overall `win_rate = 0.4000`, `net_expectancy_pips = -19.415`, `PF = 0.9576`, `MDD = 15,811.27`p. **Regime split exposes why model/regime gating matters:** `BALANCED` (`78` trades) delivered **`+49.220` pips expectancy** (`win_rate = 0.4231`), whereas `RANGE_COMPRESSION` (`82` trades) lost **`-84.703` pips expectancy** (`win_rate = 0.3780`).
- **`LONG_HOLD` (`H4`, `3,480` test bars):** `68` trades (`40` LONG, `28` SHORT, `no_trade_rate = 0.9805`), overall **`win_rate = 0.3676`**, **`net_expectancy_pips = +58.653`**, `total_net_pnl = +3,988.41`p, **`PF = 1.1180`** (`BALANCED`: `+62.496`p across `58` trades; `RANGE_COMPRESSION`: `+36.363`p across `10` trades).

*(Prior full walk-forward leaderboard reference from `task-1553`: `5/16` passed WF in `INTRADAY`, `1/7` in `LONG_HOLD`, `0` in `SCALPING`, `0` in `SHORT_HOLD`.)*

---

## 5. Trading Styles Evaluated

Style profiles remain strictly separated ([trading_styles.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/trading_styles.py)):
- **`SCALPING` (`M5`, `3` bars / `15` min target hold):** Selectable system capability; `0` WF-eligible rule strategies; **not validated** for deployment and not forced to pass.
- **`INTRADAY` (`M15`, `8` bars / `120` min target hold, `7,200s` embargo):** Primary authorized short-to-medium XAUUSD experiment (`49,376` prepared samples across `2024-10-08T20:30:00Z..2026-11-20T21:30:00Z`).
- **`SHORT_HOLD` (`H1`, full `93,144` bars):** Selectable system capability; `0` WF-eligible rule strategies; **not validated**.
- **`LONG_HOLD` (`H4`, `6` bars / `1,440` min / `24h` target hold, `86,400s` embargo):** Primary authorized multi-year full-history XAUUSD experiment (`23,272` prepared samples across `2011-01-02T20:00:00Z..2026-11-20T20:00:00Z`).
- **`AUTO`:** Evidence-driven router; currently returns **`NO_TRADE`** (`task-1553`).

---

## 6. Model Architectures Supported vs. Blocked

- **Implemented Modular Trainers (`_resolve_available_model_builders`):**
  - **Initial Local CPU Baseline:** `RandomForestClassifier` (with `class_weight="balanced"`) & `RandomForestRegressor` (lazy `sklearn.ensemble` import — zero dependency crash if GBDTs are absent).
  - **Planned Benchmark Expansion:** `LightGBM` (`LGBMClassifier` / `LGBMRegressor`), `XGBoost` (`XGBClassifier` / `XGBRegressor`), `CatBoost` (`CatBoostClassifier` / `CatBoostRegressor`), plus Colab `PyTorch TCN` (`FLUX_V2_COLAB_GPU_TRAINING.ipynb` Steps 4–5 for sequence learning after tabular benchmarks).
- **Current Fit Status:** **`0` models trained or exported.** Local `.venv` lacks `sklearn`, `lightgbm`, `xgboost`, `catboost`, `torch`; canonical gate remains `LOCKED`.

---

## 7. Dataset Coverage & Multi-Task Label Balance (`XAUUSD` Verified `task-1693`)

All features fuse `44` strictly causal columns (`21` base features + `23` `MultiTimeframeEngine` `M5..D1` alignment/conflict/missingness features; `0` missing MTF bars; `mtf_conflict_bars = 30,031` on `M15` and `13,137` on `H4`). `strategy_signals` remain decoupled.

| Metric (`task-1693`) | `XAUUSD INTRADAY` (`M15`, `50k` trailing) | `XAUUSD LONG_HOLD` (`H4`, full `2011–2026`) |
| :--- | :--- | :--- |
| Aligned Bidirectional Samples | `49,376` (`train_val=34,547`, `test=7,395`, `holdout=7,407` sealed) | `23,272` (`train_val=16,278`, `test=3,480`, `holdout=3,491` sealed) |
| `y_direction_3class` (`BEARISH` / `NEUTRAL` / `BULLISH`) | `20,648` (`41.8%`) / `6,282` (`12.7%`) / `22,446` (`45.5%`) | `9,599` (`41.3%`) / `3,248` (`14.0%`) / `10,425` (`44.8%`) |
| `y_regime_id` (`COMP` / `BAL` / `TREND` / `REV` / `MASKED`) | `24,335` / `20,123` / `3,429` / `1,489` / `0` | `8,929` / `12,851` / `1,151` / `301` / `40` |
| `y_vol_expansion_label` positive rate | `0.2815` (`28.15%`) | `0.2992` (`29.92%`) |
| `LONG` / `SHORT` barrier win rate (pre-cost) | `0.4121` / `0.4087` | `0.4230` / `0.4067` |
| Cost-eligible bars (`LONG` & `SHORT`) | `49,376 / 49,376` (`100%`) | `23,272 / 23,272` (`100%`) |

*(Multi-asset scalability across `EURUSD`, `GBPUSD`, `USDJPY`, `USDCHF`, `AUDUSD` is enabled structurally via symbol-keyed `PIP_SIZES` and `EligibilityEnforcer` without pooling instruments; XAUUSD remains first and isolated.)*

---

## 8. Validation, Economic Baselines & Gate Status

- **Chronological & Purged Integrity:** Purged walk-forward folds (`n=4`, horizon-derived embargoes `7,200s` on `M15` and `86,400s` on `H4`) strictly precede frozen `Test`; the final `15%` `Untouched Holdout` remains quarantined (`0` evaluations run against holdout).
- **Automated Regression Suite (`task-1689`):** `.\.venv\Scripts\python.exe -m unittest discover -s tests/v2 -p "test_*.py" -v` -> **`Ran 92 tests in 111.969s — OK`** (`0` failures, `0` skipped).
- **Security & Artifact Verification (`task-1693`):**
  - `training_gate_status`: **`LOCKED`**
  - Canonical Spec SHA256: **`9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863`** (unchanged)
  - V1 Champion SHA256: **`FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A`** (unchanged)
  - `models/v2/` exported files: **`[]` (`0` files)**

---

## 9. Environment & Resource Limits

- **Compute & Disk (`task-1594` + `task-1693`):** Windows host, `2` CPU cores, no GPU, `Python 3.12.10` (`C:\NekoProjects\NekoAITarderV1\.venv\Scripts\python.exe`), `~4.48–4.49 GB` free of `118.42 GB` disk.
- **CPU Runtime Observation (`task-1693`):** Preparing both `INTRADAY` (`M15`, `50k` bars + full MTF bundles) and `LONG_HOLD` (`H4`, `25k` bars + MTF bundles) end-to-end took `>120s` (~2–2.5 min) on 2 CPU cores. Multi-model / sequence (`TCN` / `LightGBM` / `XGBoost` / `CatBoost`) hyperparameter benchmarking will benefit cleanly from pre-computing datasets once or running heavy fits on authorized Colab GPU hardware.
- **Installed vs. Missing Packages (`task-1594`):** Installed: `numpy 2.5.5`, `pyarrow 18.1.0`. Missing (`NOT_INSTALLED`): `scikit-learn`, `joblib`, `pandas`, `scipy`, `lightgbm`, `xgboost`, `catboost`, `torch`.

---

## 10. Exact Minimum Requirements & Remaining Tasks to Achieve Full FLUX Objective

1. **Owner Approval #1 — Narrowly Scoped Canonical Gate Revision (Only Required Governance Action Before Fitting):**
   - Approve adding a narrowly scoped authorization block to `research_eligibility_spec.json` (`allowed_symbols: ["XAUUSD"]`, `allowed_styles: ["INTRADAY", "LONG_HOLD"]`, `allowed_model_families: ["RandomForest"]` initially, `export_allowed: false`), updating `PINNED_CANONICAL_SPEC_SHA256` in [eligibility_enforcer.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/eligibility_enforcer.py#L88), and adding scoped assertions in `assert_training_authorized(...)` & [test_eligibility_enforcement.py](file:///C:/NekoProjects/NekoAITarderV1/tests/v2/test_eligibility_enforcement.py) so all FX pairs (`BLOCKER_1`/`BLOCKER_2`), `SCALPING`/`SHORT_HOLD`, and exports remain strictly locked.
2. **Owner Approval #2 — Dependency Installation:**
   - Approve installing `scikit-learn`, `joblib` (plus `scipy`) into `.venv` for the local `RandomForest` CPU multi-task baseline (`direction_3class`, `regime_state`, `volatility_expansion`, `barrier_tp_win`, `opportunity_cost_eligible`, `mfe_regression`, `mae_regression`, `expected_move_regression`), deferring `lightgbm`/`xgboost`/`catboost`/`torch` until `RandomForest` baselines justify GBDT/TCN escalation on Colab GPU.
3. **Post-Unblock Execution Roadmap:**
   - Train `RandomForest` multi-task heads independently on `XAUUSD INTRADAY` (`M15`) and `XAUUSD LONG_HOLD` (`H4`), separately for `LONG` and `SHORT` barrier tasks alongside shared market-state tasks.
   - Run `evaluate_strategy_model_complementarity` on walk-forward + frozen `Test` splits for each of the `16` strategies to verify empirically where model probability filtering improves net expectancy & profit factor (e.g., filtering `COMPRESSION_BREAKOUT` out of unfavorable `RANGE_COMPRESSION` periods) vs. where rule strategies outperform or models over-filter.
   - Only after XAUUSD multi-task benchmarks validate cleanly, extend the exact same per-symbol style & multi-task pipeline to `EURUSD`, `GBPUSD`, `USDJPY`, `USDCHF`, and `AUDUSD` (once `BLOCKER_1` / `BLOCKER_2` are resolved in policy).


---

# PART II — Post-Foundation Training Unblock Design & Source-Level Verification (`2026-11-28`)

**Stage Status:** **`DESIGN & VERIFICATION COMPLETED`** (Authorizes design & inspection only; **`0`** `.fit()` calls, **`0`** package installations, **`0`** edits to `research_eligibility_spec.json`, `PINNED_CANONICAL_SPEC_SHA256`, or `EligibilityEnforcer`, V1 Champion SHA256 `FAA0E976...C54A` untouched).

---

## 11. Authorization Architecture Proposal (Minimal Scoped Design — NOT YET IMPLEMENTED)

### 11.1 Exact Architectural Finding on the Existing Canonical Boundary
Source inspection of [eligibility_enforcer.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/eligibility_enforcer.py#L471-L568), [strategy_tournament.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/strategy_tournament.py#L740-L751), [FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb#L415-L617), and [test_eligibility_enforcement.py](file:///C:/NekoProjects/NekoAITarderV1/tests/v2/test_eligibility_enforcement.py#L880-L952) establishes a hard structural coupling:
- `EligibilityEnforcer.assert_training_authorized()` (`L548-L568`) calls `_verify_canonical_gate_spec(..., require_unlocked_gate=True, verify_manifests=True)`, which enforces **both**:
  1. `actual_sha == PINNED_CANONICAL_SPEC_SHA256` (`9717F2F6...863`, `L88`, `L510-L515`), **AND**
  2. `spec["training_gate_status"] == "UNLOCKED"` (`L564`).
- `test_20` (`L880-L952`) explicitly verifies that `assert_training_authorized()`, `run_walk_forward_benchmark`, `_fit_model_authorized`, `_export_artifact_authorized`, and `export_v2_champion` ALL fail closed while `research_eligibility_spec.json` is `"LOCKED"`, and reject any temporary spec override or SHA mismatch.

**Consequence:** Existing `assert_training_authorized()` / `fit_predictive_model_authorized()` / `export_v2_champion()` **cannot** permit any `.fit()` call while `research_eligibility_spec.json` stays `"LOCKED"` and `PINNED_CANONICAL_SPEC_SHA256` remains unchanged.

### 11.2 Proposed Zero-Canonical-Mutation Scoped Design (`Dual-Tier Pinned Research Charter`)
The **only** way to authorize the `XAUUSD` research experiment **without modifying `research_eligibility_spec.json`, without changing `PINNED_CANONICAL_SPEC_SHA256`, and without weakening any existing `EligibilityEnforcer` / export / FX guard** is an independent, cryptographically pinned, read-only research charter boundary alongside the untouched global gate:

1. **Immutable Pinned Charter File:** Add `data/v2/v2.1_expanded/forensic_audit/xauusd_research_experiment_charter.json` with a hard-coded digest constant `PINNED_XAUUSD_RESEARCH_CHARTER_SHA256` in `eligibility_enforcer.py`:
   - `charter_version`: `"FLUX_V2.1_XAUUSD_RESEARCH_CHARTER_1.0"`
   - `allowed_symbols`: `["XAUUSD"]`
   - `allowed_styles`: `["INTRADAY", "LONG_HOLD"]` (`SCALPING`, `SHORT_HOLD`, `AUTO` rejected)
   - `allowed_tasks`: `["direction_3class", "regime_state", "volatility_expansion", "future_volatility_regression", "barrier_tp_win", "opportunity_cost_eligible", "mfe_regression", "mae_regression", "expected_move_regression", "hold_duration_regression"]`
   - `allowed_model_families`: `["RandomForest"]`
   - `allowed_output_root`: `"research/v2/experiments/xauusd_v21_baseline"` (explicitly rejects `models/`, `models/v2/`, `config/`)
   - `allow_production_export`: `false` | `allow_mt5_execution`: `false`
2. **Dedicated Method (`EligibilityEnforcer.assert_scoped_research_experiment_authorized`) + Fit Wrapper (`fit_research_experiment_model_scoped`):**
   - Rejects caller/notebook `charter_path` or `spec_path` overrides (symlink-checked, repo-root-pinned, just like `_verify_canonical_gate_spec`).
   - Re-verifies `research_eligibility_spec.json` against **unchanged** `PINNED_CANONICAL_SPEC_SHA256` (`require_unlocked_gate=False, verify_manifests=True`) AND validates dataset `SourceProvenance` (confirming `provenance.symbol == "XAUUSD"`, `track == "native"`, SHA256 intact).
   - Verifies the charter SHA256 against `PINNED_XAUUSD_RESEARCH_CHARTER_SHA256` and rejects any `symbol`, `style`, `task_name`, `model_family`, or `output_dir` outside the exact charter whitelist.
   - Confirms `V2InferenceEngine` defaults / config keep `allow_mt5_execution == False`.
3. **Zero Inheritance / Production Isolation Guarantee:**
   - `EligibilityEnforcer.assert_training_authorized()`, `check_spec_gate_status()`, `fit_predictive_model_authorized()`, `export_v2_champion()`, `_export_artifact_authorized()`, `run_walk_forward_benchmark()`, all FX instruments (`EURUSD`, `GBPUSD`, `USDJPY`, `USDCHF`, `AUDUSD`), and `models/v2/` remain **100% LOCKED** and untouched (`test_20` continues passing identically).
   - **Important Governance Disclosure for Owner Sign-Off:** Because `research_eligibility_spec.json` would still carry `"training_gate_status": "LOCKED"` while the scoped charter permits `RandomForest` fitting inside `research/v2/experiments/xauusd_v21_baseline/`, if owner policy requires *all* training authorization to live inside `research_eligibility_spec.json` alone (no second pinned authorization file), then changing `research_eligibility_spec.json` + `PINNED_CANONICAL_SPEC_SHA256` is strictly unavoidable.

---

## 12. Dependency & Hardware Assessment (Local Lenovo Measured `task-1723`, `task-1739`)

### 12.1 Observed Machine & Package Inventory (`task-1723`)
- **Host / Python:** `Windows-11-10.0.22631-SP0` | `Python 3.12.10` (`C:\NekoProjects\NekoAITarderV1\.venv\Scripts\python.exe`)
- **CPU:** `2` logical CPUs
- **Physical RAM:** **`3.83 GB` total** | **`0.11 GB` free (`97%` memory load at inspection!)**
- **Disk:** `118.42 GB` total | **`4.45 GB` free**
- **Installed Packages:** `numpy 2.5.5`, `pyarrow 18.1.0`
- **Missing ML Packages:** `scikit-learn`, `joblib`, `scipy`, `pandas`, `lightgbm`, `xgboost`, `catboost`, `torch` (all `NOT_INSTALLED`)

### 12.2 Resource Footprint, Estimates & Lenovo Feasibility
- **Minimum Dependencies Required for Baseline:** Only **`scikit-learn`**, **`joblib`**, and its dependency **`scipy`** (+ `threadpoolctl`); `pandas` is optional (`xauusd_experiment.py` operates natively on NumPy + PyArrow). Estimated disk footprint for `scikit-learn` + `scipy` + `joblib`: **~150–220 MB** (fits comfortably within `4.45 GB` free). Installing `torch` CUDA (~2.5–3.5+ GB) would critically squeeze `4.45 GB` free disk and is unjustified here.
- **Data & Matrix Memory (`task-1739`):**
  - On-disk native XAUUSD parquets (`native/`): `m1=27.45 MB`, `m5=17.51 MB`, `m15=7.74 MB`, `m30=4.32 MB`, `h1=2.44 MB`, `h4=0.83 MB`, `d1=0.17 MB`.
  - Feature matrices (`float64`): `INTRADAY` (`49,376 × 44`) = **`16.58 MB`** (`8.29 MB` in `float32`); `LONG_HOLD` (`23,272 × 44`) = **`7.81 MB`** (`3.91 MB` in `float32`).
  - **CRITICAL RAM BOTTLENECK:** Loading `M5` (~1M native bars) + `M15` + `H1` + `H4` bundles simultaneously alongside dataset prep already consumes hundreds of MB transiently via PyArrow + NumPy, pushing a **3.83 GB RAM (`97%` load)** Windows host to heavy pagefile swapping if models are trained with `n_jobs=-1` (process forking duplicates heap) or deep unpruned trees (`max_depth=8`, `150` trees across `32` fits per style).
- **Expected Training Duration & Feasibility Verdict:**
  - If run sequentially **with memory discipline** (`n_jobs=1`, `float32` features, releasing raw `native_bundles` via `del + gc.collect()` before `.fit()`, `n_estimators=100, max_depth=6`), `RandomForest` multi-task baseline (`8` tasks × `4` WF folds = `32` fits per style/direction) is **feasible on the Lenovo** in an estimated **`~3–8 minutes` per experiment (`LONG_HOLD` faster than `INTRADAY`)**, assuming heavy non-essential background processes are closed to reclaim RAM from the current `97%` load (`0.11 GB` free).
  - **Optional GBDTs (`LightGBM`, `XGBoost`, `CatBoost`) & `PyTorch TCN`:** **NOT justified for the initial local step.** Defer GBDTs until after `RandomForest` establishes clean multi-task walk-forward baselines (Brier calibration, balanced accuracy, MAE/R, and `evaluate_strategy_model_complementarity` vs rule strategies); escalate to Colab GPU if GBDT/TCN benchmarking is warranted.

---

## 13. Source-Level Verification Results (All 10 Pre-Fit Audit Checks)

| # | Check Area | Code Paths Inspected | Result & Exact Evidence |
| :--- | :--- | :--- | :--- |
| 1 | **3 Directional Classes Mapped Correctly** | `xauusd_experiment.py` (`_build_multitask_market_arrays`, `PREDICTIVE_TASK_SPECS`, `_compute_classification_metrics`, `run_xauusd_authorized_model_benchmark`) | **PASS.** `-1` (`BEARISH`) -> `0`, `0` (`NEUTRAL`, `|move| < 0.25 * ATR`) -> `1`, `+1` (`BULLISH`) -> `2`; probabilities aligned explicitly by `mdl.classes_` into `classes=[0,1,2]`. Observed real `M15` balance: `20,648 / 6,282 / 22,446`. |
| 2 | **LONG & SHORT Targets Truly Independent** | `label_engine.py:471-611`, `trading_styles.py:451-531`, `xauusd_experiment.py` (`prepare_bilateral_style_datasets`) | **PASS.** Separate `StyleTargetBuilder` runs compute independent `executable_entry`, `tp_price`, `sl_price`, `mfe`, `mae`, tie-breaking, and net PnLs; `y_direction_3class` & `y_expected_move_pips` are market-symmetric. |
| 3 | **Masked Labels Excluded From Classifiers** | `xauusd_experiment.py` (`PREDICTIVE_TASK_SPECS`, `run_xauusd_authorized_model_benchmark`), `FLUX_V2_COLAB_GPU_TRAINING.ipynb:443` | **PASS WITH TWO CAVEATS.** `run_xauusd_authorized_model_benchmark` strictly drops `mask_val == -1` on `regime_state` and `opportunity_cost_eligible`. **Caveats:** (a) legacy `run_walk_forward_benchmark` (`L443`) still targets single binary `y_direction`; (b) `short_targets["y_barrier_win"]` uses `-1` sentinel if misaligned, whereas `barrier_tp_win` spec has `mask_value=None` (`safe only when short_valid_mask is all True`). |
| 4 | **MTF Causality & Conflict/Missing Masks** | `xauusd_experiment.py:135-243`, `multi_timeframe_engine.py:65-160`, `strategy_tournament.py:651` | **PASS.** Only `is_eligible & ~is_incomplete_bucket` candles with `open_ts + TF_SECONDS[tf] <= eval_close_ts` are consumed; `mtf_has_conflict` & `mtf_missing_context_count`/`flag` are encoded in `X[:, 1:5]` and standalone arrays; decision engine applies `0.85x` conflict damping. |
| 5 | **Regime Labels & Discontinuities** | `trading_styles.py:330-382`, `label_engine.py:185-264`, `strategies.py:334-420` | **PASS WITH PRECISION NOTE.** `_classify_causal_regime` halts at ANY `!elig[idx]` and never crosses `disc[idx]`, returning `"UNKNOWN"` if `< 21` contiguous bars; `strategies.py` resets ALL rolling buffers on every `!elig[i]`/`disc[i]`; `label_engine.py` ATR resets on `disc[i]`, gap `> max_gap_seconds`, or `excl_run > 2` (1–2 isolated ineligible bars do not force full 14-bar ATR restart unless flagged `disc[i]=True`). |
| 6 | **Native Spread & Fallback Cost Logic** | `label_engine.py:426-467, 547-564`, `trading_styles.py:125-205, 467-478` | **PASS.** Uses native `spreads[entry_bar]` when finite and `> 0`; missing/`<=0`/`NaN` spreads fall back conservatively to `35.0` pips (`SCALPING` & `INTRADAY`), plus separated `2 * slippage`, `commission`, and `hold * swap`. |
| 7 | **Identical Fair Strategy Evaluation Periods** | `strategy_tournament.py:241-285` | **PASS.** All strategies evaluate on identical intersected `common_bars`, `oos_bar_set`, `fold_bar_sets`, and `test_bar_set`, enforcing `passes_cost_hurdle` uniformly. |
| 8 | **Zero Test Leakage Into Selection** | `strategy_tournament.py:255-468`, `xauusd_experiment.py` (`evaluate_strategy_model_complementarity`) | **PASS.** Strategy eligibility, OOS weights, and `disabled_regimes` come strictly from WF folds inside `train_val_idx` (`used_for_selection=False` on `test_split_evaluation`); `evaluate_strategy_model_complementarity` evaluates fixed rules/thresholds without tuning on Test. |
| 9 | **Untouched Final Holdout Quarantined** | `strategy_tournament.py:92-123, 462-468` | **PASS.** `build_chronological_split_plan` isolates the final `15%` (`7,407` `M15` / `3,491` `H4` bars) with embargoed `test_idx`; no model, strategy selector, or complementarity check reads `untouched_holdout_idx`. |
| 10 | **`INTRADAY` & `LONG_HOLD` Independence** | `trading_styles.py:155-260`, `xauusd_experiment.py:465-765` | **PASS.** Separate timeframes (`M15` vs `H4`), horizons (`8` vs `6` bars), embargoes (`7,200s` vs `86,400s`), spreads/slippage/swap profiles, target builders, and split plans; zero pooling. |

---

## 14. Remaining Defects / Edge Cases & Blockers Found

1. **Hard Governance & Dependency Blockers (Preventing `.fit()` Now):**
   - `research_eligibility_spec.json` is `"LOCKED"` (SHA256 `9717F2F6...863`) and `assert_training_authorized()` rejects fitting while locked.
   - `scikit-learn`, `joblib`, `scipy` are `NOT_INSTALLED` (`task-1723`).
2. **Code-Level Edge Cases Identified During Source Audit (Fix Cleanly When Implementing Unblock):**
   - **Edge Case 1 — Sparse Multiclass Fold Label Contiguity (`xauusd_experiment.py:run_xauusd_authorized_model_benchmark`):** If a walk-forward fold misses class `0` in `regime_state` (`[1, 2, 3]`), future `XGBClassifier` fitting would fail unless per-fold contiguous re-encoding or class validation is added (does not affect `RandomForestClassifier`). Also set `"mask_value": -1` on `PREDICTIVE_TASK_SPECS["barrier_tp_win"]` for defensive parity with `short_targets`.
   - **Edge Case 2 — Lenovo RAM Contention (`3.83 GB`, `97%` load) & `n_jobs=-1`:** `_resolve_available_model_builders` currently passes `n_jobs=-1` to `RandomForest`; on this `3.83 GB` machine, `n_jobs=-1` should be overridden to `n_jobs=1` (`float32`, unloading raw `native_bundles` prior to `.fit()`) for safe local execution.
   - **Edge Case 3 — Legacy Notebook Cell & Default Schema (`FLUX_V2_COLAB_GPU_TRAINING.ipynb:443`, `app/v2/inference.py:76`):** `run_walk_forward_benchmark` (`L443`) still defaults to binary `y_direction` instead of `run_v21_style_benchmark` (`L518`), and `V2InferenceEngine` defaults its fallback schema to `21` single-TF features until a trained contract JSON is attached.

---

## 15. Exact Minimal Changes Required Before Training

Pending explicit owner review and authorization:
1. **Approve Authorization Path:** Confirm either **(a)** implementing the pinned dual-tier `XAUUSDScopedResearchCharter` + `EligibilityEnforcer.assert_scoped_research_experiment_authorized(...)` (leaving `research_eligibility_spec.json` and `PINNED_CANONICAL_SPEC_SHA256` byte-for-byte unchanged, while isolating research outputs to `research/v2/experiments/xauusd_v21_baseline/`), OR **(b)** revising `research_eligibility_spec.json` + `PINNED_CANONICAL_SPEC_SHA256` directly.
2. **Approve Minimal Dependency Installation:** Install `scikit-learn`, `joblib` (with `scipy`) into `.venv` (`~150–220 MB`, no `lightgbm`/`xgboost`/`catboost`/`torch`).
3. **Apply Tiny Local Memory & Defensive Fixes:** Default local RandomForest baseline to `n_jobs=1`, `float32`, free unused raw bundles before `.fit()`, set `mask_value=-1` on `barrier_tp_win`, add unit tests for the new scoped charter rejecting FX symbols / `SCALPING` / `models/v2/` exports / `XGBoost` optional paths, then execute the authorized `XAUUSD` `INTRADAY` + `LONG_HOLD` `RandomForest` multi-task baseline.

---

## 16. Strict Non-Execution Confirmation

- **Model Fitting Executed:** `0` `.fit()` calls (`models/v2/` remains empty: `0` files).
- **Packages Installed / External Compute Provisioned:** None (`0` `pip install` calls, no Colab/GPU usage).
- **Gates, Specs, Pins & V1 Modified:** None (`research_eligibility_spec.json` SHA256 `9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863` untouched; `training_gate_status: LOCKED`; `PINNED_CANONICAL_SPEC_SHA256` untouched; `EligibilityEnforcer` untouched; V1 SHA256 `FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A` untouched; MT5/Deriv execution disabled).


---

# PART III — Scoped Research Authorization Implementation & Pre-Training Remediation (`2026-11-28`)

## FINAL STATUS: **`AUTHORIZATION IMPLEMENTED AND VERIFIED`**
*(Pre-Training Remediation 3A–3D: **COMPLETED & VERIFIED** | Model Fitting / `.fit()`: **NOT EXECUTED — AWAITING OWNER DEPENDENCY & FIT APPROVAL** | Canonical Spec Gate: **`LOCKED` & UNCHANGED**)*

---

## 17. Implemented Charter, Exact SHA256 & Immutable Canonical Proof

- **Canonical Specification (Untouched):**
  - File: [research_eligibility_spec.json](file:///C:/NekoProjects/NekoAITarderV1/data/v2/v2.1_expanded/forensic_audit/research_eligibility_spec.json)
  - SHA256 (Disk & `PINNED_CANONICAL_SPEC_SHA256` verified identical, `task-1865`): **`9717F2F6740DAC69CD7D780451A3E804CA232D441EDC6B903F9DB8AD5BF17863`**
  - Generic Gate (`EligibilityEnforcer.check_spec_gate_status()`): **`LOCKED`**
  - Generic methods (`assert_training_authorized()`, `fit_predictive_model_authorized()`, `export_v2_champion()`, FX protections): **unchanged & still fail closed** (`test_01`).
  - V1 Champion (`models/flux_rf_barrier_v1.0.joblib`) SHA256: **`FAA0E976A47567478EFA6CAC6229D44DAF63BFF4334A2F5535C015AFA7A7C54A`** (untouched).
- **Dedicated Scoped XAUUSD Research Charter (New):**
  - Charter File: [xauusd_research_experiment_charter.json](file:///C:/NekoProjects/NekoAITarderV1/data/v2/v2.1_expanded/forensic_audit/xauusd_research_experiment_charter.json)
  - Charter Version: `FLUX_V2.1_XAUUSD_RESEARCH_CHARTER_1.0`
  - Pinned SHA256 (`PINNED_XAUUSD_RESEARCH_CHARTER_SHA256` in [eligibility_enforcer.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/eligibility_enforcer.py#L91-L95)): **`C1AB7EC7F69D44EBD524B78477050613B009B8408AC191E390DB23CA3403E06E`**
  - Enforcement Boundary (`EligibilityEnforcer.assert_scoped_research_experiment_authorized`, [eligibility_enforcer.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/eligibility_enforcer.py#L575-L709)):
    - **Symbols:** `["XAUUSD"]` only (FX pairs rejected).
    - **Tracks:** `["native", "processed_native"]` only (`complete_derived_from_M1` rejected).
    - **Trading Styles:** `["INTRADAY", "LONG_HOLD"]` only (`SCALPING`, `SHORT_HOLD`, `AUTO` rejected).
    - **Tasks:** Explicitly enumerated 10 charter tasks only (`direction_3class`, `regime_state`, `volatility_expansion`, `future_volatility_regression`, `barrier_tp_win`, `opportunity_cost_eligible`, `mfe_regression`, `mae_regression`, `expected_move_regression`, `hold_duration_regression`).
    - **Model Family:** `["RandomForest"]` only (`LightGBM`, `XGBoost`, `CatBoost`, `TCN` rejected).
    - **Output Directory:** Restricted strictly to `research/v2/experiments/xauusd_v21_baseline/` (`models/`, `models/v2/`, `config/`, `app/`, symlinks, and external paths rejected).
    - **Permissions:** `"allow_production_export": false`, `"allow_mt5_execution": false`.
    - **Integrity Checks:** Validates canonical `research_eligibility_spec.json` (`PINNED_CANONICAL_SPEC_SHA256`), manifest JSON checksums, provenance SHA256, on-disk dataset SHA256, and pinned charter SHA256; rejects caller `charter_path`/`spec_path` overrides and symlinks.

---

## 18. Pre-Training Remediations Implemented (3A–3D)

1. **A. Resource Controls ([xauusd_experiment.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/xauusd_experiment.py)):**
   - Defaulted local RandomForest builders to **`n_jobs=1`** (`rf_n_estimators=100, rf_max_depth=6`).
   - Added `feature_dtype` control (`float32` conversion once before folding inside `_execute_multitask_benchmark_core`), intermediate deletions + `gc.collect()` per fold, and `release_unused_bundles(...)`.
   - Added `check_memory_preflight(...)` & fail-closed `assert_training_resources_available(...)` (`InsufficientResourceError`) wired into both `run_xauusd_authorized_model_benchmark` and `run_xauusd_scoped_research_benchmark`.
2. **B. Label-Mask Integrity ([xauusd_experiment.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/xauusd_experiment.py)):**
   - Set `"barrier_tp_win"` `"mask_value": -1` alongside `"opportunity_cost_eligible"` and `"regime_state"`.
   - Added `extract_valid_task_indices(...)` unconditionally dropping `mask_val`, `< 0` integer sentinels, and non-finite regression values prior to `.fit()`, plus per-fold contiguous `0..K-1` label encoding so sparse/missing-class folds (`[1, 2, 3]`) never fail.
   - Added `prepare_short_benchmark_dataset(bilateral_ds)` sharing features while exposing masked `SHORT` targets cleanly.
3. **C. Discontinuity Consistency ([label_engine.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/label_engine.py#L167-L178), [trading_styles.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/trading_styles.py#L330-L366), [strategies.py](file:///C:/NekoProjects/NekoAITarderV1/scripts/v2/strategies.py#L334-L347)):**
   - Reconciled multi-day timestamp-gap resets across `CausalLabelEngine.calculate_atr` (now defaults gap reset to `3.5d` intraday / `4.5d` D1 even via `calculate_atr_from_bundle`), `_classify_causal_regime` (`timestamps` & `max_gap_seconds` check), and `build_causal_market_arrays` (`ts_gap` reset alongside `disc` and any `!elig`).
4. **D. Notebook & Inference Contract Enforcement ([FLUX_V2_COLAB_GPU_TRAINING.ipynb](file:///C:/NekoProjects/NekoAITarderV1/research/v2/notebooks/FLUX_V2_COLAB_GPU_TRAINING.ipynb#L421-L442), [inference.py](file:///C:/NekoProjects/NekoAITarderV1/app/v2/inference.py#L41-L215)):**
   - Marked legacy `run_walk_forward_benchmark` explicitly as `[DEPRECATED LEGACY V2.0 BINARY-ONLY BENCHMARK]` and added fail-closed rejection on FLUX V2.1 multi-task datasets.
   - Updated `V2InferenceEngine` so any exported model on disk **requires** an explicit non-empty `features_schema` contract JSON, matching SHA256, `SHADOW_RESEARCH_ONLY` mode, `allow_mt5_execution == False`, and exact `n_features_in_` / `feature_names_in_` parity — failing closed (`NO_TRADE`, `0.0` PnL, `CONTRACT_ERROR`) instead of falling back silently to the `21`-feature heuristic schema.

---

## 19. Security & Correctness Test Verification (`task-1859`)

- Added dedicated test module [test_scoped_research_charter.py](file:///C:/NekoProjects/NekoAITarderV1/tests/v2/test_scoped_research_charter.py) (`8` tests covering `test_01`..`test_08` for canonical SHA immutability, locked generic gate, valid scoped XAUUSD authorization, tampered/overridden charters, FX/style/model/task/output rejections, manifest/disk checksum mismatches, `-1` label masking & sparse multiclass folds, memory preflight refusal, gap/isolated-ineligible resets, notebook deprecation, and inference contract enforcement).
- **Complete V2 Test Suite (`task-1859`):**
  `.\.venv\Scripts\python.exe -m unittest discover -s tests/v2 -p "test_*.py" -v`
  -> **`Ran 100 tests in 92.850s — OK`** (`0` failures, `0` skipped).
- **Models & Research Outputs (`task-1865`):** `models/v2/` = `[]` (`0` files), `research/v2/experiments/` = `[]` (`0` files).

---

## 20. Dependency Installation Plan, Disk/Memory Preflight & Feasibility (Local Lenovo)

- **Packages Currently Missing (Do NOT Install Without Approval):** `scikit-learn`, `joblib`, `scipy` (and deferred optional `lightgbm`, `xgboost`, `catboost`, `torch`).
- **Exact Next-Stage Installation Plan (On Approval):**
  `.\.venv\Scripts\python.exe -m pip install scikit-learn joblib` (`scipy` and `threadpoolctl` install automatically as dependencies; zero GBDTs or PyTorch installed initially).
- **Disk Estimate:** `~150–220 MB` vs measured **`4,563.31 MB` (`4.46 GB`) free disk** (`task-1865`) -> **FEASIBLE**.
- **Live Memory Preflight (`task-1865`):**
  - Measured Lenovo total RAM: **`3,918.61 MB` (`3.83 GB`)**.
  - Current free RAM after test run: **`314.96 MB` (`91.0%` load)** vs `estimated_required_ram_mb = 256.0 MB` (`float32` `M15` `49,376×44` = `8.29 MB`, `H4` `23,272×44` = `3.91 MB`) -> **`sufficient: true`**, provided Windows background apps are kept quiet (`avail_ram_mb` dropped to `~112 MB` under heavier background load in `task-1723`, where `assert_training_resources_available` cleanly blocks execution!).
- **Feasibility Assessment:** Single-threaded (`n_jobs=1`, `float32`, raw bundles released prior to `.fit()`) sequential `RandomForest` baseline (`100` trees, `max_depth=6`) on `XAUUSD` `LONG_HOLD` (`~1–2 min`) and `INTRADAY` (`~3–6 min`) is **feasible locally** once `scikit-learn` & `joblib` are approved. `LightGBM`/`XGBoost`/`CatBoost`/`TCN` remain deferred.
