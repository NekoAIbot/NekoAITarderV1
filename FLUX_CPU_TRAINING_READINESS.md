# Flux CPU readiness | 20 December 2026

**Decision — pre-fit verification pending.** No training, model promotion, trading or export authorized. Retain the V2.1 charter, global LOCKED spec and V1 champion. No GPU or subscription is needed for the scoped random forest. Zero incremental spend assumes access to an existing authorized CPU host with adequate memory and private storage.

## Existing contract

MODEL_IDENTITY.md describes per-symbol daily RF Barrier v1.0 using ordered ret1 and ret5 without a scaler. Preserve that interface and frozen configuration. Legacy RF, XGB, CNN and LSTM artifacts coexist with production regime models. The GPU-named notebook, Drive paths and Colab setup are environment dependencies. There is no CUDA requirement in the scoped sklearn builder. Avoid the full legacy requirements stack including TensorFlow, transformers and RL for a CPU pilot. The inspected local environment has Arrow and NumPy but lacks pandas. Resolve and pin imports on the external host first.

scripts/v2/xauusd_experiment.py has resource checks, causal multi-timeframe features, bilateral preparation, valid-label masks, strategy comparisons and an authorization check at fit. The signed-off scope is limited to native/processed native XAUUSD INTRADAY and LONG_HOLD research with RandomForest. The charter enumerates direction, regime, volatility expansion and future volatility, TP win, cost eligibility, MFE, MAE, expected move and hold duration. Keep outputs confined to research/v2/experiments/xauusd_v21_baseline. A permitted task is not authority to fit.

## Resource envelope

Prior experiment report records 3.83 GiB physical memory and severe contention. Its 49,376 by 44 M15 example needs 8.29 MiB at float32. A million by 44 needs 168 MiB for one matrix alone. Four copies plus OHLC, time indexes, masks, predictions and Python objects can exceed 1 GiB. Stream input and process one style, fold and target at a time. Release unused bundles. Start with one worker and existing 100 trees of depth 6, seed 42. At most 127 nodes per binary tree at that depth. Split search scales roughly with trees × rows × depth × candidate features. For 50k rows and six candidate features this is about 180 million feature visits before implementation effects.

Planning estimates only for a recent four-core CPU using one worker, local SSD and no swapping. Allow 1–3 GiB working memory for scoped preparation, 8 GiB host RAM minimum planning target and 16 GiB for deeper histories. Budget 10 seconds to 5 minutes per 50k-row forest, roughly 15 minutes to 7 hours for 80 comparable fits (two styles × ten targets × four folds), excluding preparation, calibration and final evaluation. Benchmark peak RSS and time after separate authorization. Budget 2 GiB free for scoped inputs and reports beyond environment storage, or full stored market bytes from the manifest plus at least 5 GiB scratch for wider research. Avoid expanding the entire archive. Reject jobs exceeding available memory at preflight.

## Candidates for later approval

| Candidate | Benefit on these data | Risk and required comparison |
|---|---|---|
| Bounded RF | Existing CPU classifier and regressor on tabular features | Compare against constant, strategy-only and simple linear baselines by fold |
| Extra Trees | Randomized splits can reduce search cost | Check seed variance and calibration against RF |
| LightGBM | Histogram splits suit long M1 tables | Cap leaves, bins and threads and measure memory and regime drift |
| CPU XGBoost hist | Regularized nonlinear challenger | Bound depth and rounds, early stop inside validation only |
| CPU CatBoost | Handles categorical session or strategy context | Preserve ordering, prevent target leakage and benchmark overhead |
| Logistic regression | Linear reference and sigmoid calibration | Fit only on past out-of-fold scores and inspect reliability by side |
| HMM and lightweight AR or EWMA | Filter regime probabilities and forecast volatility cheaply | Use forward filtering only, stabilize state identities and test transitions |
| Stacking | Combine complementary signals | Train meta-model only from purged out-of-fold predictions and require net gain after latency |

All alternatives beyond the charter require scope review, feature and serialization parity, a separate validation budget and approval. No feature or policy changes were made.

## Validation gaps and acceptance

1. Use the private matching eligibility spec, manifests and charter. Keep native and resampled tracks separate. Exclude known gaps and warmup and clamp all instruments to common closed-bar cutoffs. Never join on a higher bar's opening time before its close. Replay prefixes and perturb future rows to verify exact feature invariance. Verify spread units, historical coverage and timezone transitions. A selected broker universe and sparse tick window limit generalization. Do not infer historical scalp fills from M1 aggregates.
2. Reconcile decision time, next executable quote, both directions, costs and expiry against hand-checked paths. label_engine.py sets ambiguous target to zero on both branches of mark_ambiguous_as_loss. Test same-bar dual hits and exclude unresolved labels. Check tail masks and ensure future excursion, duration, realized regime and strategy results never enter features. Preserve separate M15 and H4 objectives. Later scalping and short-duration work needs its own authorization, genuine tick replay and M1 alignment for 5/10 minute outcomes.
3. Existing chronological train/validation, walk-forward, test and untouched holdout structures and target-horizon embargo are useful. Verify purge against actual final label timestamps across gaps, simultaneous sides and all tasks. Fit imputation, normalization, feature selection, regime mapping and calibration inside each fold. Freeze a small search budget and record every trial. Select thresholds, dynamic filters, entry and exit rules inside training/validation. Evaluate frozen choices once on test and reserve final holdout for independent signoff. Check prior exposure before calling any period untouched.
4. app/execution_model.py defaults to EURUSD-like fixed spread and slippage with zero commission. Its round_trip_cost excludes commission. Validate gold bid/ask conventions, fees, swaps, latency, rejects, slippage tails and gaps. Reconcile app/risk_manager.py lot bounds with MT5 stop distance, tick value, currency conversion, min/step rounding, margin and aggregate exposure. Reject orders exceeding risk after rounding. Test drawdown stops, stale feed, disconnect and duplicate-order handling in isolation.
5. Require independent strategy-only, model-only and combined comparisons. Report net P&L, profit factor, expectancy per trade, maximum drawdown, Sharpe and Sortino with sampling assumptions, Brier/log loss and reliability curves, turnover and confidence intervals by fold, session, volatility and trend. Stress costs and outages, block-bootstrap trade sequences for Monte Carlo drawdown tails and compare seeds. Evidence for robust profitability, complete regime stress, Monte Carlo and demo forward execution remains outstanding. Predeclare risk limits and acceptance thresholds before fitting. Demo only after separate approval.
6. Preserve feature order, dtypes, timestamp contract, classes, calibrated probabilities, model/version hashes and dependency lock. Trust only authenticated artifacts. Require offline prediction and rejection parity with app/v2/inference.py and user controls, including missing/conflicting inputs, before considering any integration. No production export.

## Next external entry point

After authorization for the next phase, reproduce notebook steps 1–8 in an isolated CPU environment with private paths, network and MT5 disabled and RUN_SCOPED_BASELINE_FIT false. Inspect setup cells before use. Replace the obsolete mount steps operationally. Use inspect_xauusd_native_coverage and run_xauusd_readiness_diagnostics as references. Verify spec and charter hashes, validate the V2 tests in isolation, record dependency versions, fold boundaries, masks, memory and zero-fit evidence. Stop for review before any benchmark or fit call.
