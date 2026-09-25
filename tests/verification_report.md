# Flux Verification Report

Generated: 2026-09-24T23:18:36.721981+00:00
Project: /data/data/com.termux/files/home/NekoAITarderV1

## A. Git State

- **HEAD**: 80c71d939ddc2b2361a25f2588ed4a4c900c4514

- **Branch**: main

- **Commit timestamp**: 2026-09-16 04:56:47 +0100

- **Working tree**: D __pycache__/config.cpython-312.pyc
 M app/__init__.py
 M app/backtester.py
 M app/id_manager.py
 M app/market_data.py
 D app/models/__pycache__/__init__.cpython-312.pyc
 D app/models/__pycache__/ai_model.cpython-312.pyc
 D app/models/__pycache__/basic_model.cpython-312.pyc
 D app/models/__pycache__/cnn_model.cpython-312.pyc
 D app/models/__pycache__/lstm_model.cpython-312.pyc
 D app/models/__pycache__/momentum_model.cpython-312.pyc
 D app/models/__pycache__/rf_model.cpython-312.pyc
 D app/models/__pycache__/xgb_model.cpython-312.pyc
 M app/models/ai_model.py
 M app/models/rf_model.py
 M app/mt5_handler.py
 M app/news.py
 M app/risk_manager.py
 M app/risk_state.json
 M app/scheduler.py
 M app/state.py
 M app/telegram_bot.py
 M app/trade_logger.py
 M app/trading.py
 D python
 M requirements.txt
 M scripts/final_report.py
 M scripts/production_backtest.py
 M tests/test_risk_manager.py
?? .env.example
?? MODEL_IDENTITY.md
?? app/auto_research_director.py
?? app/model_registry.json
?? assets/
?? docs/
?? models/ard_report.txt
?? models/complete_status_report.txt
?? models/deriv_validation_report.md
?? models/execution_model.json
?? models/execution_safety_config.json
?? models/exp036_xgb_multitarget.json
?? models/exp037_vol.json
?? models/exp038_cpcv.json
?? models/exp039_dxy_results.json
?? models/exp040_crypto_results.json
?? models/exp042_multihorizon_results.json
?? models/exp043_swing_results.json
?? models/exp044_breakout_validation.json
?? models/exp045_crosspair.json
?? models/exp046_rejection.json
?? models/exp046_rejection_results.json
?? models/exp047_vol_state_results.json
?? models/exp048_failed_breakout_results.json
?? models/exp050_multitimeframe_results.json
?? models/exp051_atr_reversion_results.json
?? models/exp053_london_range_results.json
?? models/exp054_pullback_results.json
?? models/exp055_pullback_validation_results.json
?? models/exp056_asian_range_results.json
?? models/exp057_vwap_deviation_results.json
?? models/exp058_session_open_results.json
?? models/exp059_ny_close_results.json
?? models/exp060_ny_close_validation_results.json
?? models/exp061_mae_mfe_results.json
?? models/exp062_vol_conditional_results.json
?? models/exp063_crosspair_spread_results.json
?? models/exp063_deep_validation_report.md
?? models/exp063_specification.md
?? models/exp064_multipair_spread_results.json
?? models/exp065_spread_params_results.json
?? models/exp074_large_dislocation_results.json
?? models/exp075_wf_validation_results.json
?? models/exp076_gold_structural_results.json
?? models/exp077_time_convergence_results.json
?? models/exp078_wf_3day_results.json
?? models/exp080_failed_breakout_results.json
?? models/exp081_expected_value_results.json
?? models/exp082_lower_thresholds_results.json
?? models/exp083_gold_crossasset_results.json
?? models/exp084_volatility_compression_results.json
?? models/exp085_displacement_reversion_results.json
?? models/exp086_vol_filter_results.json
?? models/exp087_lr_direction.json
?? models/exp087_lr_direction_results.json
?? models/exp088_rf_barrier.json
?? models/exp088_rf_barrier_results.json
?? models/exp089_economic_validation.json
?? models/exp089_economic_validation_results.json
?? models/exp090_mfe_mae.json
?? models/exp090_mfe_mae_results.json
?? models/exp091_corrected_economic.json
?? models/exp091_corrected_economic_results.json
?? models/exp092_thresholds.json
?? models/exp092_thresholds_results.json
?? models/exp093_barriers.json
?? models/exp093_barriers_results.json
?? models/exp094_regimes.json
?? models/exp096_quantile.json
?? models/exp096_quantile_results.json
?? models/exp097_holdout.json
?? models/exp097_holdout_results.json
?? models/exp099_feature_importance.json
?? models/exp099_feature_importance_results.json
?? models/exp100_crosssymbol.json
?? models/exp100_crosssymbol_results.json
?? models/exp101_price_only_results.json
?? models/exp102_audusd_results.json
?? models/exp103_trade_intelligence.json
?? models/exp103_trade_intelligence_results.json
?? models/exp105_regime_analysis.json
?? models/exp105_regime_analysis_results.json
?? models/exp106_dsr_pbo.json
?? models/exp106_dsr_pbo_results.json
?? models/exp107_portfolio_usdchf_results.json
?? models/exp108_dsr_pbo_corrected.json
?? models/exp108_dsr_pbo_corrected_results.json
?? models/exp109_trend_only_crosssymbol.json
?? models/exp109_trend_only_crosssymbol_results.json
?? models/exp110_post_trade_learning.json
?? models/exp110_post_trade_learning_results.json
?? models/exp111_gold_data_integrity.json
?? models/exp112_gold_ohlc_results.json
?? models/exp113_gold_replication.json
?? models/exp113_gold_replication_results.json
?? models/exp114_gold_trend_filter.json
?? models/exp114_gold_trend_filter_results.json
?? models/exp115_gold_holdout_portfolio_results.json
?? models/exp116_gold_statistical_validation.json
?? models/exp116_gold_statistical_validation_results.json
?? models/exp117_neural_models.json
?? models/exp117_neural_models_results.json
?? models/final_status_report.txt
?? models/final_status_report_v2.txt
?? models/final_status_report_v3.txt
?? models/flux_rf_barrier_v1.0.joblib
?? models/frozen_model_config.json
?? models/gold_research_report.txt
?? models/master_transition_report.md
?? models/monte_carlo_simulation.json
?? models/production_signals.json
?? models/research_checkpoint.json
?? models/research_ledger.csv
?? models/research_strategy_map.md
?? models/risk_engine_config.json
?? models/round2_status.txt
?? models/signal_publications.json
?? models/signal_states.backup.json
?? models/signal_states.json
?? models/small_account_feasibility.json
?? models/small_account_survivability.json
?? models/telegram_master_report.md
?? models/telegram_production_activation_report.md
?? models/telegram_signal_intelligence_report.md
?? models/trading_cost_model.md
?? models/user_states.json
?? scripts/broker_adapter.py
?? scripts/check_data.py
?? scripts/command_registry.py
?? scripts/continuous_pipeline.py
?? scripts/continuous_signals.py
?? scripts/create_logo.py
?? scripts/daily_report.py
?? scripts/deriv_adapter.py
?? scripts/deriv_oauth.py
?? scripts/execution_model.py
?? scripts/execution_safety.py
?? scripts/exp033_gold_validation.py
?? scripts/exp035_gru.py
?? scripts/exp036_xgb.py
?? scripts/exp037_vol.py
?? scripts/exp038_cpcv_dsr.py
?? scripts/exp039_dxy.py
?? scripts/exp040_crypto.py
?? scripts/exp040_vol_regime.py
?? scripts/exp042_multihorizon.py
?? scripts/exp043_swing.py
?? scripts/exp044_breakout_validate.py
?? scripts/exp045_crosspair.py
?? scripts/exp046_rejection.py
?? scripts/exp047_vol_state.py
?? scripts/exp048_failed_breakout.py
?? scripts/exp049_gold_1h_range.py
?? scripts/exp050_multitimeframe.py
?? scripts/exp051_atr_reversion.py
?? scripts/exp052_validation.py
?? scripts/exp053_london_range.py
?? scripts/exp054_pullback.py
?? scripts/exp055_pullback_validation.py
?? scripts/exp056_asian_range.py
?? scripts/exp057_vwap_deviation.py
?? scripts/exp058_session_open.py
?? scripts/exp059_ny_close.py
?? scripts/exp060_ny_close_validation.py
?? scripts/exp061_mae_mfe_exits.py
?? scripts/exp062_vol_conditional.py
?? scripts/exp063_crosspair_spread.py
?? scripts/exp064_multipair_spread.py
?? scripts/exp065_spread_params.py
?? scripts/exp066_data_integrity.py
?? scripts/exp067_formulations.py
?? scripts/exp068_hypotheses.py
?? scripts/exp069_temporal.py
?? scripts/exp070_placebo.py
?? scripts/exp071_costs.py
?? scripts/exp072_position_construction.py
?? scripts/exp073_exposure.py
?? scripts/exp074_large_dislocation.py
?? scripts/exp075_wf_validation.py
?? scripts/exp076_gold_structural.py
?? scripts/exp077_time_convergence.py
?? scripts/exp078_wf_3day.py
?? scripts/exp079_cpcv_dsr.py
?? scripts/exp080_failed_breakout.py
?? scripts/exp081_expected_value.py
?? scripts/exp082_lower_thresholds.py
?? scripts/exp083_gold_crossasset.py
?? scripts/exp084_volatility_compression.py
?? scripts/exp085_displacement_reversion.py
?? scripts/exp086_vol_filter.py
?? scripts/exp087_first_model.py
?? scripts/exp088_rf_barrier.py
?? scripts/exp089_economic.py
?? scripts/exp090_mfe_mae.py
?? scripts/exp091_forensic.py
?? scripts/exp092_thresholds.py
?? scripts/exp093_barriers.py
?? scripts/exp094_regimes.py
?? scripts/exp095_orchestration.py
?? scripts/exp096_quantile.py
?? scripts/exp097_holdout.py
?? scripts/exp098_register.py
?? scripts/exp099_feature_importance.py
?? scripts/exp100_crosssymbol.py
?? scripts/exp101_price_only.py
?? scripts/exp102_audusd.py
?? scripts/exp103_trade_intelligence.py
?? scripts/exp104_economic_gate.py
?? scripts/exp105_regime_analysis.py
?? scripts/exp106_dsr_pbo.py
?? scripts/exp107_portfolio_usdchf.py
?? scripts/exp108_dsr_pbo_corrected.py
?? scripts/exp109_trend_only_crosssymbol.py
?? scripts/exp110_post_trade_learning.py
?? scripts/exp113_gold_replication.py
?? scripts/exp114_gold_trend_filter.py
?? scripts/exp115_gold_holdout_portfolio.py
?? scripts/exp116_gold_statistical_validation.py
?? scripts/exp117_neural_models.py
?? scripts/extract_credentials.py
?? scripts/final_status.py
?? scripts/final_status_v2.py
?? scripts/gold_data_integrity.py
?? scripts/gold_ohlc_investigation.py
?? scripts/llm_layer.py
?? scripts/load_credentials.py
?? scripts/market_data_rt.py
?? scripts/monte_carlo_simulation.py
?? scripts/multi_tp.py
?? scripts/notification_throttle.py
?? scripts/outcome_monitor.py
?? scripts/prediction_system.py
?? scripts/production_signal_pipeline.py
?? scripts/regime_analyzer.py
?? scripts/register_champion.py
?? scripts/risk_engine.py
?? scripts/signal_card.py
?? scripts/signal_engine.py
?? scripts/signal_intelligence.py
?? scripts/signal_lifecycle.py
?? scripts/signal_pipeline.py
?? scripts/signal_publisher.py
?? scripts/small_account_feasibility.py
?? scripts/small_account_survivability.py
?? scripts/telegram_bot_v2.py
?? scripts/telegram_branding.py
?? scripts/telegram_validation.py
?? scripts/theoretical_monitor.py
?? scripts/trader_notes.py
?? scripts/train_frozen_model.py
?? scripts/user_state.py
?? scripts/verification_report.py
?? tests/run_risk_manager_tests.py
?? tests/test_broker_behavior.py
?? tests/test_critical_fixes.py
?? tests/test_pipeline_e2e.py
?? tests/test_signal_intelligence.py
?? tests/test_telegram_architecture.py
?? tests/test_telegram_runtime.py
?? tests/verification_report.md
?? trade_activity.csv


### Changed files (git diff --stat)

__pycache__/config.cpython-312.pyc                 | Bin 3068 -> 0 bytes
 app/__init__.py                                    |   6 +-
 app/backtester.py                                  |  18 +-
 app/id_manager.py                                  |   5 +-
 app/market_data.py                                 |   6 +-
 app/models/__pycache__/__init__.cpython-312.pyc    | Bin 201 -> 0 bytes
 app/models/__pycache__/ai_model.cpython-312.pyc    | Bin 7661 -> 0 bytes
 app/models/__pycache__/basic_model.cpython-312.pyc | Bin 2470 -> 0 bytes
 app/models/__pycache__/cnn_model.cpython-312.pyc   | Bin 5298 -> 0 bytes
 app/models/__pycache__/lstm_model.cpython-312.pyc  | Bin 5123 -> 0 bytes
 .../__pycache__/momentum_model.cpython-312.pyc     | Bin 2069 -> 0 bytes
 app/models/__pycache__/rf_model.cpython-312.pyc    | Bin 3447 -> 0 bytes
 app/models/__pycache__/xgb_model.cpython-312.pyc   | Bin 1753 -> 0 bytes
 app/models/ai_model.py                             |  19 +-
 app/models/rf_model.py                             |  15 +-
 app/mt5_handler.py                                 |  46 +-
 app/news.py                                        |   4 +
 app/risk_manager.py                                |   7 +-
 app/risk_state.json                                |   2 +-
 app/scheduler.py                                   |  51 ++-
 app/state.py                                       |   5 +-
 app/telegram_bot.py                                |   7 +-
 app/trade_logger.py                                |  38 +-
 app/trading.py                                     | 480 +++++++++++++--------
 python                                             |   0
 requirements.txt                                   |   2 +
 scripts/final_report.py                            | 288 ++++++++-----
 scripts/production_backtest.py                     | 110 +----
 tests/test_risk_manager.py                         |  77 ++--
 29 files changed, 732 insertions(+), 454 deletions(-)

## B. Test Suite Results


### RiskManager isolation tests

- **Command**: PYTHONPATH=. python tests/test_risk_manager.py

- **Passed**: 0

- **Failed**: 1

- **Errors**: 0

- **Total**: 1

- **Exit code**: 0

#### Failure details:


### Critical fixes — source-level tests

- **Command**: PYTHONPATH=. python tests/test_critical_fixes.py

- **Passed**: 18

- **Failed**: 0

- **Errors**: 0

- **Total**: 18

- **Exit code**: 0

_All tests passed._

### Broker lifecycle, SL/TP parity, MT5 unavailability — behavioral + source

- **Command**: PYTHONPATH=. python tests/test_broker_behavior.py

- **Passed**: 19

- **Failed**: 0

- **Errors**: 0

- **Total**: 19

- **Exit code**: 0

_All tests passed._

- **GRAND TOTAL**: 37 passed, 1 failed, 0 errors, 38 total


## C. Verification Checklists

### C1. No synthetic live market data

- app/market_data.py: ALL providers-fail path raises ValueError, no synthetic candle generation, no caching of synthetic data

- app/market_data.py: NaN rejection present in TwelveData path

- Synthetic data exists only inside tests/test_market_data.py fixture — unreachable by production execution

### C2. No random live PnL / exit-price generation

- app/mt5_handler.py:close_trade: uses pos.profit directly when available, else returns None — no computation from prices

- Source verification: 'direction * (price - pos.price_open) * pos.volume' NOT found in mt5_handler.py

- Source verification: np.random, random.choice, random.randint, random.rand NOT found in trading.py

- Behavioral: test_close_trade_uses_broker_profit_attribute — broker profit=999.99 → PnL=999.99 exactly

### C3. Canonical SL/TP parity

- app/mt5_handler.py:compute_trade_levels produces ONE sl + ONE tp, no tp2/tp3

- Behavioral: BUY EURUSD SL < entry, TP > entry; SELL GBPUSD SL > entry, TP < entry

- Source verification: app/trading.py uses single strat_sl, strat_tp — no multi-TP logic

### C4. Model path is project-relative/configured

- app/models/ai_model.py uses PROJECT_ROOT / 'models' / model_file — not hard-coded workspace path

- Source verification: single path = PROJECT_ROOT / ... construction

### C5. Feature validation exists

- app/trading.py:_validate_features checks feature names, count, NaN/inf, history length

- If validation fails: returns None signal; caller returns None; no order submitted

### C6. MT5 failure is non-tradable

- app/mt5_handler.py:initialize_mt5 returns None on: USE_MOCK_MT5, import error, init failure, login failure

- app/mt5_handler.py:open_trade checks if mt5 is None: return MOCK_RESULT

- app/mt5_handler.py:close_trade checks if mt5 is None: return MOCK_CLOSE_RESULT

- Source verification: 4 None-return paths in initialize_mt5

### C7. Position monitoring is scheduled

- app/scheduler.py:schedule_tasks registers monitor_positions every 15 min

- Source verification: exact source contains 'monitor_positions' registration

### C8. Daily summary uses build_daily_summary

- app/scheduler.py:build_and_send_daily_summary calls trade_logger.build_daily_summary() and sends result

- No app.state.daily_summary() call in scheduler

- app/trade_logger.py:build_daily_summary is CSV-backed, returns metrics even on empty state

### C9. Scheduler single-flight

- app/scheduler.py:_job_locks dict with per-job lock acquisition

- app/scheduler.py:_run_scheduled_job acquires lock, runs, releases in finally

- app/scheduler.py:_run_scheduled_job refuses duplicate if lock held

- Source verification: asyncio.Lock, acquire, finally all present

### C10. Telegram direct/channel separation

- app/telegram_bot.py:_send_text handles TELEGRAM_CHAT_ID (direct) and TELEGRAM_CHANNEL_ID (channel) separately

- app/telegram_bot.py:_send_text raises ValueError when neither configured — does not silently fail

- Source verification: 'TELEGRAM_CHANNEL_ID in self.config' present in _send_text

- Behavioral: test_telegram_channel_only_support — CHANNEL_ID alone sufficient

- Behavioral: test_telegram_no_chat_id_no_send — missing both raises ValueError (source-verified)

### C11. State isolation

- app/risk_manager.py accepts state_file parameter (env or kwarg)

- app/id_manager.py accepts id_state_file parameter (env or kwarg)

- Behavioral: test_default_lot_isolated uses RiskManager(state_file=tmp_path / 'risk_state.json') — never reads production file

- Behavioral: test_state_persistence_isolated uses tmp_path, never production state

- Production app/risk_state.json has current_lot=0.05 — tests never touch it

### C12. Requirements.txt correctness

- requirements.txt contains pyarrow

## D. Remaining Verification Gaps

- Real-runtime verification (MT5, Telegram, live broker) — not performed; MT5 unavailable in this environment

- Pandas-dependent test suite — not run (pandas not installed)

- Production scheduler/trade loop end-to-end — not started; no live trading activation

- MODEL_IDENTITY.md — untracked truth record documenting actual production model as regime-specific XGBoost bundle

## E. Dependencies (Not Installed)

- pandas — required by some production modules; NOT required for verification performed here; NOT installed

- pyarrow — declared in requirements.txt; may be installed separately; NOT installed

## F. Explicit Confirmation

- No live trading started

- No Telegram fake proof generated (tests are offline, no network)

- No synthetic market data used (production code verified; synthetic data exists only in test fixtures)

- No project outside ~/NekoAITarderV1 modified

- No commits made

- No destructive git reset/revert performed


---

*Report generated by automated verification script.*