"""
FLUX V2.1 — Unit & Adversarial Verification Suite for Multi-Strategy,
Trading-Style Architecture, User Control Layer, Tournament, and XAUUSD Readiness
"""

from datetime import datetime, timedelta, timezone
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from app.v2.inference import V2InferenceEngine
from app.v2.user_control import (
    FluxUserControlState,
    TelegramStyleCommandHandler,
)
from scripts.v2.eligibility_enforcer import (
    EligibilityBundle,
    EligibilityEnforcer,
    EligibilityViolationError,
    PIP_SIZES,
    SourceProvenance,
    TF_SECONDS,
)
from scripts.v2.label_engine import BarrierOutcome, TradeDirection
from scripts.v2.strategies import (
    StrategyFamily,
    StrategyRegistry,
    StrategySignal,
    align_10min_prospective_targets_from_m1,
    build_causal_market_arrays,
)
from scripts.v2.strategy_tournament import (
    MultiStrategyDecision,
    MultiStrategyDecisionEngine,
    StrategyTournamentEvaluator,
    StrategyTournamentMetrics,
    TournamentConfig,
    build_chronological_split_plan,
    fit_predictive_model_authorized,
)
from scripts.v2.trading_styles import (
    EXPLICIT_STYLES,
    OperationalMode,
    OpportunityState,
    StyleTargetBuilder,
    TradingStyle,
    _classify_causal_regime,
    get_default_xauusd_style_profiles,
)
from scripts.v2.xauusd_experiment import (
    DEFAULT_MULTI_TASK_BENCHMARK,
    PREDICTIVE_TASK_SPECS,
    REGIME_LABEL_MAP,
    _resolve_available_model_builders,
    evaluate_strategy_model_complementarity,
    prepare_bilateral_style_datasets,
    prepare_xauusd_style_dataset,
    run_xauusd_authorized_model_benchmark,
)


def _make_synthetic_xauusd_bundle(
    n_bars: int = 360,
    timeframe: str = "M15",
    step_sec: int = 900,
    start_epoch: int = 1704153600,  # 2024-01-02T00:00:00Z
    volatility: float = 2.4,
    spread_price: float = 0.25,
) -> EligibilityBundle:
    rng = np.random.default_rng(12345)
    ts = np.array([start_epoch + i * step_sec for i in range(n_bars)], dtype=np.int64)
    drift = 0.25 * np.sin(np.linspace(0, 6.0 * np.pi, n_bars)) + rng.normal(0.0, volatility * 0.4, n_bars)
    closes = 2050.0 + np.cumsum(drift)
    opens = np.concatenate(([2050.0], closes[:-1]))
    wick_up = np.abs(rng.normal(volatility * 0.45, volatility * 0.25, n_bars))
    wick_dn = np.abs(rng.normal(volatility * 0.45, volatility * 0.25, n_bars))
    highs = np.maximum(opens, closes) + wick_up
    lows = np.minimum(opens, closes) - wick_dn
    vols = np.full(n_bars, 120.0, dtype=np.float64)
    spreads = np.full(n_bars, spread_price, dtype=np.float64)
    elig = np.ones(n_bars, dtype=bool)
    sparse = np.zeros(n_bars, dtype=bool)
    disc = np.zeros(n_bars, dtype=bool)
    incomp = np.zeros(n_bars, dtype=bool)

    prov = SourceProvenance(
        symbol="XAUUSD",
        timeframe=timeframe,
        track="native",
        source_path="synthetic://xauusd",
        sha256="A" * 64,
        spec_version="FLUX_V2.1_ELIGIBILITY_SPEC_1.1",
        min_utc=datetime.fromtimestamp(int(ts[0]), tz=timezone.utc),
        max_utc=datetime.fromtimestamp(int(ts[-1]), tz=timezone.utc),
        aligned_cutoff_utc=None,
        total_raw_rows=n_bars,
        eligible_rows=n_bars,
        sparse_rows=0,
        discontinuity_count=0,
        incomplete_trimmed_rows=0,
        exclusion_reasons=(),
        pip_size=PIP_SIZES["XAUUSD"],
    )
    return EligibilityBundle(
        timestamps_utc=ts,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        volumes=vols,
        spreads=spreads,
        is_eligible=elig,
        is_sparse_regime=sparse,
        is_discontinuity=disc,
        is_incomplete_bucket=incomp,
        provenance=prov,
    )


class TestUserControlAndStyleSeparation(unittest.TestCase):
    """Tests Section 1, 2, and 3: explicit TradingStyle vs OperationalMode isolation."""

    def test_style_selection_audited_and_isolated_from_operational_mode(self):
        ctrl = FluxUserControlState(
            initial_style=TradingStyle.INTRADAY,
            operational_mode=OperationalMode.RESEARCH,
            instrument="XAUUSD",
            account_risk_cap_pct=0.50,
        )
        for target_style in EXPLICIT_STYLES + (TradingStyle.AUTO,):
            ev = ctrl.select_style(target_style, actor="tester", reason="style unit test")
            self.assertEqual(ev.new_style, target_style.value)
            self.assertEqual(ev.operational_mode_unchanged, OperationalMode.RESEARCH.value)
            self.assertEqual(ctrl.operational_mode, OperationalMode.RESEARCH)
            risk_snap = ctrl.get_risk_configuration()
            self.assertLessEqual(risk_snap.max_risk_per_trade_pct, 0.50)

        self.assertEqual(len(ctrl.audit_log), 5)
        with self.assertRaises(PermissionError):
            ctrl.set_operational_mode(OperationalMode.LIVE)

    def test_telegram_style_commands_preserve_mode_and_report_horizon(self):
        ctrl = FluxUserControlState(
            initial_style=TradingStyle.INTRADAY,
            operational_mode=OperationalMode.PAPER,
            instrument="XAUUSD",
        )
        bot = TelegramStyleCommandHandler(ctrl)
        resp = bot.handle_command("/style scalping")
        self.assertTrue(resp["ok"])
        self.assertEqual(ctrl.trading_style, TradingStyle.SCALPING)
        self.assertEqual(ctrl.operational_mode, OperationalMode.PAPER)
        self.assertEqual(resp["data"]["horizon"]["primary_timeframe"], "M5")

        bad = bot.handle_command("/style martingale_yolo")
        self.assertFalse(bad["ok"])
        self.assertEqual(ctrl.trading_style, TradingStyle.SCALPING)

        strat_resp = bot.handle_command("/strategies")
        self.assertTrue(strat_resp["ok"])
        self.assertGreaterEqual(len(strat_resp["data"]), 5)


class TestModeSpecificTargetsAndCausality(unittest.TestCase):
    """Tests Section 4, 5, 8, 10: horizon-specific targets, cost hurdle, and zero future leakage."""

    def test_scalping_rejects_sub_cost_expected_moves(self):
        # Case A: Tiny volatility (< min_volatility_pips=55) produces zero qualifying outcomes
        low_vol_bundle = _make_synthetic_xauusd_bundle(n_bars=180, timeframe="M5", step_sec=300, volatility=0.05)
        prof = get_default_xauusd_style_profiles()[TradingStyle.SCALPING]
        tb = StyleTargetBuilder(prof, pip_size=0.01)
        self.assertEqual(len(tb.build_targets_from_bundle(low_vol_bundle, direction=TradeDirection.LONG)), 0)

        # Case B: Marginal volatility (~62 pips > 55 min_vol, < ~68.3 cost hurdle floor)
        # builds target records but forces passes_cost_hurdle=False and direction_target=0.
        n_bars = 180
        ts = np.array([1704153600 + i * 300 for i in range(n_bars)], dtype=np.int64)
        closes = np.full(n_bars, 2050.0, dtype=np.float64)
        opens = np.full(n_bars, 2050.0, dtype=np.float64)
        highs = np.full(n_bars, 2050.31, dtype=np.float64)
        lows = np.full(n_bars, 2049.69, dtype=np.float64)  # true range = 0.62 USD = 62 pips
        marginal_bundle = _make_synthetic_xauusd_bundle(n_bars=n_bars, timeframe="M5", step_sec=300)
        marginal_bundle.timestamps_utc = ts
        marginal_bundle.opens = opens
        marginal_bundle.highs = highs
        marginal_bundle.lows = lows
        marginal_bundle.closes = closes

        recs = tb.build_targets_from_bundle(marginal_bundle, direction=TradeDirection.LONG)
        self.assertGreater(len(recs), 0)
        self.assertTrue(all(not r.passes_cost_hurdle for r in recs))
        self.assertTrue(all(r.opportunity_state == OpportunityState.SUB_COST_UNECONOMIC for r in recs))
        self.assertTrue(all(r.opportunity_target is None for r in recs))

    def test_strategy_signals_and_market_arrays_strictly_causal(self):
        b1 = _make_synthetic_xauusd_bundle(n_bars=260, timeframe="M15", step_sec=900, volatility=2.8)
        b2 = _make_synthetic_xauusd_bundle(n_bars=260, timeframe="M15", step_sec=900, volatility=2.8)
        # Mutate future bars [181..259] dramatically in b2
        b2.closes[181:] += 400.0
        b2.highs[181:] += 420.0
        b2.lows[181:] += 380.0

        reg = StrategyRegistry()
        s1 = reg.evaluate_all_bars(b1, style=TradingStyle.INTRADAY, include_short_horizon=True)
        s2 = reg.evaluate_all_bars(b2, style=TradingStyle.INTRADAY, include_short_horizon=True)

        for sid in s1:
            for bar in range(181):
                self.assertEqual(s1[sid][bar].direction, s2[sid][bar].direction)
                self.assertEqual(s1[sid][bar].raw_confidence, s2[sid][bar].raw_confidence)
                self.assertEqual(s1[sid][bar].invalidation_price, s2[sid][bar].invalidation_price)

    def test_all_eleven_strategy_families_present_and_rollover_blocked(self):
        reg = StrategyRegistry()
        defs = reg.list_definitions(instrument="XAUUSD")
        fams = {d.family for d in defs}
        self.assertEqual(len(fams), len(StrategyFamily))

        # Construct bundle landing in XAUUSD rollover 21:00 UTC
        b = _make_synthetic_xauusd_bundle(n_bars=120, timeframe="M15", step_sec=900, start_epoch=1704153600)
        ma = build_causal_market_arrays(b, short_horizon_enabled=False)
        sigs = reg.evaluate_all_bars(b, style=TradingStyle.INTRADAY, market_arrays=ma)
        for sig in sigs["XAUUSD_ASIAN_SWEEP_LONDON_RECLAIM"]:
            hr = datetime.fromtimestamp(sig.timestamp_utc, tz=timezone.utc).hour
            if hr in (21, 22):
                self.assertFalse(sig.is_entry)
                self.assertEqual(sig.direction, 0)


class TestTournamentConflictAutoAndGate(unittest.TestCase):
    """Tests Section 6, 7, 9, 11, 12: OOS routing, regime disabling, conflict NO_TRADE, AUTO, and LOCKED gate."""

    def test_conflict_and_disabled_regime_enforce_no_trade(self):
        eng = MultiStrategyDecisionEngine(min_net_score=0.2, max_conflict_ratio=0.40)
        tm_long = StrategyTournamentMetrics(
            strategy_id="STRAT_L", family="A", style="INTRADAY", timeframe="M15",
            direction_scope="LONG_ONLY", n_bars_evaluated=500, n_trades=20,
            trade_frequency_per_1000_bars=40.0, win_rate=0.60, gross_expectancy_pips=45.0,
            net_expectancy_pips=18.0, profit_factor=1.6, avg_reward_to_risk=1.4,
            max_drawdown_pips=80.0, avg_mfe_pips=95.0, avg_mae_pips=45.0, mfe_mae_ratio=2.1,
            avg_hold_bars=6.0, hold_period_distribution={}, walk_forward_positive_folds=3,
            walk_forward_total_folds=4, walk_forward_stability_score=0.75,
            regime_breakdown={}, disabled_regimes=("RANGE_COMPRESSION",),
            cost_sensitivity={}, eligible_to_route=True, oos_weight=0.80, disable_reasons=(),
        )
        tm_short = StrategyTournamentMetrics(
            strategy_id="STRAT_S", family="K", style="INTRADAY", timeframe="M15",
            direction_scope="SHORT_ONLY", n_bars_evaluated=500, n_trades=20,
            trade_frequency_per_1000_bars=40.0, win_rate=0.58, gross_expectancy_pips=44.0,
            net_expectancy_pips=17.0, profit_factor=1.55, avg_reward_to_risk=1.3,
            max_drawdown_pips=75.0, avg_mfe_pips=92.0, avg_mae_pips=46.0, mfe_mae_ratio=2.0,
            avg_hold_bars=6.0, hold_period_distribution={}, walk_forward_positive_folds=3,
            walk_forward_total_folds=4, walk_forward_stability_score=0.75,
            regime_breakdown={}, disabled_regimes=(),
            cost_sensitivity={}, eligible_to_route=True, oos_weight=0.78, disable_reasons=(),
        )

        sig_l = StrategySignal("STRAT_L", StrategyFamily.TREND_FOLLOWING, 100, 1704200000, 1, True, 0.85, 2040.0, "sl", "bar", "TRENDING_EXPANSION")
        sig_s = StrategySignal("STRAT_S", StrategyFamily.INDEPENDENT_SHORT, 100, 1704200000, -1, True, 0.82, 2060.0, "sl", "bar", "TRENDING_EXPANSION")

        # 1) Conflicting strong LONG vs SHORT -> NO_TRADE (even though L > S slightly)
        dec_conflict = eng.decide(
            TradingStyle.INTRADAY, [sig_l, sig_s],
            {"STRAT_L": tm_long, "STRAT_S": tm_short},
            current_regime="TRENDING_EXPANSION",
        )
        self.assertEqual(dec_conflict.action, "NO_TRADE")
        self.assertIn("conflict", dec_conflict.decision_reason.lower())

        # 2) Disabled regime blocks STRAT_L -> NO_TRADE
        dec_regime = eng.decide(
            TradingStyle.INTRADAY, [sig_l],
            {"STRAT_L": tm_long},
            current_regime="RANGE_COMPRESSION",
        )
        self.assertEqual(dec_regime.action, "NO_TRADE")
        self.assertIn("STRAT_L(REGIME_DISABLED:RANGE_COMPRESSION)", dec_regime.disabled_or_blocked_strategies)

        # 3) Inference layer honors MultiStrategyDecision NO_TRADE
        inf = V2InferenceEngine()
        feats = {f: 0.01 for f in inf.feature_schema}
        feats["trend_regime"] = 1.0
        feats["breakout_20"] = 0.90
        pred = inf.predict_with_style_decision("XAUUSD", feats, dec_conflict)
        self.assertEqual(pred.action, "NO_TRADE")
        self.assertFalse(inf.config.get("allow_mt5_execution", True))

    def test_auto_mode_never_prefers_frequency_over_oos_ev_and_falls_back_to_no_trade(self):
        eng = MultiStrategyDecisionEngine()
        tm_freq = StrategyTournamentMetrics(
            strategy_id="HIGH_FREQ", family="D", style="SCALPING", timeframe="M5",
            direction_scope="ASYMMETRIC", n_bars_evaluated=1000, n_trades=450,
            trade_frequency_per_1000_bars=450.0, win_rate=0.51, gross_expectancy_pips=39.0,
            net_expectancy_pips=4.0, profit_factor=1.08, avg_reward_to_risk=1.05,
            max_drawdown_pips=120.0, avg_mfe_pips=45.0, avg_mae_pips=40.0, mfe_mae_ratio=1.1,
            avg_hold_bars=3.0, hold_period_distribution={}, walk_forward_positive_folds=2,
            walk_forward_total_folds=4, walk_forward_stability_score=0.50,
            regime_breakdown={}, disabled_regimes=(), cost_sensitivity={},
            eligible_to_route=True, oos_weight=0.20, disable_reasons=(),
        )
        tm_quality = StrategyTournamentMetrics(
            strategy_id="HIGH_EV", family="A", style="SHORT_HOLD", timeframe="H1",
            direction_scope="LONG_ONLY", n_bars_evaluated=1000, n_trades=28,
            trade_frequency_per_1000_bars=28.0, win_rate=0.64, gross_expectancy_pips=120.0,
            net_expectancy_pips=62.0, profit_factor=1.95, avg_reward_to_risk=1.8,
            max_drawdown_pips=90.0, avg_mfe_pips=190.0, avg_mae_pips=75.0, mfe_mae_ratio=2.5,
            avg_hold_bars=6.0, hold_period_distribution={}, walk_forward_positive_folds=4,
            walk_forward_total_folds=4, walk_forward_stability_score=1.0,
            regime_breakdown={}, disabled_regimes=(), cost_sensitivity={},
            eligible_to_route=True, oos_weight=1.40, disable_reasons=(),
        )
        d_scalp = eng.decide(TradingStyle.SCALPING, [
            StrategySignal("HIGH_FREQ", StrategyFamily.BREAKOUT, 10, 1704200000, 1, True, 0.9, 2040.0, "sl", "b", "BALANCED")
        ], {"HIGH_FREQ": tm_freq}, "BALANCED")
        d_sh = eng.decide(TradingStyle.SHORT_HOLD, [
            StrategySignal("HIGH_EV", StrategyFamily.TREND_FOLLOWING, 10, 1704200000, 1, True, 0.8, 2030.0, "sl", "b", "TRENDING_EXPANSION")
        ], {"HIGH_EV": tm_quality}, "TRENDING_EXPANSION")

        auto_win = eng.select_auto_style({
            TradingStyle.SCALPING: (d_scalp, [tm_freq]),
            TradingStyle.SHORT_HOLD: (d_sh, [tm_quality]),
        })
        self.assertEqual(auto_win.effective_style, TradingStyle.SHORT_HOLD)
        self.assertEqual(auto_win.action, "BUY")

        # When neither style is eligible, AUTO must emit NO_TRADE
        d_none = eng.decide(TradingStyle.INTRADAY, [], {}, "BALANCED")
        auto_empty = eng.select_auto_style({TradingStyle.INTRADAY: (d_none, [])})
        self.assertEqual(auto_empty.action, "NO_TRADE")
        self.assertIsNone(auto_empty.effective_style)

    def test_chronological_splits_purged_and_training_gate_locked(self):
        b = _make_synthetic_xauusd_bundle(n_bars=420, timeframe="M15", step_sec=900, volatility=2.6)
        prof = get_default_xauusd_style_profiles()[TradingStyle.INTRADAY]
        ds = prepare_xauusd_style_dataset(b, prof, direction=TradeDirection.LONG, warmup_bars=100, n_wf_splits=3)
        sp = ds["split_plan"]

        # Verify strict disjoint chronological ordering & purging
        tv_set = set(sp.train_val_idx.tolist())
        te_set = set(sp.test_idx.tolist())
        ho_set = set(sp.untouched_holdout_idx.tolist())
        self.assertEqual(len(tv_set & te_set), 0)
        self.assertEqual(len(tv_set & ho_set), 0)
        self.assertEqual(len(te_set & ho_set), 0)
        self.assertLess(sp.train_val_end_utc, sp.test_start_utc)
        self.assertLess(sp.test_end_utc, sp.holdout_start_utc)

        ext_ts = ds["exit_timestamps_utc"]
        self.assertTrue(np.all(ext_ts[sp.train_val_idx] < (sp.test_start_utc - sp.embargo_seconds)))
        self.assertTrue(np.all(ext_ts[sp.test_idx] < (sp.holdout_start_utc - sp.embargo_seconds)))
        horizon_close = b.timestamps_utc[ds["signal_bars"] + prof.target_hold_bars] + 900
        self.assertTrue(np.any(horizon_close > ext_ts + 900))
        np.testing.assert_array_equal(ds["label_available_timestamps_utc"], horizon_close)
        self.assertTrue(np.all(horizon_close[sp.train_val_idx] < sp.test_start_utc - sp.embargo_seconds))
        self.assertTrue(np.all(horizon_close[sp.test_idx] < sp.holdout_start_utc - sp.embargo_seconds))
        for train, val in sp.walk_forward_folds:
            self.assertTrue(np.all(horizon_close[train] < ds["signal_timestamps_utc"][val[0]] - sp.embargo_seconds))

        # Verify tournament executes OOS cleanly while training gate refuses fitting
        tour = StrategyTournamentEvaluator(config=TournamentConfig(min_oos_trades=3)).evaluate_style_tournament(b, prof, n_wf_splits=3)
        self.assertEqual(tour["style"], "INTRADAY")
        self.assertGreater(len(tour["leaderboard"]), 0)

        gate_status, _ = EligibilityEnforcer.check_spec_gate_status()
        self.assertEqual(gate_status, "LOCKED")

        class _DummyModel:
            def fit(self, X, y):
                return self

        with self.assertRaises(EligibilityViolationError):
            fit_predictive_model_authorized(_DummyModel(), ds["X"], ds["y_direction"])
        with self.assertRaises(EligibilityViolationError):
            run_xauusd_authorized_model_benchmark(ds)

    def test_cost_stress_monotonic_expectancy_and_style_profile_separation(self):
        profiles = get_default_xauusd_style_profiles()
        self.assertTrue(profiles[TradingStyle.SCALPING].session_close_flat)
        self.assertFalse(profiles[TradingStyle.SCALPING].overnight_exposure_allowed)
        self.assertEqual(profiles[TradingStyle.SCALPING].swap_per_bar_pips, 0.0)
        self.assertTrue(profiles[TradingStyle.LONG_HOLD].overnight_exposure_allowed)
        self.assertGreater(profiles[TradingStyle.LONG_HOLD].swap_per_bar_pips, 0.0)

        b = _make_synthetic_xauusd_bundle(n_bars=420, timeframe="M15", step_sec=900, volatility=2.8)
        tour = StrategyTournamentEvaluator(
            config=TournamentConfig(min_oos_trades=3)
        ).evaluate_style_tournament(b, profiles[TradingStyle.INTRADAY], n_wf_splits=3)
        active = [m for m in tour["leaderboard"] if m.n_trades >= 5]
        self.assertGreater(len(active), 0)
        for m in active:
            cs = m.cost_sensitivity
            self.assertGreater(cs["0.5x"]["net_expectancy_pips"], cs["3.0x"]["net_expectancy_pips"])

    def test_real_xauusd_h4_readiness_and_mtf_no_future_leakage(self):
        from scripts.v2.multi_timeframe_engine import MultiTimeframeEngine

        enf = EligibilityEnforcer(require_unlocked_gate=False, verify_manifests_on_init=False)
        aligned = enf.load_multi_timeframe_aligned(
            symbol="XAUUSD",
            timeframes=("H4", "D1"),
            start_utc="2025-01-01T00:00:00+00:00",
            verify_checksum=True,
        )
        h4 = aligned["H4"]
        prof_lh = get_default_xauusd_style_profiles()[TradingStyle.LONG_HOLD]
        ds = prepare_xauusd_style_dataset(h4, prof_lh, direction=TradeDirection.LONG, warmup_bars=120, aligned_mtf_bundles=aligned)
        self.assertGreater(len(ds["X"]), 500)
        self.assertTrue(np.all(np.isfinite(ds["X"])))

        eval_dt = datetime.fromtimestamp(int(h4.timestamps_utc[-5]) + 3600, tz=timezone.utc)
        feats, avail_times = MultiTimeframeEngine(pip_size=0.01).generate_causal_multi_timeframe_features(
            m1_candles=[],
            eval_dt=eval_dt,
            aligned_bundles=aligned,
        )
        self.assertGreater(len(feats), 10)
        self.assertTrue(all(at <= eval_dt for at in avail_times.values()))


class TestB1TargetSemanticsAndMfeBounds(unittest.TestCase):
    """Dedicated adversarial tests for Blocker B1 (target separation & exit-bounded MFE/MAE)."""

    def test_b1_sub_cost_profitable_trades_preserve_direction_and_mask_opportunity(self):
        n = 80
        b = _make_synthetic_xauusd_bundle(n_bars=n, timeframe="M5", step_sec=300, volatility=0.62)
        b.opens[:] = 2050.0
        b.highs[:] = 2050.31
        b.lows[:] = 2049.69
        b.closes[:] = 2050.0
        # Bar 40->41: LONG hits TP (+200 pips rally); Bar 50->51: SHORT hits TP (-200 pips drop)
        b.opens[41] = 2050.0
        b.highs[41] = 2052.0
        b.closes[41] = 2051.8
        b.lows[41] = 2049.95
        b.opens[51] = 2050.0
        b.lows[51] = 2048.0
        b.closes[51] = 2048.2
        b.highs[51] = 2050.05

        prof = get_default_xauusd_style_profiles()[TradingStyle.SCALPING]
        tb = StyleTargetBuilder(prof, pip_size=0.01)

        recs_l = {r.signal_bar: r for r in tb.build_targets_from_bundle(b, direction=TradeDirection.LONG)}
        r40 = recs_l[40]
        self.assertEqual(r40.barrier_outcome, BarrierOutcome.TAKE_PROFIT)
        self.assertGreater(r40.net_pnl_pips, 0.0)
        self.assertFalse(r40.passes_cost_hurdle)
        # B1: direction & barrier win MUST remain 1; only opportunity_target is None (masked)!
        self.assertEqual(r40.direction_target, 1)
        self.assertEqual(r40.barrier_win_target, 1)
        self.assertEqual(r40.opportunity_state, OpportunityState.SUB_COST_UNECONOMIC)
        self.assertIsNone(r40.opportunity_target)

        # Separate clean bundle for SHORT so Wilder ATR stays at 62 pips (< cost hurdle)
        b_s = _make_synthetic_xauusd_bundle(n_bars=n, timeframe="M5", step_sec=300, volatility=0.62)
        b_s.opens[:] = 2050.0
        b_s.highs[:] = 2050.31
        b_s.lows[:] = 2049.69
        b_s.closes[:] = 2050.0
        b_s.opens[51] = 2050.0
        b_s.lows[51] = 2048.0
        b_s.closes[51] = 2048.2
        b_s.highs[51] = 2050.05

        recs_s = {r.signal_bar: r for r in tb.build_targets_from_bundle(b_s, direction=TradeDirection.SHORT)}
        r50 = recs_s[50]
        self.assertEqual(r50.barrier_outcome, BarrierOutcome.TAKE_PROFIT)
        self.assertFalse(r50.passes_cost_hurdle)
        self.assertEqual(r50.direction_target, 1)
        self.assertEqual(r50.raw_direction, -1)
        self.assertEqual(r50.barrier_win_target, 1)
        self.assertIsNone(r50.opportunity_target)

    def test_b1_mfe_and_mae_strictly_exit_bounded_plus_timeouts_and_gaps(self):
        n = 90
        b = _make_synthetic_xauusd_bundle(n_bars=n, timeframe="M5", step_sec=300)
        b.opens[:] = 2050.0
        b.highs[:] = 2050.60
        b.lows[:] = 2049.40
        b.closes[:] = 2050.0
        # 1) Stop-loss on bar 21 followed by +500 pip post-exit rally on bar 22
        b.lows[21] = 2047.50
        b.highs[21] = 2050.10
        b.closes[21] = 2048.0
        b.highs[22] = 2056.00
        b.closes[22] = 2055.0

        # 2) Take-profit on bar 35 followed by -500 pip post-exit crash on bar 36
        b.highs[35] = 2052.50
        b.lows[35] = 2049.95
        b.closes[35] = 2052.40
        b.lows[36] = 2044.00
        b.closes[36] = 2044.50

        # 3) Same-bar SL+TP ambiguity on bar 45 -> conservative STOP_LOSS
        b.highs[45] = 2055.00
        b.lows[45] = 2045.00

        # 4) Timeout (bar 60->63): quiet positive drift close (doesn't hit TP/SL)
        b.opens[61:64] = 2050.0
        b.highs[61:64] = 2050.90
        b.lows[61:64] = 2049.70
        b.closes[63] = 2050.85

        # 5) Missing/ineligible bar at index 72 skips crossing signal 70
        b.is_eligible[72] = False

        prof = get_default_xauusd_style_profiles()[TradingStyle.SCALPING]
        recs = {
            r.signal_bar: r
            for r in StyleTargetBuilder(prof, pip_size=0.01).build_targets_from_bundle(b, direction=TradeDirection.LONG)
        }

        r20 = recs[20]
        self.assertEqual(r20.barrier_outcome, BarrierOutcome.STOP_LOSS)
        self.assertEqual(r20.exit_bar, 21)
        self.assertEqual(r20.hold_duration_bars, 1)
        self.assertLess(r20.mfe_pips, 50.0)       # Post-exit bar 22 (+500 pips) ignored for MFE
        self.assertGreater(r20.future_volatility_pips, 500.0)

        r34 = recs[34]
        self.assertEqual(r34.barrier_outcome, BarrierOutcome.TAKE_PROFIT)
        self.assertEqual(r34.exit_bar, 35)
        self.assertLess(r34.mae_pips, 60.0)       # Post-exit bar 36 (-500 pips) ignored for MAE

        r44 = recs[44]
        self.assertEqual(r44.barrier_outcome, BarrierOutcome.STOP_LOSS)
        self.assertEqual(r44.exit_bar, 45)

        r60 = recs[60]
        self.assertEqual(r60.barrier_outcome, BarrierOutcome.TIME_STOP)
        self.assertEqual(r60.exit_bar, 63)

        self.assertNotIn(70, recs)
        self.assertNotIn(72, recs)


class TestB2PipelineAndNotebookWiring(unittest.TestCase):
    """Dedicated adversarial tests for Blocker B2 (dataset MTF fusion & Colab notebook wiring)."""

    def test_b2_dataset_fuses_mtf_conflict_missing_state_and_separated_targets(self):
        # Leave enough rows for the full label horizon and embargo at both split seams.
        b_m15 = _make_synthetic_xauusd_bundle(n_bars=480, timeframe="M15", step_sec=900, volatility=2.8)
        b_h4 = _make_synthetic_xauusd_bundle(n_bars=80, timeframe="H4", step_sec=14400, volatility=6.0)
        # Force H4 downtrend while M15 stays neutral/bullish -> real MTF conflict!
        b_h4.closes[:] = np.linspace(2100.0, 1950.0, len(b_h4))
        b_h4.opens[:] = b_h4.closes + 1.0
        b_h4.highs[:] = b_h4.opens + 1.5
        b_h4.lows[:] = b_h4.closes - 1.5

        prof = get_default_xauusd_style_profiles()[TradingStyle.INTRADAY]
        ds_with_mtf = prepare_xauusd_style_dataset(
            b_m15, prof, direction=TradeDirection.LONG, warmup_bars=100, aligned_mtf_bundles={"M15": b_m15, "H4": b_h4}
        )
        self.assertIn("mtf_has_conflict", ds_with_mtf["feature_names"])
        self.assertIn("mtf_any_context_missing", ds_with_mtf["feature_names"])
        self.assertGreater(ds_with_mtf["strategy_signals"].shape[1], 0)
        self.assertTrue(np.any(ds_with_mtf["mtf_has_conflict"]))
        self.assertIn("y_barrier_win", ds_with_mtf)
        self.assertIn("y_opportunity", ds_with_mtf)
        self.assertIn("cost_eligibility_mask", ds_with_mtf)

        ds_no_mtf = prepare_xauusd_style_dataset(b_m15, prof, direction=TradeDirection.LONG, warmup_bars=100, aligned_mtf_bundles=None)
        self.assertTrue(np.all(ds_no_mtf["mtf_missing_mask"]))

    def test_b2_colab_notebook_static_wiring_without_training(self):
        import ast
        import json
        from pathlib import Path

        nb_path = Path(__file__).resolve().parents[2] / "research" / "v2" / "notebooks" / "FLUX_V2_COLAB_GPU_TRAINING.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        all_code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        # Parse syntax cleanly (skip IPython `!pip` magic line)
        cleaned = "\n".join(ln for ln in all_code.splitlines() if not ln.lstrip().startswith("!"))
        ast.parse(cleaned)

        for sym in (
            "TradingStyle",
            "prepare_xauusd_style_dataset",
            "build_v21_style_dataset",
            "MultiTimeframeEngine",
            "StrategyRegistry",
            "StrategyTournamentEvaluator",
            "run_v21_style_benchmark",
            "EligibilityEnforcer.assert_training_authorized",
        ):
            self.assertIn(sym, all_code, f"Notebook missing required V2.1 wiring symbol: {sym}")

        # Execute notebook cells (excluding pip/drive/Step 8 interactive block) and confirm gate remains LOCKED
        ns = {"__name__": "__main__", "os": os, "sys": sys, "gc": __import__("gc"), "hw_profile": {}}
        for cell_idx in (5, 7, 9, 11, 13, 15):
            exec(compile("".join(nb["cells"][cell_idx]["source"]), f"nb_cell_{cell_idx}", "exec"), ns)
        ns["TRAINING_AUTHORIZED"] = True  # Attempted notebook override must stay powerless
        with self.assertRaises(EligibilityViolationError):
            ns["run_v21_style_benchmark"]({})


class TestB3B4B5B6RemediationSuites(unittest.TestCase):
    """Dedicated adversarial tests for B3 (embargo/holdout), B4 (M1/discontinuity/trap), B5 (spreads), B6 (inference)."""

    def test_b3_default_horizon_embargo_and_holdout_untouched(self):
        b1 = _make_synthetic_xauusd_bundle(n_bars=420, timeframe="M15", step_sec=900, volatility=2.8)
        b2 = _make_synthetic_xauusd_bundle(n_bars=420, timeframe="M15", step_sec=900, volatility=2.8)
        # Mutate the final 15% holdout segment wildly in b2
        ho_start = int(420 * 0.85)
        b2.closes[ho_start:] += 900.0
        b2.highs[ho_start:] += 950.0
        b2.lows[ho_start:] += 850.0

        prof = get_default_xauusd_style_profiles()[TradingStyle.INTRADAY]
        ev = StrategyTournamentEvaluator(config=TournamentConfig(min_oos_trades=3))
        t1 = ev.evaluate_style_tournament(b1, prof, n_wf_splits=3)  # embargo_seconds=None default
        t2 = ev.evaluate_style_tournament(b2, prof, n_wf_splits=3)

        self.assertEqual(t1["embargo_seconds"], TF_SECONDS["M15"] * prof.target_hold_bars)
        self.assertGreater(t1["embargo_seconds"], 0)
        self.assertFalse(t1["test_split_evaluation"]["used_for_selection"])
        self.assertFalse(t1["untouched_holdout_metadata"]["evaluated_for_selection_or_tuning"])
        self.assertEqual(
            [(m.strategy_id, m.net_expectancy_pips, m.oos_weight, m.disabled_regimes) for m in t1["leaderboard"]],
            [(m.strategy_id, m.net_expectancy_pips, m.oos_weight, m.disabled_regimes) for m in t2["leaderboard"]],
        )

    def test_b4_m1_short_horizon_discontinuity_reset_and_failed_breakout_trap(self):
        # 1) M15 without real M1 MUST stay UNAVAILABLE rather than misusing M15 bars
        b_m15 = _make_synthetic_xauusd_bundle(n_bars=120, timeframe="M15", step_sec=900, start_epoch=1704153600, volatility=2.5)
        ma_no_m1 = build_causal_market_arrays(b_m15, m1_bundle=None, short_horizon_enabled=True)
        self.assertEqual(ma_no_m1.short_horizon_source_tf, "UNAVAILABLE")
        self.assertTrue(np.all(ma_no_m1.short_horizon_dir == 0))

        # 2) Passing real M1 aligned over same UTC span activates M1 retrospective + aligned 10m prospective check
        b_m1 = _make_synthetic_xauusd_bundle(n_bars=120 * 15, timeframe="M1", step_sec=60, start_epoch=1704153600, volatility=0.9)
        ma_with_m1 = build_causal_market_arrays(b_m15, m1_bundle=b_m1, short_horizon_enabled=True)
        self.assertEqual(ma_with_m1.short_horizon_source_tf, "M1")
        prosp = align_10min_prospective_targets_from_m1(b_m1, [int(b_m15.timestamps_utc[20]) + 900])
        self.assertEqual(prosp[0]["prospective_start_utc"], int(b_m15.timestamps_utc[20]) + 900)
        self.assertEqual(prosp[0]["prospective_end_excl_utc"], int(b_m15.timestamps_utc[20]) + 1500)

        # 3) _classify_causal_regime resets to UNKNOWN at discontinuity boundaries
        b_disc = _make_synthetic_xauusd_bundle(n_bars=80, timeframe="M15", step_sec=900)
        b_disc.is_discontinuity[70] = True
        self.assertEqual(
            _classify_causal_regime(b_disc.closes, [1.5] * 80, 75, eligibility_mask=b_disc.is_eligible, discontinuity_mask=b_disc.is_discontinuity),
            "UNKNOWN",
        )

        # 4) FAILED_BREAKOUT_REVERSAL positive Bearish & Bullish traps + negative rejection
        b_trap = _make_synthetic_xauusd_bundle(n_bars=120, timeframe="M15", step_sec=900, volatility=1.0)
        b_trap.opens[:] = 2050.0
        b_trap.closes[:] = 2050.0
        b_trap.highs[:] = 2051.0
        b_trap.lows[:] = 2049.0

        # Bearish trap at bar 81 (bar 80 closes above 20-bar high 2051.0 -> bar 81 slams back below)
        b_trap.highs[80] = 2053.0
        b_trap.closes[80] = 2052.5
        b_trap.lows[80] = 2050.0
        b_trap.opens[81] = 2052.4
        b_trap.highs[81] = 2052.6
        b_trap.closes[81] = 2050.2
        b_trap.lows[81] = 2050.0

        # Bullish trap at bar 96 (bar 95 closes below 20-bar low 2049.0 -> bar 96 reclaims above)
        b_trap.lows[95] = 2047.0
        b_trap.closes[95] = 2047.5
        b_trap.highs[95] = 2050.0
        b_trap.opens[96] = 2047.6
        b_trap.lows[96] = 2047.4
        b_trap.closes[96] = 2049.8
        b_trap.highs[96] = 2050.0

        # Negative control: bar 106 inside discontinuity -> MUST be rejected
        b_trap.lows[105] = 2047.0
        b_trap.closes[105] = 2047.5
        b_trap.opens[106] = 2047.6
        b_trap.closes[106] = 2049.8
        b_trap.is_discontinuity[106] = True

        sigs = StrategyRegistry().evaluate_all_bars(b_trap, style=TradingStyle.INTRADAY)["FAILED_BREAKOUT_REVERSAL"]
        self.assertEqual(sigs[81].direction, -1)
        self.assertTrue(sigs[81].is_entry)
        self.assertEqual(sigs[96].direction, 1)
        self.assertTrue(sigs[96].is_entry)
        self.assertEqual(sigs[106].direction, 0)
        self.assertFalse(sigs[106].is_entry)

    def test_b5_native_spread_fallback_cost_components_and_m5_extreme_spike(self):
        n = 120
        b = _make_synthetic_xauusd_bundle(n_bars=n, timeframe="M5", step_sec=300, volatility=1.5, spread_price=0.25)
        b.opens[:] = 2050.0
        b.highs[:] = 2050.70
        b.lows[:] = 2049.30
        b.closes[:] = 2050.0

        # Invalid/zero spread at entry bar 41 -> conservative fallback (35.0 >= 25.0)
        b.spreads[41] = 0.0
        # Reported extreme M5 spread observation ($21.43 = 2,143.0 pips) at entry bar 61
        b.spreads[61] = 21.43
        b.spreads[62] = float("nan")

        prof = get_default_xauusd_style_profiles()[TradingStyle.SCALPING]
        self.assertEqual(prof.execution_validation_basis, "OHLC_CANDLE_RESEARCH_NOT_TICK_VALIDATED")
        self.assertIn("2h", prof.tick_coverage_limitation)

        recs = {r.signal_bar: r for r in StyleTargetBuilder(prof, pip_size=0.01).build_targets_from_bundle(b, direction=TradeDirection.LONG)}
        r40 = recs[40]
        self.assertTrue(r40.used_fallback_spread)
        self.assertEqual(r40.spread_cost_pips, 35.0)
        self.assertAlmostEqual(
            r40.total_costs_pips,
            r40.spread_cost_pips + r40.slippage_cost_pips + r40.commission_cost_pips + r40.financing_cost_pips,
            places=5,
        )

        # Extreme 2,143-pip spread destroys scalping move/cost ratio -> ineligible & NO_TRADE
        r60 = recs[60]
        self.assertFalse(r60.used_fallback_spread)
        self.assertAlmostEqual(r60.spread_cost_pips, 2143.0, places=2)
        self.assertFalse(r60.passes_cost_hurdle)
        self.assertIsNone(r60.opportunity_target)

        eng = MultiStrategyDecisionEngine()
        dec = eng.decide(
            TradingStyle.SCALPING,
            [],
            {},
            "BALANCED",
            expected_move_to_cost_ratio=r60.expected_move_to_cost_ratio,
            min_required_move_to_cost_ratio=prof.min_expected_move_to_cost_ratio,
        )
        self.assertEqual(dec.action, "NO_TRADE")

    def test_b6_inference_consistency_hold_no_trade_conflict_cost_and_valid_shadow(self):
        inf = V2InferenceEngine()
        self.assertFalse(inf.config.get("allow_mt5_execution", True))

        # 1) HOLD on predict() -> expected_pnl_pips must be 0.0
        feats_hold = {f: 0.0 for f in inf.feature_schema}
        feats_hold["breakout_20"] = 0.5
        base_hold = inf.predict("XAUUSD", feats_hold)
        self.assertEqual(base_hold.action, "HOLD")
        self.assertEqual(base_hold.expected_pnl_pips, 0.0)

        # 2) HOLD + BUY strategy decision -> NO_TRADE and expected_pnl_pips == 0.0 (no leaked +50.0!)
        dec_buy = MultiStrategyDecision(
            TradingStyle.INTRADAY, TradingStyle.INTRADAY, "BUY", 0.85, 50.0, 1.0, 0.0,
            ("STRAT_A",), (), (), "BALANCED", False, "VALIDATED_MULTI_STRATEGY_CONSENSUS",
        )
        p_hold_nt = inf.predict_with_style_decision("XAUUSD", feats_hold, dec_buy)
        self.assertEqual(p_hold_nt.action, "NO_TRADE")
        self.assertEqual(p_hold_nt.expected_pnl_pips, 0.0)
        self.assertEqual(p_hold_nt.confidence_score, 0.0)
        self.assertEqual(p_hold_nt.risk_status, "REJECTED_LOW_PROB")

        # 3) Cost rejection -> NO_TRADE + REJECTED_COST_HURDLE + expected_pnl_pips == 0.0
        feats_buy = {f: 0.01 for f in inf.feature_schema}
        feats_buy["trend_regime"] = 1.0
        feats_buy["breakout_20"] = 0.90
        dec_cost = MultiStrategyDecision(
            TradingStyle.SCALPING, TradingStyle.SCALPING, "NO_TRADE", 0.0, 0.0, 0.0, 0.0,
            (), (), ("STRAT_A",), "BALANCED", False, "NO_TRADE: expected move/cost ratio 0.10 < minimum 2.00",
        )
        p_cost = inf.predict_with_style_decision("XAUUSD", feats_buy, dec_cost)
        self.assertEqual(p_cost.action, "NO_TRADE")
        self.assertEqual(p_cost.expected_pnl_pips, 0.0)
        self.assertEqual(p_cost.risk_status, "REJECTED_COST_HURDLE")

        # 4) Conflicting direction -> NO_TRADE + REJECTED_DIRECTION_CONFLICT + 0.0 PnL
        dec_sell = MultiStrategyDecision(
            TradingStyle.INTRADAY, TradingStyle.INTRADAY, "SELL", 0.80, 42.0, 0.0, 1.0,
            ("STRAT_S",), (), (), "BALANCED", False, "VALIDATED_MULTI_STRATEGY_CONSENSUS",
        )
        p_conf = inf.predict_with_style_decision("XAUUSD", feats_buy, dec_sell)
        self.assertEqual(p_conf.action, "NO_TRADE")
        self.assertEqual(p_conf.expected_pnl_pips, 0.0)
        self.assertEqual(p_conf.risk_status, "REJECTED_DIRECTION_CONFLICT")

        # 5) Valid agreeing research-only BUY prediction preserves allow_mt5_execution=False
        p_valid = inf.predict_with_style_decision("XAUUSD", feats_buy, dec_buy)
        self.assertEqual(p_valid.action, "BUY")
        self.assertEqual(p_valid.risk_status, "PASS")
        self.assertGreater(p_valid.expected_pnl_pips, 0.0)
        self.assertFalse(inf.config.get("allow_mt5_execution", True))

    def test_multitask_bilateral_targets_and_locked_benchmark(self):
        b = _make_synthetic_xauusd_bundle(n_bars=480, timeframe="M15", step_sec=900, volatility=2.5)
        prof = get_default_xauusd_style_profiles()[TradingStyle.INTRADAY]

        bi = prepare_bilateral_style_datasets(b, prof, warmup_bars=100, n_wf_splits=3)
        self.assertEqual(bi["symbol"], "XAUUSD")
        ds_l = bi["long"]
        st = bi["short_targets"]

        # Bidirectional 3-class direction & market-state targets must be populated symmetrically
        dir3 = ds_l["y_direction_3class"]
        self.assertEqual(len(dir3), len(ds_l["X"]))
        self.assertTrue(np.any(dir3 == 1), "Expected BULLISH (+1) bars")
        self.assertTrue(np.any(dir3 == -1), "Expected BEARISH (-1) bars (no long-only bias)")
        self.assertTrue(set(np.unique(dir3)).issubset({-1, 0, 1}))
        self.assertTrue(np.array_equal(ds_l["y_direction_3class_idx"], dir3 + 1))

        # Market-state targets: masked regime id + volatility expansion
        reg_ids = ds_l["y_regime_id"]
        valid_reg_vals = set(REGIME_LABEL_MAP.values()) | {-1}
        self.assertTrue(set(np.unique(reg_ids)).issubset(valid_reg_vals))
        self.assertTrue(set(np.unique(ds_l["y_vol_expansion_label"])).issubset({0, 1}))
        self.assertEqual(len(ds_l["y_expected_move_pips"]), len(ds_l["X"]))

        # Aligned bilateral LONG + SHORT targets
        self.assertEqual(len(st["y_barrier_win"]), len(ds_l["X"]))
        self.assertGreater(int(np.sum(st["short_valid_mask"])), 0)
        self.assertIn("direction_3class_counts", ds_l["task_targets_summary"])

        # Task registry & lazy builder resilience
        self.assertTrue(set(DEFAULT_MULTI_TASK_BENCHMARK).issubset(PREDICTIVE_TASK_SPECS.keys()))
        builders, unavail = _resolve_available_model_builders(
            task_type="binary", requested_families=("NonExistentModelFam",)
        )
        self.assertEqual(builders, {})
        self.assertIn("NonExistentModelFam", unavail)

        # Gate must still refuse multi-task training while LOCKED
        with self.assertRaises(EligibilityViolationError):
            run_xauusd_authorized_model_benchmark(ds_l)

    def test_strategy_model_complementarity_improves_vs_hurts(self):
        rule_sigs = [1, 1, -1, -1, 0, 1]
        long_pnls = [40.0, -30.0, -10.0, 5.0, 2.0, 35.0]
        short_pnls = [-35.0, 25.0, 45.0, -25.0, -1.0, -20.0]
        regimes = ["TRENDING_EXPANSION", "RANGE_COMPRESSION", "TRENDING_EXPANSION", "RANGE_COMPRESSION", "BALANCED", "BALANCED"]
        long_out = [1, 0, 0, 1, 1, 1]
        short_out = [0, 1, 1, 0, 0, 0]

        # 1) Informative model catches the losing signals (idx 1 & idx 3)
        helpful = evaluate_strategy_model_complementarity(
            rule_signals=rule_sigs,
            long_net_pnl_pips=long_pnls,
            short_net_pnl_pips=short_pnls,
            long_probs=[0.80, 0.40, 0.20, 0.45, 0.50, 0.75],
            short_probs=[0.20, 0.45, 0.85, 0.35, 0.50, 0.25],
            regimes=regimes,
            long_outcomes=long_out,
            short_outcomes=short_out,
            min_prob_threshold=0.55,
            prob_margin=0.05,
        )
        self.assertEqual(helpful["rule_baseline"]["n_trades"], 5)
        self.assertEqual(helpful["model_assisted_filter"]["n_trades"], 3)
        self.assertEqual(helpful["model_assisted_filter"]["filtered_out_trades"], 2)
        self.assertGreater(
            helpful["model_assisted_filter"]["net_expectancy_pips"],
            helpful["rule_baseline"]["net_expectancy_pips"],
        )
        self.assertEqual(helpful["complementarity_verdict"], "MODEL_FILTER_IMPROVES_RULE_ECONOMICS")
        self.assertIsNotNone(helpful["calibration"]["long_brier"])

        # 2) Inverted/harmful model accepts losers and vetoes winners -> explicitly flagged
        harmful = evaluate_strategy_model_complementarity(
            rule_signals=rule_sigs,
            long_net_pnl_pips=long_pnls,
            short_net_pnl_pips=short_pnls,
            long_probs=[0.30, 0.85, 0.70, 0.20, 0.50, 0.20],
            short_probs=[0.70, 0.15, 0.30, 0.80, 0.50, 0.80],
            regimes=regimes,
            min_prob_threshold=0.55,
            prob_margin=0.05,
        )
        self.assertLess(
            harmful["model_assisted_filter"]["net_expectancy_pips"],
            harmful["rule_baseline"]["net_expectancy_pips"],
        )
        self.assertEqual(harmful["complementarity_verdict"], "MODEL_FILTER_DEGRADES_RULE_ECONOMICS")


if __name__ == "__main__":
    unittest.main()
