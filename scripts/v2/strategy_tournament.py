"""
FLUX V2.1 — Strategy Tournament, Decision Intelligence & Model Benchmark Harness
===============================================================================
Implements:
- Section 6: Evidence-based OOS strategy tournament with regime & cost breakdown.
- Section 7: Multi-strategy conflict-aware decision intelligence with NO_TRADE.
- Section 1.E: Risk/OOS-gated AUTO trading-style router (never frequency-biased).
- Section 9 & 12: Chronological Train/Val/Test + Untouched Holdout with UTC purging
  & embargo, plus training-gate-enforced model comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scripts.v2.eligibility_enforcer import (
    EligibilityBundle,
    EligibilityEnforcer,
    EligibilityViolationError,
    TF_SECONDS,
)
from scripts.v2.label_engine import (
    CausalLabelEngine,
    TradeDirection,
    purged_walk_forward_splits,
)
from scripts.v2.strategies import (
    CausalMarketArrays,
    StrategyDefinition,
    StrategyRegistry,
    StrategySignal,
    build_causal_market_arrays,
)
from scripts.v2.trading_styles import (
    EXPLICIT_STYLES,
    ModeTargetRecord,
    StyleHorizonProfile,
    StyleTargetBuilder,
    TradingStyle,
    get_default_xauusd_style_profiles,
)


@dataclass
class SplitPlan:
    """Chronological Train / Validation Walk-Forward / Test / Untouched Holdout indices."""

    total_samples: int
    train_val_idx: np.ndarray
    walk_forward_folds: List[Tuple[np.ndarray, np.ndarray]]
    test_idx: np.ndarray
    untouched_holdout_idx: np.ndarray
    embargo_seconds: int
    train_val_end_utc: int
    test_start_utc: int
    test_end_utc: int
    holdout_start_utc: int
    holdout_end_utc: int


def build_chronological_split_plan(
    signal_timestamps_utc: Sequence[int],
    exit_timestamps_utc: Sequence[int],
    train_val_frac: float = 0.70,
    test_frac: float = 0.15,
    n_wf_splits: int = 4,
    embargo_seconds: int = 0,
) -> SplitPlan:
    """
    Constructs leakage-free chronological Train/Validation (walk-forward), Test,
    and Untouched Final Holdout splits with strict UTC purging & embargo at every seam.
    """
    sig_ts = np.asarray(signal_timestamps_utc, dtype=np.int64)
    ext_ts = np.asarray(exit_timestamps_utc, dtype=np.int64)
    if len(sig_ts) != len(ext_ts):
        raise EligibilityViolationError("signal_timestamps_utc and exit_timestamps_utc length mismatch.")
    n = len(sig_ts)
    if n < max(30, n_wf_splits + 6):
        raise EligibilityViolationError(f"Insufficient samples ({n}) for chronological split + holdout.")
    if np.any(sig_ts[1:] < sig_ts[:-1]) or np.any(ext_ts < sig_ts):
        raise EligibilityViolationError("Timestamps must be ascending with exit_ts >= signal_ts.")

    raw_tv_end = int(n * train_val_frac)
    raw_test_end = int(n * (train_val_frac + test_frac))
    raw_tv_end = max(n_wf_splits + 2, min(n - 10, raw_tv_end))
    raw_test_end = max(raw_tv_end + 4, min(n - 4, raw_test_end))

    test_start_ts = int(sig_ts[raw_tv_end])
    holdout_start_ts = int(sig_ts[raw_test_end])

    all_idx = np.arange(n, dtype=np.int64)
    tv_idx = all_idx[(all_idx < raw_tv_end) & (ext_ts < (test_start_ts - embargo_seconds))]
    test_idx = all_idx[(all_idx >= raw_tv_end) & (all_idx < raw_test_end) & (ext_ts < (holdout_start_ts - embargo_seconds))]
    holdout_idx = all_idx[all_idx >= raw_test_end]

    if len(tv_idx) < (n_wf_splits + 2) or len(test_idx) == 0 or len(holdout_idx) == 0:
        raise EligibilityViolationError("Purging left an empty chronological split segment.")

    wf_folds = purged_walk_forward_splits(
        signal_timestamps_utc=sig_ts[tv_idx],
        exit_timestamps_utc=ext_ts[tv_idx],
        n_splits=n_wf_splits,
        embargo_seconds=embargo_seconds,
    )
    mapped_folds = [(tv_idx[tr], tv_idx[te]) for tr, te in wf_folds]

    return SplitPlan(
        total_samples=n,
        train_val_idx=tv_idx,
        walk_forward_folds=mapped_folds,
        test_idx=test_idx,
        untouched_holdout_idx=holdout_idx,
        embargo_seconds=embargo_seconds,
        train_val_end_utc=int(sig_ts[tv_idx[-1]]),
        test_start_utc=int(sig_ts[test_idx[0]]),
        test_end_utc=int(sig_ts[test_idx[-1]]),
        holdout_start_utc=int(sig_ts[holdout_idx[0]]),
        holdout_end_utc=int(sig_ts[holdout_idx[-1]]),
    )


@dataclass
class StrategyTournamentMetrics:
    """Comprehensive out-of-sample evaluation record for one (strategy, style, direction)."""

    strategy_id: str
    family: str
    style: str
    timeframe: str
    direction_scope: str             # "LONG", "SHORT", or "COMBINED"
    n_bars_evaluated: int
    n_trades: int
    trade_frequency_per_1000_bars: float
    win_rate: float
    gross_expectancy_pips: float
    net_expectancy_pips: float
    profit_factor: float
    avg_reward_to_risk: float
    max_drawdown_pips: float
    avg_mfe_pips: float
    avg_mae_pips: float
    mfe_mae_ratio: float
    avg_hold_bars: float
    hold_period_distribution: Dict[str, float]
    walk_forward_positive_folds: int
    walk_forward_total_folds: int
    walk_forward_stability_score: float
    regime_breakdown: Dict[str, Dict[str, float]]
    disabled_regimes: Tuple[str, ...]
    cost_sensitivity: Dict[str, Dict[str, float]]
    eligible_to_route: bool
    oos_weight: float
    disable_reasons: Tuple[str, ...]


def _compute_max_drawdown(pnls: np.ndarray) -> float:
    if len(pnls) == 0:
        return 0.0
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = peak - cum
    return float(np.max(dd)) if len(dd) > 0 else 0.0


def _summarize_trade_slice(records: Sequence[ModeTargetRecord], cost_mult: float = 1.0) -> Dict[str, float]:
    n = len(records)
    if n == 0:
        return {"n_trades": 0.0, "win_rate": 0.0, "net_expectancy_pips": 0.0, "profit_factor": 0.0, "max_drawdown_pips": 0.0}
    net = np.array([r.gross_move_pips - (r.total_costs_pips * cost_mult) for r in records], dtype=np.float64)
    wins = net[net > 0]
    losses = net[net <= 0]
    gain = float(wins.sum())
    loss = float(abs(losses.sum()))
    pf = gain / (loss + 1e-8) if loss > 0 else (10.0 if gain > 0 else 0.0)
    return {
        "n_trades": float(n),
        "win_rate": round(float(np.mean(net > 0)), 4),
        "net_expectancy_pips": round(float(np.mean(net)), 3),
        "profit_factor": round(float(pf), 3),
        "max_drawdown_pips": round(_compute_max_drawdown(net), 2),
    }


@dataclass
class TournamentConfig:
    min_oos_trades: int = 10
    min_net_expectancy_pips: float = 0.0
    min_profit_factor: float = 1.02
    min_positive_fold_ratio: float = 0.50
    cost_stress_multipliers: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)


class StrategyTournamentEvaluator:
    """
    Runs chronological OOS strategy evaluation across walk-forward validation folds
    without allowing in-sample fitting or cherry-picking.
    """

    def __init__(
        self,
        registry: Optional[StrategyRegistry] = None,
        config: Optional[TournamentConfig] = None,
    ):
        self.registry = registry or StrategyRegistry()
        self.config = config or TournamentConfig()

    def evaluate_style_tournament(
        self,
        bundle: EligibilityBundle,
        profile: StyleHorizonProfile,
        n_wf_splits: int = 4,
        embargo_seconds: Optional[int] = None,
        max_bars: Optional[int] = None,
        m1_bundle: Optional[EligibilityBundle] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates all style-compatible strategies strictly on chronological walk-forward
        validation folds inside Train/Val, reports frozen-selection Test performance separately,
        and preserves the Untouched Final Holdout strictly untouched by selection/tuning.
        """
        EligibilityEnforcer.validate_provenance(bundle.provenance)
        resolved_embargo = (
            TF_SECONDS[profile.primary_timeframe] * max(1, profile.target_hold_bars)
            if embargo_seconds is None
            else int(embargo_seconds)
        )
        if resolved_embargo < 0:
            raise ValueError(f"embargo_seconds must be non-negative, got {resolved_embargo}")

        ma = build_causal_market_arrays(
            bundle,
            m1_bundle=m1_bundle,
            short_horizon_enabled=profile.requires_short_horizon_5m_10m,
        )

        # Build mode-specific LONG & SHORT target maps indexed by signal_bar
        tb = StyleTargetBuilder(profile, pip_size=bundle.provenance.pip_size)
        long_targets = {r.signal_bar: r for r in tb.build_targets_from_bundle(bundle, direction=TradeDirection.LONG)}
        short_targets = {r.signal_bar: r for r in tb.build_targets_from_bundle(bundle, direction=TradeDirection.SHORT)}

        common_bars = sorted(set(long_targets.keys()) & set(short_targets.keys()))
        if max_bars is not None and len(common_bars) > max_bars:
            common_bars = common_bars[-max_bars:]

        sig_ts = [long_targets[b].signal_timestamp_utc for b in common_bars]
        exit_ts = [max(long_targets[b].exit_timestamp_utc, short_targets[b].exit_timestamp_utc) for b in common_bars]
        split_plan = build_chronological_split_plan(
            sig_ts, exit_ts, n_wf_splits=n_wf_splits, embargo_seconds=resolved_embargo
        )

        # Strict WF validation folds inside Train/Val ONLY (never Test or Untouched Holdout)
        oos_pos_indices: List[int] = sorted({int(pos) for _, te_idx in split_plan.walk_forward_folds for pos in te_idx})
        oos_bar_set = {common_bars[pos] for pos in oos_pos_indices}
        fold_bar_sets = [{common_bars[int(p)] for p in te_idx} for _, te_idx in split_plan.walk_forward_folds]
        test_bar_set = {common_bars[int(p)] for p in split_plan.test_idx}

        signals_by_strat = self.registry.evaluate_all_bars(
            bundle,
            style=profile.style,
            market_arrays=ma,
            include_short_horizon=profile.requires_short_horizon_5m_10m,
            m1_bundle=m1_bundle,
        )

        leaderboard: List[StrategyTournamentMetrics] = []
        n_oos_bars = max(1, len(oos_bar_set))

        for strat_id, sigs in signals_by_strat.items():
            defn = self.registry.get_definition(strat_id)
            matched: List[Tuple[StrategySignal, ModeTargetRecord]] = []
            for b in sorted(oos_bar_set):
                sig = sigs[b]
                if not sig.is_entry:
                    continue
                rec = long_targets[b] if sig.direction == 1 else short_targets[b]
                if not rec.passes_cost_hurdle:
                    continue
                matched.append((sig, rec))

            recs = [r for _, r in matched]
            n_trades = len(recs)
            freq = (n_trades / n_oos_bars) * 1000.0

            if n_trades == 0:
                leaderboard.append(
                    StrategyTournamentMetrics(
                        strategy_id=strat_id,
                        family=defn.family.value,
                        style=profile.style.value,
                        timeframe=profile.primary_timeframe,
                        direction_scope=defn.direction_capability.value,
                        n_bars_evaluated=n_oos_bars,
                        n_trades=0,
                        trade_frequency_per_1000_bars=0.0,
                        win_rate=0.0,
                        gross_expectancy_pips=0.0,
                        net_expectancy_pips=0.0,
                        profit_factor=0.0,
                        avg_reward_to_risk=0.0,
                        max_drawdown_pips=0.0,
                        avg_mfe_pips=0.0,
                        avg_mae_pips=0.0,
                        mfe_mae_ratio=0.0,
                        avg_hold_bars=0.0,
                        hold_period_distribution={},
                        walk_forward_positive_folds=0,
                        walk_forward_total_folds=len(fold_bar_sets),
                        walk_forward_stability_score=0.0,
                        regime_breakdown={},
                        disabled_regimes=tuple(),
                        cost_sensitivity={},
                        eligible_to_route=False,
                        oos_weight=0.0,
                        disable_reasons=(f"Zero qualifying OOS trades (min={self.config.min_oos_trades})",),
                    )
                )
                continue

            net = np.array([r.net_pnl_pips for r in recs], dtype=np.float64)
            gross = np.array([r.gross_move_pips for r in recs], dtype=np.float64)
            mfe = np.array([r.mfe_pips for r in recs], dtype=np.float64)
            mae = np.array([r.mae_pips for r in recs], dtype=np.float64)
            holds = np.array([r.hold_duration_bars for r in recs], dtype=np.float64)

            wins = net[net > 0]
            losses = net[net <= 0]
            win_rate = float(np.mean(net > 0))
            gain = float(wins.sum())
            loss = float(abs(losses.sum()))
            pf = gain / (loss + 1e-8) if loss > 0 else 10.0
            avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
            avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 1e-6
            rr = avg_win / max(avg_loss, 1e-6)
            mdd = _compute_max_drawdown(net)

            # Hold distribution
            hold_dist = {
                "p25_bars": round(float(np.percentile(holds, 25)), 2),
                "p50_bars": round(float(np.percentile(holds, 50)), 2),
                "p75_bars": round(float(np.percentile(holds, 75)), 2),
                "max_bars": float(np.max(holds)),
            }

            # Walk-forward stability across individual OOS folds
            pos_folds = 0
            active_folds = 0
            for f_bars in fold_bar_sets:
                f_net = [r.net_pnl_pips for r in recs if r.signal_bar in f_bars]
                if f_net:
                    active_folds += 1
                    if float(np.mean(f_net)) > 0.0:
                        pos_folds += 1
            stab = (pos_folds / active_folds) if active_folds > 0 else 0.0

            # Regime breakdown & automatic per-regime disabling
            regime_groups: Dict[str, List[ModeTargetRecord]] = {}
            for sig, r in matched:
                regime_groups.setdefault(sig.regime_at_signal, []).append(r)
            regime_breakdown = {reg: _summarize_trade_slice(g) for reg, g in regime_groups.items()}
            disabled_regimes = tuple(
                sorted(
                    reg for reg, stats in regime_breakdown.items()
                    if stats["n_trades"] >= 3 and stats["net_expectancy_pips"] <= 0.0
                )
            )

            # Cost stress sensitivity (0.5x..3.0x)
            cost_stress = {
                f"{mult:.1f}x": _summarize_trade_slice(recs, cost_mult=mult)
                for mult in self.config.cost_stress_multipliers
            }

            # Eligibility & objective OOS weight
            reasons: List[str] = []
            if n_trades < self.config.min_oos_trades:
                reasons.append(f"Insufficient OOS trades ({n_trades} < {self.config.min_oos_trades})")
            net_exp = float(np.mean(net))
            if net_exp <= self.config.min_net_expectancy_pips:
                reasons.append(f"Non-positive OOS net expectancy ({net_exp:.2f} pips)")
            if pf < self.config.min_profit_factor:
                reasons.append(f"Profit factor below threshold ({pf:.2f} < {self.config.min_profit_factor})")
            if stab < self.config.min_positive_fold_ratio:
                reasons.append(f"Weak walk-forward fold stability ({stab:.2f} < {self.config.min_positive_fold_ratio})")

            eligible = len(reasons) == 0
            weight = max(0.0, net_exp * stab * min(1.5, pf - 0.5)) if eligible else 0.0

            leaderboard.append(
                StrategyTournamentMetrics(
                    strategy_id=strat_id,
                    family=defn.family.value,
                    style=profile.style.value,
                    timeframe=profile.primary_timeframe,
                    direction_scope=defn.direction_capability.value,
                    n_bars_evaluated=n_oos_bars,
                    n_trades=n_trades,
                    trade_frequency_per_1000_bars=round(freq, 2),
                    win_rate=round(win_rate, 4),
                    gross_expectancy_pips=round(float(np.mean(gross)), 3),
                    net_expectancy_pips=round(net_exp, 3),
                    profit_factor=round(pf, 3),
                    avg_reward_to_risk=round(rr, 3),
                    max_drawdown_pips=round(mdd, 2),
                    avg_mfe_pips=round(float(np.mean(mfe)), 2),
                    avg_mae_pips=round(float(np.mean(mae)), 2),
                    mfe_mae_ratio=round(float(np.mean(mfe) / max(float(np.mean(mae)), 1e-6)), 3),
                    avg_hold_bars=round(float(np.mean(holds)), 2),
                    hold_period_distribution=hold_dist,
                    walk_forward_positive_folds=pos_folds,
                    walk_forward_total_folds=len(fold_bar_sets),
                    walk_forward_stability_score=round(stab, 3),
                    regime_breakdown=regime_breakdown,
                    disabled_regimes=disabled_regimes,
                    cost_sensitivity=cost_stress,
                    eligible_to_route=eligible,
                    oos_weight=round(weight, 4),
                    disable_reasons=tuple(reasons),
                )
            )

        leaderboard.sort(key=lambda m: (m.eligible_to_route, m.oos_weight, m.net_expectancy_pips), reverse=True)

        # Evaluate frozen WF-selected strategies on the separate Test split (read-only reporting;
        # Test results never alter WF eligibility, weights, or thresholds).
        test_eval_by_strategy: Dict[str, Dict[str, float]] = {}
        for m in leaderboard:
            sigs = signals_by_strat[m.strategy_id]
            t_recs: List[ModeTargetRecord] = []
            for b in sorted(test_bar_set):
                sig = sigs[b]
                if not sig.is_entry:
                    continue
                if sig.regime_at_signal in m.disabled_regimes:
                    continue
                rec = long_targets[b] if sig.direction == 1 else short_targets[b]
                if not rec.passes_cost_hurdle:
                    continue
                t_recs.append(rec)
            t_slice = _summarize_trade_slice(t_recs)
            t_slice["mean_total_cost_pips"] = round(float(np.mean([r.total_costs_pips for r in t_recs])), 2) if t_recs else 0.0
            test_eval_by_strategy[m.strategy_id] = t_slice

        return {
            "symbol": bundle.provenance.symbol,
            "style": profile.style.value,
            "timeframe": profile.primary_timeframe,
            "embargo_seconds": resolved_embargo,
            "split_plan": split_plan,
            "leaderboard": leaderboard,
            "eligible_strategy_count": sum(1 for m in leaderboard if m.eligible_to_route),
            "test_split_evaluation": {
                "n_bars": len(test_bar_set),
                "test_start_utc": split_plan.test_start_utc,
                "test_end_utc": split_plan.test_end_utc,
                "used_for_selection": False,
                "by_strategy": test_eval_by_strategy,
            },
            "untouched_holdout_metadata": {
                "n_bars": int(len(split_plan.untouched_holdout_idx)),
                "holdout_start_utc": split_plan.holdout_start_utc,
                "holdout_end_utc": split_plan.holdout_end_utc,
                "evaluated_for_selection_or_tuning": False,
            },
        }


@dataclass(frozen=True)
class MultiStrategyDecision:
    """Explainable decision record generated from independent strategy outputs + OOS routing."""

    selected_style: TradingStyle
    effective_style: Optional[TradingStyle]
    action: str                               # "BUY", "SELL", or "NO_TRADE"
    confidence: float
    expected_net_value_pips: float
    long_score: float
    short_score: float
    agreeing_strategies: Tuple[str, ...]
    disagreeing_strategies: Tuple[str, ...]
    disabled_or_blocked_strategies: Tuple[str, ...]
    regime: str
    mtf_conflict: bool
    decision_reason: str


class MultiStrategyDecisionEngine:
    """
    Combines independent strategy signals using OOS tournament reliability rather than
    arbitrary equal weights or naive majority votes. Enforces NO_TRADE whenever evidence
    is conflicting, regime-incompatible, cost-insufficient, or lacks OOS backing.
    """

    def __init__(
        self,
        min_net_score: float = 0.25,
        max_conflict_ratio: float = 0.45,
        min_expected_value_pips: float = 1.0,
    ):
        self.min_net_score = min_net_score
        self.max_conflict_ratio = max_conflict_ratio
        self.min_expected_value_pips = min_expected_value_pips

    def decide(
        self,
        selected_style: TradingStyle,
        signals: Sequence[StrategySignal],
        tournament_metrics: Dict[str, StrategyTournamentMetrics],
        current_regime: str,
        mtf_has_conflict: bool = False,
        expected_move_to_cost_ratio: float = 2.5,
        min_required_move_to_cost_ratio: float = 2.0,
    ) -> MultiStrategyDecision:
        if expected_move_to_cost_ratio < min_required_move_to_cost_ratio:
            return MultiStrategyDecision(
                selected_style=selected_style,
                effective_style=selected_style if selected_style != TradingStyle.AUTO else None,
                action="NO_TRADE",
                confidence=0.0,
                expected_net_value_pips=0.0,
                long_score=0.0,
                short_score=0.0,
                agreeing_strategies=tuple(),
                disagreeing_strategies=tuple(),
                disabled_or_blocked_strategies=tuple(s.strategy_id for s in signals if s.is_entry),
                regime=current_regime,
                mtf_conflict=mtf_has_conflict,
                decision_reason=(
                    f"NO_TRADE: expected move/cost ratio {expected_move_to_cost_ratio:.2f} "
                    f"< minimum {min_required_move_to_cost_ratio:.2f}"
                ),
            )

        long_score = 0.0
        short_score = 0.0
        long_ev_num = 0.0
        short_ev_num = 0.0
        long_strats: List[str] = []
        short_strats: List[str] = []
        blocked: List[str] = []

        for sig in signals:
            if not sig.is_entry or sig.direction == 0:
                continue
            tm = tournament_metrics.get(sig.strategy_id)
            if tm is None or not tm.eligible_to_route or tm.oos_weight <= 0.0:
                blocked.append(f"{sig.strategy_id}(OOS_DISABLED)")
                continue
            if current_regime in tm.disabled_regimes:
                blocked.append(f"{sig.strategy_id}(REGIME_DISABLED:{current_regime})")
                continue

            contrib = tm.oos_weight * sig.raw_confidence
            ev_contrib = tm.net_expectancy_pips * contrib
            if sig.direction > 0:
                long_score += contrib
                long_ev_num += ev_contrib
                long_strats.append(sig.strategy_id)
            else:
                short_score += contrib
                short_ev_num += ev_contrib
                short_strats.append(sig.strategy_id)

        total_weight = long_score + short_score
        if total_weight <= 0.0:
            return MultiStrategyDecision(
                selected_style=selected_style,
                effective_style=selected_style if selected_style != TradingStyle.AUTO else None,
                action="NO_TRADE",
                confidence=0.0,
                expected_net_value_pips=0.0,
                long_score=0.0,
                short_score=0.0,
                agreeing_strategies=tuple(),
                disagreeing_strategies=tuple(),
                disabled_or_blocked_strategies=tuple(blocked),
                regime=current_regime,
                mtf_conflict=mtf_has_conflict,
                decision_reason="NO_TRADE: no OOS-validated active strategies for current regime/style",
            )

        minor_side = min(long_score, short_score)
        conflict_ratio = minor_side / (total_weight + 1e-9)
        if conflict_ratio > self.max_conflict_ratio:
            return MultiStrategyDecision(
                selected_style=selected_style,
                effective_style=selected_style if selected_style != TradingStyle.AUTO else None,
                action="NO_TRADE",
                confidence=0.0,
                expected_net_value_pips=0.0,
                long_score=round(long_score, 4),
                short_score=round(short_score, 4),
                agreeing_strategies=tuple(long_strats),
                disagreeing_strategies=tuple(short_strats),
                disabled_or_blocked_strategies=tuple(blocked),
                regime=current_regime,
                mtf_conflict=mtf_has_conflict,
                decision_reason=f"NO_TRADE: directional conflict ratio {conflict_ratio:.2f} exceeds {self.max_conflict_ratio:.2f}",
            )

        net_direction_score = abs(long_score - short_score)
        if net_direction_score < self.min_net_score:
            return MultiStrategyDecision(
                selected_style=selected_style,
                effective_style=selected_style if selected_style != TradingStyle.AUTO else None,
                action="NO_TRADE",
                confidence=round(net_direction_score / max(total_weight, 1e-9), 4),
                expected_net_value_pips=0.0,
                long_score=round(long_score, 4),
                short_score=round(short_score, 4),
                agreeing_strategies=tuple(long_strats if long_score >= short_score else short_strats),
                disagreeing_strategies=tuple(short_strats if long_score >= short_score else long_strats),
                disabled_or_blocked_strategies=tuple(blocked),
                regime=current_regime,
                mtf_conflict=mtf_has_conflict,
                decision_reason=f"NO_TRADE: net weighted evidence {net_direction_score:.3f} < {self.min_net_score:.3f}",
            )

        if long_score > short_score:
            action = "BUY"
            agreeing, disagreeing = tuple(long_strats), tuple(short_strats)
            exp_ev = long_ev_num / max(long_score, 1e-9)
        else:
            action = "SELL"
            agreeing, disagreeing = tuple(short_strats), tuple(long_strats)
            exp_ev = short_ev_num / max(short_score, 1e-9)

        if mtf_has_conflict:
            exp_ev *= 0.80

        if exp_ev < self.min_expected_value_pips:
            return MultiStrategyDecision(
                selected_style=selected_style,
                effective_style=selected_style if selected_style != TradingStyle.AUTO else None,
                action="NO_TRADE",
                confidence=0.0,
                expected_net_value_pips=round(exp_ev, 3),
                long_score=round(long_score, 4),
                short_score=round(short_score, 4),
                agreeing_strategies=agreeing,
                disagreeing_strategies=disagreeing,
                disabled_or_blocked_strategies=tuple(blocked),
                regime=current_regime,
                mtf_conflict=mtf_has_conflict,
                decision_reason=f"NO_TRADE: expected net value {exp_ev:.2f} pips < {self.min_expected_value_pips:.2f}",
            )

        conf = min(1.0, (net_direction_score / max(total_weight, 1e-9)) * (0.85 if mtf_has_conflict else 1.0))
        return MultiStrategyDecision(
            selected_style=selected_style,
            effective_style=selected_style if selected_style != TradingStyle.AUTO else None,
            action=action,
            confidence=round(conf, 4),
            expected_net_value_pips=round(exp_ev, 3),
            long_score=round(long_score, 4),
            short_score=round(short_score, 4),
            agreeing_strategies=agreeing,
            disagreeing_strategies=disagreeing,
            disabled_or_blocked_strategies=tuple(blocked),
            regime=current_regime,
            mtf_conflict=mtf_has_conflict,
            decision_reason="VALIDATED_MULTI_STRATEGY_CONSENSUS",
        )

    def select_auto_style(
        self,
        style_decisions: Dict[TradingStyle, Tuple[MultiStrategyDecision, List[StrategyTournamentMetrics]]],
        cost_ratios_by_style: Optional[Dict[TradingStyle, float]] = None,
    ) -> MultiStrategyDecision:
        """
        Selects the best validated explicit style for AUTO mode based ONLY on OOS-proven
        expectancy, stability, and net opportunity — NEVER raw signal frequency.
        Returns NO_TRADE when no style has sufficient OOS-validated evidence.
        """
        best_style: Optional[TradingStyle] = None
        best_score = -1.0
        best_decision: Optional[MultiStrategyDecision] = None

        profiles = get_default_xauusd_style_profiles()
        for style, (dec, metrics_list) in style_decisions.items():
            if style not in EXPLICIT_STYLES:
                continue
            if dec.action not in ("BUY", "SELL"):
                continue
            eligible_ms = [m for m in metrics_list if m.eligible_to_route and m.strategy_id in dec.agreeing_strategies]
            if not eligible_ms:
                continue
            avg_stab = sum(m.walk_forward_stability_score for m in eligible_ms) / len(eligible_ms)
            if avg_stab < 0.50:
                continue
            if cost_ratios_by_style is not None:
                min_ratio = profiles[style].min_expected_move_to_cost_ratio
                if cost_ratios_by_style.get(style, 0.0) < min_ratio:
                    continue

            # Score prioritizes OOS net expected value * stability * confidence (ignores trade count/frequency)
            candidate_score = dec.expected_net_value_pips * avg_stab * max(0.1, dec.confidence)
            if candidate_score > best_score:
                best_score = candidate_score
                best_style = style
                best_decision = dec

        if best_style is None or best_decision is None:
            return MultiStrategyDecision(
                selected_style=TradingStyle.AUTO,
                effective_style=None,
                action="NO_TRADE",
                confidence=0.0,
                expected_net_value_pips=0.0,
                long_score=0.0,
                short_score=0.0,
                agreeing_strategies=tuple(),
                disagreeing_strategies=tuple(),
                disabled_or_blocked_strategies=tuple(),
                regime="AUTO_NO_VALIDATED_STYLE",
                mtf_conflict=False,
                decision_reason="AUTO NO_TRADE: no trading style met OOS stability, expectancy, and cost criteria",
            )

        return MultiStrategyDecision(
            selected_style=TradingStyle.AUTO,
            effective_style=best_style,
            action=best_decision.action,
            confidence=best_decision.confidence,
            expected_net_value_pips=best_decision.expected_net_value_pips,
            long_score=best_decision.long_score,
            short_score=best_decision.short_score,
            agreeing_strategies=best_decision.agreeing_strategies,
            disagreeing_strategies=best_decision.disagreeing_strategies,
            disabled_or_blocked_strategies=best_decision.disabled_or_blocked_strategies,
            regime=best_decision.regime,
            mtf_conflict=best_decision.mtf_conflict,
            decision_reason=f"AUTO selected {best_style.value} via OOS evidence ({best_decision.decision_reason})",
        )


def fit_predictive_model_authorized(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    spec_path: Optional[str] = None,
) -> Any:
    """
    Training-gate-enforced model fitting boundary.
    Always fails closed when the canonical specification gate is LOCKED.
    """
    EligibilityEnforcer.assert_training_authorized(spec_path=spec_path)
    return model.fit(X_train, y_train)
