"""
FLUX V2.1 — User-Selectable Trading Styles, Horizons & Mode-Specific Targets
===========================================================================
Architecturally separates:
- Trading Style (SCALPING, INTRADAY, SHORT_HOLD, LONG_HOLD, AUTO)
- Operational Mode (RESEARCH, BACKTEST, PAPER, DERIV_DEMO, LIVE, EMERGENCY)
- Independent Strategy Definitions (handled in scripts/v2/strategies.py)

Guarantees:
1. Semantically independent targets: direction_target, barrier_win_target,
   cost_eligibility_mask (passes_cost_hurdle), opportunity_target (Optional[int]),
   MFE/MAE, and fixed-horizon future volatility are never conflated.
2. Exit-bounded excursion: MFE and MAE scan strictly [out.entry_bar : out.exit_bar + 1].
3. Realistic per-bar native spread usage with conservative fallback for invalid spreads,
   explicitly separated cost components, and explicit OHLC candle research disclaimer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from scripts.v2.eligibility_enforcer import (
    EligibilityBundle,
    EligibilityEnforcer,
    EligibilityViolationError,
    PIP_SIZES,
    TF_SECONDS,
)
from scripts.v2.label_engine import (
    BarrierOutcome,
    CausalLabelEngine,
    LabelConfig,
    TradeDirection,
    TradeOutcome,
)


class TradingStyle(Enum):
    """User-selectable holding-horizon and risk configuration styles."""

    SCALPING = "SCALPING"
    INTRADAY = "INTRADAY"
    SHORT_HOLD = "SHORT_HOLD"
    LONG_HOLD = "LONG_HOLD"
    AUTO = "AUTO"


class OperationalMode(Enum):
    """Execution/runtime safety mode; strictly independent from TradingStyle."""

    RESEARCH = "RESEARCH"
    BACKTEST = "BACKTEST"
    PAPER = "PAPER"
    DERIV_DEMO = "DERIV_DEMO"
    LIVE = "LIVE"
    EMERGENCY = "EMERGENCY"


EXPLICIT_STYLES: tuple[TradingStyle, ...] = (
    TradingStyle.SCALPING,
    TradingStyle.INTRADAY,
    TradingStyle.SHORT_HOLD,
    TradingStyle.LONG_HOLD,
)


class OpportunityState(Enum):
    """Explicit semantic status differentiating directional/barrier outcomes from uneconomic gating."""

    ELIGIBLE_WIN = "ELIGIBLE_WIN"
    ELIGIBLE_LOSS = "ELIGIBLE_LOSS"
    SUB_COST_UNECONOMIC = "SUB_COST_UNECONOMIC"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class StyleHorizonProfile:
    """Explicit holding horizon, timeframe priority, cost model, and risk bounds per style."""

    style: TradingStyle
    primary_timeframe: str
    context_timeframes: tuple[str, ...]
    min_hold_bars: int
    target_hold_bars: int
    max_hold_bars: int
    tp_atr_mult: float
    sl_atr_mult: float
    min_expected_move_to_cost_ratio: float
    min_volatility_pips: float
    spread_pips: float
    fallback_spread_pips: float
    slippage_pips: float
    commission_per_trade_pips: float
    swap_per_bar_pips: float
    assumed_latency_ms: float
    overnight_exposure_allowed: bool
    session_close_flat: bool
    max_risk_per_trade_pct: float
    max_concurrent_positions: int
    max_drawdown_pct: float
    latency_sensitive: bool
    requires_short_horizon_5m_10m: bool
    use_native_spreads: bool = True
    empirically_validated: bool = False
    execution_validation_basis: str = "OHLC_CANDLE_RESEARCH_NOT_TICK_VALIDATED"
    tick_coverage_limitation: str = (
        "Available tick history (xauusd_ticks_raw.parquet) covers ~2h 01m (50,000 ticks on 2026-11-13); "
        "scalping and intraday latency/tick replay are not historically validated."
    )
    calibration_notes: str = "Baseline XAUUSD horizon profile using per-bar native spreads"

    @property
    def target_hold_minutes(self) -> float:
        return (self.target_hold_bars * TF_SECONDS[self.primary_timeframe]) / 60.0

    @property
    def max_hold_minutes(self) -> float:
        return (self.max_hold_bars * TF_SECONDS[self.primary_timeframe]) / 60.0

    def to_label_config(
        self,
        direction: TradeDirection = TradeDirection.LONG,
        pip_size: float = 0.01,
        cost_multiplier: float = 1.0,
        use_native_spreads: Optional[bool] = None,
    ) -> LabelConfig:
        """Converts style horizon and separated cost parameters into a causal LabelConfig."""
        if cost_multiplier <= 0:
            raise ValueError(f"cost_multiplier must be > 0, got {cost_multiplier}")
        native_flag = self.use_native_spreads if use_native_spreads is None else use_native_spreads
        return LabelConfig(
            direction=direction,
            tp_mult=self.tp_atr_mult,
            sl_mult=self.sl_atr_mult,
            hold_bars=self.target_hold_bars,
            spread_pips=self.spread_pips * cost_multiplier,
            slippage_pips=self.slippage_pips * cost_multiplier,
            pip_size=pip_size,
            swap_per_bar_pips=self.swap_per_bar_pips * cost_multiplier,
            conservative_tie_breaker=True,
            mark_ambiguous_as_loss=True,
            min_volatility_pips=self.min_volatility_pips,
            commission_per_trade_pips=self.commission_per_trade_pips * cost_multiplier,
            use_native_spreads=native_flag,
            fallback_spread_pips=self.fallback_spread_pips * cost_multiplier,
            assumed_latency_ms=self.assumed_latency_ms,
        )


def get_default_xauusd_style_profiles() -> Dict[TradingStyle, StyleHorizonProfile]:
    """
    Returns baseline trading-style profiles tailored for XAUUSD (`pip_size=0.01`).
    Native bar spreads from MT5 OHLCV are consumed when positive/finite; missing or
    non-positive spreads fall back conservatively to `fallback_spread_pips` (>= baseline).
    """
    return {
        TradingStyle.SCALPING: StyleHorizonProfile(
            style=TradingStyle.SCALPING,
            primary_timeframe="M5",
            context_timeframes=("M1", "M5", "M15"),
            min_hold_bars=1,
            target_hold_bars=3,
            max_hold_bars=6,
            tp_atr_mult=1.2,
            sl_atr_mult=0.9,
            min_expected_move_to_cost_ratio=2.0,
            min_volatility_pips=55.0,
            spread_pips=25.0,
            fallback_spread_pips=35.0,
            slippage_pips=6.0,
            commission_per_trade_pips=4.0,
            swap_per_bar_pips=0.0,
            assumed_latency_ms=150.0,
            overnight_exposure_allowed=False,
            session_close_flat=True,
            max_risk_per_trade_pct=0.25,
            max_concurrent_positions=1,
            max_drawdown_pct=3.0,
            latency_sensitive=True,
            requires_short_horizon_5m_10m=True,
        ),
        TradingStyle.INTRADAY: StyleHorizonProfile(
            style=TradingStyle.INTRADAY,
            primary_timeframe="M15",
            context_timeframes=("M5", "M15", "M30", "H1"),
            min_hold_bars=2,
            target_hold_bars=8,
            max_hold_bars=24,
            tp_atr_mult=1.5,
            sl_atr_mult=1.0,
            min_expected_move_to_cost_ratio=2.2,
            min_volatility_pips=90.0,
            spread_pips=25.0,
            fallback_spread_pips=35.0,
            slippage_pips=5.0,
            commission_per_trade_pips=4.0,
            swap_per_bar_pips=0.0,
            assumed_latency_ms=250.0,
            overnight_exposure_allowed=False,
            session_close_flat=True,
            max_risk_per_trade_pct=0.50,
            max_concurrent_positions=2,
            max_drawdown_pct=5.0,
            latency_sensitive=False,
            requires_short_horizon_5m_10m=True,
        ),
        TradingStyle.SHORT_HOLD: StyleHorizonProfile(
            style=TradingStyle.SHORT_HOLD,
            primary_timeframe="H1",
            context_timeframes=("M15", "M30", "H1", "H4"),
            min_hold_bars=2,
            target_hold_bars=6,
            max_hold_bars=18,
            tp_atr_mult=1.8,
            sl_atr_mult=1.1,
            min_expected_move_to_cost_ratio=2.5,
            min_volatility_pips=180.0,
            spread_pips=25.0,
            fallback_spread_pips=35.0,
            slippage_pips=5.0,
            commission_per_trade_pips=4.0,
            swap_per_bar_pips=1.2,
            assumed_latency_ms=300.0,
            overnight_exposure_allowed=True,
            session_close_flat=False,
            max_risk_per_trade_pct=0.75,
            max_concurrent_positions=2,
            max_drawdown_pct=7.5,
            latency_sensitive=False,
            requires_short_horizon_5m_10m=False,
        ),
        TradingStyle.LONG_HOLD: StyleHorizonProfile(
            style=TradingStyle.LONG_HOLD,
            primary_timeframe="H4",
            context_timeframes=("H1", "H4", "D1"),
            min_hold_bars=2,
            target_hold_bars=6,
            max_hold_bars=24,
            tp_atr_mult=2.2,
            sl_atr_mult=1.2,
            min_expected_move_to_cost_ratio=3.0,
            min_volatility_pips=350.0,
            spread_pips=25.0,
            fallback_spread_pips=35.0,
            slippage_pips=5.0,
            commission_per_trade_pips=4.0,
            swap_per_bar_pips=4.5,
            assumed_latency_ms=300.0,
            overnight_exposure_allowed=True,
            session_close_flat=False,
            max_risk_per_trade_pct=1.00,
            max_concurrent_positions=1,
            max_drawdown_pct=10.0,
            latency_sensitive=False,
            requires_short_horizon_5m_10m=False,
        ),
    }


def get_style_profile(
    style: TradingStyle,
    symbol: str = "XAUUSD",
    overrides: Optional[Dict[TradingStyle, StyleHorizonProfile]] = None,
) -> StyleHorizonProfile:
    """Fetches profile for an explicit TradingStyle (raises ValueError on AUTO)."""
    if style == TradingStyle.AUTO:
        raise ValueError("AUTO does not have a single fixed horizon profile; evaluate candidate styles first.")
    profiles = overrides if overrides is not None else get_default_xauusd_style_profiles()
    if style not in profiles:
        raise ValueError(f"Unsupported TradingStyle: {style}")
    return profiles[style]


@dataclass
class ModeTargetRecord:
    """
    Multi-task causal target record with semantically independent fields.

    - `raw_direction` / `direction_target`: pure unmasked market direction outcome
      never overwritten by cost-hurdle rejection.
    - `barrier_win_target`: cost-aware barrier outcome (`out.target`) before ATR hurdle gating.
    - `passes_cost_hurdle`: independent cost-eligibility mask.
    - `opportunity_state`: explicit state (`ELIGIBLE_WIN`, `ELIGIBLE_LOSS`, `SUB_COST_UNECONOMIC`).
    - `opportunity_target`: `1`/`0` only when cost-eligible; `None` when uneconomic so no
      downstream learner can misinterpret uneconomic bars as negative directional outcomes.
    - `mfe_pips` / `mae_pips`: strictly exit-bounded across `[entry_bar : exit_bar + 1]`.
    """

    signal_bar: int
    entry_bar: int
    exit_bar: int
    signal_timestamp_utc: int
    exit_timestamp_utc: int
    style: TradingStyle
    direction: TradeDirection
    barrier_outcome: BarrierOutcome
    raw_direction: int
    direction_target: int
    barrier_win_target: int
    opportunity_target: Optional[int]
    opportunity_state: OpportunityState
    gross_move_pips: float
    net_pnl_pips: float
    total_costs_pips: float
    spread_cost_pips: float
    slippage_cost_pips: float
    commission_cost_pips: float
    financing_cost_pips: float
    used_fallback_spread: bool
    assumed_latency_ms: float
    mfe_pips: float                       # Strictly [entry_bar .. exit_bar]
    mae_pips: float                       # Strictly [entry_bar .. exit_bar]
    future_volatility_pips: float         # Fixed-horizon forward range [entry_bar .. horizon_end]
    expected_move_atr_pips: float
    expected_move_to_cost_ratio: float
    passes_cost_hurdle: bool
    hold_duration_bars: int
    causal_regime: str

    @property
    def cost_eligibility_mask(self) -> bool:
        return self.passes_cost_hurdle


def _classify_causal_regime(
    closes: Sequence[float],
    atr_causal: Sequence[float],
    signal_bar: int,
    eligibility_mask: Optional[Sequence[bool]] = None,
    discontinuity_mask: Optional[Sequence[bool]] = None,
    timestamps: Optional[Sequence[int]] = None,
    max_gap_seconds: Optional[int] = None,
) -> str:
    """
    Classifies market regime strictly causally using ONLY contiguous in-segment
    eligible bars <= `signal_bar`. Never crosses discontinuities, timestamp gaps,
    or ineligible holes.
    """
    if signal_bar < 0 or math.isnan(atr_causal[signal_bar]):
        return "UNKNOWN"
    if eligibility_mask is not None and not eligibility_mask[signal_bar]:
        return "UNKNOWN"

    gap_lim = int(3.5 * 86400) if max_gap_seconds is None else int(max_gap_seconds)

    # Collect up to 21 contiguous in-segment eligible indices ending at signal_bar
    seg: List[int] = []
    idx = signal_bar
    while idx >= 0 and len(seg) < 21:
        if eligibility_mask is not None and not eligibility_mask[idx]:
            break
        seg.append(idx)
        if discontinuity_mask is not None and discontinuity_mask[idx]:
            # Current bar began a new contiguous segment; do not step prior to idx
            break
        if timestamps is not None and idx > 0:
            if (int(timestamps[idx]) - int(timestamps[idx - 1])) > gap_lim:
                break
        idx -= 1

    if len(seg) < 21:
        return "UNKNOWN"

    seg.reverse()  # Chronological ascending contiguous indices ending at signal_bar
    atr_now = float(atr_causal[signal_bar])
    atr_vals = [float(atr_causal[k]) for k in seg if not math.isnan(atr_causal[k])]
    if not atr_vals:
        return "UNKNOWN"
    atr_mean = sum(atr_vals) / len(atr_vals)
    vol_ratio = atr_now / (atr_mean + 1e-9)

    c_start = float(closes[seg[0]])
    c_end = float(closes[seg[-1]])
    net_disp = abs(c_end - c_start)
    path_len = sum(abs(float(closes[seg[k]]) - float(closes[seg[k - 1]])) for k in range(1, len(seg)))
    efficiency = net_disp / (path_len + 1e-9)

    if vol_ratio >= 1.15 and efficiency >= 0.30:
        return "TRENDING_EXPANSION"
    if vol_ratio <= 0.85 or efficiency < 0.16:
        return "RANGE_COMPRESSION"
    if vol_ratio >= 1.15 and efficiency < 0.25:
        return "TRANSITIONAL_REVERSAL"
    return "BALANCED"


class StyleTargetBuilder:
    """
    Constructs mode-specific multi-task predictive & economic targets directly from
    a validated `EligibilityBundle`.
    """

    def __init__(
        self,
        profile: StyleHorizonProfile,
        pip_size: Optional[float] = None,
        cost_multiplier: float = 1.0,
        use_native_spreads: Optional[bool] = None,
    ):
        self.profile = profile
        self.pip_size = pip_size if pip_size is not None else PIP_SIZES["XAUUSD"]
        self.cost_multiplier = cost_multiplier
        self.use_native_spreads = use_native_spreads

    def build_targets_from_bundle(
        self,
        bundle: EligibilityBundle,
        direction: TradeDirection = TradeDirection.LONG,
        atr_period: int = 14,
    ) -> List[ModeTargetRecord]:
        """Builds causal multi-task target records from an EligibilityBundle."""
        EligibilityEnforcer.validate_provenance(bundle.provenance, strict_pip_size=self.pip_size)
        if bundle.provenance.timeframe != self.profile.primary_timeframe:
            raise EligibilityViolationError(
                f"Style {self.profile.style.value} requires timeframe {self.profile.primary_timeframe}, "
                f"got {bundle.provenance.timeframe}."
            )

        cfg = self.profile.to_label_config(
            direction=direction,
            pip_size=self.pip_size,
            cost_multiplier=self.cost_multiplier,
            use_native_spreads=self.use_native_spreads,
        )
        lbl_engine = CausalLabelEngine(cfg)
        atr_causal = lbl_engine.calculate_atr_from_bundle(bundle, period=atr_period, strict_pip_size=True)
        outcomes: List[TradeOutcome] = lbl_engine.generate_labels(
            opens=bundle.opens,
            highs=bundle.highs,
            lows=bundle.lows,
            closes=bundle.closes,
            volatilities=atr_causal,
            timestamps=bundle.timestamps_utc,
            eligibility_mask=bundle.is_eligible,
            discontinuity_mask=bundle.is_discontinuity,
            strict_eligibility=True,
            provenance=bundle.provenance,
            require_provenance=True,
            spreads=bundle.spreads,
        )

        highs = bundle.highs
        lows = bundle.lows
        closes = bundle.closes
        ts_arr = bundle.timestamps_utc
        elig = bundle.is_eligible
        disc = bundle.is_discontinuity
        pip = self.pip_size

        records: List[ModeTargetRecord] = []
        for out in outcomes:
            i = out.signal_bar

            # Strict exit-bounded MFE/MAE: ONLY bars [entry_bar .. exit_bar] inclusive.
            trade_high = float(np.max(highs[out.entry_bar : out.exit_bar + 1]))
            trade_low = float(np.min(lows[out.entry_bar : out.exit_bar + 1]))
            if direction == TradeDirection.LONG:
                mfe = max(0.0, (trade_high - out.entry_price) / pip)
                mae = max(0.0, (out.entry_price - trade_low) / pip)
            else:
                mfe = max(0.0, (out.entry_price - trade_low) / pip)
                mae = max(0.0, (trade_high - out.entry_price) / pip)

            # Fixed-horizon volatility target over the scheduled lookahead horizon (distinct from trade MFE/MAE)
            horizon_end = min(len(closes) - 1, i + self.profile.target_hold_bars)
            fwd_high = float(np.max(highs[out.entry_bar : horizon_end + 1]))
            fwd_low = float(np.min(lows[out.entry_bar : horizon_end + 1]))
            fwd_range = max(0.0, (fwd_high - fwd_low) / pip)

            # Cost hurdle uses actual bar spread + slippage + commission + scheduled holding financing
            bar_round_trip_cost = (
                out.spread_cost_pips
                + out.slippage_cost_pips
                + out.commission_cost_pips
                + max(1, cfg.hold_bars) * cfg.swap_per_bar_pips
            )
            atr_pips = float(atr_causal[i]) / pip if not math.isnan(atr_causal[i]) else 0.0
            expected_move_pips = atr_pips * self.profile.tp_atr_mult
            exp_cost_ratio = expected_move_pips / max(bar_round_trip_cost, 1e-6)
            passes_hurdle = exp_cost_ratio >= self.profile.min_expected_move_to_cost_ratio

            if not passes_hurdle:
                opp_state = OpportunityState.SUB_COST_UNECONOMIC
                opp_target: Optional[int] = None
            elif out.target == 1:
                opp_state = OpportunityState.ELIGIBLE_WIN
                opp_target = 1
            else:
                opp_state = OpportunityState.ELIGIBLE_LOSS
                opp_target = 0

            regime = _classify_causal_regime(
                closes,
                atr_causal,
                i,
                eligibility_mask=elig,
                discontinuity_mask=disc,
                timestamps=ts_arr,
                max_gap_seconds=int((4.5 if self.profile.primary_timeframe == "D1" else 3.5) * 86400),
            )

            records.append(
                ModeTargetRecord(
                    signal_bar=i,
                    entry_bar=out.entry_bar,
                    exit_bar=out.exit_bar,
                    signal_timestamp_utc=int(ts_arr[i]),
                    exit_timestamp_utc=int(ts_arr[out.exit_bar]),
                    style=self.profile.style,
                    direction=direction,
                    barrier_outcome=out.outcome,
                    raw_direction=out.raw_direction,
                    direction_target=out.raw_direction_target,
                    barrier_win_target=out.target,
                    opportunity_target=opp_target,
                    opportunity_state=opp_state,
                    gross_move_pips=out.gross_pnl_pips,
                    net_pnl_pips=out.net_pnl_pips,
                    total_costs_pips=out.total_costs_pips,
                    spread_cost_pips=out.spread_cost_pips,
                    slippage_cost_pips=out.slippage_cost_pips,
                    commission_cost_pips=out.commission_cost_pips,
                    financing_cost_pips=out.financing_cost_pips,
                    used_fallback_spread=out.used_fallback_spread,
                    assumed_latency_ms=self.profile.assumed_latency_ms,
                    mfe_pips=mfe,
                    mae_pips=mae,
                    future_volatility_pips=fwd_range,
                    expected_move_atr_pips=expected_move_pips,
                    expected_move_to_cost_ratio=exp_cost_ratio,
                    passes_cost_hurdle=passes_hurdle,
                    hold_duration_bars=out.hold_duration,
                    causal_regime=regime,
                )
            )
        return records


def summarize_empirical_style_readiness(
    bundle: EligibilityBundle,
    profile: StyleHorizonProfile,
    direction: TradeDirection = TradeDirection.LONG,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Empirically summarizes ATR, forward range, exit-bounded MFE/MAE, cost-hurdle pass rate,
    native/fallback spread telemetry, and unmasked targets without fitting any model.
    """
    records = StyleTargetBuilder(profile, pip_size=bundle.provenance.pip_size).build_targets_from_bundle(
        bundle, direction=direction
    )
    if max_samples is not None and len(records) > max_samples:
        records = records[-max_samples:]

    if not records:
        return {
            "style": profile.style.value,
            "timeframe": profile.primary_timeframe,
            "direction": direction.name,
            "sample_count": 0,
            "cost_hurdle_pass_rate": 0.0,
            "execution_validation_basis": profile.execution_validation_basis,
        }

    mfe = np.array([r.mfe_pips for r in records], dtype=np.float64)
    mae = np.array([r.mae_pips for r in records], dtype=np.float64)
    fut_vol = np.array([r.future_volatility_pips for r in records], dtype=np.float64)
    costs = np.array([r.total_costs_pips for r in records], dtype=np.float64)
    sp_costs = np.array([r.spread_cost_pips for r in records], dtype=np.float64)
    hurdle = np.array([1.0 if r.passes_cost_hurdle else 0.0 for r in records], dtype=np.float64)
    raw_dir_wins = np.array([r.direction_target for r in records], dtype=np.float64)
    barrier_wins = np.array([r.barrier_win_target for r in records], dtype=np.float64)
    elig_opp = [r.opportunity_target for r in records if r.opportunity_target is not None]
    holds = np.array([r.hold_duration_bars for r in records], dtype=np.float64)
    fallback_count = sum(1 for r in records if r.used_fallback_spread)

    return {
        "style": profile.style.value,
        "timeframe": profile.primary_timeframe,
        "direction": direction.name,
        "target_hold_bars": profile.target_hold_bars,
        "target_hold_minutes": round(profile.target_hold_minutes, 1),
        "sample_count": len(records),
        "raw_direction_positive_rate": round(float(raw_dir_wins.mean()), 4),
        "barrier_win_rate": round(float(barrier_wins.mean()), 4),
        "cost_eligible_opportunity_win_rate": round(float(np.mean(elig_opp)), 4) if elig_opp else 0.0,
        "cost_hurdle_pass_rate": round(float(hurdle.mean()), 4),
        "median_mfe_pips": round(float(np.median(mfe)), 2),
        "median_mae_pips": round(float(np.median(mae)), 2),
        "median_future_vol_pips": round(float(np.median(fut_vol)), 2),
        "mean_total_cost_pips": round(float(costs.mean()), 2),
        "median_observed_spread_pips": round(float(np.median(sp_costs)), 2),
        "max_observed_spread_pips": round(float(np.max(sp_costs)), 2),
        "fallback_spread_count": fallback_count,
        "assumed_latency_ms": profile.assumed_latency_ms,
        "execution_validation_basis": profile.execution_validation_basis,
        "mean_hold_bars": round(float(holds.mean()), 2),
        "first_signal_utc": records[0].signal_timestamp_utc,
        "last_signal_utc": records[-1].signal_timestamp_utc,
    }
