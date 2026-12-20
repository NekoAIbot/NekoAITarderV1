"""
FLUX V2 — Causal Execution-Aware Label Engine
=============================================
Mathematically rigorous, strictly causal target-labeling engine for quantitative trading.
Designed specifically to prevent:
1. Signal-candle lookahead (bar i evaluation).
2. Entry-price leakage (anchoring to Close[i] instead of Open[i+1]).
3. Volatility/ATR leakage (using current or future bar volatility).
4. Omission of forward evaluation boundary bars.
5. Unrealistic zero-cost assumptions (models spread, slippage, and swap).
6. Asymmetric ambiguity bias (conservative tie-breaking on simultaneous TP/SL hits).
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import math

import numpy as np

from scripts.v2.eligibility_enforcer import (
    EligibilityBundle,
    EligibilityEnforcer,
    EligibilityViolationError,
    SourceProvenance,
)


class TradeDirection(Enum):
    LONG = 1
    SHORT = -1


class BarrierOutcome(Enum):
    TAKE_PROFIT = "TP"
    STOP_LOSS = "SL"
    TIME_STOP = "TIME"
    AMBIGUOUS = "AMBIGUOUS"
    NO_TRADE = "NO_TRADE"


@dataclass
class LabelConfig:
    """Configuration parameters for causal barrier labeling."""
    direction: TradeDirection = TradeDirection.LONG
    tp_mult: float = 1.0                  # Multiplier of volatility for Take-Profit
    sl_mult: float = 1.0                  # Multiplier of volatility for Stop-Loss
    hold_bars: int = 3                    # Maximum holding period in bars
    spread_pips: float = 0.5              # Baseline broker spread in pips (used when use_native_spreads=False)
    slippage_pips: float = 0.2            # Execution slippage in pips per side
    pip_size: float = 0.0001              # Pip size (0.0001 for standard FX, 0.01 for JPY/XAUUSD)
    swap_per_bar_pips: float = 0.05       # Estimated financing/swap cost per holding bar
    conservative_tie_breaker: bool = True # If True, simultaneous TP/SL touch is marked as SL (0)
    mark_ambiguous_as_loss: bool = True   # Treat ambiguous outcome as class 0
    min_volatility_pips: float = 5.0      # Minimum required volatility in pips to allow trade
    commission_per_trade_pips: float = 0.0
    use_native_spreads: bool = False
    fallback_spread_pips: Optional[float] = None  # Explicit conservative fallback when native spread <= 0 / NaN
    assumed_latency_ms: float = 0.0


@dataclass
class TradeOutcome:
    """Individual trade evaluation record."""
    signal_bar: int
    entry_bar: int
    exit_bar: int
    direction: TradeDirection
    entry_price: float
    exit_price: float
    tp_price: float
    sl_price: float
    outcome: BarrierOutcome
    target: int                          # Binary classification label: 1 = Win, 0 = Loss/Timeout
    hold_duration: int                   # Bars held after entry
    gross_pnl_pips: float
    net_pnl_pips: float
    total_costs_pips: float
    spread_cost_pips: float = 0.0
    slippage_cost_pips: float = 0.0
    commission_cost_pips: float = 0.0
    financing_cost_pips: float = 0.0
    used_fallback_spread: bool = False
    raw_direction: int = 0               # Pure exit price sign relative to raw_entry (+1, -1, 0)
    raw_direction_target: int = 0        # 1 if favorable gross direction move occurred, else 0


class CausalLabelEngine:
    """
    Independent, leakage-free causal label generator.
    Works natively with Pandas DataFrames or Python dict/list structures.
    """

    def __init__(self, config: Optional[LabelConfig] = None):
        self.config = config or LabelConfig()

    @staticmethod
    def _normalize_timestamps(timestamps: Sequence[Any]) -> List[int]:
        epochs: List[int] = []
        for ts in timestamps:
            if isinstance(ts, (int, float)):
                ep = int(ts)
            elif isinstance(ts, datetime):
                if ts.tzinfo is None or ts.utcoffset() != timedelta(0):
                    raise EligibilityViolationError(f"Non-UTC datetime encountered: {ts!r}")
                ep = int(ts.timestamp())
            elif isinstance(ts, str):
                if not (ts.endswith("+00:00") or ts.endswith("Z")):
                    raise EligibilityViolationError(f"Non-UTC string timestamp: {ts!r}")
                norm = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
                ep = int(datetime.fromisoformat(norm).timestamp())
            else:
                ep = int(ts)
            if epochs and ep <= epochs[-1]:
                raise EligibilityViolationError(
                    f"Non-monotonic or duplicate timestamp encountered: {ep} <= {epochs[-1]}"
                )
            epochs.append(ep)
        return epochs

    def calculate_atr(
        self,
        high: Sequence[float],
        low: Sequence[float],
        close: Sequence[float],
        period: int = 14,
        eligibility_mask: Optional[Sequence[bool]] = None,
        discontinuity_mask: Optional[Sequence[bool]] = None,
        timestamps: Optional[Sequence[Any]] = None,
        max_gap_seconds: Optional[int] = None,
        strict_eligibility: bool = True,
        provenance: Optional[SourceProvenance] = None,
        require_provenance: bool = False,
    ) -> List[float]:
        """
        Calculates ATR with strict causal lag and discontinuity reset.
        Fails closed unless explicit eligibility_mask and discontinuity_mask
        (plus valid SourceProvenance when provided or require_provenance=True) are supplied.
        ATR at index i uses strictly contiguous pre-i eligible bars and never crosses a discontinuity.
        """
        if not strict_eligibility:
            raise EligibilityViolationError(
                "strict_eligibility cannot be disabled on calculate_atr; "
                "use calculate_atr_unvalidated_math_only strictly for isolated synthetic math."
            )
        if eligibility_mask is None or discontinuity_mask is None:
            raise EligibilityViolationError(
                "calculate_atr requires explicit eligibility_mask and discontinuity_mask "
                "(or call calculate_atr_from_bundle / calculate_atr_unvalidated_math_only)."
            )
        if provenance is not None or require_provenance:
            EligibilityEnforcer.validate_provenance(provenance, strict_pip_size=self.config.pip_size)

        n = len(close)
        if len(high) != n or len(low) != n:
            raise EligibilityViolationError(
                f"OHLC length mismatch in calculate_atr: high={len(high)}, low={len(low)}, close={n}"
            )
        if len(eligibility_mask) != n:
            raise EligibilityViolationError(f"eligibility_mask length ({len(eligibility_mask)}) != close ({n})")
        if len(discontinuity_mask) != n:
            raise EligibilityViolationError(f"discontinuity_mask length ({len(discontinuity_mask)}) != close ({n})")

        elig = [bool(eligibility_mask[i]) for i in range(n)]
        disc = [bool(discontinuity_mask[i]) for i in range(n)]
        if timestamps is not None:
            if len(timestamps) != n:
                raise EligibilityViolationError(f"timestamps length ({len(timestamps)}) != close ({n})")
            ts_epochs = self._normalize_timestamps(timestamps)
            is_daily = provenance is not None and provenance.timeframe.upper() == "D1"
            gap_lim = int((4.5 if is_daily else 3.5) * 86400) if max_gap_seconds is None else max_gap_seconds
            for i in range(1, n):
                if (ts_epochs[i] - ts_epochs[i - 1]) > gap_lim:
                    disc[i] = True

        return self._calculate_atr_impl(
            high=high,
            low=low,
            close=close,
            period=period,
            eligibility_mask=elig,
            discontinuity_mask=disc,
        )

    def _calculate_atr_impl(
        self,
        high: Sequence[float],
        low: Sequence[float],
        close: Sequence[float],
        period: int,
        eligibility_mask: Sequence[bool],
        discontinuity_mask: Sequence[bool],
    ) -> List[float]:
        """Internal segment-aware ATR computation kernel shared by strict and math-only entry points."""
        n = len(close)
        elig = [bool(eligibility_mask[i]) for i in range(n)]
        disc = [bool(discontinuity_mask[i]) for i in range(n)]
        excl_run = 0
        for i in range(n):
            if not elig[i]:
                excl_run += 1
            else:
                if excl_run > 2:
                    disc[i] = True
                excl_run = 0

        tr = [0.0] * n
        last_elig_idx = -1
        for i in range(n):
            if not elig[i]:
                tr[i] = float("nan")
                continue
            if last_elig_idx < 0 or disc[i]:
                tr[i] = high[i] - low[i]
            else:
                prev_c = close[last_elig_idx]
                hl = high[i] - low[i]
                hc = abs(high[i] - prev_c)
                lc = abs(low[i] - prev_c)
                tr[i] = max(hl, hc, lc)
            last_elig_idx = i

        atr = [float("nan")] * n
        if n <= period:
            return atr

        seg_len = 0
        seg_sum = 0.0
        prev_atr_val = float("nan")
        saw_elig = False
        for i in range(n):
            if not elig[i] or math.isnan(tr[i]):
                continue
            if not saw_elig or disc[i]:
                # First eligible bar of a new segment (index 0 within segment has no prior close)
                saw_elig = True
                seg_len = 0
                seg_sum = 0.0
                prev_atr_val = float("nan")
                continue

            seg_len += 1
            if seg_len < period:
                seg_sum += tr[i]
            elif seg_len == period:
                seg_sum += tr[i]
                atr[i] = seg_sum / period
                prev_atr_val = atr[i]
            else:
                atr[i] = (prev_atr_val * (period - 1) + tr[i]) / period
                prev_atr_val = atr[i]

        # STRICT CAUSAL SHIFT: atr_causal[i] = atr[last_eligible_before_i] inside contiguous segment
        atr_causal = [float("nan")] * n
        last_elig_val = float("nan")
        for i in range(n):
            if not elig[i]:
                continue
            if disc[i]:
                last_elig_val = float("nan")
            atr_causal[i] = last_elig_val
            last_elig_val = atr[i]

        return atr_causal

    def calculate_atr_from_bundle(
        self,
        bundle: EligibilityBundle,
        period: int = 14,
        strict_pip_size: bool = True,
    ) -> List[float]:
        """Generates causal ATR directly from an EligibilityBundle with provenance and pip-size verification."""
        if bundle is None or not isinstance(bundle, EligibilityBundle):
            raise EligibilityViolationError("calculate_atr_from_bundle requires a valid EligibilityBundle.")
        EligibilityEnforcer.validate_provenance(
            bundle.provenance,
            strict_pip_size=self.config.pip_size if strict_pip_size else None,
        )
        return self.calculate_atr(
            high=bundle.highs,
            low=bundle.lows,
            close=bundle.closes,
            period=period,
            eligibility_mask=bundle.is_eligible,
            discontinuity_mask=bundle.is_discontinuity,
            timestamps=bundle.timestamps_utc,
            strict_eligibility=True,
            provenance=bundle.provenance,
            require_provenance=True,
        )

    def calculate_atr_unvalidated_math_only(
        self,
        high: Sequence[float],
        low: Sequence[float],
        close: Sequence[float],
        period: int = 14,
    ) -> List[float]:
        """
        Explicitly separated low-level ATR math kernel for isolated synthetic arithmetic ONLY.
        Not an authorized research path and must never be fed historical market series or training runs.
        """
        n = len(close)
        if len(high) != n or len(low) != n:
            raise ValueError(f"OHLC length mismatch: high={len(high)}, low={len(low)}, close={n}")
        return self._calculate_atr_impl(
            high=high,
            low=low,
            close=close,
            period=period,
            eligibility_mask=[True] * n,
            discontinuity_mask=[False] * n,
        )

    def generate_labels(
        self,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        volatilities: Optional[Sequence[float]] = None,
        timestamps: Optional[Sequence[Any]] = None,
        eligibility_mask: Optional[Sequence[bool]] = None,
        discontinuity_mask: Optional[Sequence[bool]] = None,
        max_gap_seconds: Optional[int] = None,
        strict_eligibility: bool = True,
        provenance: Optional[SourceProvenance] = None,
        require_provenance: bool = False,
        spreads: Optional[Sequence[float]] = None,
    ) -> List[TradeOutcome]:
        """
        Generates causal barrier outcomes for an entire series.
        Fails closed unless explicit UTC timestamps, eligibility_mask, and discontinuity_mask
        (plus provenance when require_provenance=True) are supplied.
        """
        if not strict_eligibility:
            raise EligibilityViolationError(
                "strict_eligibility cannot be disabled on generate_labels; "
                "use generate_labels_unvalidated_math_only strictly for isolated synthetic math."
            )
        if timestamps is None or eligibility_mask is None or discontinuity_mask is None:
            raise EligibilityViolationError(
                "strict_eligibility=True requires explicit UTC timestamps, eligibility_mask, "
                "and discontinuity_mask (or call generate_labels_from_bundle)."
            )
        return self._generate_labels_impl(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            volatilities=volatilities,
            timestamps=timestamps,
            eligibility_mask=eligibility_mask,
            discontinuity_mask=discontinuity_mask,
            max_gap_seconds=max_gap_seconds,
            provenance=provenance,
            require_provenance=require_provenance,
            spreads=spreads,
        )

    def _generate_labels_impl(
        self,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        volatilities: Optional[Sequence[float]] = None,
        timestamps: Optional[Sequence[Any]] = None,
        eligibility_mask: Optional[Sequence[bool]] = None,
        discontinuity_mask: Optional[Sequence[bool]] = None,
        max_gap_seconds: Optional[int] = None,
        provenance: Optional[SourceProvenance] = None,
        require_provenance: bool = False,
        spreads: Optional[Sequence[float]] = None,
    ) -> List[TradeOutcome]:
        """
        Internal barrier-labeling implementation shared by strict research callers and the
        explicitly separated math-only synthetic test utility.
        """
        if provenance is not None or require_provenance:
            EligibilityEnforcer.validate_provenance(provenance, strict_pip_size=self.config.pip_size)

        n = len(closes)
        cfg = self.config
        pip = cfg.pip_size

        ts_epochs: Optional[List[int]] = None
        if timestamps is not None:
            if len(timestamps) != n:
                raise EligibilityViolationError(f"timestamps length ({len(timestamps)}) != closes ({n})")
            ts_epochs = self._normalize_timestamps(timestamps)

        if eligibility_mask is not None and len(eligibility_mask) != n:
            raise EligibilityViolationError(f"eligibility_mask length ({len(eligibility_mask)}) != closes ({n})")
        if discontinuity_mask is not None and len(discontinuity_mask) != n:
            raise EligibilityViolationError(f"discontinuity_mask length ({len(discontinuity_mask)}) != closes ({n})")

        elig = [bool(eligibility_mask[i]) for i in range(n)] if eligibility_mask is not None else [True] * n
        disc = [bool(discontinuity_mask[i]) for i in range(n)] if discontinuity_mask is not None else [False] * n
        if ts_epochs is not None:
            is_daily = provenance is not None and provenance.timeframe.upper() == "D1"
            gap_lim = int((4.5 if is_daily else 3.5) * 86400) if max_gap_seconds is None else max_gap_seconds
            for i in range(1, n):
                if (ts_epochs[i] - ts_epochs[i - 1]) > gap_lim:
                    disc[i] = True
            excl_run = 0
            for i in range(n):
                if not elig[i]:
                    excl_run += 1
                else:
                    if excl_run > 2:
                        disc[i] = True
                    excl_run = 0

        if volatilities is None:
            volatilities = self.calculate_atr(
                highs, lows, closes, period=14,
                eligibility_mask=elig,
                discontinuity_mask=disc,
            )

        if spreads is not None and len(spreads) != n:
            raise EligibilityViolationError(f"spreads length ({len(spreads)}) != closes ({n})")

        outcomes: List[TradeOutcome] = []

        half_comm_pips = 0.5 * cfg.commission_per_trade_pips
        fallback_sp_pips = (
            float(cfg.fallback_spread_pips)
            if cfg.fallback_spread_pips is not None
            else max(cfg.spread_pips * 1.4, cfg.spread_pips + 10.0)
        )
        exit_friction = (cfg.slippage_pips + half_comm_pips) * pip

        for i in range(n):
            if (n - 1) - i < cfg.hold_bars:
                break

            if not elig[i]:
                continue

            # Invalidate if entry or any forward holding bar crosses a discontinuity or ineligible bar
            horizon_end = i + cfg.hold_bars
            horizon_valid = True
            for k in range(i + 1, horizon_end + 1):
                if (not elig[k]) or disc[k]:
                    horizon_valid = False
                    break
            if not horizon_valid:
                continue

            vol = volatilities[i]
            if math.isnan(vol) or vol < (cfg.min_volatility_pips * pip):
                continue

            used_fallback = False
            if cfg.use_native_spreads:
                raw_sp = spreads[i + 1] if spreads is not None else None
                if raw_sp is None or math.isnan(float(raw_sp)) or math.isinf(float(raw_sp)) or float(raw_sp) <= 0.0:
                    spread_pips_bar = fallback_sp_pips
                    used_fallback = True
                else:
                    spread_pips_bar = float(raw_sp) / pip
            else:
                spread_pips_bar = cfg.spread_pips

            entry_friction = (spread_pips_bar + cfg.slippage_pips + half_comm_pips) * pip

            # Trade entry occurs at Open of bar i + 1
            raw_entry = float(opens[i + 1])

            if cfg.direction == TradeDirection.LONG:
                executable_entry = raw_entry + entry_friction
                tp_price = executable_entry + (vol * cfg.tp_mult)
                sl_price = executable_entry - (vol * cfg.sl_mult)
            else:  # SHORT
                executable_entry = raw_entry - entry_friction
                tp_price = executable_entry - (vol * cfg.tp_mult)
                sl_price = executable_entry + (vol * cfg.sl_mult)

            trade_finished = False
            hit_outcome = BarrierOutcome.TIME_STOP
            exit_price = float(closes[horizon_end])
            exit_bar = horizon_end
            hold_duration = horizon_end - i

            for j in range(i + 1, horizon_end + 1):
                h_j = highs[j]
                l_j = lows[j]

                tp_hit = False
                sl_hit = False

                if cfg.direction == TradeDirection.LONG:
                    if h_j >= tp_price:
                        tp_hit = True
                    if l_j <= sl_price:
                        sl_hit = True
                else:  # SHORT
                    if l_j <= tp_price:
                        tp_hit = True
                    if h_j >= sl_price:
                        sl_hit = True

                # Intrabar ambiguity check
                if tp_hit and sl_hit:
                    if cfg.conservative_tie_breaker:
                        # Pessimistic broker assumption: assume stop loss hit first
                        hit_outcome = BarrierOutcome.STOP_LOSS
                        exit_price = sl_price - (exit_friction if cfg.direction == TradeDirection.LONG else -exit_friction)
                        exit_bar = j
                        hold_duration = j - i
                        trade_finished = True
                        break
                    else:
                        hit_outcome = BarrierOutcome.AMBIGUOUS
                        exit_price = sl_price
                        exit_bar = j
                        hold_duration = j - i
                        trade_finished = True
                        break

                elif sl_hit:
                    hit_outcome = BarrierOutcome.STOP_LOSS
                    exit_price = sl_price - (exit_friction if cfg.direction == TradeDirection.LONG else -exit_friction)
                    exit_bar = j
                    hold_duration = j - i
                    trade_finished = True
                    break

                elif tp_hit:
                    hit_outcome = BarrierOutcome.TAKE_PROFIT
                    exit_price = tp_price - (exit_friction if cfg.direction == TradeDirection.LONG else -exit_friction)
                    exit_bar = j
                    hold_duration = j - i
                    trade_finished = True
                    break

            if not trade_finished:
                # Time-based exit at Close of the horizon_end candle
                hit_outcome = BarrierOutcome.TIME_STOP
                raw_exit = closes[horizon_end]
                exit_price = raw_exit - (exit_friction if cfg.direction == TradeDirection.LONG else -exit_friction)
                exit_bar = horizon_end
                hold_duration = horizon_end - i

            # Calculate gross and net PnL
            swap_cost_total = (hold_duration * cfg.swap_per_bar_pips) * pip
            total_frictional_costs = entry_friction + exit_friction + swap_cost_total

            if cfg.direction == TradeDirection.LONG:
                gross_pnl_price = exit_price - raw_entry
                net_pnl_price = exit_price - executable_entry - swap_cost_total
            else:
                gross_pnl_price = raw_entry - exit_price
                net_pnl_price = executable_entry - exit_price - swap_cost_total

            gross_pnl_pips = gross_pnl_price / pip
            net_pnl_pips = net_pnl_price / pip
            total_costs_pips = total_frictional_costs / pip
            spread_cost_pips = spread_pips_bar
            slippage_cost_pips = 2.0 * cfg.slippage_pips
            commission_cost_pips = cfg.commission_per_trade_pips
            financing_cost_pips = hold_duration * cfg.swap_per_bar_pips

            # Pure unmasked market direction independent of transaction costs or ATR hurdle
            if hit_outcome == BarrierOutcome.TAKE_PROFIT:
                raw_dir = int(cfg.direction.value)
                raw_dir_target = 1
            elif hit_outcome in (BarrierOutcome.STOP_LOSS, BarrierOutcome.AMBIGUOUS):
                raw_dir = -int(cfg.direction.value)
                raw_dir_target = 0
            else:
                time_delta = float(closes[horizon_end]) - raw_entry
                raw_dir = 1 if time_delta > 0 else (-1 if time_delta < 0 else 0)
                favorable_delta = time_delta if cfg.direction == TradeDirection.LONG else -time_delta
                raw_dir_target = 1 if favorable_delta > 0 else 0

            # Cost-aware barrier outcome label:
            # 1 only if hit TP or if time exit yielded positive net PnL after all costs
            if hit_outcome == BarrierOutcome.TAKE_PROFIT:
                target = 1
            elif hit_outcome == BarrierOutcome.STOP_LOSS:
                target = 0
            elif hit_outcome == BarrierOutcome.AMBIGUOUS:
                target = 0 if cfg.mark_ambiguous_as_loss else 0
            else:  # TIME_STOP
                target = 1 if net_pnl_pips > 0 else 0

            outcomes.append(TradeOutcome(
                signal_bar=i,
                entry_bar=i + 1,
                exit_bar=exit_bar,
                direction=cfg.direction,
                entry_price=executable_entry,
                exit_price=exit_price,
                tp_price=tp_price,
                sl_price=sl_price,
                outcome=hit_outcome,
                target=target,
                hold_duration=hold_duration,
                gross_pnl_pips=gross_pnl_pips,
                net_pnl_pips=net_pnl_pips,
                total_costs_pips=total_costs_pips,
                spread_cost_pips=spread_cost_pips,
                slippage_cost_pips=slippage_cost_pips,
                commission_cost_pips=commission_cost_pips,
                financing_cost_pips=financing_cost_pips,
                used_fallback_spread=used_fallback,
                raw_direction=raw_dir,
                raw_direction_target=raw_dir_target,
            ))

        return outcomes

    def generate_labels_from_bundle(
        self,
        bundle: EligibilityBundle,
        strict_pip_size: bool = True,
    ) -> List[TradeOutcome]:
        """Generates labels directly from an EligibilityBundle with provenance and pip-size verification."""
        if bundle is None or not isinstance(bundle, EligibilityBundle):
            raise EligibilityViolationError("generate_labels_from_bundle requires a valid EligibilityBundle.")
        EligibilityEnforcer.validate_provenance(
            bundle.provenance,
            strict_pip_size=self.config.pip_size if strict_pip_size else None,
        )
        return self.generate_labels(
            opens=bundle.opens,
            highs=bundle.highs,
            lows=bundle.lows,
            closes=bundle.closes,
            timestamps=bundle.timestamps_utc,
            eligibility_mask=bundle.is_eligible,
            discontinuity_mask=bundle.is_discontinuity,
            strict_eligibility=True,
            provenance=bundle.provenance,
            require_provenance=True,
            spreads=bundle.spreads,
        )

    def generate_labels_unvalidated_math_only(
        self,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        volatilities: Optional[Sequence[float]] = None,
    ) -> List[TradeOutcome]:
        """
        Explicitly separated low-level barrier math kernel for isolated synthetic arithmetic ONLY.
        Not an authorized research path and must never be fed historical market series or training runs.
        """
        n = len(closes)
        return self._generate_labels_impl(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            volatilities=volatilities,
            timestamps=None,
            eligibility_mask=[True] * n,
            discontinuity_mask=[False] * n,
            provenance=None,
            require_provenance=False,
        )

    def to_dataframe(self, outcomes: List[TradeOutcome]):
        """Converts outcomes to a pandas DataFrame if pandas is installed."""
        try:
            import pandas as pd
            records = [
                {
                    "signal_bar": o.signal_bar,
                    "entry_bar": o.entry_bar,
                    "exit_bar": o.exit_bar,
                    "direction": o.direction.name,
                    "entry_price": o.entry_price,
                    "exit_price": o.exit_price,
                    "tp_price": o.tp_price,
                    "sl_price": o.sl_price,
                    "outcome": o.outcome.value,
                    "target": o.target,
                    "hold_duration": o.hold_duration,
                    "gross_pnl_pips": o.gross_pnl_pips,
                    "net_pnl_pips": o.net_pnl_pips,
                    "total_costs_pips": o.total_costs_pips,
                }
                for o in outcomes
            ]
            return pd.DataFrame.from_records(records)
        except ImportError:
            return outcomes


def purged_walk_forward_splits(
    signal_timestamps_utc: Sequence[int],
    exit_timestamps_utc: Sequence[int],
    n_splits: int = 5,
    embargo_seconds: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Produces expanding chronological walk-forward folds with UTC purging and embargo.
    Guarantees:
    - All timestamps are strictly non-decreasing.
    - No training sample whose exit_timestamps_utc[k] >= test_start_ts - embargo_seconds
      remains in the training fold (prevents forward-barrier leakage across split boundaries).
    """
    sig_ts = np.asarray(signal_timestamps_utc, dtype=np.int64)
    ext_ts = np.asarray(exit_timestamps_utc, dtype=np.int64)
    if len(sig_ts) != len(ext_ts):
        raise EligibilityViolationError("signal_timestamps_utc and exit_timestamps_utc length mismatch.")
    n = len(sig_ts)
    if n < (n_splits + 1):
        raise EligibilityViolationError(f"Insufficient samples ({n}) for {n_splits} walk-forward splits.")
    if n > 1 and np.any(sig_ts[1:] < sig_ts[:-1]):
        raise EligibilityViolationError("signal_timestamps_utc must be chronologically sorted.")
    if np.any(ext_ts < sig_ts):
        raise EligibilityViolationError("exit_timestamps_utc cannot precede signal_timestamps_utc.")

    split_size = n // (n_splits + 1)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        raw_train_end = (k + 1) * split_size
        test_start_idx = raw_train_end
        test_end_idx = min(test_start_idx + split_size, n)
        if test_start_idx >= n:
            break

        test_start_ts = int(sig_ts[test_start_idx])
        purge_cutoff = test_start_ts - embargo_seconds
        train_idx = np.where((np.arange(n) < raw_train_end) & (ext_ts < purge_cutoff))[0]
        test_idx = np.arange(test_start_idx, test_end_idx, dtype=np.int64)
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        folds.append((train_idx, test_idx))
    return folds
