"""
FLUX V2 — Multi-Timeframe Architecture & Intelligence Engine
============================================================
Provides synchronized, strictly causal multi-timeframe data aggregation and intelligence
across seven mandatory timeframes:
    M1, M5, M15, M30, H1, H4, D1

Core Guarantees:
1. Strict Temporal Integrity & Lookahead Prevention:
   - Explicit UTC timestamps on every bar.
   - Only COMPLETED candles may provide completed-candle features.
   - In-progress / forming candles are tracked strictly up to evaluation timestamp `t`.
   - Every feature has a documented `available_at` timestamp.
2. Independent Multi-Timeframe Signals & Conflict Visibility:
   - M1 / M5: Immediate price action, velocity, spread dynamics, microstructure.
   - M15 / M30: Intraday trend direction, momentum persistence, intraday swings.
   - H1: Session bias, intraday volatility regime, key intraday zones.
   - H4 / D1: Structural trend hierarchy, major support/resistance, macro regime.
   - Explicit Conflict Matrix: Retains disagreements, pullbacks, and transitions without forcing consensus.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import math


class Timeframe(Enum):
    M1 = "M1"
    M5 = "M5"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"


TIMEFRAME_MINUTES: Dict[Timeframe, int] = {
    Timeframe.M1: 1,
    Timeframe.M5: 5,
    Timeframe.M15: 15,
    Timeframe.M30: 30,
    Timeframe.H1: 60,
    Timeframe.H4: 240,
    Timeframe.D1: 1440,
}


@dataclass
class Candle:
    """Represents a discrete candle with strict temporal bounds."""
    timeframe: Timeframe
    start_dt: datetime       # UTC candle start (inclusive)
    end_dt: datetime         # UTC candle scheduled end (exclusive, start_dt + duration)
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    spread: float = 0.0
    is_completed: bool = False
    available_at: Optional[datetime] = None  # Exact timestamp when this candle became fully known

    def validate_geometry(self) -> bool:
        if self.high < max(self.open, self.close):
            return False
        if self.low > min(self.open, self.close):
            return False
        if self.high < self.low:
            return False
        return True


@dataclass
class FormingCandleSnapshot:
    """
    Point-in-time observation of an in-progress candle up to evaluation timestamp `t`.
    Does NOT leak future extrema or final bar close.
    """
    timeframe: Timeframe
    start_dt: datetime
    eval_dt: datetime        # Exactly `t`
    current_open: float
    current_high: float      # Highest price seen from start_dt to eval_dt
    current_low: float       # Lowest price seen from start_dt to eval_dt
    latest_price: float      # Price at eval_dt
    elapsed_minutes: float
    completion_fraction: float


@dataclass
class TimeframeState:
    """State of an individual timeframe at evaluation timestamp `t`."""
    timeframe: Timeframe
    last_completed_candle: Optional[Candle]
    forming_candle: Optional[FormingCandleSnapshot]
    trend_bias: int            # +1 (Bullish), -1 (Bearish), 0 (Neutral/Range)
    momentum_score: float      # Normalized momentum [-1.0, 1.0]
    volatility_ratio: float    # Recent ATR / Baseline ATR
    nearest_resistance: float
    nearest_support: float


@dataclass
class MultiTimeframeIntelligenceSnapshot:
    """
    Comprehensive multi-timeframe market intelligence at evaluation timestamp `t`.
    Preserves timeframe alignment and explicit conflicts.
    """
    eval_dt: datetime
    states: Dict[Timeframe, TimeframeState]
    
    # Conflict & Regime Analytics
    alignment_score: float     # Average directional bias across all 7 timeframes [-1.0 to +1.0]
    is_aligned: bool           # True if M15, H1, H4, D1 agree
    has_conflict: bool         # True if lower timeframe opposes higher timeframe (e.g. M5 bear in H4 bull)
    conflict_type: str         # "NONE", "COUNTER_TREND_PULLBACK", "HIGHER_TF_DIVERGENCE", "CONSOLIDATION"
    dominant_regime: str       # "TRENDING_EXPANSION", "RANGE_COMPRESSION", "TRANSITIONAL_REVERSAL"
    active_timeframes: List[str]


class MultiTimeframeEngine:
    """
    Synchronizes M1 raw observations into higher timeframes (M5 to D1),
    enforces strict completion rules, and derives causal multi-timeframe intelligence.
    """

    def __init__(self, pip_size: float = 0.01):  # Default 0.01 for Gold (XAUUSD)
        self.pip_size = pip_size
        self.last_aggregation_decisions: List[Dict[str, Any]] = []

    @staticmethod
    def get_candle_bounds(dt: datetime, tf: Timeframe) -> Tuple[datetime, datetime]:
        """
        Calculates UTC start and end bounds for a timeframe enclosing timestamp `dt`.
        Guarantees deterministic, calendar-aligned boundaries.
        """
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)

        duration = TIMEFRAME_MINUTES[tf]

        if tf in (Timeframe.M1, Timeframe.M5, Timeframe.M15, Timeframe.M30):
            minute_bucket = (dt.minute // duration) * duration
            start_dt = dt.replace(minute=minute_bucket, second=0, microsecond=0)
            end_dt = start_dt + timedelta(minutes=duration)
        elif tf == Timeframe.H1:
            start_dt = dt.replace(minute=0, second=0, microsecond=0)
            end_dt = start_dt + timedelta(hours=1)
        elif tf == Timeframe.H4:
            hour_bucket = (dt.hour // 4) * 4
            start_dt = dt.replace(hour=hour_bucket, minute=0, second=0, microsecond=0)
            end_dt = start_dt + timedelta(hours=4)
        elif tf == Timeframe.D1:
            start_dt = dt.replace(hour=0, minute=0, second=0, microsecond=0)
            end_dt = start_dt + timedelta(days=1)
        else:
            raise ValueError(f"Unsupported timeframe: {tf}")

        return start_dt, end_dt

    @staticmethod
    def _is_holiday_early_close_day(bucket_date, symbol: Optional[str] = None) -> bool:
        """
        Determines whether `bucket_date` (UTC date) has a scheduled holiday early market close
        (Christmas/New Year eve, Good Friday eve, or XAUUSD US Federal holidays).
        """
        from scripts.v2.eligibility_enforcer import (
            _easter_sunday,
            _observed_fixed,
            _us_metals_holidays,
        )

        nxt = bucket_date + timedelta(days=1)
        years = {bucket_date.year, nxt.year, bucket_date.year + 1}
        major_eves = set()
        good_fridays = set()
        for y in years:
            major_eves |= _observed_fixed(datetime(y, 1, 1, tzinfo=timezone.utc).date())
            major_eves |= _observed_fixed(datetime(y, 12, 25, tzinfo=timezone.utc).date())
            good_fridays.add(_easter_sunday(y) - timedelta(days=2))
        if nxt in major_eves or nxt in good_fridays:
            return True
        if symbol and symbol.upper() == "XAUUSD":
            return bucket_date in _us_metals_holidays(bucket_date.year)
        return False

    def _evaluate_bucket_completion(
        self,
        bucket_start: datetime,
        bucket_end: datetime,
        target_tf: Timeframe,
        bars_sorted: List[Candle],
        required_m1_count: int,
        has_internal_interruption: bool,
        eval_dt: Optional[datetime],
        latest_m1_end_dt: datetime,
        closed_set: set,
        source_provenance_complete: bool,
        symbol: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        Evaluates whether an aggregated timeframe bucket is complete without fabricating minutes.
        Returns `(is_completed, reason)`.
        Never treats `eval_dt >= bucket_end` alone as proof that a truncated daily snapshot completed.
        """
        last_m1_end = bars_sorted[-1].end_dt
        m1_count = len(bars_sorted)

        if eval_dt is not None and eval_dt < bucket_end:
            return False, "REJECTED_IN_PROGRESS_BEFORE_BUCKET_END"
        if has_internal_interruption:
            return False, "REJECTED_INTERNAL_INTERRUPTION"
        if m1_count >= required_m1_count:
            return True, "ACCEPTED_FULL_BAR_QUOTA"

        if bucket_start in closed_set:
            return True, "ACCEPTED_EXPLICIT_CLOSED_SESSION"
        if source_provenance_complete:
            return True, "ACCEPTED_PROVENANCE_COMPLETE"

        session_closed_by_stream = latest_m1_end_dt > bucket_end
        eval_after_end = eval_dt is not None and eval_dt >= bucket_end

        if target_tf == Timeframe.D1:
            if not (session_closed_by_stream or eval_after_end):
                return False, "REJECTED_UNCLOSED_TRAILING_DAILY_BUCKET"

            b_date = bucket_start.date()
            is_hol_eve = self._is_holiday_early_close_day(b_date, symbol=symbol)
            if is_hol_eve:
                close_threshold = bucket_start + timedelta(hours=16)
            elif b_date.weekday() == 4:
                close_threshold = bucket_start + timedelta(hours=20)
            else:
                # Normal Mon-Thu OTC FX / Spot Gold daily session closes into rollover >=21:00Z
                close_threshold = bucket_start + timedelta(hours=21)

            if last_m1_end < close_threshold:
                return (
                    False,
                    f"REJECTED_TRUNCATED_DAILY_SNAPSHOT(last_m1_end={last_m1_end.isoformat()}<"
                    f"{close_threshold.isoformat()})",
                )

            if session_closed_by_stream:
                return True, (
                    "ACCEPTED_SHORTENED_EARLY_CLOSE_STREAM"
                    if is_hol_eve
                    else "ACCEPTED_SESSION_CLOSE_STREAM_CONTINUED"
                )
            return True, (
                "ACCEPTED_SHORTENED_HOLIDAY_CLOSE"
                if is_hol_eve
                else "ACCEPTED_UNDER_QUOTA_FULL_SESSION_CLOSE"
            )

        # Under-quota intraday buckets (M5..H4)
        if session_closed_by_stream:
            return True, "ACCEPTED_INTRADAY_STREAM_CONTINUED"
        if eval_after_end:
            tol_min = min(15, max(1, TIMEFRAME_MINUTES[target_tf] // 2))
            if last_m1_end >= (bucket_end - timedelta(minutes=tol_min)):
                return True, "ACCEPTED_INTRADAY_NEAR_BUCKET_END"
            return (
                False,
                f"REJECTED_TRUNCATED_INTRADAY_SNAPSHOT(last_m1_end={last_m1_end.isoformat()})",
            )
        return False, "REJECTED_UNCLOSED_TRAILING_INTRADAY_BUCKET"

    def aggregate_m1_to_timeframe(
        self,
        m1_candles: List[Candle],
        target_tf: Timeframe,
        eval_dt: Optional[datetime] = None,
        completed_only: bool = True,
        max_internal_gap_minutes: Optional[int] = None,
        closed_sessions: Optional[List[datetime]] = None,
        source_provenance_complete: bool = False,
        symbol: Optional[str] = None,
        decision_log: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Candle]:
        """
        Aggregates a sequence of completed M1 candles into target timeframe candles.
        By default (`completed_only=True`), incomplete/unclosed, truncated right-edge snapshots,
        and internally interrupted buckets are strictly excluded without fabricating missing minutes.
        Under-quota sessions (e.g., EURUSD 1999-01-04 734 M1 bars or holiday-shortened sessions)
        are accepted only when session closure and end-of-session reachability are established.
        Records acceptance/rejection reasons per bucket in `self.last_aggregation_decisions`.
        """
        if eval_dt is not None and (eval_dt.tzinfo is None or eval_dt.utcoffset() != timedelta(0)):
            if eval_dt.tzinfo is None:
                eval_dt = eval_dt.replace(tzinfo=timezone.utc)
            else:
                eval_dt = eval_dt.astimezone(timezone.utc)

        decisions: List[Dict[str, Any]] = []
        self.last_aggregation_decisions = decisions

        if target_tf == Timeframe.M1:
            if eval_dt is None:
                out_m1 = [c for c in m1_candles if (not completed_only or c.is_completed)]
            else:
                out_m1 = [c for c in m1_candles if c.is_completed and c.available_at is not None and c.available_at <= eval_dt]
            for c in m1_candles:
                acc = c in out_m1
                rec = {
                    "timeframe": "M1",
                    "bucket_start_utc": c.start_dt.isoformat(),
                    "bucket_end_utc": c.end_dt.isoformat(),
                    "m1_count": 1,
                    "required_m1_count": 1,
                    "first_m1_start_utc": c.start_dt.isoformat(),
                    "last_m1_end_utc": c.end_dt.isoformat(),
                    "has_internal_interruption": False,
                    "accepted": acc,
                    "reason": "ACCEPTED_M1_COMPLETED" if acc else "REJECTED_M1_UNCLOSED_OR_AFTER_EVAL",
                }
                decisions.append(rec)
            if decision_log is not None:
                decision_log.extend(decisions)
            return out_m1

        valid_m1 = [c for c in m1_candles if c.is_completed]
        if not valid_m1:
            return []

        latest_m1_end_dt = max(c.end_dt for c in valid_m1)
        closed_set = set()
        if closed_sessions:
            for cs in closed_sessions:
                cs_u = cs.replace(tzinfo=timezone.utc) if cs.tzinfo is None else cs.astimezone(timezone.utc)
                closed_set.add(self.get_candle_bounds(cs_u, target_tf)[0])

        # Group M1 candles by target timeframe bucket
        buckets: Dict[datetime, List[Candle]] = {}
        for c in valid_m1:
            start_dt, _ = self.get_candle_bounds(c.start_dt, target_tf)
            if start_dt not in buckets:
                buckets[start_dt] = []
            buckets[start_dt].append(c)

        target_candles: List[Candle] = []
        required_m1_count = TIMEFRAME_MINUTES[target_tf]
        if max_internal_gap_minutes is not None:
            gap_limit_min = max_internal_gap_minutes
        else:
            default_gap_limits = {
                Timeframe.M5: 5,
                Timeframe.M15: 15,
                Timeframe.M30: 20,
                Timeframe.H1: 30,
                Timeframe.H4: 60,
                Timeframe.D1: 120,
            }
            gap_limit_min = default_gap_limits.get(target_tf, 30)

        for bucket_start, bars in sorted(buckets.items()):
            bars_sorted = sorted(bars, key=lambda b: b.start_dt)
            _, bucket_end = self.get_candle_bounds(bucket_start, target_tf)

            has_internal_interruption = False
            for k in range(1, len(bars_sorted)):
                gap_min = (bars_sorted[k].start_dt - bars_sorted[k - 1].end_dt).total_seconds() / 60.0
                if gap_min > gap_limit_min:
                    has_internal_interruption = True
                    break

            is_completed, decision_reason = self._evaluate_bucket_completion(
                bucket_start=bucket_start,
                bucket_end=bucket_end,
                target_tf=target_tf,
                bars_sorted=bars_sorted,
                required_m1_count=required_m1_count,
                has_internal_interruption=has_internal_interruption,
                eval_dt=eval_dt,
                latest_m1_end_dt=latest_m1_end_dt,
                closed_set=closed_set,
                source_provenance_complete=source_provenance_complete,
                symbol=symbol,
            )

            decisions.append({
                "timeframe": target_tf.value,
                "bucket_start_utc": bucket_start.isoformat(),
                "bucket_end_utc": bucket_end.isoformat(),
                "m1_count": len(bars_sorted),
                "required_m1_count": required_m1_count,
                "first_m1_start_utc": bars_sorted[0].start_dt.isoformat(),
                "last_m1_end_utc": bars_sorted[-1].end_dt.isoformat(),
                "has_internal_interruption": has_internal_interruption,
                "accepted": bool(is_completed),
                "reason": decision_reason,
            })

            available_at = bucket_end if is_completed else None

            agg_candle = Candle(
                timeframe=target_tf,
                start_dt=bucket_start,
                end_dt=bucket_end,
                open=bars_sorted[0].open,
                high=max(b.high for b in bars_sorted),
                low=min(b.low for b in bars_sorted),
                close=bars_sorted[-1].close,
                volume=sum(b.volume for b in bars_sorted),
                spread=sum(b.spread for b in bars_sorted) / len(bars_sorted),
                is_completed=is_completed,
                available_at=available_at
            )

            if eval_dt is not None or completed_only:
                if is_completed:
                    target_candles.append(agg_candle)
            else:
                target_candles.append(agg_candle)

        if decision_log is not None:
            decision_log.extend(decisions)
        return target_candles

    def extract_from_aligned_bundles(
        self,
        bundles: Dict[str, Any],
        eval_dt: datetime,
    ) -> MultiTimeframeIntelligenceSnapshot:
        """
        Point-in-time multi-timeframe intelligence using pre-validated EligibilityBundle tracks
        (native or derived) without re-aggregating higher TFs from M1 when higher-TF tracks exist.
        Strictly restricts every TF to completed candles with end_dt <= eval_dt and builds
        forming snapshots strictly from M1 bars up to eval_dt.
        """
        if eval_dt.tzinfo is None:
            eval_dt = eval_dt.replace(tzinfo=timezone.utc)
        else:
            eval_dt = eval_dt.astimezone(timezone.utc)

        all_tfs = [
            Timeframe.M1, Timeframe.M5, Timeframe.M15,
            Timeframe.M30, Timeframe.H1, Timeframe.H4, Timeframe.D1
        ]
        m1_candles: List[Candle] = bundles["M1"].to_candles(completed_only=True) if "M1" in bundles else []
        states: Dict[Timeframe, TimeframeState] = {}

        for tf in all_tfs:
            if tf.value in bundles:
                candles_tf = bundles[tf.value].to_candles(completed_only=True)
                completed = [
                    c for c in candles_tf
                    if c.is_completed and c.available_at is not None and c.available_at <= eval_dt
                ]
            else:
                completed = self.aggregate_m1_to_timeframe(m1_candles, tf, eval_dt=eval_dt)
            forming = self.get_forming_candle_snapshot(m1_candles, tf, eval_dt=eval_dt) if m1_candles else None
            states[tf] = self.evaluate_timeframe_state(tf, completed, forming)

        biases = [states[tf].trend_bias for tf in all_tfs]
        alignment_score = sum(biases) / float(len(biases))
        core_htf = [Timeframe.M15, Timeframe.H1, Timeframe.H4, Timeframe.D1]
        active_htf_biases = [
            states[tf].trend_bias for tf in core_htf
            if states[tf].last_completed_candle is not None
        ]
        is_aligned = (len(active_htf_biases) > 0 and len(set(active_htf_biases)) == 1)

        ltf_bias = states[Timeframe.M5].trend_bias
        macro_bias = states[Timeframe.H4].trend_bias
        if ltf_bias != 0 and macro_bias != 0 and ltf_bias != macro_bias:
            has_conflict = True
            conflict_type = "COUNTER_TREND_PULLBACK"
        elif states[Timeframe.H1].trend_bias != states[Timeframe.H4].trend_bias:
            has_conflict = True
            conflict_type = "HIGHER_TF_DIVERGENCE"
        elif abs(alignment_score) < 0.25:
            has_conflict = True
            conflict_type = "CONSOLIDATION"
        else:
            has_conflict = False
            conflict_type = "NONE"

        avg_vol_ratio = sum(s.volatility_ratio for s in states.values()) / 7.0
        if is_aligned and avg_vol_ratio >= 1.1:
            dominant_regime = "TRENDING_EXPANSION"
        elif avg_vol_ratio < 0.85:
            dominant_regime = "RANGE_COMPRESSION"
        elif has_conflict:
            dominant_regime = "TRANSITIONAL_REVERSAL"
        else:
            dominant_regime = "BALANCED"

        return MultiTimeframeIntelligenceSnapshot(
            eval_dt=eval_dt,
            states=states,
            alignment_score=alignment_score,
            is_aligned=is_aligned,
            has_conflict=has_conflict,
            conflict_type=conflict_type,
            dominant_regime=dominant_regime,
            active_timeframes=[tf.value for tf in all_tfs],
        )

    def get_forming_candle_snapshot(
        self,
        m1_candles: List[Candle],
        target_tf: Timeframe,
        eval_dt: datetime
    ) -> Optional[FormingCandleSnapshot]:
        """
        Extracts current partial/developing candle at `eval_dt` without lookahead.
        Only considers M1 bars whose end_dt <= eval_dt.
        """
        if eval_dt.tzinfo is None:
            eval_dt = eval_dt.replace(tzinfo=timezone.utc)

        bucket_start, bucket_end = self.get_candle_bounds(eval_dt, target_tf)
        
        # Collect M1 bars strictly belonging to current forming candle up to eval_dt
        current_m1_bars = [
            b for b in m1_candles
            if b.start_dt >= bucket_start and b.end_dt <= eval_dt
        ]

        if not current_m1_bars:
            return None

        total_duration = TIMEFRAME_MINUTES[target_tf]
        elapsed = (eval_dt - bucket_start).total_seconds() / 60.0
        fraction = min(1.0, max(0.0, elapsed / total_duration))

        return FormingCandleSnapshot(
            timeframe=target_tf,
            start_dt=bucket_start,
            eval_dt=eval_dt,
            current_open=current_m1_bars[0].open,
            current_high=max(b.high for b in current_m1_bars),
            current_low=min(b.low for b in current_m1_bars),
            latest_price=current_m1_bars[-1].close,
            elapsed_minutes=elapsed,
            completion_fraction=fraction
        )

    def evaluate_timeframe_state(
        self,
        tf: Timeframe,
        completed_candles: List[Candle],
        forming_candle: Optional[FormingCandleSnapshot]
    ) -> TimeframeState:
        """Derives trend, momentum, volatility, and key levels for a specific timeframe."""
        if not completed_candles:
            return TimeframeState(
                timeframe=tf,
                last_completed_candle=None,
                forming_candle=forming_candle,
                trend_bias=0,
                momentum_score=0.0,
                volatility_ratio=1.0,
                nearest_resistance=0.0,
                nearest_support=0.0
            )

        last_c = completed_candles[-1]
        closes = [c.close for c in completed_candles]
        highs = [c.high for c in completed_candles]
        lows = [c.low for c in completed_candles]

        # 1. Trend Direction (SMA comparison if enough bars, else recent slope)
        if len(closes) >= 20:
            sma20 = sum(closes[-20:]) / 20.0
            trend_bias = 1 if last_c.close > sma20 else -1
        elif len(closes) >= 5:
            sma5 = sum(closes[-5:]) / 5.0
            trend_bias = 1 if last_c.close > sma5 else -1
        else:
            trend_bias = 1 if last_c.close >= last_c.open else -1

        # 2. Momentum Score [-1.0, +1.0]
        if len(closes) >= 5:
            ret5 = (closes[-1] - closes[-5]) / (closes[-5] + 1e-9)
            momentum_score = math.tanh(ret5 * 200.0)  # Bound to [-1, 1]
        else:
            ret1 = (last_c.close - last_c.open) / (last_c.open + 1e-9)
            momentum_score = math.tanh(ret1 * 200.0)

        # 3. Volatility Ratio
        ranges = [h - l for h, l in zip(highs[-10:], lows[-10:])]
        recent_range = ranges[-1] if ranges else 1.0
        avg_range = sum(ranges) / len(ranges) if ranges else 1.0
        vol_ratio = recent_range / (avg_range + 1e-9)

        # 4. Support and Resistance (Recent 10-bar swing high/low)
        window = min(len(highs), 10)
        res_level = max(highs[-window:])
        sup_level = min(lows[-window:])

        return TimeframeState(
            timeframe=tf,
            last_completed_candle=last_c,
            forming_candle=forming_candle,
            trend_bias=trend_bias,
            momentum_score=momentum_score,
            volatility_ratio=vol_ratio,
            nearest_resistance=res_level,
            nearest_support=sup_level
        )

    def extract_multi_timeframe_intelligence(
        self,
        m1_candles: List[Candle],
        eval_dt: datetime
    ) -> MultiTimeframeIntelligenceSnapshot:
        """
        Coordinates full multi-timeframe analysis across all 7 timeframes at `eval_dt`.
        Guarantees strict point-in-time causality.
        """
        all_tfs = [
            Timeframe.M1, Timeframe.M5, Timeframe.M15,
            Timeframe.M30, Timeframe.H1, Timeframe.H4, Timeframe.D1
        ]
        states: Dict[Timeframe, TimeframeState] = {}

        for tf in all_tfs:
            completed = self.aggregate_m1_to_timeframe(m1_candles, tf, eval_dt=eval_dt)
            forming = self.get_forming_candle_snapshot(m1_candles, tf, eval_dt=eval_dt)
            states[tf] = self.evaluate_timeframe_state(tf, completed, forming)

        # Cross-Timeframe Analysis
        biases = [states[tf].trend_bias for tf in all_tfs]
        alignment_score = sum(biases) / float(len(biases))

        # Check alignment across intraday and higher timeframes (M15, H1, H4, D1)
        core_htf = [Timeframe.M15, Timeframe.H1, Timeframe.H4, Timeframe.D1]
        active_htf_biases = [
            states[tf].trend_bias for tf in core_htf
            if states[tf].last_completed_candle is not None
        ]
        is_aligned = (len(active_htf_biases) > 0 and len(set(active_htf_biases)) == 1)

        # Conflict Detection:
        # Lower timeframes (M1/M5) vs Higher timeframes (H1/H4/D1)
        ltf_bias = states[Timeframe.M5].trend_bias
        macro_bias = states[Timeframe.H4].trend_bias

        if ltf_bias != 0 and macro_bias != 0 and ltf_bias != macro_bias:
            has_conflict = True
            conflict_type = "COUNTER_TREND_PULLBACK"
        elif states[Timeframe.H1].trend_bias != states[Timeframe.H4].trend_bias:
            has_conflict = True
            conflict_type = "HIGHER_TF_DIVERGENCE"
        elif abs(alignment_score) < 0.25:
            has_conflict = True
            conflict_type = "CONSOLIDATION"
        else:
            has_conflict = False
            conflict_type = "NONE"

        # Dominant Regime Determination
        avg_vol_ratio = sum(s.volatility_ratio for s in states.values()) / 7.0
        if is_aligned and avg_vol_ratio >= 1.1:
            dominant_regime = "TRENDING_EXPANSION"
        elif avg_vol_ratio < 0.85:
            dominant_regime = "RANGE_COMPRESSION"
        elif has_conflict:
            dominant_regime = "TRANSITIONAL_REVERSAL"
        else:
            dominant_regime = "BALANCED"

        return MultiTimeframeIntelligenceSnapshot(
            eval_dt=eval_dt,
            states=states,
            alignment_score=alignment_score,
            is_aligned=is_aligned,
            has_conflict=has_conflict,
            conflict_type=conflict_type,
            dominant_regime=dominant_regime,
            active_timeframes=[tf.value for tf in all_tfs]
        )

    def generate_causal_multi_timeframe_features(
        self,
        m1_candles: List[Candle],
        eval_dt: datetime,
        aligned_bundles: Optional[Dict[str, Any]] = None,
        strict_missing: bool = False,
    ) -> Tuple[Dict[str, float], Dict[str, datetime]]:
        """
        Generates a flat dictionary of strictly causal multi-timeframe features
        along with the exact `available_at` timestamp for each feature.
        
        Guarantees:
        - Completed candle features only use candles whose available_at <= eval_dt.
        - Forming candle features strictly measure progress up to eval_dt.
        - Zero future leakage across all 7 timeframes.
        """
        if eval_dt.tzinfo is None:
            eval_dt = eval_dt.replace(tzinfo=timezone.utc)
        else:
            eval_dt = eval_dt.astimezone(timezone.utc)

        if aligned_bundles is not None:
            snapshot = self.extract_from_aligned_bundles(aligned_bundles, eval_dt)
        else:
            snapshot = self.extract_multi_timeframe_intelligence(m1_candles, eval_dt)
        features: Dict[str, float] = {}
        avail_times: Dict[str, datetime] = {}

        # 1. Cross-Timeframe Intelligence Features
        features["mtf_alignment_score"] = snapshot.alignment_score
        features["mtf_is_aligned"] = 1.0 if snapshot.is_aligned else 0.0
        features["mtf_has_conflict"] = 1.0 if snapshot.has_conflict else 0.0
        features["mtf_is_counter_trend_pullback"] = 1.0 if snapshot.conflict_type == "COUNTER_TREND_PULLBACK" else 0.0
        features["mtf_is_htf_divergence"] = 1.0 if snapshot.conflict_type == "HIGHER_TF_DIVERGENCE" else 0.0
        features["mtf_is_consolidation"] = 1.0 if snapshot.conflict_type == "CONSOLIDATION" else 0.0
        features["mtf_regime_expansion"] = 1.0 if snapshot.dominant_regime == "TRENDING_EXPANSION" else 0.0
        features["mtf_regime_compression"] = 1.0 if snapshot.dominant_regime == "RANGE_COMPRESSION" else 0.0

        for k in [
            "mtf_alignment_score", "mtf_is_aligned", "mtf_has_conflict",
            "mtf_is_counter_trend_pullback", "mtf_is_htf_divergence",
            "mtf_is_consolidation", "mtf_regime_expansion", "mtf_regime_compression"
        ]:
            avail_times[k] = eval_dt

        # 2. Per-Timeframe Completed and Forming Features
        for tf, state in snapshot.states.items():
            prefix = tf.value.lower()
            last_c = state.last_completed_candle
            forming = state.forming_candle

            if strict_missing and last_c is None:
                raise ValueError(f"Missing completed candle for timeframe {tf.value} at {eval_dt.isoformat()}")

            features[f"{prefix}_has_completed_candle"] = 1.0 if last_c is not None else 0.0
            avail_times[f"{prefix}_has_completed_candle"] = last_c.available_at if last_c and last_c.available_at else eval_dt

            # State properties
            features[f"{prefix}_trend_bias"] = float(state.trend_bias)
            features[f"{prefix}_momentum_score"] = float(state.momentum_score)
            features[f"{prefix}_volatility_ratio"] = float(state.volatility_ratio)
            avail_times[f"{prefix}_trend_bias"] = last_c.available_at if last_c and last_c.available_at else eval_dt
            avail_times[f"{prefix}_momentum_score"] = last_c.available_at if last_c and last_c.available_at else eval_dt
            avail_times[f"{prefix}_volatility_ratio"] = last_c.available_at if last_c and last_c.available_at else eval_dt

            # Support & Resistance distances (normalized by current price)
            ref_price = forming.latest_price if forming else (last_c.close if last_c else 1.0)
            if state.nearest_resistance > 0:
                features[f"{prefix}_dist_resistance_pct"] = (state.nearest_resistance - ref_price) / ref_price
            else:
                features[f"{prefix}_dist_resistance_pct"] = 0.0

            if state.nearest_support > 0:
                features[f"{prefix}_dist_support_pct"] = (ref_price - state.nearest_support) / ref_price
            else:
                features[f"{prefix}_dist_support_pct"] = 0.0

            avail_times[f"{prefix}_dist_resistance_pct"] = eval_dt
            avail_times[f"{prefix}_dist_support_pct"] = eval_dt

            # Forming candle features (strictly point-in-time up to eval_dt)
            if forming:
                features[f"{prefix}_forming_completion_pct"] = forming.completion_fraction
                features[f"{prefix}_forming_range_pct"] = (forming.current_high - forming.current_low) / ref_price
                features[f"{prefix}_forming_return_pct"] = (forming.latest_price - forming.current_open) / forming.current_open
            else:
                features[f"{prefix}_forming_completion_pct"] = 0.0
                features[f"{prefix}_forming_range_pct"] = 0.0
                features[f"{prefix}_forming_return_pct"] = 0.0

            avail_times[f"{prefix}_forming_completion_pct"] = eval_dt
            avail_times[f"{prefix}_forming_range_pct"] = eval_dt
            avail_times[f"{prefix}_forming_return_pct"] = eval_dt

        return features, avail_times

