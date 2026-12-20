"""
FLUX V2 — Short-Horizon Market Intelligence Engine
===================================================
Specialized engine providing:
1. Retrospective 5-Minute Microstructure Context (Recent Market Understanding):
   - Price velocity & momentum acceleration.
   - Spread expansion dynamics.
   - Intrabar realized volatility.
   - Microstructure instability scoring.
2. Prospective 10-Minute Probabilistic Intelligence (Forward-Looking Research):
   - Probability of directional movement (Upward / Downward).
   - Probability of meaningful price expansion.
   - Expected Favourable Excursion (EFE) and Expected Adverse Excursion (EAE).
   - Uncertainty scoring & automated "NO_PREDICTION" gating.
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum


class ShortHorizonAction(Enum):
    PREDICT_UP = "PREDICT_UP"
    PREDICT_DOWN = "PREDICT_DOWN"
    PREDICT_EXPANSION = "PREDICT_EXPANSION"
    NO_PREDICTION = "NO_PREDICTION"


@dataclass
class Retrospective5MinContext:
    """Microstructure dynamics over the trailing 5-minute window."""
    price_change_pips: float
    abs_velocity_pips_per_min: float
    current_spread_pips: float
    spread_expansion_ratio: float   # Current spread / Median 5m spread
    realized_volatility_pips: float # Std dev of 1-minute close-to-close returns
    momentum_acceleration: float    # Second difference of returns
    is_spread_abnormal: bool
    instability_score: float        # Normalized risk score [0.0 - 1.0]


@dataclass
class Prospective10MinForecast:
    """Probabilistic forecast for the next 10-minute horizon."""
    action: ShortHorizonAction
    prob_upward: float
    prob_downward: float
    prob_expansion: float
    expected_favourable_excursion_pips: float
    expected_adverse_excursion_pips: float
    confidence_score: float
    uncertainty_score: float
    gating_reason: str


class ShortHorizonIntelligenceEngine:
    """
    Computes trailing 5-minute context and evaluates 10-minute forward outcomes.
    """

    def __init__(self, pip_size: float = 0.0001, max_allowed_spread_expansion: float = 2.0):
        self.pip_size = pip_size
        self.max_allowed_spread_expansion = max_allowed_spread_expansion

    def compute_5min_retrospective_context(
        self,
        m1_opens: List[float],
        m1_highs: List[float],
        m1_lows: List[float],
        m1_closes: List[float],
        m1_spreads: List[float]
    ) -> Retrospective5MinContext:
        """
        Analyzes the last 5 completed 1-minute bars.
        Requires at least 5 completed M1 bars.
        """
        if len(m1_closes) < 5:
            return Retrospective5MinContext(
                price_change_pips=0.0,
                abs_velocity_pips_per_min=0.0,
                current_spread_pips=m1_spreads[-1] if m1_spreads else 0.5,
                spread_expansion_ratio=1.0,
                realized_volatility_pips=0.0,
                momentum_acceleration=0.0,
                is_spread_abnormal=False,
                instability_score=0.0
            )

        c5 = m1_closes[-5:]
        s5 = m1_spreads[-5:] if len(m1_spreads) >= 5 else [0.5] * 5

        # 1. Price change over 5 mins
        net_price_change = (c5[-1] - c5[0]) / self.pip_size
        abs_velocity = abs(net_price_change) / 5.0

        # 2. Spread dynamics
        curr_spread = s5[-1]
        median_spread = sorted(s5)[len(s5) // 2]
        spread_ratio = curr_spread / (median_spread + 1e-6)
        is_spread_abnormal = spread_ratio >= self.max_allowed_spread_expansion

        # 3. Realized volatility (std dev of 1m returns in pips)
        m1_returns = [(c5[k] - c5[k - 1]) / self.pip_size for k in range(1, 5)]
        mean_ret = sum(m1_returns) / len(m1_returns)
        var_ret = sum((r - mean_ret) ** 2 for r in m1_returns) / len(m1_returns)
        realized_vol = math.sqrt(var_ret)

        # 4. Momentum acceleration
        # Compare velocity in first 2 mins vs last 2 mins
        vel_first = (c5[2] - c5[0]) / (2.0 * self.pip_size)
        vel_last = (c5[4] - c5[2]) / (2.0 * self.pip_size)
        acceleration = vel_last - vel_first

        # 5. Instability scoring: combines spread expansion and extreme realized vol
        norm_vol_risk = min(1.0, realized_vol / 10.0)
        norm_spread_risk = min(1.0, (spread_ratio - 1.0))
        instability_score = round(min(1.0, (norm_vol_risk * 0.5) + (norm_spread_risk * 0.5)), 4)

        return Retrospective5MinContext(
            price_change_pips=round(net_price_change, 2),
            abs_velocity_pips_per_min=round(abs_velocity, 2),
            current_spread_pips=round(curr_spread, 2),
            spread_expansion_ratio=round(spread_ratio, 2),
            realized_volatility_pips=round(realized_vol, 2),
            momentum_acceleration=round(acceleration, 2),
            is_spread_abnormal=is_spread_abnormal,
            instability_score=instability_score
        )

    def generate_10min_forward_target(
        self,
        current_close: float,
        forward_highs_10m: List[float],
        forward_lows_10m: List[float],
        forward_final_close: float,
        baseline_atr_10m: float,
        spread_pips: float
    ) -> Dict[str, Any]:
        """
        Calculates ground-truth outcomes for the subsequent 10-minute window.
        Strictly causal: uses forward observations strictly to construct training labels.
        """
        pip = self.pip_size
        max_high = max(forward_highs_10m)
        min_low = min(forward_lows_10m)

        net_move_pips = (forward_final_close - current_close) / pip
        favourable_long = (max_high - current_close) / pip
        adverse_long = (current_close - min_low) / pip

        # Directional target threshold (+/- 0.5 ATR)
        threshold_pips = (baseline_atr_10m * 0.5) / pip

        is_upward = net_move_pips >= threshold_pips
        is_downward = net_move_pips <= -threshold_pips

        # Price expansion target (Range exceeds 1.5 ATR)
        total_range_pips = (max_high - min_low) / pip
        is_expansion = total_range_pips >= ((baseline_atr_10m * 1.5) / pip)

        return {
            "net_move_10m_pips": round(net_move_pips, 2),
            "target_upward": 1 if is_upward else 0,
            "target_downward": 1 if is_downward else 0,
            "target_expansion": 1 if is_expansion else 0,
            "favourable_excursion_pips": round(favourable_long, 2),
            "adverse_excursion_pips": round(adverse_long, 2),
            "range_10m_pips": round(total_range_pips, 2)
        }

    def evaluate_10min_forecast(
        self,
        context: Retrospective5MinContext,
        feed_is_healthy: bool,
        mtf_intelligence: Optional[Any] = None
    ) -> Prospective10MinForecast:
        """
        Produces a short-horizon probabilistic forecast based on retrospective context
        and optional multi-timeframe intelligence.
        Enforces automated 'NO_PREDICTION' lockout if conditions are abnormal or feed is stale.
        """
        # GATING 1: Stale or degraded feed
        if not feed_is_healthy:
            return Prospective10MinForecast(
                action=ShortHorizonAction.NO_PREDICTION,
                prob_upward=0.0,
                prob_downward=0.0,
                prob_expansion=0.0,
                expected_favourable_excursion_pips=0.0,
                expected_adverse_excursion_pips=0.0,
                confidence_score=0.0,
                uncertainty_score=1.0,
                gating_reason="Feed is STALE or DISCONNECTED"
            )

        # GATING 2: Spread expansion anomaly
        if context.is_spread_abnormal:
            return Prospective10MinForecast(
                action=ShortHorizonAction.NO_PREDICTION,
                prob_upward=0.0,
                prob_downward=0.0,
                prob_expansion=0.0,
                expected_favourable_excursion_pips=0.0,
                expected_adverse_excursion_pips=0.0,
                confidence_score=0.0,
                uncertainty_score=1.0,
                gating_reason=f"Spread expansion {context.spread_expansion_ratio:.2f}x exceeds safety threshold"
            )

        # GATING 3: Extreme microstructure instability
        if context.instability_score > 0.80:
            return Prospective10MinForecast(
                action=ShortHorizonAction.NO_PREDICTION,
                prob_upward=0.0,
                prob_downward=0.0,
                prob_expansion=0.0,
                expected_favourable_excursion_pips=0.0,
                expected_adverse_excursion_pips=0.0,
                confidence_score=0.0,
                uncertainty_score=1.0,
                gating_reason="Microstructure instability score > 0.80 (liquidity shock / high churn)"
            )

        # Probabilistic directional calculation
        # Baseline probability: 0.50 adjusted by momentum velocity and acceleration
        drift_factor = (context.price_change_pips / 10.0) + (context.momentum_acceleration / 5.0)
        
        # Incorporate multi-timeframe alignment if available without forcing consensus
        mtf_reason = ""
        mtf_bias_weight = 0.0
        if mtf_intelligence is not None:
            # Check for conflicting timeframe structures
            if getattr(mtf_intelligence, "has_conflict", False):
                conflict = getattr(mtf_intelligence, "conflict_type", "NONE")
                if conflict == "COUNTER_TREND_PULLBACK":
                    # LTF pullback inside HTF trend: slight moderation of LTF drift
                    mtf_bias_weight = getattr(mtf_intelligence, "alignment_score", 0.0) * 0.15
                    mtf_reason = " [MTF Alert: Counter-trend pullback against higher timeframe]"
                elif conflict == "CONSOLIDATION":
                    mtf_reason = " [MTF Alert: Multi-timeframe range consolidation]"
            elif getattr(mtf_intelligence, "is_aligned", False):
                # Full multi-timeframe concordance
                mtf_bias_weight = getattr(mtf_intelligence, "alignment_score", 0.0) * 0.25
                mtf_reason = " [MTF Concordance: Higher timeframes agree]"

        effective_drift = drift_factor + mtf_bias_weight
        prob_up = 0.50 + math.tanh(effective_drift * 0.15) * 0.35
        prob_up = max(0.05, min(0.95, prob_up))
        prob_down = 1.0 - prob_up

        # Expansion probability rises with realized volatility
        prob_expansion = max(0.10, min(0.90, context.realized_volatility_pips / 8.0))

        # Expected excursions based on realized volatility
        efe = max(1.0, context.realized_volatility_pips * 1.2)
        eae = max(1.0, context.realized_volatility_pips * 0.8)

        confidence = abs(prob_up - 0.50) * 2.0
        if mtf_intelligence is not None and getattr(mtf_intelligence, "has_conflict", False):
            # Elevate uncertainty when timeframes conflict
            confidence = max(0.0, confidence * 0.85)
        uncertainty = 1.0 - confidence

        action = ShortHorizonAction.NO_PREDICTION
        if prob_up >= 0.60:
            action = ShortHorizonAction.PREDICT_UP
        elif prob_down >= 0.60:
            action = ShortHorizonAction.PREDICT_DOWN
        elif prob_expansion >= 0.70:
            action = ShortHorizonAction.PREDICT_EXPANSION

        gating_reason = "PASSED_FILTERS" + mtf_reason if action != ShortHorizonAction.NO_PREDICTION else "Probability below directional threshold (0.60)" + mtf_reason

        return Prospective10MinForecast(
            action=action,
            prob_upward=round(prob_up, 4),
            prob_downward=round(prob_down, 4),
            prob_expansion=round(prob_expansion, 4),
            expected_favourable_excursion_pips=round(efe, 2),
            expected_adverse_excursion_pips=round(eae, 2),
            confidence_score=round(confidence, 4),
            uncertainty_score=round(uncertainty, 4),
            gating_reason=gating_reason
        )
