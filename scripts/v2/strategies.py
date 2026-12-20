"""
FLUX V2.1 — Independent Multi-Strategy Research Architecture (Families A–K)
===========================================================================
Implements strictly causal, modular trading strategies across all 11 research
families (Trend Following, Market Structure, Smart Money Concepts, Breakout,
Momentum, Mean Reversion, Range Trading, Volatility/Regime, Session-Aware,
XAUUSD-Specific, and Independent Short-Side logic).

Design Rules:
1. Completely decoupled from TradingStyle (horizon/risk) and predictive models.
2. Strictly causal: bar `i` signals inspect ONLY contiguous pre-gap bars `<= i`.
3. Every strategy states explicit entry conditions, exit logic, invalidation level/reason,
   and regime/style compatibility.
4. Short strategies are developed and parameterized independently of long strategies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from scripts.v2.eligibility_enforcer import (
    EligibilityBundle,
    EligibilityEnforcer,
    EligibilityViolationError,
    PIP_SIZES,
    TF_SECONDS,
)
from scripts.v2.short_horizon_intelligence import (
    ShortHorizonAction,
    ShortHorizonIntelligenceEngine,
)
from scripts.v2.trading_styles import TradingStyle


class StrategyFamily(Enum):
    TREND_FOLLOWING = "A_TREND_FOLLOWING"
    MARKET_STRUCTURE = "B_MARKET_STRUCTURE"
    SMART_MONEY_CONCEPTS = "C_SMART_MONEY_CONCEPTS"
    BREAKOUT = "D_BREAKOUT"
    MOMENTUM = "E_MOMENTUM"
    MEAN_REVERSION = "F_MEAN_REVERSION"
    RANGE_TRADING = "G_RANGE_TRADING"
    VOLATILITY_REGIME = "H_VOLATILITY_REGIME"
    SESSION_AWARE = "I_SESSION_AWARE"
    XAUUSD_SPECIFIC = "J_XAUUSD_SPECIFIC"
    INDEPENDENT_SHORT = "K_INDEPENDENT_SHORT"


class DirectionCapability(Enum):
    LONG_ONLY = "LONG_ONLY"
    SHORT_ONLY = "SHORT_ONLY"
    ASYMMETRIC = "ASYMMETRIC"


@dataclass(frozen=True)
class StrategyDefinition:
    """Declarative metadata and behavioral contract for a strategy."""

    strategy_id: str
    name: str
    family: StrategyFamily
    direction_capability: DirectionCapability
    allowed_instruments: Tuple[str, ...]
    compatible_styles: Tuple[TradingStyle, ...]
    compatible_regimes: Tuple[str, ...]
    entry_summary: str
    exit_logic: str
    invalidation_rule: str


@dataclass(frozen=True)
class StrategySignal:
    """Point-in-time output of an independent strategy at bar `signal_bar`."""

    strategy_id: str
    family: StrategyFamily
    signal_bar: int
    timestamp_utc: int
    direction: int                  # +1 (LONG), -1 (SHORT), 0 (NONE)
    is_entry: bool
    raw_confidence: float           # [0.0, 1.0]
    invalidation_price: float       # 0.0 when direction == 0
    invalidation_reason: str
    exit_logic: str
    regime_at_signal: str
    evidence: Dict[str, float] = field(default_factory=dict)


@dataclass
class CausalMarketArrays:
    """
    Strictly causal precomputed bar-by-bar indicators reset cleanly at every
    ineligible gap / discontinuity boundary. At index `i`, only bars `<= i` inside
    the active contiguous segment contribute.
    """

    n: int
    pip_size: float
    timestamps: np.ndarray
    utc_hours: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    spreads: np.ndarray
    eligible: np.ndarray
    discontinuity: np.ndarray
    seg_run: np.ndarray             # contiguous eligible bars ending at i
    atr_causal: np.ndarray          # trailing ATR shifted 1 bar (ATR[i-1])
    vol_ratio: np.ndarray           # short ATR / longer ATR shifted
    sma20: np.ndarray
    sma50: np.ndarray
    roc5: np.ndarray
    roc1: np.ndarray
    efficiency_20: np.ndarray
    zscore_20: np.ndarray
    swing_high_20_prev: np.ndarray  # max high over [i-20..i-1]
    swing_low_20_prev: np.ndarray   # min low over [i-20..i-1]
    swing_high_20_prev2: np.ndarray # max high over [i-21..i-2]
    swing_low_20_prev2: np.ndarray  # min low over [i-21..i-2]
    range_width_20_prev: np.ndarray
    regime: List[str]
    short_horizon_dir: np.ndarray   # +1 / -1 / 0 strictly from actual M1 5m retrospective data
    short_horizon_conf: np.ndarray
    short_horizon_source_tf: str = "UNAVAILABLE"


def _compute_m1_5min_context_array(
    eval_close_timestamps: np.ndarray,
    eligible: np.ndarray,
    m1_bundle: EligibilityBundle,
    fallback_spread_pips: float = 35.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aligns strictly completed 1-minute bars (`m1_ts + 60 <= eval_ts`) covering the
    actual trailing 5-minute window `[eval_ts - 300 .. eval_ts)` for each completed bar.
    Never substitutes higher-timeframe bars for M1 inputs and never peeks > eval_ts.
    """
    EligibilityEnforcer.validate_provenance(m1_bundle.provenance)
    if m1_bundle.provenance.timeframe != "M1":
        raise EligibilityViolationError(
            f"5m retrospective context requires actual M1 bundle, got {m1_bundle.provenance.timeframe!r}."
        )

    n = len(eval_close_timestamps)
    sh_dir = np.zeros(n, dtype=np.int8)
    sh_conf = np.zeros(n, dtype=np.float64)

    m1_ts = np.asarray(m1_bundle.timestamps_utc, dtype=np.int64)
    m1_o = np.asarray(m1_bundle.opens, dtype=np.float64)
    m1_h = np.asarray(m1_bundle.highs, dtype=np.float64)
    m1_l = np.asarray(m1_bundle.lows, dtype=np.float64)
    m1_c = np.asarray(m1_bundle.closes, dtype=np.float64)
    m1_sp = np.asarray(m1_bundle.spreads, dtype=np.float64)
    m1_el = np.asarray(m1_bundle.is_eligible, dtype=bool)
    m1_disc = np.asarray(m1_bundle.is_discontinuity, dtype=bool)
    pip = float(m1_bundle.provenance.pip_size)
    sh_engine = ShortHorizonIntelligenceEngine(pip_size=pip)

    m1_n = len(m1_ts)
    m1_cursor = 0
    for i in range(n):
        if not eligible[i]:
            continue
        eval_ts = int(eval_close_timestamps[i])
        while m1_cursor < m1_n and (int(m1_ts[m1_cursor]) + 60) <= eval_ts:
            m1_cursor += 1
        if m1_cursor < 5:
            continue
        s0 = m1_cursor - 5
        # Require 5 contiguous 60-second M1 bars covering the exact 5m window ending at eval_ts
        if int(m1_ts[s0]) != (eval_ts - 300) or int(m1_ts[m1_cursor - 1]) != (eval_ts - 60):
            continue
        if not bool(np.all(m1_el[s0:m1_cursor])) or bool(np.any(m1_disc[s0 + 1 : m1_cursor])):
            continue
        diffs_ok = True
        for k in range(s0 + 1, m1_cursor):
            if int(m1_ts[k]) - int(m1_ts[k - 1]) != 60:
                diffs_ok = False
                break
        if not diffs_ok:
            continue

        sp_slice = []
        for raw_sp in m1_sp[s0:m1_cursor]:
            val = float(raw_sp) / pip if (np.isfinite(raw_sp) and float(raw_sp) > 0.0) else fallback_spread_pips
            sp_slice.append(val)

        ctx = sh_engine.compute_5min_retrospective_context(
            m1_opens=m1_o[s0:m1_cursor].tolist(),
            m1_highs=m1_h[s0:m1_cursor].tolist(),
            m1_lows=m1_l[s0:m1_cursor].tolist(),
            m1_closes=m1_c[s0:m1_cursor].tolist(),
            m1_spreads=sp_slice,
        )
        fc = sh_engine.evaluate_10min_forecast(ctx, feed_is_healthy=True)
        if fc.action == ShortHorizonAction.PREDICT_UP:
            sh_dir[i] = 1
            sh_conf[i] = fc.confidence_score
        elif fc.action == ShortHorizonAction.PREDICT_DOWN:
            sh_dir[i] = -1
            sh_conf[i] = fc.confidence_score

    return sh_dir, sh_conf


def align_10min_prospective_targets_from_m1(
    m1_bundle: EligibilityBundle,
    eval_close_timestamps_utc: Sequence[int],
    fallback_spread_pips: float = 35.0,
) -> List[Optional[Dict[str, Any]]]:
    """
    Constructs ground-truth 10-minute forward outcome targets strictly aligned to
    prospective M1 intervals `[eval_ts, eval_ts + 600)` (10 contiguous 60s bars).
    Returns None whenever prospective M1 bars are missing or cross a discontinuity.
    """
    EligibilityEnforcer.validate_provenance(m1_bundle.provenance)
    if m1_bundle.provenance.timeframe != "M1":
        raise EligibilityViolationError("Prospective 10m alignment requires M1 bundle.")

    m1_ts = np.asarray(m1_bundle.timestamps_utc, dtype=np.int64)
    m1_h = np.asarray(m1_bundle.highs, dtype=np.float64)
    m1_l = np.asarray(m1_bundle.lows, dtype=np.float64)
    m1_c = np.asarray(m1_bundle.closes, dtype=np.float64)
    m1_sp = np.asarray(m1_bundle.spreads, dtype=np.float64)
    m1_el = np.asarray(m1_bundle.is_eligible, dtype=bool)
    m1_disc = np.asarray(m1_bundle.is_discontinuity, dtype=bool)
    pip = float(m1_bundle.provenance.pip_size)
    sh_engine = ShortHorizonIntelligenceEngine(pip_size=pip)

    ts_to_idx = {int(t): idx for idx, t in enumerate(m1_ts)}
    out: List[Optional[Dict[str, Any]]] = []
    for ev_ts_raw in eval_close_timestamps_utc:
        ev_ts = int(ev_ts_raw)
        prev_idx = ts_to_idx.get(ev_ts - 60)
        fwd_first = ts_to_idx.get(ev_ts)
        if prev_idx is None or fwd_first is None or prev_idx < 14 or (fwd_first + 9) >= len(m1_ts):
            out.append(None)
            continue
        if not bool(m1_el[prev_idx]):
            out.append(None)
            continue
        f_end = fwd_first + 10
        if int(m1_ts[f_end - 1]) != (ev_ts + 540):
            out.append(None)
            continue
        if not bool(np.all(m1_el[fwd_first:f_end])) or bool(np.any(m1_disc[fwd_first:f_end])):
            out.append(None)
            continue
        if any(int(m1_ts[k]) - int(m1_ts[k - 1]) != 60 for k in range(fwd_first + 1, f_end)):
            out.append(None)
            continue

        atr_10m_approx = float(np.mean(m1_h[prev_idx - 13 : prev_idx + 1] - m1_l[prev_idx - 13 : prev_idx + 1])) * math.sqrt(10.0)
        raw_sp = float(m1_sp[fwd_first])
        sp_pips = raw_sp / pip if (np.isfinite(raw_sp) and raw_sp > 0.0) else fallback_spread_pips
        tgt = sh_engine.generate_10min_forward_target(
            current_close=float(m1_c[prev_idx]),
            forward_highs_10m=m1_h[fwd_first:f_end].tolist(),
            forward_lows_10m=m1_l[fwd_first:f_end].tolist(),
            forward_final_close=float(m1_c[f_end - 1]),
            baseline_atr_10m=max(atr_10m_approx, pip),
            spread_pips=sp_pips,
        )
        tgt["prospective_start_utc"] = ev_ts
        tgt["prospective_end_excl_utc"] = ev_ts + 600
        out.append(tgt)
    return out


def build_causal_market_arrays(
    bundle: EligibilityBundle,
    m1_bundle: Optional[EligibilityBundle] = None,
    short_horizon_enabled: bool = False,
) -> CausalMarketArrays:
    """
    Computes single-pass causal technical & microstructure arrays from an EligibilityBundle.
    Strictly resets all rolling state at every discontinuity or ineligible gap boundary,
    and ensures 5m short-horizon context uses ONLY actual aligned M1 bars.
    """
    EligibilityEnforcer.validate_provenance(bundle.provenance)
    n = len(bundle)
    tf_sec = TF_SECONDS[bundle.provenance.timeframe]
    ts = np.asarray(bundle.timestamps_utc, dtype=np.int64)
    o = np.asarray(bundle.opens, dtype=np.float64)
    h = np.asarray(bundle.highs, dtype=np.float64)
    l = np.asarray(bundle.lows, dtype=np.float64)
    c = np.asarray(bundle.closes, dtype=np.float64)
    sp = np.asarray(bundle.spreads, dtype=np.float64)
    elig = np.asarray(bundle.is_eligible, dtype=bool)
    disc = np.asarray(bundle.is_discontinuity, dtype=bool)
    pip = float(bundle.provenance.pip_size)

    utc_hours = ((ts % 86400) // 3600).astype(np.int32)
    seg_run = np.zeros(n, dtype=np.int32)
    atr_causal = np.full(n, np.nan, dtype=np.float64)
    vol_ratio = np.ones(n, dtype=np.float64)
    sma20 = np.full(n, np.nan, dtype=np.float64)
    sma50 = np.full(n, np.nan, dtype=np.float64)
    roc5 = np.zeros(n, dtype=np.float64)
    roc1 = np.zeros(n, dtype=np.float64)
    efficiency_20 = np.zeros(n, dtype=np.float64)
    zscore_20 = np.zeros(n, dtype=np.float64)
    sh20 = np.full(n, np.nan, dtype=np.float64)
    sl20 = np.full(n, np.nan, dtype=np.float64)
    sh20_prev2 = np.full(n, np.nan, dtype=np.float64)
    sl20_prev2 = np.full(n, np.nan, dtype=np.float64)
    rw20 = np.full(n, np.nan, dtype=np.float64)
    regime: List[str] = ["UNKNOWN"] * n

    seg_indices: List[int] = []
    tr_buf: List[float] = []
    sum_c20 = 0.0
    sum_c2_20 = 0.0
    sum_c50 = 0.0
    sum_abs_dc20 = 0.0
    saw_ineligible = False

    def _reset_rolling() -> None:
        nonlocal sum_c20, sum_c2_20, sum_c50, sum_abs_dc20
        seg_indices.clear()
        tr_buf.clear()
        sum_c20 = 0.0
        sum_c2_20 = 0.0
        sum_c50 = 0.0
        sum_abs_dc20 = 0.0

    gap_lim = int((4.5 if bundle.provenance.timeframe.upper() == "D1" else 3.5) * 86400)
    for i in range(n):
        if not elig[i]:
            saw_ineligible = True
            _reset_rolling()
            continue
        ts_gap = i > 0 and (int(ts[i]) - int(ts[i - 1])) > gap_lim
        if disc[i] or saw_ineligible or ts_gap:
            _reset_rolling()
            saw_ineligible = False

        seg_indices.append(i)
        run = len(seg_indices)
        seg_run[i] = run
        c_i = float(c[i])

        if run == 1:
            tr_val = float(h[i] - l[i])
        else:
            prev_c = float(c[seg_indices[-2]])
            tr_val = max(float(h[i] - l[i]), abs(float(h[i]) - prev_c), abs(float(l[i]) - prev_c))
            roc1[i] = (c_i - prev_c) / (prev_c + 1e-12)
            sum_abs_dc20 += abs(c_i - prev_c)
        tr_buf.append(tr_val)

        if run >= 22:
            # Drop step from 21 bars ago so sum_abs_dc20 sums exactly 20 consecutive steps
            old_b = seg_indices[-22]
            old_a = seg_indices[-21]
            sum_abs_dc20 -= abs(float(c[old_a]) - float(c[old_b]))

        sum_c20 += c_i
        sum_c2_20 += c_i * c_i
        if run > 20:
            drop20 = float(c[seg_indices[-21]])
            sum_c20 -= drop20
            sum_c2_20 -= drop20 * drop20

        sum_c50 += c_i
        if run > 50:
            sum_c50 -= float(c[seg_indices[-51]])

        if len(tr_buf) >= 15:
            atr_causal[i] = sum(tr_buf[-15:-1]) / 14.0
        if len(tr_buf) >= 29:
            a7 = sum(tr_buf[-8:-1]) / 7.0
            a28 = sum(tr_buf[-29:-1]) / 28.0
            vol_ratio[i] = a7 / (a28 + 1e-12)

        if run >= 6:
            c_prev5 = float(c[seg_indices[-6]])
            roc5[i] = (c_i - c_prev5) / (c_prev5 + 1e-12)

        if run >= 21:
            mean20 = sum_c20 / 20.0
            var20 = max(0.0, (sum_c2_20 / 20.0) - (mean20 * mean20))
            std20 = math.sqrt(var20)
            sma20[i] = mean20
            zscore_20[i] = (c_i - mean20) / (std20 + 1e-12)

            idx_start_prev = seg_indices[-21]
            idx_end_prev = seg_indices[-2] + 1
            # seg_indices is contiguous inside active segment
            hi20 = float(np.max(h[idx_start_prev:idx_end_prev]))
            lo20 = float(np.min(l[idx_start_prev:idx_end_prev]))
            sh20[i] = hi20
            sl20[i] = lo20
            rw20[i] = hi20 - lo20

            efficiency_20[i] = abs(c_i - float(c[seg_indices[-21]])) / (sum_abs_dc20 + 1e-12)

        if run >= 22:
            sh20_prev2[i] = float(np.max(h[seg_indices[-22] : seg_indices[-3] + 1]))
            sl20_prev2[i] = float(np.min(l[seg_indices[-22] : seg_indices[-3] + 1]))

        if run >= 50:
            sma50[i] = sum_c50 / 50.0

        if run >= 30 and not math.isnan(atr_causal[i]):
            vr = vol_ratio[i]
            eff = efficiency_20[i]
            if vr >= 1.15 and eff >= 0.30:
                regime[i] = "TRENDING_EXPANSION"
            elif vr <= 0.85 or eff < 0.16:
                regime[i] = "RANGE_COMPRESSION"
            elif vr >= 1.15 and eff < 0.25:
                regime[i] = "TRANSITIONAL_REVERSAL"
            else:
                regime[i] = "BALANCED"

    m1_src = bundle if bundle.provenance.timeframe == "M1" else m1_bundle
    if short_horizon_enabled and m1_src is not None:
        eval_closes_ts = ts + tf_sec
        sh_dir, sh_conf = _compute_m1_5min_context_array(eval_closes_ts, elig, m1_src)
        sh_src_tf = "M1"
    else:
        sh_dir = np.zeros(n, dtype=np.int8)
        sh_conf = np.zeros(n, dtype=np.float64)
        sh_src_tf = "UNAVAILABLE"

    return CausalMarketArrays(
        n=n,
        pip_size=pip,
        timestamps=ts,
        utc_hours=utc_hours,
        opens=o,
        highs=h,
        lows=l,
        closes=c,
        spreads=sp,
        eligible=elig,
        discontinuity=disc,
        seg_run=seg_run,
        atr_causal=atr_causal,
        vol_ratio=vol_ratio,
        sma20=sma20,
        sma50=sma50,
        roc5=roc5,
        roc1=roc1,
        efficiency_20=efficiency_20,
        zscore_20=zscore_20,
        swing_high_20_prev=sh20,
        swing_low_20_prev=sl20,
        swing_high_20_prev2=sh20_prev2,
        swing_low_20_prev2=sl20_prev2,
        range_width_20_prev=rw20,
        regime=regime,
        short_horizon_dir=sh_dir,
        short_horizon_conf=sh_conf,
        short_horizon_source_tf=sh_src_tf,
    )


def _clip_conf(val: float) -> float:
    return round(max(0.0, min(1.0, float(val))), 4)


def _is_xauusd_rollover_hour(utc_hour: int) -> bool:
    """Blocks XAUUSD entries during low-liquidity rollover hours 21:00–22:59 UTC."""
    return utc_hour in (21, 22)


def _signal(
    defn: StrategyDefinition,
    ma: CausalMarketArrays,
    i: int,
    direction: int,
    conf: float,
    inv_price: float,
    inv_reason: str,
    evidence: Dict[str, float],
) -> StrategySignal:
    return StrategySignal(
        strategy_id=defn.strategy_id,
        family=defn.family,
        signal_bar=i,
        timestamp_utc=int(ma.timestamps[i]),
        direction=direction,
        is_entry=(direction != 0),
        raw_confidence=_clip_conf(conf) if direction != 0 else 0.0,
        invalidation_price=round(float(inv_price), 5) if direction != 0 else 0.0,
        invalidation_reason=inv_reason if direction != 0 else "No active entry",
        exit_logic=defn.exit_logic,
        regime_at_signal=ma.regime[i],
        evidence=evidence,
    )


def _base_ready(ma: CausalMarketArrays, i: int, min_run: int = 55) -> bool:
    return (
        bool(ma.eligible[i])
        and int(ma.seg_run[i]) >= min_run
        and not math.isnan(ma.atr_causal[i])
        and ma.atr_causal[i] > 0
        and not math.isnan(ma.sma50[i])
        and not math.isnan(ma.swing_high_20_prev[i])
    )


def _eval_trend_pullback_long(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    if not _base_ready(ma, i) or i < 2:
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    c_i, o_i, l_i, h_i = ma.closes[i], ma.opens[i], ma.lows[i], ma.highs[i]
    atr = ma.atr_causal[i]
    # Bullish higher hierarchy + controlled pullback near SMA20 + bullish close reclaim
    bull_trend = ma.sma20[i] > ma.sma50[i] and ma.roc5[i] > -0.004
    pullback_touch = l_i <= ma.sma20[i] + 0.25 * atr and c_i > ma.sma20[i] and c_i > o_i
    not_exhausted = (h_i - l_i) < 2.8 * atr
    if bull_trend and pullback_touch and not_exhausted and ma.regime[i] != "RANGE_COMPRESSION":
        conf = 0.56 + min(0.30, ma.efficiency_20[i] * 0.6)
        return _signal(
            defn, ma, i, 1, conf, ma.lows[i] - 0.8 * atr,
            "Close drops below pullback swing low - 0.8 ATR",
            {"efficiency_20": round(float(ma.efficiency_20[i]), 3), "atr_pips": round(atr / ma.pip_size, 1)},
        )
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_trend_continuation_short(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    """Independent short-side trend continuation (asymmetric volatility & wick thresholds)."""
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    c_i, o_i, h_i, l_i = ma.closes[i], ma.opens[i], ma.highs[i], ma.lows[i]
    atr = ma.atr_causal[i]
    bear_trend = ma.sma20[i] < ma.sma50[i] and ma.vol_ratio[i] >= 0.95
    upper_wick = h_i - max(o_i, c_i)
    retest_reject = h_i >= ma.sma20[i] - 0.2 * atr and c_i < ma.sma20[i] and c_i < o_i and upper_wick >= 0.15 * (h_i - l_i + 1e-9)
    if bear_trend and retest_reject:
        conf = 0.58 + min(0.30, abs(ma.roc5[i]) * 25.0)
        return _signal(
            defn, ma, i, -1, conf, h_i + 0.7 * atr,
            "Close reclaims above rejection high + 0.7 ATR",
            {"roc5": round(float(ma.roc5[i]), 5), "vol_ratio": round(float(ma.vol_ratio[i]), 2)},
        )
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_bos_breakout_long(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    c_i, o_i, l_i = ma.closes[i], ma.opens[i], ma.lows[i]
    atr = ma.atr_causal[i]
    bos = c_i > ma.swing_high_20_prev[i] and (c_i - o_i) >= 0.35 * atr
    if bos and ma.roc5[i] > 0:
        conf = 0.57 + min(0.28, (c_i - ma.swing_high_20_prev[i]) / (atr + 1e-9) * 0.2)
        return _signal(
            defn, ma, i, 1, conf, min(l_i, ma.swing_high_20_prev[i]) - 0.6 * atr,
            "False BOS if close falls back below broken swing high",
            {"bos_margin_atr": round((c_i - ma.swing_high_20_prev[i]) / (atr + 1e-9), 3)},
        )
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_choch_retest_short(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    c_i, o_i, h_i = ma.closes[i], ma.opens[i], ma.highs[i]
    atr = ma.atr_causal[i]
    if c_i < ma.swing_low_20_prev[i] and (o_i - c_i) >= 0.40 * atr and ma.sma20[i] <= ma.sma50[i] * 1.001:
        conf = 0.58 + min(0.28, (ma.swing_low_20_prev[i] - c_i) / (atr + 1e-9) * 0.2)
        return _signal(
            defn, ma, i, -1, conf, max(h_i, ma.swing_low_20_prev[i]) + 0.6 * atr,
            "Invalidated if price reclaims broken swing low",
            {"choch_break_atr": round((ma.swing_low_20_prev[i] - c_i) / (atr + 1e-9), 3)},
        )
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_smc_liquidity_sweep_long(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    """Sell-side sweep below prior 20-bar low + same-bar reclaim with lower wick displacement."""
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    o_i, h_i, l_i, c_i = ma.opens[i], ma.highs[i], ma.lows[i], ma.closes[i]
    atr = ma.atr_causal[i]
    sl_prev = ma.swing_low_20_prev[i]
    lower_wick = min(o_i, c_i) - l_i
    swept_and_reclaimed = l_i < sl_prev and c_i > sl_prev and lower_wick >= 0.45 * atr and c_i > o_i
    if swept_and_reclaimed:
        conf = 0.62 + min(0.28, (lower_wick / (atr + 1e-9)) * 0.2)
        return _signal(
            defn, ma, i, 1, conf, l_i - 0.3 * atr,
            "Sweep low breached cleanly on close",
            {"lower_wick_atr": round(lower_wick / (atr + 1e-9), 3)},
        )
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_smc_liquidity_sweep_short(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    """Buy-side sweep above prior 20-bar high + bearish displacement (strict asymmetric FVG threshold)."""
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    o_i, h_i, l_i, c_i = ma.opens[i], ma.highs[i], ma.lows[i], ma.closes[i]
    atr = ma.atr_causal[i]
    sh_prev = ma.swing_high_20_prev[i]
    upper_wick = h_i - max(o_i, c_i)
    body = o_i - c_i
    swept_and_displaced = h_i > sh_prev and c_i < sh_prev and upper_wick >= 0.50 * atr and body >= 0.25 * atr
    if swept_and_displaced:
        conf = 0.63 + min(0.28, (upper_wick / (atr + 1e-9)) * 0.2)
        return _signal(
            defn, ma, i, -1, conf, h_i + 0.3 * atr,
            "Sweep high reclaimed on upside close",
            {"upper_wick_atr": round(upper_wick / (atr + 1e-9), 3)},
        )
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_compression_breakout(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    o_i, h_i, l_i, c_i = ma.opens[i], ma.highs[i], ma.lows[i], ma.closes[i]
    atr = ma.atr_causal[i]
    compressed_context = ma.vol_ratio[i] <= 0.92
    expansion_bar = (h_i - l_i) >= 1.25 * atr
    if compressed_context and expansion_bar:
        if c_i > ma.swing_high_20_prev[i] and c_i > o_i:
            return _signal(defn, ma, i, 1, 0.61, ma.sma20[i], "Close returns below SMA20 mid-range", {"vol_ratio": round(float(ma.vol_ratio[i]), 2)})
        if c_i < ma.swing_low_20_prev[i] and c_i < o_i:
            return _signal(defn, ma, i, -1, 0.61, ma.sma20[i], "Close returns above SMA20 mid-range", {"vol_ratio": round(float(ma.vol_ratio[i]), 2)})
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_failed_breakout_reversal(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    """
    Reversal back inside prior 20-bar channel [i-21..i-2] after bar i-1 closed strictly outside it.
    Uses `swing_high_20_prev2` / `swing_low_20_prev2` (excluding bar i-1) so traps are mathematically
    reachable without lookahead or segment-crossing.
    """
    if (
        not _base_ready(ma, i, min_run=56)
        or i < 1
        or not ma.eligible[i - 1]
        or ma.discontinuity[i]
        or math.isnan(ma.swing_high_20_prev2[i])
        or math.isnan(ma.swing_low_20_prev2[i])
    ):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    c_i, o_i, h_i, l_i = ma.closes[i], ma.opens[i], ma.highs[i], ma.lows[i]
    atr = ma.atr_causal[i]
    c_prev = ma.closes[i - 1]
    sh_lvl = ma.swing_high_20_prev2[i]
    sl_lvl = ma.swing_low_20_prev2[i]
    if c_prev > sh_lvl and c_i < sh_lvl and (o_i - c_i) >= 0.25 * atr:
        trap_high = max(h_i, float(ma.highs[i - 1]))
        return _signal(
            defn,
            ma,
            i,
            -1,
            0.60,
            trap_high + 0.4 * atr,
            "New close above trap high",
            {"trap_type": -1.0, "trap_level": round(float(sh_lvl), 5)},
        )
    if c_prev < sl_lvl and c_i > sl_lvl and (c_i - o_i) >= 0.25 * atr:
        trap_low = min(l_i, float(ma.lows[i - 1]))
        return _signal(
            defn,
            ma,
            i,
            1,
            0.60,
            trap_low - 0.4 * atr,
            "New close below trap low",
            {"trap_type": 1.0, "trap_level": round(float(sl_lvl), 5)},
        )
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_momentum_acceleration(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    if not _base_ready(ma, i) or ma.regime[i] == "RANGE_COMPRESSION":
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    c_i, o_i = ma.closes[i], ma.opens[i]
    atr = ma.atr_causal[i]
    impulse = (c_i - o_i) / (atr + 1e-9)
    if impulse >= 0.70 and ma.roc5[i] > 0.002 and ma.roc1[i] > 0:
        return _signal(defn, ma, i, 1, 0.58 + min(0.25, impulse * 0.1), ma.lows[i] - 0.5 * atr, "Momentum failure below bar low", {"impulse_atr": round(impulse, 2)})
    if impulse <= -0.75 and ma.roc5[i] < -0.002 and ma.roc1[i] < 0:
        return _signal(defn, ma, i, -1, 0.58 + min(0.25, abs(impulse) * 0.1), ma.highs[i] + 0.5 * atr, "Momentum failure above bar high", {"impulse_atr": round(impulse, 2)})
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_momentum_exhaustion_reversal(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    o_i, h_i, l_i, c_i = ma.opens[i], ma.highs[i], ma.lows[i], ma.closes[i]
    atr = ma.atr_causal[i]
    rng = h_i - l_i + 1e-9
    upper_w = (h_i - max(o_i, c_i)) / rng
    lower_w = (min(o_i, c_i) - l_i) / rng
    if ma.zscore_20[i] >= 2.1 and upper_w >= 0.45:
        return _signal(defn, ma, i, -1, 0.59, h_i + 0.4 * atr, "Blow-off high exceeded", {"zscore_20": round(float(ma.zscore_20[i]), 2)})
    if ma.zscore_20[i] <= -2.1 and lower_w >= 0.45:
        return _signal(defn, ma, i, 1, 0.59, l_i - 0.4 * atr, "Capitulation low breached", {"zscore_20": round(float(ma.zscore_20[i]), 2)})
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_mean_reversion_extreme(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    """Explicitly fails/disables itself during TRENDING_EXPANSION to avoid fighting strong trends."""
    if not _base_ready(ma, i) or ma.regime[i] == "TRENDING_EXPANSION":
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    atr = ma.atr_causal[i]
    if ma.zscore_20[i] <= -1.9 and ma.closes[i] > ma.opens[i]:
        return _signal(defn, ma, i, 1, 0.57, ma.lows[i] - 0.6 * atr, "Price continues lower beyond extreme band", {"zscore_20": round(float(ma.zscore_20[i]), 2)})
    if ma.zscore_20[i] >= 1.9 and ma.closes[i] < ma.opens[i]:
        return _signal(defn, ma, i, -1, 0.57, ma.highs[i] + 0.6 * atr, "Price continues higher beyond extreme band", {"zscore_20": round(float(ma.zscore_20[i]), 2)})
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_range_boundary_rejection(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    if not _base_ready(ma, i) or ma.regime[i] != "RANGE_COMPRESSION":
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    atr = ma.atr_causal[i]
    rw = ma.range_width_20_prev[i]
    if rw <= 0:
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    pos = (ma.closes[i] - ma.swing_low_20_prev[i]) / rw
    if pos <= 0.15 and ma.closes[i] > ma.opens[i]:
        return _signal(defn, ma, i, 1, 0.58, ma.swing_low_20_prev[i] - 0.5 * atr, "Range floor breakdown", {"range_pos": round(pos, 2)})
    if pos >= 0.85 and ma.closes[i] < ma.opens[i]:
        return _signal(defn, ma, i, -1, 0.58, ma.swing_high_20_prev[i] + 0.5 * atr, "Range ceiling breakout", {"range_pos": round(pos, 2)})
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_volatility_expansion_break(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    atr = ma.atr_causal[i]
    if ma.vol_ratio[i] >= 1.25 and ma.efficiency_20[i] >= 0.35:
        if ma.closes[i] > ma.sma20[i] and ma.roc1[i] > 0:
            return _signal(defn, ma, i, 1, 0.60, ma.sma20[i] - 0.5 * atr, "Volatility expansion stalls under SMA20", {"vol_ratio": round(float(ma.vol_ratio[i]), 2)})
        if ma.closes[i] < ma.sma20[i] and ma.roc1[i] < 0:
            return _signal(defn, ma, i, -1, 0.60, ma.sma20[i] + 0.5 * atr, "Volatility expansion stalls above SMA20", {"vol_ratio": round(float(ma.vol_ratio[i]), 2)})
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_london_ny_session_impulse(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    """UTC session-aware strategy active strictly during high-liquidity London/NY hours (07:00–16:59 UTC)."""
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    hr = int(ma.utc_hours[i])
    if not (7 <= hr <= 16):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    atr = ma.atr_causal[i]
    body = ma.closes[i] - ma.opens[i]
    if body >= 0.55 * atr and ma.closes[i] > ma.sma20[i]:
        return _signal(defn, ma, i, 1, 0.59, ma.lows[i] - 0.5 * atr, "Session impulse fails below entry bar", {"utc_hour": float(hr)})
    if body <= -0.55 * atr and ma.closes[i] < ma.sma20[i]:
        return _signal(defn, ma, i, -1, 0.59, ma.highs[i] + 0.5 * atr, "Session impulse fails above entry bar", {"utc_hour": float(hr)})
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_xauusd_asian_sweep_london_reclaim(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    """
    Gold-specific session/liquidity strategy: active around London/NY COMEX transition
    (07:00–15:59 UTC), strictly locks out rollover hours 21:00–22:59 UTC.
    """
    if not _base_ready(ma, i):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    hr = int(ma.utc_hours[i])
    if _is_xauusd_rollover_hour(hr) or not (7 <= hr <= 15):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    atr = ma.atr_causal[i]
    l_i, h_i, o_i, c_i = ma.lows[i], ma.highs[i], ma.opens[i], ma.closes[i]
    if l_i < ma.swing_low_20_prev[i] and c_i > ma.swing_low_20_prev[i] and (c_i - o_i) >= 0.30 * atr:
        return _signal(defn, ma, i, 1, 0.63, l_i - 0.35 * atr, "London reclaim low invalidated", {"utc_hour": float(hr)})
    if h_i > ma.swing_high_20_prev[i] and c_i < ma.swing_high_20_prev[i] and (o_i - c_i) >= 0.35 * atr:
        return _signal(defn, ma, i, -1, 0.63, h_i + 0.35 * atr, "London sweep high invalidated", {"utc_hour": float(hr)})
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


def _eval_independent_exhaustion_short(defn: StrategyDefinition, ma: CausalMarketArrays, i: int) -> StrategySignal:
    """Dedicated short-side model: upper-wick selling rejection + negative acceleration + below SMA20."""
    if not _base_ready(ma, i) or _is_xauusd_rollover_hour(int(ma.utc_hours[i])):
        return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})
    o_i, h_i, l_i, c_i = ma.opens[i], ma.highs[i], ma.lows[i], ma.closes[i]
    atr = ma.atr_causal[i]
    upper_wick = h_i - max(o_i, c_i)
    if upper_wick >= 0.45 * atr and c_i < o_i and c_i < ma.sma20[i] and ma.roc1[i] < 0 and ma.vol_ratio[i] >= 0.90:
        conf = 0.61 + min(0.25, upper_wick / (atr + 1e-9) * 0.15)
        return _signal(
            defn, ma, i, -1, conf, h_i + 0.45 * atr,
            "Selling rejection invalidated above wick high",
            {"upper_wick_atr": round(upper_wick / (atr + 1e-9), 2)},
        )
    return _signal(defn, ma, i, 0, 0.0, 0.0, "", {})


ALL_STYLES = (
    TradingStyle.SCALPING,
    TradingStyle.INTRADAY,
    TradingStyle.SHORT_HOLD,
    TradingStyle.LONG_HOLD,
)


class StrategyRegistry:
    """Registry of independent multi-family trading strategies with causal evaluators."""

    def __init__(self):
        self._strategies: Dict[str, Tuple[StrategyDefinition, Callable[[StrategyDefinition, CausalMarketArrays, int], StrategySignal]]] = {}
        self._register_defaults()

    def _register(self, defn: StrategyDefinition, fn: Callable[[StrategyDefinition, CausalMarketArrays, int], StrategySignal]) -> None:
        self._strategies[defn.strategy_id] = (defn, fn)

    def _register_defaults(self) -> None:
        specs: List[Tuple[StrategyDefinition, Callable[[StrategyDefinition, CausalMarketArrays, int], StrategySignal]]] = [
            (
                StrategyDefinition(
                    "TREND_PULLBACK_LONG", "Trend Pullback Long", StrategyFamily.TREND_FOLLOWING,
                    DirectionCapability.LONG_ONLY, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD, TradingStyle.LONG_HOLD),
                    ("TRENDING_EXPANSION", "BALANCED"),
                    "Bullish SMA20>SMA50 hierarchy with pullback reclaim above SMA20",
                    "Style barrier TP/SL or close below pullback low",
                    "Close < pullback low - 0.8 ATR",
                ),
                _eval_trend_pullback_long,
            ),
            (
                StrategyDefinition(
                    "TREND_CONTINUATION_SHORT", "Trend Continuation Short", StrategyFamily.TREND_FOLLOWING,
                    DirectionCapability.SHORT_ONLY, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD, TradingStyle.LONG_HOLD),
                    ("TRENDING_EXPANSION", "BALANCED", "TRANSITIONAL_REVERSAL"),
                    "Bearish SMA20<SMA50 with upper-wick rejection at SMA20 retest",
                    "Style barrier TP/SL or reclaim above rejection high",
                    "Close > rejection high + 0.7 ATR",
                ),
                _eval_trend_continuation_short,
            ),
            (
                StrategyDefinition(
                    "STRUCTURE_BOS_BREAKOUT_LONG", "Structure BOS Breakout Long", StrategyFamily.MARKET_STRUCTURE,
                    DirectionCapability.LONG_ONLY, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    ALL_STYLES,
                    ("TRENDING_EXPANSION", "BALANCED"),
                    "Causal close above 20-bar swing high with strong body displacement",
                    "Style barrier TP/SL or broken structure fail",
                    "Close drops back below broken 20-bar high",
                ),
                _eval_bos_breakout_long,
            ),
            (
                StrategyDefinition(
                    "STRUCTURE_CHOCH_RETEST_SHORT", "Structure CHOCH Breakdown Short", StrategyFamily.MARKET_STRUCTURE,
                    DirectionCapability.SHORT_ONLY, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    ALL_STYLES,
                    ("TRENDING_EXPANSION", "TRANSITIONAL_REVERSAL", "BALANCED"),
                    "Causal close below 20-bar swing low with bearish structure alignment",
                    "Style barrier TP/SL or reclaim above broken low",
                    "Close reclaims above broken swing low",
                ),
                _eval_choch_retest_short,
            ),
            (
                StrategyDefinition(
                    "SMC_LIQUIDITY_SWEEP_LONG", "SMC Sell-Side Liquidity Sweep Long", StrategyFamily.SMART_MONEY_CONCEPTS,
                    DirectionCapability.LONG_ONLY, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD),
                    ("TRANSITIONAL_REVERSAL", "BALANCED", "RANGE_COMPRESSION"),
                    "Sweep of 20-bar lows followed by strong lower-wick close reclaim",
                    "Style barrier TP/SL or sweep-low violation",
                    "Close below sweep wick low",
                ),
                _eval_smc_liquidity_sweep_long,
            ),
            (
                StrategyDefinition(
                    "SMC_LIQUIDITY_SWEEP_SHORT", "SMC Buy-Side Liquidity Sweep Short", StrategyFamily.SMART_MONEY_CONCEPTS,
                    DirectionCapability.SHORT_ONLY, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD),
                    ("TRANSITIONAL_REVERSAL", "BALANCED", "RANGE_COMPRESSION"),
                    "Sweep of 20-bar highs with asymmetric bearish FVG/body displacement",
                    "Style barrier TP/SL or sweep-high violation",
                    "Close above sweep wick high",
                ),
                _eval_smc_liquidity_sweep_short,
            ),
            (
                StrategyDefinition(
                    "COMPRESSION_BREAKOUT", "Volatility Compression Breakout", StrategyFamily.BREAKOUT,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    ALL_STYLES,
                    ("RANGE_COMPRESSION", "TRANSITIONAL_REVERSAL", "BALANCED"),
                    "Volatility compression (vol_ratio <= 0.92) transitioning into range expansion breakout",
                    "Style barrier TP/SL or failure back into SMA20",
                    "Close returns across SMA20",
                ),
                _eval_compression_breakout,
            ),
            (
                StrategyDefinition(
                    "FAILED_BREAKOUT_REVERSAL", "Failed Breakout Reversal", StrategyFamily.BREAKOUT,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD),
                    ("RANGE_COMPRESSION", "TRANSITIONAL_REVERSAL", "BALANCED"),
                    "Prior bar closes beyond 20-bar S/R and immediately fails back inside",
                    "Style barrier TP/SL or trap extreme re-breach",
                    "New close beyond failed breakout extreme",
                ),
                _eval_failed_breakout_reversal,
            ),
            (
                StrategyDefinition(
                    "MOMENTUM_ACCELERATION", "Momentum Impulse Acceleration", StrategyFamily.MOMENTUM,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD),
                    ("TRENDING_EXPANSION", "BALANCED"),
                    "Asymmetric body impulse >=0.70/-0.75 ATR aligned with 5-bar ROC",
                    "Style barrier TP/SL or reversal past impulse bar extreme",
                    "Break beyond entry impulse bar",
                ),
                _eval_momentum_acceleration,
            ),
            (
                StrategyDefinition(
                    "MOMENTUM_EXHAUSTION_REVERSAL", "Momentum Exhaustion Fade", StrategyFamily.MOMENTUM,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY),
                    ("TRANSITIONAL_REVERSAL", "BALANCED"),
                    "Z-score extremity >= |2.1| with >45% rejection wick",
                    "Style barrier TP/SL or climax extreme breach",
                    "Exceed climax bar extreme",
                ),
                _eval_momentum_exhaustion_reversal,
            ),
            (
                StrategyDefinition(
                    "MEAN_REVERSION_EXTREME", "Statistical Mean Reversion", StrategyFamily.MEAN_REVERSION,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD),
                    ("RANGE_COMPRESSION", "BALANCED"),
                    "Z-score deviation >= |1.9| with confirmation close (disabled in trending expansion)",
                    "Mean reversion toward SMA20 or hard stop",
                    "Continuation beyond statistical band",
                ),
                _eval_mean_reversion_extreme,
            ),
            (
                StrategyDefinition(
                    "RANGE_BOUNDARY_REJECTION", "Range Boundary Rejection", StrategyFamily.RANGE_TRADING,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY),
                    ("RANGE_COMPRESSION",),
                    "20-bar range extreme (<15% / >85%) rejection strictly in RANGE_COMPRESSION regime",
                    "Opposite range boundary or expansion breakout stop",
                    "Close breaks 20-bar range boundary",
                ),
                _eval_range_boundary_rejection,
            ),
            (
                StrategyDefinition(
                    "VOLATILITY_EXPANSION_BREAK", "Volatility Regime Transition Break", StrategyFamily.VOLATILITY_REGIME,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    ALL_STYLES,
                    ("TRENDING_EXPANSION", "TRANSITIONAL_REVERSAL"),
                    "ATR expansion vol_ratio >= 1.25 with high path efficiency >= 0.35",
                    "Style barrier TP/SL or SMA20 stall",
                    "Loss of expansion back through SMA20",
                ),
                _eval_volatility_expansion_break,
            ),
            (
                StrategyDefinition(
                    "LONDON_NY_SESSION_IMPULSE", "London/NY Session Transition Impulse", StrategyFamily.SESSION_AWARE,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD),
                    ("TRENDING_EXPANSION", "BALANCED", "TRANSITIONAL_REVERSAL"),
                    "UTC 07:00–16:59 liquidity session directional body impulse >= 0.55 ATR",
                    "Session close or style barrier",
                    "Impulse candle extreme breached",
                ),
                _eval_london_ny_session_impulse,
            ),
            (
                StrategyDefinition(
                    "XAUUSD_ASIAN_SWEEP_LONDON_RECLAIM", "XAUUSD Asian Sweep & London Reclaim", StrategyFamily.XAUUSD_SPECIFIC,
                    DirectionCapability.ASYMMETRIC, ("XAUUSD",),
                    (TradingStyle.SCALPING, TradingStyle.INTRADAY, TradingStyle.SHORT_HOLD),
                    ("TRANSITIONAL_REVERSAL", "BALANCED", "RANGE_COMPRESSION"),
                    "Gold-specific 07:00–15:59 UTC liquidity sweep reclaim; 21:00–22:59 UTC rollover blocked",
                    "Style barrier TP/SL prior to rollover",
                    "Sweep reclaim extreme breached",
                ),
                _eval_xauusd_asian_sweep_london_reclaim,
            ),
            (
                StrategyDefinition(
                    "INDEPENDENT_EXHAUSTION_SHORT", "Independent Asymmetric Short Breakdown", StrategyFamily.INDEPENDENT_SHORT,
                    DirectionCapability.SHORT_ONLY, ("XAUUSD", "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDJPY"),
                    ALL_STYLES,
                    ("TRENDING_EXPANSION", "TRANSITIONAL_REVERSAL", "BALANCED"),
                    "Dedicated short rule: upper-wick selling rejection below SMA20 + negative ROC1",
                    "Style barrier TP/SL or wick high stop",
                    "Close above rejection wick high + 0.45 ATR",
                ),
                _eval_independent_exhaustion_short,
            ),
        ]
        for defn, fn in specs:
            self._register(defn, fn)

    def list_definitions(
        self,
        style: Optional[TradingStyle] = None,
        instrument: Optional[str] = None,
    ) -> List[StrategyDefinition]:
        defs = []
        for defn, _ in self._strategies.values():
            if style is not None and style != TradingStyle.AUTO and style not in defn.compatible_styles:
                continue
            if instrument is not None and instrument.upper() not in defn.allowed_instruments:
                continue
            defs.append(defn)
        return defs

    def get_definition(self, strategy_id: str) -> StrategyDefinition:
        if strategy_id not in self._strategies:
            raise KeyError(f"Unknown strategy_id: {strategy_id}")
        return self._strategies[strategy_id][0]

    def evaluate_all_bars(
        self,
        bundle: EligibilityBundle,
        style: Optional[TradingStyle] = None,
        market_arrays: Optional[CausalMarketArrays] = None,
        include_short_horizon: bool = False,
        m1_bundle: Optional[EligibilityBundle] = None,
    ) -> Dict[str, List[StrategySignal]]:
        """
        Evaluates all compatible strategies across every bar in `bundle` strictly causally.
        Returns dict mapping `strategy_id -> List[StrategySignal]` (length == len(bundle)).
        """
        ma = market_arrays if market_arrays is not None else build_causal_market_arrays(
            bundle, m1_bundle=m1_bundle, short_horizon_enabled=include_short_horizon
        )
        sym = bundle.provenance.symbol.upper()
        selected = self.list_definitions(style=style, instrument=sym)

        outputs: Dict[str, List[StrategySignal]] = {}
        for defn in selected:
            _, fn = self._strategies[defn.strategy_id]
            signals: List[StrategySignal] = []
            for i in range(ma.n):
                sig = fn(defn, ma, i)
                # Adjust confidence slightly if 5m/10m micro intelligence confirms/conflicts
                # without letting short-horizon dictate higher-timeframe modes.
                if include_short_horizon and sig.is_entry and ma.short_horizon_dir[i] != 0:
                    if int(ma.short_horizon_dir[i]) == sig.direction:
                        adj_conf = _clip_conf(sig.raw_confidence + 0.05 * ma.short_horizon_conf[i])
                    else:
                        adj_conf = _clip_conf(sig.raw_confidence * 0.85)
                    sig = StrategySignal(
                        strategy_id=sig.strategy_id,
                        family=sig.family,
                        signal_bar=sig.signal_bar,
                        timestamp_utc=sig.timestamp_utc,
                        direction=sig.direction,
                        is_entry=sig.is_entry,
                        raw_confidence=adj_conf,
                        invalidation_price=sig.invalidation_price,
                        invalidation_reason=sig.invalidation_reason,
                        exit_logic=sig.exit_logic,
                        regime_at_signal=sig.regime_at_signal,
                        evidence={**sig.evidence, "short_horizon_dir": float(ma.short_horizon_dir[i])},
                    )
                signals.append(sig)
            outputs[defn.strategy_id] = signals
        return outputs
