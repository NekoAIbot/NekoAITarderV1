"""
FLUX V2 — Causal Feature Engineering Pipeline
==============================================
Generates a rich, economically grounded, strictly causal feature space for quantitative trading.
Designed to prevent lookahead leakage, revision leakage, and redundant multicollinearity.

Categories:
1. Price and Momentum (multi-horizon returns, acceleration, trend persistence).
2. Volatility and Risk (multi-horizon ATR, realized volatility, volatility expansion/compression).
3. Trend and Market Structure (EMA/SMA alignment, distance to swing highs/lows).
4. Microstructure Proxies (price efficiency, wick ratios, gap dynamics).
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scripts.v2.eligibility_enforcer import (
    EligibilityBundle,
    EligibilityEnforcer,
    EligibilityViolationError,
    SourceProvenance,
)


@dataclass
class FeatureDefinition:
    name: str
    category: str
    description: str
    formula: str


class CausalFeaturePipeline:
    """
    Computes strictly causal, lookahead-free features for time-series forecasting.
    Works natively on standard list/dict series or Pandas DataFrames.
    """

    def __init__(self):
        self.feature_definitions = [
            # Price and Momentum
            FeatureDefinition("ret_1", "Price/Momentum", "1-bar percentage return", "(C[i] - C[i-1]) / C[i-1]"),
            FeatureDefinition("ret_3", "Price/Momentum", "3-bar percentage return", "(C[i] - C[i-3]) / C[i-3]"),
            FeatureDefinition("ret_5", "Price/Momentum", "5-bar percentage return", "(C[i] - C[i-5]) / C[i-5]"),
            FeatureDefinition("ret_10", "Price/Momentum", "10-bar percentage return", "(C[i] - C[i-10]) / C[i-10]"),
            FeatureDefinition("ret_21", "Price/Momentum", "21-bar percentage return", "(C[i] - C[i-21]) / C[i-21]"),
            FeatureDefinition("accel_3", "Price/Momentum", "Return acceleration", "ret_1[i] - ret_1[i-2]"),
            FeatureDefinition("trend_persist_5", "Price/Momentum", "Count of positive return bars in last 5", "sum(ret_1 > 0) / 5"),
            FeatureDefinition("breakout_20", "Price/Momentum", "Position in 20-bar channel", "(C[i] - min20) / (max20 - min20)"),
            
            # Volatility and Risk
            FeatureDefinition("atr_7", "Volatility/Risk", "7-bar causal ATR normalized by Close", "ATR7[i-1] / C[i]"),
            FeatureDefinition("atr_14", "Volatility/Risk", "14-bar causal ATR normalized by Close", "ATR14[i-1] / C[i]"),
            FeatureDefinition("atr_28", "Volatility/Risk", "28-bar causal ATR normalized by Close", "ATR28[i-1] / C[i]"),
            FeatureDefinition("vol_regime", "Volatility/Risk", "Volatility expansion ratio", "ATR7[i-1] / ATR28[i-1]"),
            FeatureDefinition("norm_range", "Volatility/Risk", "Normalized bar range", "(H[i] - L[i]) / C[i]"),
            FeatureDefinition("gap_atr", "Volatility/Risk", "Open gap relative to 14-bar ATR", "(O[i] - C[i-1]) / ATR14[i-1]"),
            
            # Trend and Market Structure
            FeatureDefinition("dist_sma_20", "Trend/Structure", "Distance to 20-bar SMA", "(C[i] / SMA20[i]) - 1.0"),
            FeatureDefinition("dist_sma_50", "Trend/Structure", "Distance to 50-bar SMA", "(C[i] / SMA50[i]) - 1.0"),
            FeatureDefinition("dist_sma_200", "Trend/Structure", "Distance to 200-bar SMA", "(C[i] / SMA200[i]) - 1.0"),
            FeatureDefinition("trend_regime", "Trend/Structure", "Moving average hierarchy", "1 if SMA20 > SMA50 > SMA200 else -1 if SMA20 < SMA50 < SMA200 else 0"),
            
            # Microstructure Proxies
            FeatureDefinition("efficiency_ratio", "Microstructure", "Kaufman-style bar efficiency", "abs(C[i] - O[i]) / (H[i] - L[i] + eps)"),
            FeatureDefinition("upper_wick_ratio", "Microstructure", "Selling pressure wick", "(H[i] - max(O[i], C[i])) / (H[i] - L[i] + eps)"),
            FeatureDefinition("lower_wick_ratio", "Microstructure", "Buying support wick", "(min(O[i], C[i]) - L[i]) / (H[i] - L[i] + eps)"),
        ]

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

    def compute_features(
        self,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        warmup_bars: int = 200,
        timestamps: Optional[Sequence[Any]] = None,
        eligibility_mask: Optional[Sequence[bool]] = None,
        discontinuity_mask: Optional[Sequence[bool]] = None,
        max_gap_seconds: Optional[int] = None,
        strict_eligibility: bool = True,
        provenance: Optional[SourceProvenance] = None,
        require_provenance: bool = False,
    ) -> Tuple[List[str], List[List[float]], List[int]]:
        """
        Extracts feature matrix from OHLC series while invalidating lookbacks across
        ineligible regimes or missing-data discontinuities.
        Fails closed unless valid UTC timestamps, eligibility_mask, and discontinuity_mask
        (plus provenance when require_provenance=True) are supplied.
        """
        if not strict_eligibility:
            raise EligibilityViolationError(
                "strict_eligibility cannot be disabled on compute_features; "
                "use compute_features_unvalidated_math_only strictly for isolated synthetic math."
            )
        if timestamps is None or eligibility_mask is None or discontinuity_mask is None:
            raise EligibilityViolationError(
                "strict_eligibility=True requires explicit UTC timestamps, eligibility_mask, "
                "and discontinuity_mask (or call compute_features_from_bundle)."
            )
        return self._compute_features_impl(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            warmup_bars=warmup_bars,
            timestamps=timestamps,
            eligibility_mask=eligibility_mask,
            discontinuity_mask=discontinuity_mask,
            max_gap_seconds=max_gap_seconds,
            provenance=provenance,
            require_provenance=require_provenance,
        )

    def _compute_features_impl(
        self,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        warmup_bars: int = 200,
        timestamps: Optional[Sequence[Any]] = None,
        eligibility_mask: Optional[Sequence[bool]] = None,
        discontinuity_mask: Optional[Sequence[bool]] = None,
        max_gap_seconds: Optional[int] = None,
        provenance: Optional[SourceProvenance] = None,
        require_provenance: bool = False,
    ) -> Tuple[List[str], List[List[float]], List[int]]:
        """Internal feature extraction kernel shared by strict research callers and isolated math utility."""
        if provenance is not None or require_provenance:
            EligibilityEnforcer.validate_provenance(provenance)

        n = len(closes)
        feature_names = [f.name for f in self.feature_definitions]
        feature_matrix: List[List[float]] = []
        valid_indices: List[int] = []

        if n <= warmup_bars:
            return feature_names, feature_matrix, valid_indices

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
            if max_gap_seconds is not None:
                for i in range(1, n):
                    if (ts_epochs[i] - ts_epochs[i - 1]) > max_gap_seconds:
                        disc[i] = True
            # Multi-bar exclusions (>2 bars) must always force a segment reset upon re-entry
            excl_run = 0
            for i in range(n):
                if not elig[i]:
                    excl_run += 1
                else:
                    if excl_run > 2:
                        disc[i] = True
                    excl_run = 0

        # Precompute True Range on eligible bars (bridges isolated non-trading holiday/Sunday
        # exclusions cleanly using last_elig_idx when disc[i] is False, while resetting on disc[i]).
        tr = [0.0] * n
        last_elig_idx = -1
        for i in range(n):
            if not elig[i]:
                tr[i] = float("nan")
                continue
            if last_elig_idx < 0 or disc[i]:
                tr[i] = highs[i] - lows[i]
            else:
                prev_c = closes[last_elig_idx]
                hl = highs[i] - lows[i]
                hc = abs(highs[i] - prev_c)
                lc = abs(lows[i] - prev_c)
                tr[i] = max(hl, hc, lc)
            last_elig_idx = i

        # Segment-aware Simple Moving Average over eligible bars, resetting strictly on discontinuities
        def segment_rolling_sma(series: List[float], window: int) -> List[float]:
            res = [float("nan")] * n
            seg_buf: List[float] = []
            seg_sum = 0.0
            for i in range(n):
                if not elig[i]:
                    continue
                if disc[i] or math.isnan(series[i]):
                    seg_buf.clear()
                    seg_sum = 0.0
                    if math.isnan(series[i]):
                        continue
                seg_buf.append(series[i])
                seg_sum += series[i]
                if len(seg_buf) > window:
                    seg_sum -= seg_buf.pop(0)
                if len(seg_buf) == window:
                    res[i] = seg_sum / window
            return res

        sma_20 = segment_rolling_sma(list(closes), 20)
        sma_50 = segment_rolling_sma(list(closes), 50)
        sma_200 = segment_rolling_sma(list(closes), 200)

        atr_7_raw = segment_rolling_sma(tr, 7)
        atr_14_raw = segment_rolling_sma(tr, 14)
        atr_28_raw = segment_rolling_sma(tr, 28)

        eps = 1e-8
        seg_elig_indices: List[int] = []

        for i in range(n):
            if not elig[i]:
                continue
            if disc[i]:
                seg_elig_indices.clear()
            seg_elig_indices.append(i)
            contiguous_run = len(seg_elig_indices)

            # Require strict contiguous warmup (+1 ensures shifted ATR/prev close sit inside segment)
            if contiguous_run <= warmup_bars or contiguous_run <= 21 or i < warmup_bars:
                continue

            i_prev1 = seg_elig_indices[-2]
            i_prev2 = seg_elig_indices[-3]
            i_prev3 = seg_elig_indices[-4]
            i_prev5 = seg_elig_indices[-6]
            i_prev10 = seg_elig_indices[-11]
            i_prev21 = seg_elig_indices[-22]

            atr7_prev = atr_7_raw[i_prev1]
            atr14_prev = atr_14_raw[i_prev1]
            atr28_prev = atr_28_raw[i_prev1]
            if any(math.isnan(x) for x in (atr7_prev, atr14_prev, atr28_prev, sma_20[i], sma_50[i], sma_200[i])):
                continue

            c_i = float(closes[i])
            o_i = float(opens[i])
            h_i = float(highs[i])
            l_i = float(lows[i])

            # Price/Momentum strictly using in-segment eligible bars
            ret_1 = (c_i - closes[i_prev1]) / closes[i_prev1]
            ret_3 = (c_i - closes[i_prev3]) / closes[i_prev3]
            ret_5 = (c_i - closes[i_prev5]) / closes[i_prev5]
            ret_10 = (c_i - closes[i_prev10]) / closes[i_prev10]
            ret_21 = (c_i - closes[i_prev21]) / closes[i_prev21]

            ret_1_prev2 = (closes[i_prev2] - closes[i_prev3]) / closes[i_prev3]
            accel_3 = ret_1 - ret_1_prev2

            last5_pairs = zip(seg_elig_indices[-5:], seg_elig_indices[-6:-1])
            trend_persist_5 = sum(1.0 for cur_k, prv_k in last5_pairs if closes[cur_k] > closes[prv_k]) / 5.0

            win20_idx = seg_elig_indices[-20:]
            max_20 = max(highs[k] for k in win20_idx)
            min_20 = min(lows[k] for k in win20_idx)
            breakout_20 = (c_i - min_20) / (max_20 - min_20 + eps)

            # Volatility/Risk — Causal shift: uses atr from previous eligible in-segment bar
            atr_7 = atr7_prev / c_i
            atr_14 = atr14_prev / c_i
            atr_28 = atr28_prev / c_i
            vol_regime = atr7_prev / (atr28_prev + eps)

            norm_range = (h_i - l_i) / c_i
            gap_atr = (o_i - closes[i_prev1]) / (atr14_prev + eps)

            # Trend/Structure
            dist_sma_20 = (c_i / sma_20[i]) - 1.0
            dist_sma_50 = (c_i / sma_50[i]) - 1.0
            dist_sma_200 = (c_i / sma_200[i]) - 1.0

            if sma_20[i] > sma_50[i] > sma_200[i]:
                trend_regime = 1.0
            elif sma_20[i] < sma_50[i] < sma_200[i]:
                trend_regime = -1.0
            else:
                trend_regime = 0.0

            # Microstructure Proxies
            bar_range = (h_i - l_i) + eps
            efficiency_ratio = abs(c_i - o_i) / bar_range
            upper_wick_ratio = (h_i - max(o_i, c_i)) / bar_range
            lower_wick_ratio = (min(o_i, c_i) - l_i) / bar_range

            row = [
                ret_1, ret_3, ret_5, ret_10, ret_21, accel_3, trend_persist_5, breakout_20,
                atr_7, atr_14, atr_28, vol_regime, norm_range, gap_atr,
                dist_sma_20, dist_sma_50, dist_sma_200, trend_regime,
                efficiency_ratio, upper_wick_ratio, lower_wick_ratio
            ]

            feature_matrix.append(row)
            valid_indices.append(i)

        return feature_names, feature_matrix, valid_indices

    def compute_features_from_bundle(
        self,
        bundle: EligibilityBundle,
        warmup_bars: int = 200,
    ) -> Tuple[List[str], List[List[float]], List[int]]:
        """Extracts features directly from an EligibilityBundle with strict provenance & mask enforcement."""
        if bundle is None or not isinstance(bundle, EligibilityBundle):
            raise EligibilityViolationError("compute_features_from_bundle requires a valid EligibilityBundle.")
        EligibilityEnforcer.validate_provenance(bundle.provenance)
        return self.compute_features(
            opens=bundle.opens,
            highs=bundle.highs,
            lows=bundle.lows,
            closes=bundle.closes,
            warmup_bars=warmup_bars,
            timestamps=bundle.timestamps_utc,
            eligibility_mask=bundle.is_eligible,
            discontinuity_mask=bundle.is_discontinuity,
            strict_eligibility=True,
            provenance=bundle.provenance,
            require_provenance=True,
        )

    def compute_features_unvalidated_math_only(
        self,
        opens: Sequence[float],
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
        warmup_bars: int = 200,
    ) -> Tuple[List[str], List[List[float]], List[int]]:
        """
        Explicitly separated low-level pure-math kernel for isolated synthetic unit arithmetic ONLY.
        Not an authorized research path and must never be fed historical market series or training runs.
        """
        n = len(closes)
        return self._compute_features_impl(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            warmup_bars=warmup_bars,
            timestamps=None,
            eligibility_mask=[True] * n,
            discontinuity_mask=[False] * n,
            provenance=None,
            require_provenance=False,
        )
