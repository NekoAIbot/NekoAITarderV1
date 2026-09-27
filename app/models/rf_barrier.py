"""
Flux RF Barrier Champion Adapter — FLUX-RF-BARRIER-v1.0

Recovered frozen Random Forest model trained on EURUSD daily data with
price-only features (ret1, ret5) and a +0.5R/-1.0R asymmetric barrier target.

This is the RECOVERED CHAMPION model. The previously-active XGB regime model
(models/production/fx_regime_models.joblib) is preserved as a historical artifact
and is no longer the active champion for the trading signal path.

IMPORTANT: This module does NOT import pandas, numpy, or sklearn at import time.
All heavy dependencies are imported lazily inside functions, so the module can be
imported on systems where pandas is not available (e.g. Android Termux).
Only call predict() or load_model() where pandas + sklearn + joblib are installed
(Debian proot).
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Model identity
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RF_ARTIFACT_PATH = PROJECT_ROOT / "models" / "flux_rf_barrier_v1.0.joblib"

MODEL_ID = "FLUX-RF-BARRIER-v1.0"
MODEL_VERSION = "v1.0"
MODEL_TYPE = "RandomForestClassifier"
FROZEN_AT = "2026-09-20"
CHAMPION_STATUS = "RECOVERED — active Flux champion"
XGB_PRESERVED_STATUS = "PRESERVED — historical/research artifact"

SUPPORTED_SYMBOLS = ["EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "XAUUSD"]

# Feature contract (EXACT — matches frozen_model_config.json)
FEATURE_COLUMNS = ["ret1", "ret5"]

# Probability threshold (EXACT — matches frozen_model_config.json)
PROB_THRESHOLD = 0.55

# Barrier / R definitions (EXACT — matches training code + EXP-093/097)
TP_MULT = 0.5   # +0.5R take-profit
SL_MULT = 1.0   # -1.0R stop-loss
HOLD_BARS = 3   # holding window in bars
ATR_PERIOD = 14
SMA_PERIOD = 50

# ATR computation: rolling(14).mean() of True Range, shifted by 1
# This is the lookahead-protected R definition from the research code.

# Trend filter: close > SMA50 → LONG eligible
# The research was LONG-oriented; the config mentions shorts but the
# frozen model was trained on +0.5R/-1R barrier (long-direction target).


# ---------------------------------------------------------------------------
# Lazy model state
# ---------------------------------------------------------------------------

_bundle: Optional[Dict[str, Any]] = None
_models: Dict[str, Any] = {}  # symbol -> RandomForestClassifier
_bundle_loaded = False


def _load_bundle() -> bool:
    """Load the RF barrier model artifact lazily.

    Returns True on success, False if the artifact cannot be loaded.
    """
    global _bundle, _models, _bundle_loaded
    if _bundle_loaded:
        return True
    if not RF_ARTIFACT_PATH.exists():
        return False
    import joblib  # lazy
    try:
        _bundle = joblib.load(RF_ARTIFACT_PATH)
    except Exception:
        return False

    raw_models = _bundle.get("models", {})
    for sym, model in raw_models.items():
        _models[sym] = model

    _bundle_loaded = True
    return True


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------

def _compute_true_range(high, low, close_prev):
    """True Range for a single bar."""
    return max(
        high - low,
        abs(high - close_prev),
        abs(low - close_prev),
    )


def build_features_and_context(df) -> Dict[str, Any]:
    """Build RF features (ret1, ret5) and inference context from daily OHLC.

    Args:
        df: pandas DataFrame with columns ['open', 'high', 'low', 'close'],
            indexed by datetime. Must have >= 55 rows (SMA50 + ret5 + buffer).

    Returns:
        dict with keys:
            - 'features': numpy array of shape (1, 2) with [ret1, ret5]
            - 'ret1': float
            - 'ret5': float
            - 'close': float (current close)
            - 'sma50': float
            - 'atr': float (ATR(14).shift(1) — lookahead-protected)
            - 'trend_pass': bool (close > SMA50)
            - 'timestamp': datetime of the last bar
            - 'valid': bool (whether all inputs are valid)
    """
    import pandas as pd  # lazy
    import numpy as np  # lazy

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Need enough history: SMA50 + ret5 + ATR(14) shift(1) = 55 bars minimum
    if len(df) < 55:
        return {"valid": False, "reason": "insufficient_data"}

    # Features: ret1, ret5
    ret1 = close.iloc[-1] / close.iloc[-2] - 1.0
    ret5 = close.iloc[-1] / close.iloc[-6] - 1.0

    if np.isnan(ret1) or np.isnan(ret5):
        return {"valid": False, "reason": "nan_features"}

    # SMA50
    sma50 = close.iloc[-50:].mean()

    if np.isnan(sma50):
        return {"valid": False, "reason": "nan_sma50"}

    # ATR(14).shift(1) — lookahead protected
    # True Range for bars [-15 .. -2] (need 14 TR values ending at bar -2,
    # because shift(1) moves ATR from bar i to bar i+1)
    # ATR[i] uses TR from bars [i-13 .. i]. shift(1) means we use ATR[-2]
    # which uses TR from bars [-15 .. -2].
    tr_values = []
    for k in range(-15, -1):  # bars -15 to -2 (14 values)
        h = high.iloc[k]
        l = low.iloc[k]
        cp = close.iloc[k - 1]
        tr_values.append(_compute_true_range(h, l, cp))
    atr = sum(tr_values) / len(tr_values)

    if np.isnan(atr) or atr <= 0:
        return {"valid": False, "reason": "invalid_atr"}

    current_close = close.iloc[-1]
    trend_pass = current_close > sma50

    return {
        "valid": True,
        "features": np.array([[ret1, ret5]], dtype=np.float64),
        "ret1": float(ret1),
        "ret5": float(ret5),
        "close": float(current_close),
        "sma50": float(sma50),
        "atr": float(atr),
        "trend_pass": bool(trend_pass),
        "timestamp": df.index[-1],
    }


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

@dataclass
class RFBarrierPrediction:
    """Result of RF barrier model inference for a single symbol/bar."""

    model_id: str = MODEL_ID
    model_version: str = MODEL_VERSION
    symbol: str = ""
    timestamp: Any = None
    ret1: float = 0.0
    ret5: float = 0.0
    probability_barrier: float = 0.0  # P(+0.5R hit first)
    probability_fail: float = 0.0      # P(-1.0R or neither)
    sma50: float = 0.0
    current_price: float = 0.0
    atr: float = 0.0
    trend_pass: bool = False
    threshold: float = PROB_THRESHOLD
    eligible: bool = False  # trend filter + probability threshold met
    eligible_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "symbol": self.symbol,
            "timestamp": str(self.timestamp) if self.timestamp is not None else None,
            "ret1": self.ret1,
            "ret5": self.ret5,
            "probability_barrier": self.probability_barrier,
            "probability_fail": self.probability_fail,
            "sma50": self.sma50,
            "current_price": self.current_price,
            "atr": self.atr,
            "trend_pass": self.trend_pass,
            "threshold": self.threshold,
            "eligible": self.eligible,
            "eligible_reason": self.eligible_reason,
        }


def predict_symbol(symbol: str, df) -> Optional[RFBarrierPrediction]:
    """Run RF barrier model inference for a single symbol.

    Args:
        symbol: one of SUPPORTED_SYMBOLS
        df: pandas DataFrame with daily OHLC (open, high, low, close),
            indexed by datetime. Must have >= 55 rows.

    Returns:
        RFBarrierPrediction if inference succeeded, None on unrecoverable error.
    """
    import pandas as pd  # lazy
    if symbol not in SUPPORTED_SYMBOLS:
        pred = RFBarrierPrediction(symbol=symbol)
        pred.eligible_reason = f"rejected: unsupported_symbol_{symbol}"
        return pred

    if df is None or not isinstance(df, pd.DataFrame) or len(df) < 55:
        pred = RFBarrierPrediction(symbol=symbol)
        pred.eligible_reason = "rejected: insufficient_data"
        return pred

    if not _load_bundle():
        pred = RFBarrierPrediction(symbol=symbol)
        pred.eligible_reason = "rejected: model_artifact_not_loaded"
        return pred

    model = _models.get(symbol)
    if model is None:
        pred = RFBarrierPrediction(symbol=symbol)
        pred.eligible_reason = f"rejected: no_model_for_symbol_{symbol}"
        return pred

    import numpy as np  # lazy
    ctx = build_features_and_context(df)
    if not ctx["valid"]:
        pred = RFBarrierPrediction(symbol=symbol)
        pred.eligible_reason = f"rejected: {ctx.get('reason', 'unknown')}"
        return pred

    X = ctx["features"]
    proba = model.predict_proba(X)[0]
    # classes_ is sorted: [0, 1] → index 1 = P(class=1) = P(+0.5R)
    prob_barrier = float(proba[1])
    prob_fail = float(proba[0])

    eligible = False
    reason_parts = []

    # Trend filter
    if not ctx["trend_pass"]:
        reason_parts.append("trend_filter_fail (close <= SMA50)")
    else:
        reason_parts.append("trend_filter_pass")

    # Probability threshold
    if prob_barrier > PROB_THRESHOLD:
        reason_parts.append(f"prob_{prob_barrier:.4f}_above_{PROB_THRESHOLD}")
        if ctx["trend_pass"]:
            eligible = True
    else:
        reason_parts.append(f"prob_{prob_barrier:.4f}_below_{PROB_THRESHOLD}")

    pred = RFBarrierPrediction(
        symbol=symbol,
        timestamp=ctx["timestamp"],
        ret1=ctx["ret1"],
        ret5=ctx["ret5"],
        probability_barrier=prob_barrier,
        probability_fail=prob_fail,
        sma50=ctx["sma50"],
        current_price=ctx["close"],
        atr=ctx["atr"],
        trend_pass=ctx["trend_pass"],
        eligible=eligible,
        eligible_reason="; ".join(reason_parts),
    )
    return pred


def predict_all(df_by_symbol: Dict[str, Any]) -> Dict[str, RFBarrierPrediction]:
    """Run inference across all supported symbols.

    Args:
        df_by_symbol: dict mapping symbol -> daily OHLC DataFrame.

    Returns:
        dict mapping symbol -> RFBarrierPrediction (including rejected ones).
    """
    results = {}
    for symbol in SUPPORTED_SYMBOLS:
        df = df_by_symbol.get(symbol)
        if df is None or len(df) < 55:
            pred = RFBarrierPrediction(symbol=symbol)
            pred.eligible_reason = "rejected: no_data_or_insufficient_history"
            results[symbol] = pred
        else:
            results[symbol] = predict_symbol(symbol, df)
    return results


# ---------------------------------------------------------------------------
# Trade levels (R-based, from research contract)
# ---------------------------------------------------------------------------

@dataclass
class RBasedTradeLevels:
    """SL/TP levels computed from the historical R definition.

    R = ATR(14).shift(1) — the exact lookahead-protected ATR from the research.
    TP = Entry + 0.5 * R
    SL = Entry - 1.0 * R
    """

    entry: float
    tp: float
    sl: float
    r_value: float  # ATR value used
    tp_mult: float = TP_MULT
    sl_mult: float = SL_MULT

    def to_dict(self) -> dict:
        return {
            "entry": self.entry,
            "tp": self.tp,
            "sl": self.sl,
            "r_value": self.r_value,
            "tp_mult": self.tp_mult,
            "sl_mult": self.sl_mult,
            "note": "PAPER/MANUAL — not executed",
        }


def compute_trade_levels(
    current_price: float,
    atr: float,
    tp_mult: float = TP_MULT,
    sl_mult: float = SL_MULT,
) -> RBasedTradeLevels:
    """Compute +0.5R / -1.0R trade levels from the research R definition.

    Args:
        current_price: reference executable price (entry)
        atr: ATR(14).shift(1) value
        tp_mult: TP multiple of R (default 0.5)
        sl_mult: SL multiple of R (default 1.0)

    Returns:
        RBasedTradeLevels with entry, tp, sl, r_value.
    """
    if atr <= 0 or np.isnan(atr):
        raise ValueError(f"Invalid ATR: {atr}")
    r = atr
    tp = current_price + r * tp_mult
    sl = current_price - r * sl_mult
    return RBasedTradeLevels(
        entry=current_price,
        tp=tp,
        sl=sl,
        r_value=r,
        tp_mult=tp_mult,
        sl_mult=sl_mult,
    )


# Convenience import for the compute_trade_levels function
import numpy as np  # noqa: E402 (needed by compute_trade_levels)


# ---------------------------------------------------------------------------
# Model metadata
# ---------------------------------------------------------------------------

def get_model_id() -> str:
    return MODEL_ID


def get_model_version() -> str:
    return MODEL_VERSION


def get_artifact_path() -> Path:
    return RF_ARTIFACT_PATH


def get_supported_symbols() -> List[str]:
    return list(SUPPORTED_SYMBOLS)


def is_champion() -> bool:
    return True


def get_model_description() -> str:
    return (
        f"{MODEL_ID} ({MODEL_TYPE}) — "
        f"Recovered frozen champion. "
        f"Features: {FEATURE_COLUMNS}. "
        f"Target: +0.5R/-1.0R barrier outcome. "
        f"Threshold: P > {PROB_THRESHOLD}. "
        f"Trend filter: close > SMA{SMA_PERIOD}. "
        f"R = ATR({ATR_PERIOD}).shift(1)."
    )


# ---------------------------------------------------------------------------
# XGB preservation note
# ---------------------------------------------------------------------------

XGB_ARTIFACT_PATH = PROJECT_ROOT / "models" / "production" / "fx_regime_models.joblib"
XGB_STATUS_NOTE = (
    f"XGB regime model preserved at: {XGB_ARTIFACT_PATH}\n"
    f"Status: {XGB_PRESERVED_STATUS}\n"
    f"The XGB model is NOT the active champion. "
    f"The RF Barrier v1.0 model is the active Flux champion."
)
