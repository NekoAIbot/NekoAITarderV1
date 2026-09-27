# app/models/ai_model.py
"""Production regime-aware XGBRegressor model for Flux.

Loads models/production/fx_regime_models.joblib and uses the canonical
19-feature pipeline from features.py for both training and inference.

This replaces the deprecated MomentumModel (XGBClassifier, wrong features).

IMPORTANT: This module does NOT import pandas, numpy, or sklearn at import
time.  All heavy dependencies are imported lazily inside functions, so the
module can be imported on systems where pandas is not available (e.g. Android
Termux).  Only call predict_symbol() or get_regime_models() where pandas +
sklearn + xgboost are installed (Debian proot).
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# Model identity
# ---------------------------------------------------------------------------

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

# The production model bundle lives at models/production/fx_regime_models.joblib
# Resolve from project root (same convention as trading.py)
import sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parent.parent.parent
_BUNDLE_PATH = _PROJECT_ROOT / "models" / "production" / "fx_regime_models.joblib"

# Lazy placeholders — set when bundle is loaded
_bundle = None
_models: dict = {}
_bundle_features: list = []
_model_id = "fx_regime_models"
_model_version = "unknown"
_bundle_loaded = False


def _load_bundle():
    """Load the production model bundle lazily.

    On first call, loads the joblib bundle from disk and extracts
    regime-specific models, feature list, and metadata.

    Returns the regime→model dict on success, False if the bundle
    cannot be loaded, or the already-loaded dict if already cached.
    """
    global _bundle, _models, _bundle_features, _model_id, _model_version, _bundle_loaded
    if _bundle_loaded:
        return _models
    if not _BUNDLE_PATH.exists():
        return False
    import joblib
    try:
        _bundle = joblib.load(_BUNDLE_PATH)
    except Exception:
        return False

    # Bundle structure: {"models": {regime_int: Pipeline}, "features": [...], ...}
    raw_models = _bundle.get("models", {})
    _models = {}
    for k, m in raw_models.items():
        try:
            rk = int(k)
        except Exception:
            rk = k
        _models[rk] = m

    _bundle_features = _bundle.get("features", [])
    _model_id = _bundle.get("model_id", "fx_regime_models")
    _model_version = _bundle.get("version", "unknown")
    _bundle_loaded = True
    return _models


# ---------------------------------------------------------------------------
# Prediction object — dataclass with runtime-resolved defaults
# ---------------------------------------------------------------------------

_FEATURE_NAMES = None  # resolved lazily on first use


def _get_feature_names():
    """Return canonical 19 feature names, loading features.py if needed."""
    global _FEATURE_NAMES
    if _FEATURE_NAMES is not None:
        return _FEATURE_NAMES
    from app.models.features import FEATURE_NAMES as _FN
    _FEATURE_NAMES = list(_FN)
    return _FEATURE_NAMES


@dataclass
class Prediction:
    """Structured model prediction for one symbol at one timestamp.

    This is NOT a trade signal — it is a raw model output that must be
    processed by the opportunity/strategy layer before any execution decision.
    """

    symbol: str
    timestamp: datetime
    regime: int
    predicted_return: float
    model_id: str = ""
    model_version: str = ""
    model_artifact: str = ""
    feature_schema: str = "fx_regime_19v1"
    feature_names: list[str] = field(default_factory=lambda: _get_feature_names())
    feature_valid: bool = True
    sufficient_history: bool = True
    raw_features: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        """Resolve model_id/model_version/artifact from bundle if not set."""
        if not self.model_id:
            self.model_id = _model_id
        if not self.model_version:
            self.model_version = _model_version
        if not self.model_artifact:
            self.model_artifact = str(_BUNDLE_PATH)

    @property
    def is_positive(self) -> bool:
        """True if predicted_return > 0 (upward bias)."""
        return self.predicted_return > 0

    @property
    def magnitude(self) -> float:
        """Absolute predicted return magnitude."""
        return abs(self.predicted_return)


# ---------------------------------------------------------------------------
# Public API — module-level functions (lazy, no heavy imports at module level)
# ---------------------------------------------------------------------------

def get_model_id() -> str:
    """Return the production model identifier."""
    _load_bundle()
    return _model_id


def get_model_version() -> str:
    """Return the production model version string."""
    _load_bundle()
    return _model_version


def get_bundle_path() -> Path:
    """Return the path to the production model bundle."""
    return _BUNDLE_PATH


def get_regime_models() -> dict[int, Any]:
    """Return the dict of regime → model from the production bundle.

    Models are the raw sklearn Pipeline objects (XGBRegressor inside).
    Returns {} if the bundle cannot be loaded (e.g. pandas/sklearn missing).
    """
    result = _load_bundle()
    if result is False:
        return {}
    return _models


def predict_symbol(
    symbol: str,
    df,  # pd.DataFrame
    panel_features=None,  # pd.DataFrame | None
) -> Prediction:
    """Run production model inference for one symbol.

    Args:
        symbol: Trading symbol (e.g. "EURUSD").
        df: OHLCV DataFrame with DatetimeIndex (single symbol).
        panel_features: Optional pre-computed panel features. If None,
            features are computed from df alone (cs_momentum will be NaN
            and the prediction may be less accurate).

    Returns:
        Prediction object with model output and metadata.

    Raises:
        ValueError: if data is insufficient or features are invalid.
        RuntimeError: if the model bundle cannot be loaded or no regime
            model matches the detected regime.
    """
    import numpy as np
    import pandas as pd

    result = _load_bundle()
    if result is False:
        raise RuntimeError(
            f"Production model bundle not available at {_BUNDLE_PATH}. "
            f"Model ID: {_model_id}, version: {_model_version}"
        )
    if not _models:
        raise RuntimeError(
            f"No regime models found in bundle at {_BUNDLE_PATH}. "
            f"Model ID: {_model_id}, version: {_model_version}"
        )

    # Import features lazily inside the function (features.py already defers pandas)
    from app.models.features import build_features, detect_regime, FEATURE_NAMES, validate_features

    # Validate input
    if df is None or df.empty:
        raise ValueError(f"No data for symbol {symbol}")

    # Build features
    if panel_features is not None:
        # Use pre-computed panel — extract this symbol's row
        sym_rows = panel_features[panel_features.get("symbol", "") == symbol]
        if sym_rows.empty:
            raise ValueError(f"Symbol {symbol} not found in panel_features")
        feats = sym_rows.iloc[-1:]
    else:
        feats = build_features(df)
        # cs_momentum will be NaN — caller should provide panel for accuracy

    # Validate features
    ok, missing, reason = validate_features(feats)
    if not ok:
        raise ValueError(f"Feature validation failed for {symbol}: {reason}")

    # Detect regime
    try:
        regime = detect_regime(df)
    except ValueError as e:
        raise ValueError(f"Regime detection failed for {symbol}: {e}")

    # Select regime model
    if regime not in _models:
        raise ValueError(
            f"No model for regime {regime}. Available regimes: {sorted(_models.keys())}"
        )

    model = _models[regime]

    # Extract feature vector in the correct order
    feature_cols = [c for c in feats.columns if c in FEATURE_NAMES]
    missing_feats = [f for f in FEATURE_NAMES if f not in feature_cols]
    if missing_feats:
        raise ValueError(
            f"Missing features for prediction: {missing_feats}. "
            f"Available: {list(feats.columns)}"
        )

    X = feats[FEATURE_NAMES].iloc[[-1]]

    # Check for NaN/inf
    if not np.isfinite(X.values).all():
        raise ValueError(
            f"Non-finite features for {symbol}. "
            f"Features with issues: {list(X.columns[~np.isfinite(X.values).all(axis=0)])}"
        )

    # Predict (XGBRegressor — returns predicted forward return, NOT probability)
    try:
        pred = float(model.predict(X)[0])
    except Exception as e:
        raise RuntimeError(f"Model prediction failed for {symbol}: {e}")

    # Build raw feature snapshot
    raw_feats = {}
    for col in FEATURE_NAMES:
        val = feats[col].iloc[-1]
        raw_feats[col] = float(val) if pd.notna(val) else None

    return Prediction(
        symbol=symbol,
        timestamp=datetime.now(timezone.utc),
        regime=regime,
        predicted_return=pred,
        model_id=_model_id,
        model_version=_model_version,
        model_artifact=str(_BUNDLE_PATH),
        feature_schema="fx_regime_19v1",
        feature_names=list(FEATURE_NAMES),
        feature_valid=True,
        sufficient_history=True,
        raw_features=raw_feats,
    )


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------

__all__ = [
    "Prediction",
    "get_model_id",
    "get_model_version",
    "get_bundle_path",
    "get_regime_models",
    "predict_symbol",
]
