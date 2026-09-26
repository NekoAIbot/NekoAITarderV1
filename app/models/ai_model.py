# app/models/ai_model.py
"""Production regime-aware XGBRegressor model for Flux.

Loads models/production/fx_regime_models.joblib and uses the canonical
19-feature pipeline from features.py for both training and inference.

This replaces the deprecated MomentumModel (XGBClassifier, wrong features).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from app.models.features import (
    FEATURE_NAMES,
    RAW_FEATURES,
    build_features,
    build_panel,
    detect_regime,
    model_features_from_panel,
    validate_features,
)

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

import joblib

_bundle = None
_models = {}
_bundle_features = []
_model_id = "fx_regime_models"
_model_version = "unknown"
_bundle_loaded = False


def _load_bundle():
    """Load the production model bundle lazily."""
    global _bundle, _models, _bundle_features, _model_id, _model_version, _bundle_loaded
    if _bundle_loaded and _models:
        return True
    if not _BUNDLE_PATH.exists():
        return False
    try:
        _bundle = joblib.load(_BUNDLE_PATH)
    except Exception:
        return False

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
    return True


# ---------------------------------------------------------------------------
# Prediction object
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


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
    model_id: str = _model_id
    model_version: str = _model_version
    model_artifact: str = str(_BUNDLE_PATH)
    feature_schema: str = "fx_regime_19v1"
    feature_names: list[str] = field(default_factory=lambda: FEATURE_NAMES.copy())
    feature_valid: bool = True
    sufficient_history: bool = True
    raw_features: dict[str, float] = field(default_factory=dict)

    @property
    def is_positive(self) -> bool:
        """True if predicted_return > 0 (upward bias)."""
        return self.predicted_return > 0

    @property
    def magnitude(self) -> float:
        """Absolute predicted return magnitude."""
        return abs(self.predicted_return)


# ---------------------------------------------------------------------------
# Public API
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
    """
    _load_bundle()
    return _models



import numpy as np
import pandas as pd

def predict_symbol(
    symbol: str,
    df: pd.DataFrame,
    panel_features: pd.DataFrame | None = None,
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
    """
    _load_bundle()

    if not _models:
        raise RuntimeError(
            f"Production model bundle not available at {_BUNDLE_PATH}. "
            f"Model ID: {_model_id}, version: {_model_version}"
        )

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
        feature_valid=True,
        sufficient_history=True,
        raw_features=raw_feats,
    )


def predict_from_panel(
    panel: pd.DataFrame,
    symbols: list[str] | None = None,
) -> dict[str, Prediction]:
    """Run production model inference for multiple symbols from a panel.

    This is the canonical batch inference path — it computes cs_momentum
    correctly across all symbols and predicts for each.

    Args:
        panel: Panel DataFrame with all 19 FEATURE_NAMES + 'symbol' column.
        symbols: Optional list of symbols to predict. If None, predicts for
            all symbols in the panel.

    Returns:
        dict mapping symbol → Prediction.
    """
    _load_bundle()

    if symbols is None:
        symbols = sorted(panel["symbol"].unique())

    results = {}
    for sym in symbols:
        sym_rows = panel[panel.get("symbol", "") == sym]
        if sym_rows.empty:
            continue

        # Detect regime from the raw OHLCV data embedded in the panel
        # (we need the raw data for regime detection — extract it)
        raw_cols = [c for c in RAW_FEATURES if c in sym_rows.columns]
        if not raw_cols:
            raise ValueError(f"No raw OHLCV columns in panel for {sym}")

        # Build a temporary df with just raw OHLCV for regime detection
        raw_df = sym_rows[raw_cols].copy()
        raw_df.index = sym_rows.index

        try:
            regime = detect_regime(raw_df)
        except ValueError:
            # Fall back to vol_regime column if available
            if "vol_regime" in sym_rows.columns:
                regime = int(sym_rows["vol_regime"].iloc[-1])
                if pd.isna(regime):
                    raise
            else:
                raise

        if regime not in _models:
            continue

        model = _models[regime]

        # Validate features
        ok, missing, reason = validate_features(sym_rows)
        if not ok:
            continue

        X = sym_rows[FEATURE_NAMES].iloc[[-1]]
        if not np.isfinite(X.values).all():
            continue

        try:
            pred = float(model.predict(X)[0])
        except Exception:
            continue

        raw_feats = {}
        for col in FEATURE_NAMES:
            val = sym_rows[col].iloc[-1]
            raw_feats[col] = float(val) if pd.notna(val) else None

        results[sym] = Prediction(
            symbol=sym,
            timestamp=datetime.now(timezone.utc),
            regime=regime,
            predicted_return=pred,
            feature_valid=True,
            sufficient_history=True,
            raw_features=raw_feats,
        )

    return results


__all__ = [
    "Prediction",
    "build_features",
    "build_panel",
    "detect_regime",
    "FEATURE_NAMES",
    "RAW_FEATURES",
    "get_model_id",
    "get_model_version",
    "get_bundle_path",
    "get_regime_models",
    "predict_symbol",
    "predict_from_panel",
    "validate_features",
]
