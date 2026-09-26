"""Model proxy — thin wrapper returned by load_production_model().

Provides a consistent interface regardless of whether the underlying
sklearn/pandas stack is available (e.g. Android without pandas).
"""

from __future__ import annotations


class _ModelProxy:
    """Lazy-loading proxy for the production model bundle.

    Attributes:
        model_id: Production model identifier string.
        model_version: Version string.
        bundle_path: Path to the .joblib file.
        models: Dict of regime → sklearn Pipeline (lazy-loaded).
    """

    def __init__(self, model_id: str, model_version: str, bundle_path, models: dict):
        self.model_id = model_id
        self.model_version = model_version
        self.bundle_path = bundle_path
        self._models = models
        self._load_attempted = True

    @property
    def models(self) -> dict:
        """Return the regime → model dict."""
        return self._models

    @property
    def feature_names(self) -> list[str]:
        """Return the canonical 19 feature names."""
        from app.models.features import FEATURE_NAMES

        return list(FEATURE_NAMES)

    def __repr__(self) -> str:
        return (
            f"_ModelProxy(model_id={self.model_id!r}, "
            f"version={self.model_version!r}, "
            f"regimes={len(self._models)})"
        )


__all__ = ["_ModelProxy"]
