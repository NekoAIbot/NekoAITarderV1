# app/model_registry.py
"""Model registry for Flux.

Tracks model versions, training runs, validation results, and deployment status.
"""
import json
import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict

REGISTRY_FILE = Path(__file__).parent / "model_registry.json"


@dataclass
class ModelRecord:
    """Record of a trained model."""
    model_id: str
    name: str
    version: int
    model_type: str
    feature_version: str
    dataset_version: str
    training_cutoff: str
    training_timestamp: str
    symbols: list
    n_samples: int
    validation_score: float
    oos_score: float
    walk_forward_score: float
    sharpe: float
    max_drawdown: float
    win_rate: float
    n_trades: int
    status: str  # "candidate", "challenger", "champion", "rejected", "archived"
    promotion_reason: Optional[str] = None
    rejection_reason: Optional[str] = None
    metadata: Optional[dict] = None


class ModelRegistry:
    """Persistent model registry using JSON."""

    def __init__(self, path=None):
        self.path = path or REGISTRY_FILE
        self.records = []
        self._load()

    def _load(self):
        """Load registry from JSON."""
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                self.records = [ModelRecord(**r) for r in data.get("records", [])]
            except (json.JSONDecodeError, IOError):
                self.records = []

    def _save(self):
        """Save registry atomically."""
        try:
            tmp = self.path.with_suffix(".tmp")
            payload = {
                "version": 1,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "records": [asdict(r) for r in self.records],
            }
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(self.path)
        except IOError as e:
            print(f"Warning: could not save registry: {e}")

    def add_record(self, record: ModelRecord):
        """Add a new model record."""
        # Auto-increment version for same model name
        existing = [r for r in self.records if r.name == record.name]
        if existing:
            record.version = max(r.version for r in existing) + 1
        else:
            record.version = 1
        record.model_id = f"{record.name}_v{record.version}_{int(time.time())}"
        self.records.append(record)
        self._save()
        return record.model_id

    def get_champion(self) -> Optional[ModelRecord]:
        """Get current champion model."""
        for r in self.records:
            if r.status == "champion":
                return r
        return None

    def get_challengers(self) -> list:
        """Get all challenger models."""
        return [r for r in self.records if r.status == "challenger"]

    def get_candidates(self) -> list:
        """Get all candidate models."""
        return [r for r in self.records if r.status == "candidate"]

    def promote_to_champion(self, model_id: str, reason: str):
        """Promote a model to champion. Demotes existing champion."""
        # Archive existing champion
        for r in self.records:
            if r.status == "champion":
                r.status = "archived"
                r.metadata = r.metadata or {}
                r.metadata["demoted_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        # Promote new champion
        for r in self.records:
            if r.model_id == model_id:
                r.status = "champion"
                r.promotion_reason = reason
                break
        self._save()

    def reject(self, model_id: str, reason: str):
        """Reject a candidate/challenger."""
        for r in self.records:
            if r.model_id == model_id:
                r.status = "rejected"
                r.rejection_reason = reason
                break
        self._save()

    def update_status(self, model_id: str, status: str):
        """Update model status."""
        for r in self.records:
            if r.model_id == model_id:
                r.status = status
                break
        self._save()

    def best_candidate(self) -> Optional[ModelRecord]:
        """Get best candidate by OOS score."""
        candidates = self.get_candidates()
        if not candidates:
            return None
        return max(candidates, key=lambda r: r.oos_score)

    def summary(self) -> dict:
        """Get registry summary."""
        return {
            "total": len(self.records),
            "champions": len([r for r in self.records if r.status == "champion"]),
            "challengers": len(self.get_challengers()),
            "candidates": len(self.get_candidates()),
            "rejected": len([r for r in self.records if r.status == "rejected"]),
            "archived": len([r for r in self.records if r.status == "archived"]),
        }
