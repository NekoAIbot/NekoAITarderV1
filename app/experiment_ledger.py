"""Experiment ledger for Flux.

Records every experiment with:
- model, dataset, features, target, timeframe
- train/val/OOS periods
- hyperparameters, seed
- all OOS metrics
- costs, stress test results
- what improved/failed and why
"""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Any

ROOT = Path(__file__).parent.parent
LEDGER_FILE = ROOT / "models" / "experiment_ledger.json"


class Experiment:
    """Record of a single research experiment."""

    def __init__(
        self,
        experiment_id: str = None,
        model: str = "",
        dataset_version: str = "",
        feature_version: str = "",
        target: str = "",
        timeframe: str = "",
        symbols: list[str] = None,
        train_period: tuple = None,
        oos_period: tuple = None,
        hyperparameters: dict = None,
        random_seed: int = 42,
        n_train_samples: int = 0,
        n_oos_samples: int = 0,
        n_trades: int = 0,
        cost_per_trade: float = 0.00015,
        results: dict = None,
        stress_test: dict = None,
        notes: str = "",
        status: str = "pending",
    ):
        self.experiment_id = experiment_id or str(uuid.uuid4())[:8]
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.model = model
        self.dataset_version = dataset_version
        self.feature_version = feature_version
        self.target = target
        self.timeframe = timeframe
        self.symbols = symbols or []
        self.train_period = train_period or ("", "")
        self.oos_period = oos_period or ("", "")
        self.hyperparameters = hyperparameters or {}
        self.random_seed = random_seed
        self.n_train_samples = n_train_samples
        self.n_oos_samples = n_oos_samples
        self.n_trades = n_trades
        self.cost_per_trade = cost_per_trade
        self.results = results or {}
        self.stress_test = stress_test or {}
        self.notes = notes
        self.status = status

    def to_dict(self) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "created_at": self.created_at,
            "model": self.model,
            "dataset_version": self.dataset_version,
            "feature_version": self.feature_version,
            "target": self.target,
            "timeframe": self.timeframe,
            "symbols": self.symbols,
            "train_period": self.train_period,
            "oos_period": self.oos_period,
            "hyperparameters": self.hyperparameters,
            "random_seed": self.random_seed,
            "n_train_samples": self.n_train_samples,
            "n_oos_samples": self.n_oos_samples,
            "n_trades": self.n_trades,
            "cost_per_trade": self.cost_per_trade,
            "results": self.results,
            "stress_test": self.stress_test,
            "notes": self.notes,
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Experiment":
        return cls(**{k: v for k, v in d.items() if k in cls.__init__.__code__.co_varnames})


class ExperimentLedger:
    """Manages experiment records."""

    def __init__(self, ledger_file: Optional[Path] = None):
        self.ledger_file = ledger_file or LEDGER_FILE
        self.experiments: dict[str, Experiment] = {}
        self._load()

    def _load(self):
        if self.ledger_file.exists():
            with open(self.ledger_file) as f:
                data = json.load(f)
            for k, v in data.items():
                self.experiments[k] = Experiment.from_dict(v)

    def _save(self):
        self.ledger_file.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v.to_dict() for k, v in self.experiments.items()}
        with open(self.ledger_file, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def add(self, experiment: Experiment):
        self.experiments[experiment.experiment_id] = experiment
        self._save()

    def get(self, experiment_id: str) -> Optional[Experiment]:
        return self.experiments.get(experiment_id)

    def list_all(self) -> list[Experiment]:
        return sorted(self.experiments.values(), key=lambda e: e.created_at)

    def summary(self) -> dict:
        """Return a summary of all experiments."""
        result = {}
        for eid, exp in self.experiments.items():
            sharpe = exp.results.get("sharpe", "N/A")
            result[eid] = {
                "model": exp.model,
                "target": exp.target,
                "dataset": exp.dataset_version,
                "train": f"{exp.train_period[0][:10]} to {exp.train_period[1][:10]}",
                "oos": f"{exp.oos_period[0][:10]} to {exp.oos_period[1][:10]}",
                "trades": exp.n_trades,
                "sharpe": sharpe,
                "status": exp.status,
            }
        return result

    def count_by_status(self) -> dict:
        counts = {}
        for exp in self.experiments.values():
            counts[exp.status] = counts.get(exp.status, 0) + 1
        return counts

    def best_experiment(self) -> Optional[Experiment]:
        """Find the best experiment by Sharpe."""
        best = None
        best_sharpe = -999
        for exp in self.experiments.values():
            sharpe = exp.results.get("sharpe", -999)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best = exp
        return best


if __name__ == "__main__":
    ledger = ExperimentLedger()
    print("=== EXPERIMENT LEDGER ===")
    print(f"Total experiments: {len(ledger.experiments)}")
    for eid, info in ledger.summary().items():
        print(f"  {eid}: {info['model']}/{info['target']} | Sharpe={info['sharpe']} | {info['status']}")
