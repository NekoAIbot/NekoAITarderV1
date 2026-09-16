"""Tests for Flux model registry and champion/challenger."""
import pytest
import json
from pathlib import Path
from unittest import mock

from app.model_registry import ModelRegistry, ModelRecord
from app.champion_challenger import ChampionChallenger, DEFAULT_CRITERIA


@pytest.fixture(autouse=True)
def clean_registry(tmp_path, monkeypatch):
    """Use a temp directory for registry files."""
    monkeypatch.setattr("app.model_registry.REGISTRY_FILE", tmp_path / "registry.json")
    yield


def make_record(**kwargs):
    """Create a ModelRecord with defaults."""
    defaults = {
        "model_id": "",
        "name": "TestModel",
        "version": 1,
        "model_type": "RF",
        "feature_version": "v1",
        "dataset_version": "v1",
        "training_cutoff": "0.7",
        "training_timestamp": "2024-01-01T00:00:00Z",
        "symbols": ["EURUSD"],
        "n_samples": 1000,
        "validation_score": 0.01,
        "oos_score": 0.005,
        "walk_forward_score": 0.003,
        "sharpe": 1.2,
        "max_drawdown": -0.1,
        "win_rate": 0.55,
        "n_trades": 100,
        "status": "candidate",
    }
    defaults.update(kwargs)
    return ModelRecord(**defaults)


class TestModelRegistry:
    def test_add_record(self):
        reg = ModelRegistry()
        record = make_record(name="TestModel")
        model_id = reg.add_record(record)
        assert model_id.startswith("TestModel_v1_")
        assert len(reg.records) == 1

    def test_version_increment(self):
        reg = ModelRegistry()
        r1 = make_record(name="TestModel")
        r2 = make_record(name="TestModel")
        reg.add_record(r1)
        reg.add_record(r2)
        assert r1.version == 1
        assert r2.version == 2

    def test_get_champion_empty(self):
        reg = ModelRegistry()
        assert reg.get_champion() is None

    def test_promote_to_champion(self):
        reg = ModelRegistry()
        record = make_record(status="candidate")
        model_id = reg.add_record(record)
        reg.promote_to_champion(model_id, "Best Sharpe")
        assert record.status == "champion"
        assert record.promotion_reason == "Best Sharpe"

    def test_promote_demotes_existing(self):
        reg = ModelRegistry()
        r1 = make_record(name="M1")
        r2 = make_record(name="M2")
        id1 = reg.add_record(r1)
        id2 = reg.add_record(r2)
        reg.promote_to_champion(id1, "First")
        reg.promote_to_champion(id2, "Better")
        assert r1.status == "archived"
        assert r2.status == "champion"

    def test_reject(self):
        reg = ModelRegistry()
        record = make_record()
        model_id = reg.add_record(record)
        reg.reject(model_id, "Insufficient trades")
        assert record.status == "rejected"

    def test_persistence(self, tmp_path):
        reg = ModelRegistry()
        record = make_record()
        reg.add_record(record)

        # Create new registry instance
        reg2 = ModelRegistry()
        assert len(reg2.records) == 1

    def test_summary(self):
        reg = ModelRegistry()
        reg.add_record(make_record(status="candidate"))
        reg.add_record(make_record(name="M2", status="rejected"))
        summary = reg.summary()
        assert summary["total"] == 2


class TestChampionChallenger:
    def test_no_champion_promotes_if_passes(self):
        reg = ModelRegistry()
        cc = ChampionChallenger(registry=reg)

        record = make_record(
            sharpe=1.5,
            max_drawdown=-0.05,
            win_rate=0.6,
            n_trades=100,
            oos_score=0.01,
        )
        model_id = reg.add_record(record)

        passed, reasons = cc.evaluate_candidate(record)
        assert passed
        assert len(reasons) == 0

    def test_fails_on_low_sharpe(self):
        reg = ModelRegistry()
        cc = ChampionChallenger(registry=reg)
        record = make_record(sharpe=0.1)
        passed, reasons = cc.evaluate_candidate(record)
        assert not passed
        assert any("Sharpe" in r for r in reasons)

    def test_fails_on_high_drawdown(self):
        reg = ModelRegistry()
        cc = ChampionChallenger(registry=reg)
        record = make_record(max_drawdown=-0.3)
        passed, reasons = cc.evaluate_candidate(record)
        assert not passed
        assert any("drawdown" in r for r in reasons)

    def test_no_champion_promotes(self):
        reg = ModelRegistry()
        cc = ChampionChallenger(registry=reg)

        record = make_record(
            sharpe=1.5,
            max_drawdown=-0.05,
            win_rate=0.6,
            n_trades=100,
            oos_score=0.01,
        )
        model_id = reg.add_record(record)
        reg.update_status(model_id, "challenger")

        should_promote, reason = cc.compare_with_champion(record)
        assert should_promote
        assert "No existing champion" in reason

    def test_must_beat_champion(self):
        reg = ModelRegistry()
        cc = ChampionChallenger(registry=reg)

        # Create champion
        champion = make_record(name="Champion", sharpe=1.5, status="champion")
        champ_id = reg.add_record(champion)

        # Create challenger
        challenger = make_record(name="Challenger", sharpe=1.55, status="challenger")
        chal_id = reg.add_record(challenger)

        # 0.05 improvement < 0.1 threshold
        should_promote, reason = cc.compare_with_champion(challenger)
        assert not should_promote
        assert "improvement" in reason

    def test_sufficient_improvement_promotes(self):
        reg = ModelRegistry()
        cc = ChampionChallenger(registry=reg)

        champion = make_record(name="Champion", sharpe=1.0)
        champ_id = reg.add_record(champion)
        reg.promote_to_champion(champ_id, "Initial")

        challenger = make_record(name="Challenger", sharpe=1.2, n_trades=100,
                                 max_drawdown=-0.05, win_rate=0.6, oos_score=0.01,
                                 walk_forward_score=0.01)
        chal_id = reg.add_record(challenger)
        reg.update_status(chal_id, "challenger")

        # 0.2 improvement > 0.1 threshold
        should_promote, reason = cc.compare_with_champion(challenger)
        assert should_promote

    def test_full_pipeline_promotion(self):
        reg = ModelRegistry()
        cc = ChampionChallenger(registry=reg)

        candidate = make_record(
            sharpe=1.5,
            max_drawdown=-0.05,
            win_rate=0.6,
            n_trades=100,
            oos_score=0.01,
            walk_forward_score=0.01,
        )
        model_id = reg.add_record(candidate)

        action, reason = cc.process_candidate(candidate)
        assert action == "promoted"
        assert candidate.status == "champion"

    def test_full_pipeline_rejection(self):
        reg = ModelRegistry()
        cc = ChampionChallenger(registry=reg)

        candidate = make_record(
            sharpe=0.1,
            max_drawdown=-0.3,
            win_rate=0.4,
            n_trades=10,
            oos_score=-0.01,
        )
        model_id = reg.add_record(candidate)

        action, reason = cc.process_candidate(candidate)
        assert action == "rejected"
        assert candidate.status == "rejected"
