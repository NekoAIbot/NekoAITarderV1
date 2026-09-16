"""Tests for Flux risk manager."""
import pytest
from pathlib import Path
from unittest import mock

from app.risk_manager import RiskManager


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    """Use a temp directory for state files."""
    monkeypatch.setattr("app.risk_manager.STATE_FILE", tmp_path / "risk_state.json")
    yield


class TestRiskManager:
    def test_default_lot(self):
        rm = RiskManager()
        assert rm.get_lot() == pytest.approx(0.01)

    def test_risk_approve_valid_trade(self):
        rm = RiskManager()
        assert rm.risk_approve_intent("EURUSD", "BUY", 0.01) is True

    def test_risk_reject_volume_too_small(self):
        rm = RiskManager()
        assert rm.risk_approve_intent("EURUSD", "BUY", 0.001) is False

    def test_risk_reject_volume_too_large(self):
        rm = RiskManager()
        assert rm.risk_approve_intent("EURUSD", "BUY", 1.0) is False

    def test_risk_reject_empty_symbol(self):
        rm = RiskManager()
        assert rm.risk_approve_intent("", "BUY", 0.01) is False

    def test_risk_reject_empty_signal(self):
        rm = RiskManager()
        assert rm.risk_approve_intent("EURUSD", "", 0.01) is False

    def test_adjust_win(self):
        rm = RiskManager()
        rm.current_lot = 0.05
        rm._save_state()
        new = rm.adjust(win=True)
        assert new > 0.05
        assert new == pytest.approx(0.05 * 1.1)

    def test_adjust_loss(self):
        rm = RiskManager()
        rm.current_lot = 0.05
        rm._save_state()
        new = rm.adjust(win=False)
        assert new < 0.05
        assert new == pytest.approx(0.05 * 0.9)

    def test_lot_never_exceeds_max(self):
        rm = RiskManager()
        rm.current_lot = 0.20
        rm._save_state()
        new = rm.adjust(win=True)
        assert new <= 0.20

    def test_lot_never_below_min(self):
        rm = RiskManager()
        rm.current_lot = 0.01
        rm._save_state()
        new = rm.adjust(win=False)
        assert new >= 0.01

    def test_state_persistence(self, tmp_path):
        rm = RiskManager()
        rm.current_lot = 0.05
        rm._save_state()

        # Reload
        rm2 = RiskManager()
        assert rm2.get_lot() == pytest.approx(0.05)
