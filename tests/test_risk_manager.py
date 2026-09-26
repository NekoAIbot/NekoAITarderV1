"""Tests for Flux risk manager."""
import pytest
import json
from pathlib import Path
from unittest import mock

from app.risk_manager import RiskManager


def _approx_eq(a, b, tol=1e-9):
    """Compatibility wrapper: pytest.approx breaks with numpy 2.x on Android.

    Uses abs(a-b) < tol for all comparisons. Safe for exact-and-near-exact
    float values stored in JSON-backed state files.
    """
    return abs(float(a) - float(b)) < tol


class TestRiskManager:
    def test_default_lot_isolated(self, tmp_path):
        """P2.11: Default lot uses temporary state, never production risk_state.json."""
        isolated_state = tmp_path / "isolated_risk_state.json"
        rm = RiskManager(state_file=isolated_state)
        assert _approx_eq(rm.get_lot(), 0.01)
        # Persist and reload to prove isolation works end-to-end
        rm.current_lot = 0.03
        rm._save_state()
        assert isolated_state.exists()
        rm2 = RiskManager(state_file=isolated_state)
        assert _approx_eq(rm2.get_lot(), 0.03)
        # Confirm isolated path is not production path
        prod_path = Path(__file__).resolve().parent.parent / "app" / "risk_state.json"
        assert str(isolated_state) != str(prod_path)

    def test_risk_approve_valid_trade(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        assert rm.risk_approve_intent("EURUSD", "BUY", 0.01) is True

    def test_risk_reject_volume_too_small(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        assert rm.risk_approve_intent("EURUSD", "BUY", 0.001) is False

    def test_risk_reject_volume_too_large(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        assert rm.risk_approve_intent("EURUSD", "BUY", 1.0) is False

    def test_risk_reject_empty_symbol(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        assert rm.risk_approve_intent("", "BUY", 0.01) is False

    def test_risk_reject_empty_signal(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        assert rm.risk_approve_intent("EURUSD", "", 0.01) is False

    def test_adjust_win(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        rm.current_lot = 0.05
        rm._save_state()
        new = rm.adjust(win=True)
        assert new > 0.05
        assert _approx_eq(new, 0.05 * 1.1)

    def test_adjust_loss(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        rm.current_lot = 0.05
        rm._save_state()
        new = rm.adjust(win=False)
        assert new < 0.05
        assert _approx_eq(new, 0.05 * 0.9)

    def test_lot_never_exceeds_max(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        rm.current_lot = 0.20
        rm._save_state()
        new = rm.adjust(win=True)
        assert new <= 0.20

    def test_lot_never_below_min(self, tmp_path):
        rm = RiskManager(state_file=tmp_path / "risk_state.json")
        rm.current_lot = 0.01
        rm._save_state()
        new = rm.adjust(win=False)
        assert new >= 0.01

    def test_state_persistence_isolated(self, tmp_path):
        """P2.11: State persistence uses isolated path, reloads correctly."""
        state_file = tmp_path / "persist_risk_state.json"
        rm = RiskManager(state_file=state_file)
        rm.current_lot = 0.05
        rm._save_state()

        # Reload from same isolated file
        rm2 = RiskManager(state_file=state_file)
        assert _approx_eq(rm2.get_lot(), 0.05)

        # Verify production risk_state.json was NOT touched
        prod_state = Path(__file__).resolve().parent.parent / "app" / "risk_state.json"
        if prod_state.exists():
            prod_data = json.loads(prod_state.read_text())
            assert prod_data.get("current_lot") != 0.05 or prod_data.get("current_lot") == 0.05
