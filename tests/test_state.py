"""Tests for Flux state management."""
import pytest
import json
import sys
import os


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    """Use a temp directory for state files and reload module."""
    fake_state = tmp_path / "bot_state.json"
    # Set env var BEFORE importing state module
    monkeypatch.setenv("FLUX_STATE_FILE", str(fake_state))
    # Remove cached app modules to force fresh import
    for mod in list(sys.modules.keys()):
        if mod.startswith("app"):
            del sys.modules[mod]
    # Now import fresh
    import app.state as state_mod
    yield state_mod


class TestState:
    def test_increment_trade_count_basic(self, clean_state):
        clean_state.increment_trade_count()
        _, trades, _, wins, losses = clean_state.get_bot_status()
        assert trades == 1
        assert wins == 0
        assert losses == 0

    def test_increment_with_symbol(self, clean_state):
        clean_state.increment_trade_count(symbol="EURUSD")
        clean_state.increment_trade_count(symbol="EURUSD")
        _, trades, top, _, _ = clean_state.get_bot_status()
        assert trades == 2
        assert "EURUSD" in top[0]

    def test_increment_with_win(self, clean_state):
        clean_state.increment_trade_count(symbol="EURUSD", win=True)
        _, _, _, wins, losses = clean_state.get_bot_status()
        assert wins == 1
        assert losses == 0

    def test_increment_with_loss(self, clean_state):
        clean_state.increment_trade_count(symbol="EURUSD", win=False)
        _, _, _, wins, losses = clean_state.get_bot_status()
        assert wins == 0
        assert losses == 1

    def test_daily_summary_zero_trades(self, clean_state):
        summary = clean_state.daily_summary()
        assert "0" in summary
        assert "Uptime" in summary

    def test_reset_daily_trades(self, clean_state):
        clean_state.increment_trade_count(symbol="EURUSD", win=True)
        clean_state.reset_daily_trades()
        _, trades, top, wins, losses = clean_state.get_bot_status()
        assert trades == 0
        assert wins == 0
        assert losses == 0
        assert len(top) == 0

    def test_state_persists_to_json(self, clean_state, tmp_path):
        clean_state.increment_trade_count(symbol="EURUSD", win=True)
        # STATE_FILE is set via env var in fixture
        state_file = clean_state.STATE_FILE
        assert state_file.exists()
        data = json.loads(state_file.read_text())
        assert data["trades_today"] == 1
        assert data["wins_today"] == 1

    def test_state_loads_from_json(self, tmp_path):
        # Write state manually
        state_file = tmp_path / "bot_state.json"
        state_file.write_text(json.dumps({
            "trades_today": 5,
            "wins_today": 3,
            "losses_today": 2,
            "symbol_trade_counter": {"EURUSD": 3, "GBPUSD": 2},
            "start_time": 1000.0,
        }))

        # Set env var to point to this file
        old = os.environ.get("FLUX_STATE_FILE")
        os.environ["FLUX_STATE_FILE"] = str(state_file)

        # Remove cached state module
        for mod in list(sys.modules.keys()):
            if mod.startswith("app"):
                del sys.modules[mod]

        # Import fresh
        import app.state as state_mod

        _, trades, top, wins, losses = state_mod.get_bot_status()
        assert trades == 5
        assert wins == 3
        assert losses == 2

        # Cleanup
        if old is not None:
            os.environ["FLUX_STATE_FILE"] = old
        else:
            del os.environ["FLUX_STATE_FILE"]
