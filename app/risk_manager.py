# app/risk_manager.py
"""Risk management engine for Flux.

Controls position sizing, exposure, and trade approval.
All decisions are deterministic and auditable.
"""
import json
import os
from pathlib import Path
from config import LOT_BASE, LOT_MIN, LOT_MAX, LOT_ADJUST_PERCENT

STATE_FILE = Path(__file__).parent / "risk_state.json"


class RiskManager:
    """Manages trading risk: position sizing, exposure limits, trade approval."""

    def __init__(self, state_file=None):
        self.file = Path(state_file or os.getenv("FLUX_RISK_STATE_FILE") or STATE_FILE)
        self.current_lot = LOT_BASE
        self._load_state()

    def _load_state(self):
        """Load persisted risk state."""
        self.file = Path(self.file)
        if self.file.exists():
            try:
                data = json.loads(self.file.read_text())
                self.current_lot = data.get("current_lot", LOT_BASE)
            except (json.JSONDecodeError, IOError):
                self.current_lot = LOT_BASE

    def _save_state(self):
        """Persist risk state atomically."""
        self.file = Path(self.file)
        try:
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"current_lot": self.current_lot}))
            tmp.replace(self.file)
        except IOError as e:
            print(f"Warning: could not save risk state: {e}")

    def get_lot(self) -> float:
        """Get current position size."""
        return self.current_lot

    def risk_approve_intent(self, symbol: str, signal: str, volume: float) -> bool:
        """Approve or reject a trade intent.

        Checks:
        - Volume within LOT_MIN/LOT_MAX bounds
        - Symbol and signal are non-empty
        """
        if volume < LOT_MIN or volume > LOT_MAX:
            return False
        if not symbol or not signal:
            return False
        return True

    def adjust(self, win: bool) -> float:
        """Adjust lot size based on trade outcome."""
        if win:
            new = self.current_lot * (1 + LOT_ADJUST_PERCENT / 100)
        else:
            new = self.current_lot * (1 - LOT_ADJUST_PERCENT / 100)
        self.current_lot = max(LOT_MIN, min(LOT_MAX, new))
        self._save_state()
        return self.current_lot
