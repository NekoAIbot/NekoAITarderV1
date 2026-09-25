# app/id_manager.py
"""Atomic ID generator for trade signal identity."""

import json
import tempfile
import os
from pathlib import Path

ID_FILE = Path(__file__).parent / "id_state.json"


class IDManager:
    def __init__(self, state_file=None):
        self.file = state_file or os.getenv("FLUX_ID_STATE_FILE") or ID_FILE
        self.current_id = 0
        self._load()

    def _load(self):
        self.file = Path(self.file)
        if self.file.exists():
            try:
                payload = json.loads(self.file.read_text())
                self.current_id = payload.get("current_id", 0)
            except (json.JSONDecodeError, IOError):
                self.current_id = 0

    def next(self) -> int:
        self.current_id += 1
        payload = json.dumps({"current_id": self.current_id})
        try:
            # Atomic write via temp file + rename
            fd, tmp_path = tempfile.mkstemp(
                dir=str(self.file.parent), suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(payload)
                os.replace(tmp_path, self.file)
            except Exception:
                # Clean up temp file on failure
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except IOError as e:
            print(f"Warning: could not persist ID state: {e}")
        return self.current_id
