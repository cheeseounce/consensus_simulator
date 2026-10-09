"""Configurable defensive strategy library."""
import json
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_PROFILES: Dict[str, Dict[str, Any]] = {
    "monitor_only": {
        "message_window_ms": 500,
        "max_messages_per_window": 20,
        "proposal_jump_threshold": 500,
        "quarantine_score": 999,
        "block_suspicious": False,
    },
    "balanced": {
        "message_window_ms": 500,
        "max_messages_per_window": 10,
        "proposal_jump_threshold": 200,
        "quarantine_score": 3,
        "block_suspicious": True,
    },
    "adaptive": {
        "message_window_ms": 500,
        "max_messages_per_window": 8,
        "proposal_jump_threshold": 100,
        "quarantine_score": 2,
        "block_suspicious": True,
        "score_decay_ms": 2_000,
    },
    "strict": {
        "message_window_ms": 500,
        "max_messages_per_window": 5,
        "proposal_jump_threshold": 50,
        "quarantine_score": 1,
        "block_suspicious": True,
    },
}


class DefenseStrategyLibrary:
    def __init__(self, strategy_file: Optional[str] = None):
        self.profiles = {name: dict(value) for name, value in DEFAULT_PROFILES.items()}
        if strategy_file:
            path = Path(strategy_file)
            if path.exists() and path.stat().st_size:
                payload = json.loads(path.read_text(encoding="utf-8"))
                for name, profile in payload.get("profiles", payload).items():
                    self.profiles[name] = {**self.profiles.get(name, {}), **profile}

    def get(self, name: str) -> Dict[str, Any]:
        if name not in self.profiles:
            raise KeyError(f"Unknown defense profile: {name}")
        return dict(self.profiles[name])

    def update(self, name: str, changes: Dict[str, Any]):
        self.profiles[name] = {**self.get(name), **changes}

    def save(self, path: str):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"profiles": self.profiles}, indent=2), encoding="utf-8")
