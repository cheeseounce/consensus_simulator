"""Persistent strategy memory, novelty scoring, and replay buffer."""
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _tokens(strategy: Dict[str, Any]) -> set:
    text = json.dumps(strategy, ensure_ascii=False, sort_keys=True).lower()
    return {token for token in text.replace('"', ' ').replace(':', ' ').replace(',', ' ').split() if token}


class StrategyRepository:
    def __init__(self, path: Optional[str] = None, replay_capacity: int = 500):
        self.path = Path(path) if path else None
        self.data: Dict[str, Any] = {
            "version": 1,
            "red_strategies": {},
            "blue_strategies": {},
            "distilled_rules": [],
            "episodes": [],
        }
        self.replay = deque(maxlen=replay_capacity)
        if self.path and self.path.exists() and self.path.stat().st_size:
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
            self.replay.extend(self.data.get("episodes", [])[-replay_capacity:])

    @staticmethod
    def strategy_id(strategy: Dict[str, Any]) -> str:
        canonical = json.dumps(strategy, ensure_ascii=False, sort_keys=True)
        return sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def novelty(self, strategy: Dict[str, Any], strategy_type: str) -> float:
        collection = self.data[f"{strategy_type}_strategies"]
        candidate = _tokens(strategy)
        if not collection or not candidate:
            return 1.0
        similarities = []
        for record in collection.values():
            known = _tokens(record["strategy"])
            union = candidate | known
            similarities.append(len(candidate & known) / len(union) if union else 1.0)
        return round(1.0 - max(similarities), 4)

    def register_strategy(self, strategy: Dict[str, Any], strategy_type: str) -> Dict[str, Any]:
        strategy_id = self.strategy_id(strategy)
        collection = self.data[f"{strategy_type}_strategies"]
        record = collection.setdefault(strategy_id, {
            "strategy": deepcopy(strategy),
            "uses": 0,
            "mean_reward": 0.0,
            "novelty": self.novelty(strategy, strategy_type),
        })
        return record

    def record_episode(
        self,
        red_strategy: Dict[str, Any],
        blue_strategy: Dict[str, Any],
        result: Dict[str, Any],
        round_index: int,
    ) -> Dict[str, Any]:
        red_id = self.strategy_id(red_strategy)
        blue_id = self.strategy_id(blue_strategy)
        red_record = self.register_strategy(red_strategy, "red")
        blue_record = self.register_strategy(blue_strategy, "blue")
        defender_reward = float(result.get("reward", 0.0))
        for record, reward in ((red_record, -defender_reward), (blue_record, defender_reward)):
            record["uses"] += 1
            record["mean_reward"] += (reward - record["mean_reward"]) / record["uses"]
        episode = {
            "round": round_index,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "red_strategy_id": red_id,
            "blue_strategy_id": blue_id,
            "red_novelty": red_record["novelty"],
            "blue_novelty": blue_record["novelty"],
            "result": deepcopy(result),
        }
        # Timelines are valuable for a run report but too bulky for long-term replay.
        episode["result"].pop("timeline", None)
        self.data["episodes"].append(episode)
        self.replay.append(episode)
        return episode

    def add_distilled_rule(self, rule: Dict[str, Any]):
        rule_id = self.strategy_id(rule)
        if not any(item.get("rule_id") == rule_id for item in self.data["distilled_rules"]):
            self.data["distilled_rules"].append({"rule_id": rule_id, **deepcopy(rule)})

    def sample_replay(self, count: int, seed: int = 0) -> List[Dict[str, Any]]:
        import random
        rng = random.Random(seed)
        items = list(self.replay)
        return rng.sample(items, min(count, len(items)))

    def save(self, path: Optional[str] = None):
        target = Path(path) if path else self.path
        if not target:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
