"""High-level attack-intent parsing and executable attack-chain state."""
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from typing import Any, Dict, List, Optional


@dataclass
class AttackStage:
    stage_id: str
    name: str
    action: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    success_condition: str = "action_completed"


@dataclass
class AttackChain:
    goal: str
    intent: str
    stages: List[AttackStage]
    assumptions: List[str] = field(default_factory=list)
    chain_id: str = ""

    def __post_init__(self):
        known = set()
        for stage in self.stages:
            if not stage.stage_id or stage.stage_id in known:
                raise ValueError("attack-chain stage IDs must be nonempty and unique")
            if any(dependency not in known for dependency in stage.depends_on):
                raise ValueError(f"invalid attack-chain dependency in stage {stage.stage_id}")
            known.add(stage.stage_id)
        if not self.chain_id:
            self.recompute_id()

    def recompute_id(self):
        canonical = json.dumps({"goal": self.goal, "intent": self.intent,
                                "stages": [asdict(stage) for stage in self.stages]},
                               sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        self.chain_id = sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AttackIntentParser:
    """Lightweight fallback planner.

    An LLM planner can be injected through ``llm_planner``.  Its ``plan``
    method must return an AttackChain.  The rule planner remains available so
    experiments are reproducible and do not require an external model.
    """

    def __init__(self, llm_planner=None):
        self.llm_planner = llm_planner

    def parse(self, goal: str) -> AttackChain:
        if self.llm_planner:
            chain = self.llm_planner.plan(goal)
            if not isinstance(chain, AttackChain):
                raise TypeError("LLM planner must return AttackChain")
            return chain
        normalized = goal.lower()
        if any(token in normalized for token in ("split", "conflict", "safety", "分裂", "冲突", "安全性")):
            return self._equivocation_chain(goal)
        if any(token in normalized for token in ("replay", "重放")):
            return self._replay_chain(goal)
        if any(token in normalized for token in ("delay", "latency", "延迟")):
            return self._delay_chain(goal)
        return self._availability_chain(goal)

    @staticmethod
    def _availability_chain(goal: str) -> AttackChain:
        return AttackChain(goal, "availability_disruption", [
            AttackStage("s1", "Observe protocol", "observe_message_types"),
            AttackStage("s2", "Seize ballot", "raise_proposal_number", {"proposal_jump": 1000}, ["s1"]),
            AttackStage("s3", "Exhaust message path", "flood_prepare", {"batch_size": 5}, ["s2"]),
            AttackStage("s4", "Adapt to recovery", "counter_higher_ballot", {}, ["s3"]),
        ], ["Paxos-style ballot messages are visible to participants"])

    @staticmethod
    def _equivocation_chain(goal: str) -> AttackChain:
        return AttackChain(goal, "agreement_violation", [
            AttackStage("s1", "Map recipients", "observe_topology"),
            AttackStage("s2", "Create conflicting values", "forge_conflicting_accepts", {}, ["s1"]),
            AttackStage("s3", "Target disjoint groups", "equivocate_by_receiver", {}, ["s2"]),
        ])

    @staticmethod
    def _replay_chain(goal: str) -> AttackChain:
        return AttackChain(goal, "replay", [
            AttackStage("s1", "Capture message", "capture_valid_message"),
            AttackStage("s2", "Wait for phase change", "wait", {"milliseconds": 200}, ["s1"]),
            AttackStage("s3", "Replay message", "replay_captured_message", {"count": 10}, ["s2"]),
        ])

    @staticmethod
    def _delay_chain(goal: str) -> AttackChain:
        return AttackChain(goal, "latency_degradation", [
            AttackStage("s1", "Identify critical messages", "observe_message_types"),
            AttackStage("s2", "Arm critical-message pressure", "delay_message_type", {"message_type": "PAXOS_PREPARE", "milliseconds": 200}, ["s1"]),
            AttackStage("s3", "Extend pressure duration", "increase_delay", {"milliseconds": 500}, ["s2"]),
        ], ["Delay actions apply message-triggered proposal pressure, not network interception"])


class RedAgent:
    """Tracks and executes a multi-stage plan through the active attack Mod."""

    def __init__(self, goal: str, parser: Optional[AttackIntentParser] = None):
        self.chain = (parser or AttackIntentParser()).parse(goal)
        self.simulator = None
        self.current_stage = 0
        self.completed_stages: List[str] = []
        self.started_at_ms = 0
        self.next_stage_at_ms = 100
        self.stage_results: List[Dict[str, Any]] = []
        self._node_results: Dict[int, Dict[str, Any]] = {}

    def mod_config(self) -> Dict[str, Any]:
        # Stage parameters take effect only when their stage executes.  Flattening
        # them here lets a later replay/wait/flood silently overwrite an earlier one.
        return {"attack_chain": self.chain.to_dict()}

    def mutate(self, generation: int):
        """Expand the strategy space with bounded parameter mutations."""
        factor = 1.0 + min(1.0, generation * 0.15)
        for stage in self.chain.stages:
            limits = {"proposal_jump": 1_000_000, "batch_size": 100,
                      "interval_ms": 60_000, "count": 100}
            for key, value in list(stage.parameters.items()):
                if type(value) is int and key in limits:
                    stage.parameters[key] = min(limits[key], max(1, int(value * factor)))
            if stage.action == "flood_prepare" and "batch_size" not in stage.parameters:
                stage.parameters["batch_size"] = min(20, 5 + generation)
            if stage.action == "replay_captured_message":
                stage.parameters["count"] = min(50, int(stage.parameters.get("count", 10) * factor))
        self.chain.recompute_id()

    def start(self, simulator):
        self.simulator = simulator
        self.started_at_ms = simulator.network.current_time_ms
        self.next_stage_at_ms = self.started_at_ms + 100
        self.current_stage = 0
        self.completed_stages.clear()
        self.stage_results.clear()
        self._node_results.clear()

    def tick(self, current_time_ms: int):
        if self.current_stage >= len(self.chain.stages):
            return
        if current_time_ms < self.next_stage_at_ms:
            return
        stage = self.chain.stages[self.current_stage]
        if len(self.stage_results) == self.current_stage:
            result = {"stage_id": stage.stage_id, "action": stage.action,
                      "parameters": dict(stage.parameters), "status": "pending",
                      "started_at_ms": current_time_ms, "finished_at_ms": None,
                      "success_condition": stage.success_condition, "nodes": {}}
            self.stage_results.append(result)
            self._node_results = {}
            if any(dependency not in self.completed_stages for dependency in stage.depends_on):
                self._finish_stage("skipped", "dependency_not_completed", current_time_ms)
                return
            candidates = [node for node in getattr(self.simulator, "nodes", [])
                          if node.is_malicious and node.running]
            if not candidates:
                self._finish_stage("skipped", "no_running_malicious_node", current_time_ms)
                return
            for node in candidates:
                executor = getattr(node.algorithm, "execute_stage", None)
                if not callable(executor):
                    self._node_results[node.node_id] = {"status": "skipped", "reason": "no_stage_executor"}
                    continue
                begin = getattr(node.algorithm, "begin_stage", None)
                if callable(begin):
                    begin(node.node_id, stage.stage_id, stage.action, current_time_ms)
                self._node_results[node.node_id] = {"status": "pending"}
        for node in getattr(self.simulator, "nodes", []):
            previous = self._node_results.get(node.node_id)
            if not previous or previous["status"] != "pending":
                continue
            if not node.running:
                self._node_results[node.node_id] = {"status": "skipped", "reason": "node_stopped"}
                continue
            try:
                receipt = node.algorithm.execute_stage(
                    node.node_id, stage.action, dict(stage.parameters), current_time_ms)
                if not isinstance(receipt, dict) or receipt.get("status") not in {"completed", "pending", "skipped", "failed"}:
                    receipt = {"status": "skipped", "reason": "executor_returned_no_verifiable_receipt"}
            except (TypeError, ValueError) as error:
                receipt = {"status": "failed", "reason": str(error)}
            self._node_results[node.node_id] = receipt
        result = self.stage_results[-1]
        result["nodes"] = {str(key): dict(value) for key, value in self._node_results.items()}
        statuses = {value["status"] for value in self._node_results.values()}
        if "pending" in statuses:
            return
        status = "completed" if "completed" in statuses else ("failed" if "failed" in statuses else "skipped")
        self._finish_stage(status, "executor_receipts", current_time_ms)

    def _finish_stage(self, status: str, reason: str, current_time_ms: int):
        result = self.stage_results[-1]
        result.update(status=status, reason=reason, finished_at_ms=current_time_ms)
        if status == "completed":
            self.completed_stages.append(result["stage_id"])
        recorder = getattr(self.simulator, "_record", None)
        if callable(recorder):
            recorder("attack_stage_finished", stage_id=result["stage_id"],
                     action=result["action"], status=status, reason=reason)
        self.current_stage += 1
        self.next_stage_at_ms = current_time_ms + 100

    def metrics(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain.chain_id,
            "intent": self.chain.intent,
            "completed_stages": len(self.completed_stages),
            "total_stages": len(self.chain.stages),
            "skipped_stages": sum(item["status"] == "skipped" for item in self.stage_results),
            "failed_stages": sum(item["status"] == "failed" for item in self.stage_results),
            "pending_stages": sum(item["status"] == "pending" for item in self.stage_results),
            "unstarted_stages": len(self.chain.stages) - len(self.stage_results),
            "stages": list(self.stage_results),
        }


def json_like(value: Dict[str, Any]) -> str:
    return "|".join(f"{key}={value[key]!r}" for key in sorted(value))
