"""Bounded, composable consensus-message attack actions with execution receipts."""
from typing import Any, Dict

from core.message import Message, MessageFactory
from mod_system.mod_api import MaliciousModAPI, ModMetadata


ACTION_PARAMETERS = {
    "observe_message_types": {}, "observe_topology": {}, "capture_valid_message": {},
    "forge_conflicting_accepts": {}, "equivocate_by_receiver": {},
    "raise_proposal_number": {"proposal_jump": (1, 1_000_000)},
    "counter_higher_ballot": {"proposal_jump": (1, 1_000_000)},
    "flood_prepare": {"batch_size": (1, 100), "interval_ms": (1, 60_000)},
    "wait": {"milliseconds": (0, 60_000)},
    "replay_captured_message": {"count": (1, 100)},
    "delay_message_type": {"message_type": None, "milliseconds": (0, 60_000)},
    "increase_delay": {"milliseconds": (0, 60_000)},
}
CONSENSUS_MESSAGE_TYPES = {
    "PAXOS_PREPARE", "PAXOS_PROMISE", "PAXOS_ACCEPT", "PAXOS_ACCEPTED", "PAXOS_DECIDE",
    "PBFT_PREPREPARE", "PBFT_PREPARE", "PBFT_COMMIT", "RAFT_REQUEST_VOTE", "RAFT_VOTE",
    "RAFT_APPEND", "RAFT_ACK", "RAFT_COMMIT",
}


def _bounded_integer(value, minimum, maximum, key):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer between {minimum} and {maximum}")
    return value


class DoSAttackMod(MaliciousModAPI):
    def __init__(self):
        super().__init__()
        self.node_states: Dict[int, Dict[str, Any]] = {}
        self.current_time_ms = 0

    def get_metadata(self) -> ModMetadata:
        return ModMetadata(
            mod_id="dyn_attack_baseline", name="Consensus Message Attack Chain", version="2.1.0",
            author="Security Research Team",
            description="Audited proposal pressure, replay and conflicting-message stages",
        )

    def initialize_node(self, node_id: int, total_nodes: int, config: Dict[str, Any]):
        chain = config.get("attack_chain", {})
        self.node_states[node_id] = {
            "total_nodes": total_nodes, "sent": 0,
            "max_attacks": _bounded_integer(config.get("max_attacks", 40), 0, 10_000, "max_attacks"),
            "batch_size": _bounded_integer(config.get("batch_size", 5), 1, 100, "batch_size"),
            "interval_ms": _bounded_integer(config.get("interval_ms", 150), 1, 60_000, "interval_ms"),
            "proposal_jump": _bounded_integer(config.get("proposal_jump", 1_000), 1, 1_000_000, "proposal_jump"),
            "proposal_number": _bounded_integer(config.get("initial_proposal", 1_000 + node_id), 0, 1_000_000_000, "initial_proposal"),
            "last_attack_ms": -1, "active": True, "stage": "reconnaissance",
            "stage_action": None, "stage_started_ms": None, "counter_attacks": 0,
            "intent": chain.get("intent", "availability_disruption"),
            "captured": None, "observed_types": set(), "conflicting_values": None,
            "replay_count": _bounded_integer(config.get("count", 10), 1, 100, "count"),
            "pressure_message_type": None, "pressure_duration_ms": 200,
            "pressure_until_ms": -1, "pressure_triggered": False, "counter_pending": False,
        }

    def set_current_time(self, current_time_ms: int):
        self.current_time_ms = current_time_ms

    def execute_attack(self, node_id: int, value: Any) -> bool:
        return node_id in self.node_states

    def begin_stage(self, node_id: int, stage_id: str, action: str, current_time_ms: int):
        """A new stage pauses the previous stage's periodic action, including waits."""
        state = self.node_states[node_id]
        state.update(stage=action, stage_action=action, stage_id=stage_id,
                     stage_started_ms=current_time_ms)

    @staticmethod
    def _validate_parameters(action: str, parameters: Dict[str, Any]):
        if action not in ACTION_PARAMETERS:
            raise ValueError(f"unsupported attack action: {action}")
        if not isinstance(parameters, dict):
            raise ValueError("action parameters must be an object")
        schema = ACTION_PARAMETERS[action]
        unknown = set(parameters) - set(schema)
        if unknown:
            raise ValueError(f"unsupported parameters for {action}: {sorted(unknown)}")
        for key, value in parameters.items():
            limits = schema[key]
            if limits is None:
                if not isinstance(value, str) or value not in CONSENSUS_MESSAGE_TYPES:
                    raise ValueError("message_type must name a supported consensus message")
            else:
                _bounded_integer(value, *limits, key)

    @staticmethod
    def _receipt(status="completed", reason="action_completed", **details):
        return {"status": status, "reason": reason, **details}

    def execute_stage(self, node_id: int, action: str, parameters: Dict[str, Any], current_time_ms: int):
        self._validate_parameters(action, parameters)
        state = self.node_states.get(node_id)
        if not state or not state["active"]:
            return self._receipt("skipped", "node_inactive")
        self.current_time_ms = current_time_ms
        if state["stage_action"] != action:
            self.begin_stage(node_id, action, action, current_time_ms)
        state.update({key: value for key, value in parameters.items()
                      if key in {"proposal_jump", "batch_size", "interval_ms"}})
        if action == "observe_topology":
            return self._receipt(recipients=[i for i in range(state["total_nodes"]) if i != node_id])
        if action == "observe_message_types":
            types = sorted(state["observed_types"])
            return self._receipt("completed" if types else "pending", "observed_messages" if types else "awaiting_message",
                                 message_types=types)
        if action == "capture_valid_message":
            captured = state["captured"]
            return self._receipt("completed" if captured else "pending", "captured_message" if captured else "awaiting_message",
                                 message_type=captured.msg_type if captured else None)
        if action == "wait":
            duration = parameters.get("milliseconds", 200)
            due = state["stage_started_ms"] + duration
            return self._receipt("completed" if current_time_ms >= due else "pending", "simulation_time_wait",
                                 waiting_until_ms=due, elapsed_ms=current_time_ms - state["stage_started_ms"])
        if action == "replay_captured_message":
            state["replay_count"] = parameters.get("count", 10)
            if state["captured"] is None:
                return self._receipt("pending", "awaiting_captured_message")
            return self._sent_receipt(self._replay(node_id, state))
        if action in {"raise_proposal_number", "flood_prepare", "counter_higher_ballot",
                      "forge_conflicting_accepts", "equivocate_by_receiver"}:
            if not any(kind.startswith("PAXOS_") for kind in state["observed_types"]):
                return self._receipt("skipped", "requires_observed_paxos_messages")
        if action == "raise_proposal_number":
            state["stage"] = "proposal_hijack"
            return self._sent_receipt(self._send_batch(node_id, state, count=1))
        if action == "flood_prepare":
            state["stage"] = "flood"
            return self._sent_receipt(self._send_batch(node_id, state))
        if action == "counter_higher_ballot":
            state["stage"] = "adaptive_counter"
            return self._receipt(reason="armed_for_higher_ballot", messages_sent=0)
        if action == "forge_conflicting_accepts":
            state["conflicting_values"] = ("FORGED_A", "FORGED_B")
            return self._receipt(reason="conflicting_payloads_prepared", messages_sent=0)
        if action == "equivocate_by_receiver":
            if not state["conflicting_values"]:
                return self._receipt("skipped", "conflicting_payloads_not_prepared")
            return self._sent_receipt(self._send_equivocation(node_id, state))
        if action == "delay_message_type":
            state["stage"] = "delay_pressure"
            state["pressure_message_type"] = parameters.get("message_type", "PAXOS_PREPARE")
            state["pressure_duration_ms"] = parameters.get("milliseconds", 200)
            state["pressure_triggered"] = False
            return self._receipt(reason="pressure_not_network_delay", armed=True,
                                 trigger=state["pressure_message_type"], duration_ms=state["pressure_duration_ms"])
        if action == "increase_delay":
            if state["pressure_message_type"] is None:
                return self._receipt("skipped", "message_pressure_not_armed")
            state["stage"] = "delay_pressure"
            extension = parameters.get("milliseconds", 500)
            state["pressure_duration_ms"] = min(60_000, state["pressure_duration_ms"] + extension)
            if state["pressure_triggered"]:
                state["pressure_until_ms"] += extension
            return self._receipt(reason="pressure_not_network_delay", armed=True,
                                 duration_ms=state["pressure_duration_ms"])

    def _sent_receipt(self, count):
        return self._receipt("completed" if count else "skipped",
                             "messages_emitted" if count else "message_budget_exhausted", messages_sent=count)

    def _emit(self, state, message):
        if state["sent"] >= state["max_attacks"]:
            return False
        self.send_message(message)
        state["sent"] += 1
        return True

    def _send_equivocation(self, node_id: int, state: Dict[str, Any]):
        state["stage"] = "equivocation"
        state["proposal_number"] += state["proposal_jump"]
        sent = 0
        for receiver in range(state["total_nodes"]):
            if receiver == node_id:
                continue
            sent += self._emit(state, MessageFactory.create(
                "PAXOS_ACCEPT", node_id, receiver, proposal_num=state["proposal_number"],
                content=state["conflicting_values"][receiver % 2], malicious=True, attack_stage="equivocation"))
        return sent

    def _send_batch(self, node_id: int, state: Dict[str, Any], count=None):
        sent = 0
        for _ in range(min(count if count is not None else state["batch_size"],
                           state["max_attacks"] - state["sent"])):
            state["proposal_number"] += state["proposal_jump"]
            sent += self._emit(state, MessageFactory.create(
                "PAXOS_PREPARE", node_id, -1, proposal_num=state["proposal_number"],
                content="ATTACK_PROBE", attack_stage=state["stage"], malicious=True))
        state["last_attack_ms"] = self.current_time_ms
        return sent

    def process_message(self, node_id: int, msg: Message):
        state = self.node_states.get(node_id)
        if not state or not state["active"] or msg.get_extra("malicious", False):
            return
        state["observed_types"].add(msg.msg_type)
        if state["captured"] is None and msg.msg_type in CONSENSUS_MESSAGE_TYPES:
            state["captured"] = msg.clone()
        if state["stage"] == "delay_pressure" and msg.msg_type == state["pressure_message_type"]:
            state["pressure_triggered"] = True
            state["pressure_until_ms"] = self.current_time_ms + state["pressure_duration_ms"]
            if state["pressure_duration_ms"] > 0:
                self._send_batch(node_id, state)
        if msg.msg_type == "PAXOS_PREPARE" and state["stage"] == "adaptive_counter":
            number = msg.get_extra("proposal_num", -1)
            if type(number) is int and number >= state["proposal_number"]:
                state["proposal_number"] = number
                state["counter_attacks"] += 1
                state["counter_pending"] = True

    def on_tick(self, node_id: int, current_time_ms: int):
        self.current_time_ms = current_time_ms
        state = self.node_states.get(node_id)
        if not state or not state["active"]:
            return
        periodic = state["stage"] == "flood"
        periodic |= state["stage"] == "adaptive_counter" and state["counter_pending"]
        periodic |= state["stage"] == "delay_pressure" and state["pressure_triggered"] and current_time_ms < state["pressure_until_ms"]
        if periodic and (state["last_attack_ms"] < 0 or current_time_ms - state["last_attack_ms"] >= state["interval_ms"]):
            self._send_batch(node_id, state)
            state["counter_pending"] = False

    def _replay(self, node_id: int, state: Dict[str, Any]):
        captured = state["captured"]
        state["stage"] = "replay"
        sent = 0
        for _ in range(min(state["replay_count"], state["max_attacks"] - state["sent"])):
            payload = dict(captured.extra_data)
            payload.update(replay_of=captured.msg_id, malicious=True, attack_stage="replay")
            sent += self._emit(state, MessageFactory.create(captured.msg_type, node_id, -1, **payload))
        return sent

    def is_active(self, node_id: int) -> bool:
        # Budget exhaustion stops emissions, not later observation/wait stages.
        return bool(self.node_states.get(node_id, {}).get("active", False))

    def get_attack_description(self) -> str:
        return "Executes bounded proposal pressure, conflicting payloads and replay; never delays honest network traffic"

    def get_metrics(self, node_id: int) -> Dict[str, Any]:
        state = self.node_states.get(node_id, {})
        return {"messages_sent": state.get("sent", 0), "counter_attacks": state.get("counter_attacks", 0),
                "stage": state.get("stage", "unknown"), "budget_exhausted": state.get("sent", 0) >= state.get("max_attacks", 0),
                "pressure_triggered": state.get("pressure_triggered", False),
                "pressure_semantics": "pressure_not_network_delay"}

    def on_enable(self):
        super().on_enable()
        print("[DoSMod] Consensus message attack chain enabled")
