"""Single-request PBFT-style consensus for message-level experiments."""
from collections import defaultdict
from typing import Any, Dict, List

from core.message import Message, MessageFactory
from mod_system.mod_api import ConsensusModAPI, ModMetadata


class PBFTConsensusMod(ConsensusModAPI):
    def __init__(self):
        super().__init__()
        self.states: Dict[int, Dict[str, Any]] = {}
        self.current_time_ms = 0

    def set_current_time(self, current_time_ms: int):
        self.current_time_ms = current_time_ms

    def get_metadata(self) -> ModMetadata:
        return ModMetadata("pbft_basic", "Basic PBFT", "1.0.0", "Consensus Simulator Team", "Single-request PBFT message flow")

    def get_required_message_types(self) -> List[str]:
        return ["PBFT_PREPREPARE", "PBFT_PREPARE", "PBFT_COMMIT"]

    def initialize_node(self, node_id: int, total_nodes: int, config: Dict[str, Any]):
        fault_limit = max(0, (total_nodes - 1) // 3)
        self.states[node_id] = {
            "leader": int(config.get("leader_id", 0)),
            "view": int(config.get("initial_view", 0)),
            "total": total_nodes,
            "quorum": min(total_nodes, 2 * fault_limit + 1),
            "value": None,
            "prepares": defaultdict(set),
            "commits": defaultdict(set),
            "commit_sent": set(),
            "decided": False,
            "processed": set(),
            "retry_interval_ms": int(config.get("retry_interval_ms", 500)),
            "last_broadcast_ms": 0,
            "retries": 0,
            "max_retries": int(config.get("max_retries", 5)),
            "local_value": None,
            "view_timeout_ms": int(config.get("view_timeout_ms", 500)),
            "last_progress_ms": 0,
        }

    def propose(self, node_id: int, value: Any) -> bool:
        state = self.states[node_id]
        state["local_value"] = value
        if node_id == state["leader"]:
            state["value"] = value
            self.send_message(MessageFactory.create("PBFT_PREPREPARE", node_id, -1, view=state["view"], sequence=1, content=value))
            self._broadcast_prepare(node_id, state, value)
        return True

    def process_message(self, node_id: int, msg: Message):
        state = self.states[node_id]
        if msg.msg_id in state["processed"] or state["decided"]:
            return
        state["processed"].add(msg.msg_id)
        value = msg.get_extra("content")
        view = int(msg.get_extra("view", state["view"]))
        if msg.msg_type == "PBFT_PREPREPARE" and view >= state["view"] and msg.sender_id == view % state["total"]:
            state["view"] = view
            state["leader"] = msg.sender_id
            state["last_progress_ms"] = self.current_time_ms
            if state["value"] not in (None, value):
                return
            state["value"] = value
            self._broadcast_prepare(node_id, state, value)
        elif msg.msg_type == "PBFT_PREPARE" and view == state["view"] and value == state["value"]:
            state["last_progress_ms"] = self.current_time_ms
            state["prepares"][(view, repr(value))].add(msg.sender_id)
            self._maybe_commit(node_id, state, value)
        elif msg.msg_type == "PBFT_COMMIT" and view == state["view"] and value == state["value"]:
            state["last_progress_ms"] = self.current_time_ms
            key = (view, repr(value))
            state["commits"][key].add(msg.sender_id)
            if len(state["commits"][key]) >= state["quorum"]:
                state["decided"] = True

    def _broadcast_prepare(self, node_id: int, state: Dict[str, Any], value: Any):
        key = (state["view"], repr(value))
        state["prepares"][key].add(node_id)
        self.send_message(MessageFactory.create("PBFT_PREPARE", node_id, -1, view=state["view"], sequence=1, content=value))
        self._maybe_commit(node_id, state, value)

    def _maybe_commit(self, node_id: int, state: Dict[str, Any], value: Any):
        key = (state["view"], repr(value))
        if len(state["prepares"][key]) >= state["quorum"] and key not in state["commit_sent"]:
            state["commit_sent"].add(key)
            state["commits"][key].add(node_id)
            self.send_message(MessageFactory.create("PBFT_COMMIT", node_id, -1, view=state["view"], sequence=1, content=value))

    def on_tick(self, node_id: int, current_time_ms: int):
        state = self.states[node_id]
        if state["decided"]:
            return
        if current_time_ms - state["last_progress_ms"] >= state["view_timeout_ms"]:
            state["view"] += 1
            state["leader"] = state["view"] % state["total"]
            state["last_progress_ms"] = current_time_ms
            state["prepares"].clear()
            state["commits"].clear()
            state["commit_sent"].clear()
            if node_id == state["leader"]:
                state["value"] = state["local_value"]
                self.send_message(MessageFactory.create(
                    "PBFT_PREPREPARE", node_id, -1,
                    view=state["view"], sequence=1, content=state["value"],
                ))
                self._broadcast_prepare(node_id, state, state["value"])
            return
        if node_id != state["leader"] or state["retries"] >= state["max_retries"]:
            return
        if current_time_ms - state["last_broadcast_ms"] >= state["retry_interval_ms"]:
            state["last_broadcast_ms"] = current_time_ms
            state["retries"] += 1
            self.send_message(MessageFactory.create("PBFT_PREPREPARE", node_id, -1, view=state["view"], sequence=1, content=state["value"]))

    def is_consensus_reached(self, node_id: int) -> bool:
        return bool(self.states[node_id]["decided"])

    def get_final_value(self, node_id: int) -> Any:
        return self.states[node_id]["value"] if self.states[node_id]["decided"] else None

    def on_enable(self):
        super().on_enable()
        print("[PBFTMod] Basic PBFT enabled")
