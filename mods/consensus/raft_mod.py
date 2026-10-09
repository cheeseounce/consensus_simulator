"""Leader election plus a single replicated Raft log entry."""
from typing import Any, Dict, List

from core.message import Message, MessageFactory
from mod_system.mod_api import ConsensusModAPI, ModMetadata


class RaftConsensusMod(ConsensusModAPI):
    def __init__(self):
        super().__init__()
        self.states: Dict[int, Dict[str, Any]] = {}
        self.current_time_ms = 0

    def set_current_time(self, current_time_ms: int):
        self.current_time_ms = current_time_ms

    def get_metadata(self) -> ModMetadata:
        return ModMetadata("raft_basic", "Basic Raft", "2.0.0", "Consensus Simulator Team", "Single-entry Raft with leader failover")

    def get_required_message_types(self) -> List[str]:
        return ["RAFT_REQUEST_VOTE", "RAFT_VOTE", "RAFT_APPEND", "RAFT_ACK", "RAFT_COMMIT"]

    def initialize_node(self, node_id: int, total_nodes: int, config: Dict[str, Any]):
        leader = int(config.get("leader_id", 0))
        self.states[node_id] = {
            "node_id": node_id,
            "total": total_nodes,
            "leader": leader,
            "quorum": total_nodes // 2 + 1,
            "term": 1,
            "role": "leader" if node_id == leader else "follower",
            "voted_for": None,
            "votes": set(),
            "log_value": None,
            "local_value": None,
            "acks": set(),
            "decided": False,
            "processed": set(),
            "retry_interval_ms": int(config.get("retry_interval_ms", 500)),
            "last_broadcast_ms": 0,
            "election_timeout_ms": int(config.get("election_timeout_ms", 400 + node_id * 200)),
            "election_deadline_ms": int(config.get("election_timeout_ms", 400 + node_id * 200)),
            "retries": 0,
            "max_retries": int(config.get("max_retries", 10)),
        }

    def propose(self, node_id: int, value: Any) -> bool:
        state = self.states[node_id]
        state["local_value"] = value
        if state["role"] == "leader":
            state["log_value"] = value
            state["acks"] = {node_id}
            self._append(node_id, state)
        return True

    def _append(self, node_id: int, state: Dict[str, Any]):
        self.send_message(MessageFactory.create(
            "RAFT_APPEND", node_id, -1, term=state["term"], index=1, content=state["log_value"]
        ))

    def _start_election(self, node_id: int, state: Dict[str, Any]):
        state["term"] += 1
        state["role"] = "candidate"
        state["leader"] = None
        state["voted_for"] = node_id
        state["votes"] = {node_id}
        state["election_deadline_ms"] = self.current_time_ms + state["election_timeout_ms"]
        self.send_message(MessageFactory.create(
            "RAFT_REQUEST_VOTE", node_id, -1, term=state["term"]
        ))

    def process_message(self, node_id: int, msg: Message):
        state = self.states[node_id]
        if msg.msg_id in state["processed"]:
            return
        state["processed"].add(msg.msg_id)
        term = int(msg.get_extra("term", 0))
        if term > state["term"]:
            state["term"] = term
            state["role"] = "follower"
            state["voted_for"] = None
        if term < state["term"]:
            return

        if msg.msg_type == "RAFT_REQUEST_VOTE":
            if state["voted_for"] in (None, msg.sender_id):
                state["voted_for"] = msg.sender_id
                state["election_deadline_ms"] = self.current_time_ms + state["election_timeout_ms"]
                self.send_message(MessageFactory.create(
                    "RAFT_VOTE", node_id, msg.sender_id, term=state["term"]
                ))
        elif msg.msg_type == "RAFT_VOTE" and state["role"] == "candidate":
            state["votes"].add(msg.sender_id)
            if len(state["votes"]) >= state["quorum"]:
                state["role"] = "leader"
                state["leader"] = node_id
                state["log_value"] = state["local_value"]
                state["acks"] = {node_id}
                state["last_broadcast_ms"] = self.current_time_ms
                self._append(node_id, state)
        elif msg.msg_type == "RAFT_APPEND":
            state["role"] = "follower"
            state["leader"] = msg.sender_id
            state["log_value"] = msg.get_extra("content")
            state["election_deadline_ms"] = self.current_time_ms + state["election_timeout_ms"]
            self.send_message(MessageFactory.create(
                "RAFT_ACK", node_id, msg.sender_id, term=term, index=1
            ))
        elif msg.msg_type == "RAFT_ACK" and state["role"] == "leader":
            state["acks"].add(msg.sender_id)
            if len(state["acks"]) >= state["quorum"] and not state["decided"]:
                state["decided"] = True
                self.send_message(MessageFactory.create(
                    "RAFT_COMMIT", node_id, -1, term=state["term"], index=1,
                    content=state["log_value"], certificate=sorted(state["acks"]),
                ))
        elif msg.msg_type == "RAFT_COMMIT":
            if len(set(msg.get_extra("certificate", []))) >= state["quorum"]:
                state["leader"] = msg.sender_id
                state["log_value"] = msg.get_extra("content")
                state["decided"] = True

    def on_tick(self, node_id: int, current_time_ms: int):
        state = self.states[node_id]
        if state["decided"]:
            return
        if state["role"] != "leader" and current_time_ms >= state["election_deadline_ms"]:
            self._start_election(node_id, state)
            return
        if state["role"] == "leader" and state["log_value"] is not None:
            if state["retries"] < state["max_retries"] and current_time_ms - state["last_broadcast_ms"] >= state["retry_interval_ms"]:
                state["last_broadcast_ms"] = current_time_ms
                state["retries"] += 1
                self._append(node_id, state)

    def is_consensus_reached(self, node_id: int) -> bool:
        return bool(self.states[node_id]["decided"])

    def get_final_value(self, node_id: int) -> Any:
        state = self.states[node_id]
        return state["log_value"] if state["decided"] else None

    def on_enable(self):
        super().on_enable()
        print("[RaftMod] Raft with failover enabled")
