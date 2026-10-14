"""A small but safety-correct single-decree Paxos Mod."""
from typing import Any, Dict, List, Optional, Tuple

from core.message import Message, MessageFactory
from mod_system.mod_api import ConsensusModAPI, ModMetadata


class PaxosConsensusMod(ConsensusModAPI):
    def __init__(self):
        super().__init__()
        self.node_states: Dict[int, Dict[str, Any]] = {}

    def get_metadata(self) -> ModMetadata:
        return ModMetadata(
            mod_id="paxos_basic",
            name="Single-Decree Paxos",
            version="2.0.0",
            author="Consensus Simulator Team",
            description="Quorum-based Paxos with accepted-value recovery and retries",
        )

    def get_required_message_types(self) -> List[str]:
        return ["PAXOS_PREPARE", "PAXOS_PROMISE", "PAXOS_ACCEPT", "PAXOS_ACCEPTED", "PAXOS_DECIDE"]

    def initialize_node(self, node_id: int, total_nodes: int, config: Dict[str, Any]):
        self.node_states[node_id] = {
            "node_id": node_id,
            "total_nodes": total_nodes,
            "quorum": total_nodes // 2 + 1,
            "round": 0,
            "proposal_number": -1,
            "active_proposal": None,
            "local_value": None,
            "candidate_value": None,
            "promised_number": -1,
            "accepted_number": None,
            "accepted_value": None,
            "promises": {},
            "accepts": set(),
            "processed_messages": set(),
            "phase": "idle",
            "decided": False,
            "final_value": None,
            "decision_number": None,
            "decision_certificate": [],
            "last_proposal_ms": 0,
            "retry_interval_ms": int(config.get("retry_interval_ms", 300)),
            "max_retries": int(config.get("max_retries", 5)),
            "retries": 0,
        }

    def _next_proposal_number(self, state: Dict[str, Any]) -> int:
        state["round"] = max(
            state["round"] + 1,
            (state["promised_number"] // state["total_nodes"]) + 1,
        )
        return state["round"] * state["total_nodes"] + state["node_id"]

    def propose(self, node_id: int, value: Any) -> bool:
        state = self.node_states.get(node_id)
        if not state or state["decided"]:
            return bool(state and state["decided"])
        state["local_value"] = value
        proposal_number = self._next_proposal_number(state)
        state["proposal_number"] = proposal_number
        state["active_proposal"] = proposal_number
        state["promised_number"] = proposal_number
        state["promises"] = {
            node_id: (state["accepted_number"], state["accepted_value"])
        }
        state["accepts"] = set()
        state["phase"] = "prepare"
        self.send_message(MessageFactory.create(
            "PAXOS_PREPARE", node_id, -1, proposal_num=proposal_number
        ))
        return True

    def process_message(self, node_id: int, msg: Message):
        state = self.node_states.get(node_id)
        if not state or msg.msg_id in state["processed_messages"]:
            return
        state["processed_messages"].add(msg.msg_id)
        if state["decided"] and msg.msg_type in ("PAXOS_PREPARE", "PAXOS_ACCEPT"):
            self._send_decision(node_id, state, msg.sender_id)
            return
        if msg.msg_type == "PAXOS_PREPARE":
            self._handle_prepare(node_id, state, msg)
        elif msg.msg_type == "PAXOS_PROMISE":
            self._handle_promise(node_id, state, msg)
        elif msg.msg_type == "PAXOS_ACCEPT":
            self._handle_accept(node_id, state, msg)
        elif msg.msg_type == "PAXOS_ACCEPTED":
            self._handle_accepted(node_id, state, msg)
        elif msg.msg_type == "PAXOS_DECIDE":
            certificate = msg.get_extra("certificate", [])
            if len(set(certificate)) >= state["quorum"]:
                self._decide(
                    state, msg.get_extra("content"), msg.get_extra("proposal_num"),
                    list(certificate),
                )

    def _handle_prepare(self, node_id: int, state: Dict[str, Any], msg: Message):
        number = msg.get_extra("proposal_num", -1)
        if number < state["promised_number"]:
            return
        state["promised_number"] = number
        self.send_message(MessageFactory.create(
            "PAXOS_PROMISE",
            node_id,
            msg.sender_id,
            proposal_num=number,
            accepted_num=state["accepted_number"],
            accepted_value=state["accepted_value"],
        ))

    def _handle_promise(self, node_id: int, state: Dict[str, Any], msg: Message):
        number = msg.get_extra("proposal_num", -1)
        if state["phase"] != "prepare" or number != state["active_proposal"]:
            return
        state["promises"][msg.sender_id] = (
            msg.get_extra("accepted_num"), msg.get_extra("accepted_value")
        )
        if len(state["promises"]) < state["quorum"]:
            return
        if state["promised_number"] > number:
            return
        accepted: List[Tuple[int, Any]] = [
            (accepted_num, value)
            for accepted_num, value in state["promises"].values()
            if accepted_num is not None
        ]
        candidate = max(accepted, key=lambda item: item[0])[1] if accepted else state["local_value"]
        state["candidate_value"] = candidate
        state["phase"] = "accept"
        # The proposer also acts as an acceptor.
        state["accepted_number"] = number
        state["accepted_value"] = candidate
        state["accepts"] = {node_id}
        self.send_message(MessageFactory.create(
            "PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate
        ))

    def _handle_accept(self, node_id: int, state: Dict[str, Any], msg: Message):
        number = msg.get_extra("proposal_num", -1)
        if number < state["promised_number"]:
            return
        state["promised_number"] = number
        state["accepted_number"] = number
        state["accepted_value"] = msg.get_extra("content")
        self.send_message(MessageFactory.create(
            "PAXOS_ACCEPTED",
            node_id,
            msg.sender_id,
            proposal_num=number,
            content=state["accepted_value"],
        ))

    def _handle_accepted(self, node_id: int, state: Dict[str, Any], msg: Message):
        number = msg.get_extra("proposal_num", -1)
        if state["phase"] != "accept" or number != state["active_proposal"]:
            return
        if msg.get_extra("content") != state["candidate_value"]:
            return
        state["accepts"].add(msg.sender_id)
        if len(state["accepts"]) >= state["quorum"]:
            self._decide(state, state["candidate_value"], number, sorted(state["accepts"]))
            self._send_decision(node_id, state)

    def _send_decision(self, node_id: int, state: Dict[str, Any], receiver_id: int = -1):
        self.send_message(MessageFactory.create(
            "PAXOS_DECIDE",
            node_id,
            receiver_id,
            proposal_num=state["decision_number"],
            content=state["final_value"],
            certificate=list(state["decision_certificate"]),
        ))

    @staticmethod
    def _decide(state: Dict[str, Any], value: Any, number: int, certificate: List[int]):
        if state["decided"]:
            if state["final_value"] != value:
                raise RuntimeError("Paxos safety violation: conflicting decision")
            return
        state["decided"] = True
        state["final_value"] = value
        state["decision_number"] = number
        state["decision_certificate"] = list(certificate)
        state["phase"] = "decided"

    def on_tick(self, node_id: int, current_time_ms: int):
        state = self.node_states.get(node_id)
        if not state or state["decided"] or state["retries"] >= state["max_retries"]:
            return
        if current_time_ms - state["last_proposal_ms"] >= state["retry_interval_ms"]:
            state["last_proposal_ms"] = current_time_ms
            state["retries"] += 1
            active = state["active_proposal"]
            # Preserve acknowledgements when a packet is merely lost. Starting
            # a fresh ballot on every timer used to erase useful progress and
            # could livelock four honest proposers on a lossy P2P topology.
            if active is not None and state["promised_number"] > active:
                self.propose(node_id, state["local_value"])
            elif state["phase"] == "prepare":
                self.send_message(MessageFactory.create(
                    "PAXOS_PREPARE", node_id, -1, proposal_num=active
                ))
            elif state["phase"] == "accept":
                self.send_message(MessageFactory.create(
                    "PAXOS_ACCEPT",
                    node_id,
                    -1,
                    proposal_num=active,
                    content=state["candidate_value"],
                ))
            else:
                self.propose(node_id, state["local_value"])

    def is_consensus_reached(self, node_id: int) -> bool:
        return bool(self.node_states.get(node_id, {}).get("decided", False))

    def get_final_value(self, node_id: int) -> Any:
        return self.node_states.get(node_id, {}).get("final_value")

    def should_continue_after_decision(self, node_id: int) -> bool:
        return True

    def on_enable(self):
        super().on_enable()
        print("[PaxosMod] Single-Decree Paxos enabled")
