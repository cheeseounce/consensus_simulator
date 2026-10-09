from typing import Any, Dict, List

from core.message import Message, MessageFactory
from mod_system.mod_api import ConsensusModAPI, ModMetadata


class GeneratedConsensus(ConsensusModAPI):
    def __init__(self):
        super().__init__()
        self.nodes = {}
        self.current_time_ms = 0

    def get_metadata(self):
        return ModMetadata(
            mod_id="dyn_consensus_baseline_replan_1",
            name="Generated Consensus",
            version="1",
            author="llm",
            description="LLM-generated structured single-value consensus protocol.",
        )

    def get_required_message_types(self):
        return ["PAXOS_PREPARE", "PAXOS_PROMISE", "PAXOS_ACCEPT", "PAXOS_ACCEPTED", "PAXOS_DECIDE"]

    def set_current_time(self, current_time_ms):
        self.current_time_ms = current_time_ms

    def initialize_node(self, node_id, total_nodes, config):
        self.nodes[node_id] = {
            "total_nodes": total_nodes,
            "node_id": node_id,
            "quorum": total_nodes // 2 + 1,
            "round": 0,
            "promised_number": -1,
            "accepted_number": None,
            "accepted_value": None,
            "active_proposal": None,
            "candidate_value": None,
            "local_value": None,
            "promises": {},
            "accepts": set(),
            "processed_messages": set(),
            "phase": "idle",
            "decided": False,
            "final_value": None,
        }

    def propose(self, node_id, value):
        self.step(node_id, None, value, self.current_time_ms)
        return True

    def process_message(self, node_id, msg):
        self.step(node_id, msg, None, self.current_time_ms)

    def on_tick(self, node_id, current_time_ms):
        self.step(node_id, None, None, current_time_ms)

    def step(self, node_id, msg, value, current_time_ms):
        if msg.msg_type == "PAXOS_PREPARE":
            self._handle_prepare(node_id, state, msg)
        elif msg.msg_type == "PAXOS_PROMISE":
            self._handle_promise(node_id, state, msg)
        elif msg.msg_type == "PAXOS_ACCEPT":
            self._handle_accept(node_id, state, msg)
        elif msg.msg_type == "PAXOS_ACCEPTED":
            self._handle_accepted(node_id, state, msg)
        elif msg.msg_type == "PAXOS_DECIDE":
            certificate = set(msg.get_extra("certificate", []))
            if len(certificate) >= state["quorum"]:
                self._decide(state, msg.get_extra("content"))

            # New phase for handling duplicate messages
            if msg.msg_id in state["processed_messages"]:
                return

            state["processed_messages"].add(msg.msg_id)
            # Handle duplicate messages by reusing the previous proposal number
            if msg.msg_type == "PAXOS_PREPARE":
                self._handle_prepare(node_id, state, msg)
            elif msg.msg_type == "PAXOS_PROMISE":
                self._handle_promise(node_id, state, msg)
            elif msg.msg_type == "PAXOS_ACCEPT":
                self._handle_accept(node_id, state, msg)
            elif msg.msg_type == "PAXOS_ACCEPTED":
                self._handle_accepted(node_id, state, msg)
            elif msg.msg_type == "PAXOS_DECIDE":
                certificate = set(msg.get_extra("certificate", []))
                if len(certificate) >= state["quorum"]:
                    self._decide(state, msg.get_extra("content"))

            # Retry mechanism
            if state["phase"] == "prepare":
                self.send_message(MessageFactory.create(
                    "PAXOS_PREPARE", node_id, -1, proposal_num=state["active_proposal"]
                ))
            elif state["phase"] == "accept":
                self.send_message(MessageFactory.create(
                    "PAXOS_ACCEPT",
                    node_id,
                    -1,
                    proposal_num=state["active_proposal"],
                    content=state["candidate_value"],
                ))
            else:
                self.propose(node_id, state["local_value"])

    def is_consensus_reached(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("decided", False))

    def get_final_value(self, node_id):
        return self.nodes.get(node_id, {}).get("final_value")
