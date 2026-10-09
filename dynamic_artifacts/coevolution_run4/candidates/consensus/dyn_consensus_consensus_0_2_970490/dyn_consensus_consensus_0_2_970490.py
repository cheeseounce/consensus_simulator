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
            mod_id="dyn_consensus_consensus_0_2_970490",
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
        def step(self, node_id, msg, value, current_time_ms):
            if msg is not None and msg.msg_id in self.processed_messages:
                return
            if msg is not None:
                self.processed_messages.add(msg.msg_id)
            if value is not None:
                self.local_value = value
                self.round += 1
                self.promised_number = max(self.promised_number + 1, self.round * self.total_nodes + node_id)
                self.active_proposal = self.promised_number
                self.promises = {node_id: (self.accepted_number, self.accepted_value)}
                self.accepts = set()
                self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=self.promised_number))
            elif msg is not None and msg.msg_type == "PAXOS_PREPARE":
                number = msg.get_extra("proposal_num", -1)
                if number >= self.promised_number:
                    self.promised_number = number
                    self.send_message(MessageFactory.create("PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=number, accepted_num=self.accepted_number, accepted_value=self.accepted_value))
            elif msg is not None and msg.msg_type == "PAXOS_PROMISE":
                number = msg.get_extra("proposal_num", -1)
                if self.phase == "prepare" and number == self.active_proposal:
                    self.promises[msg.sender_id] = (msg.get_extra("accepted_num"), msg.get_extra("accepted_value"))
                    if len(self.promises) >= self.quorum:
                        accepted = [(n, v) for n, v in self.promises.values() if n is not None]
                        candidate = max(accepted, key=lambda item: item[0])[1] if accepted else self.local_value
                        self.candidate_value = candidate
                        self.phase = "accept"
                        self.accepted_number = number
                        self.accepted_value = candidate
                        self.accepts = {node_id}
                        self.send_message(MessageFactory.create("PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate))
            elif msg is not None and msg.msg_type == "PAXOS_ACCEPT":
                number = msg.get_extra("proposal_num", -1)
                if number >= self.promised_number:
                    self.promised_number = number
                    self.accepted_number = number
                    self.accepted_value = msg.get_extra("content")
                    self.send_message(MessageFactory.create("PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=self.accepted_value))
            elif msg is not None and msg.msg_type == "PAXOS_ACCEPTED":
                number = msg.get_extra("proposal_num", -1)
                if self.phase == "accept" and number == self.active_proposal and msg.get_extra("content") == self.candidate_value:
                    self.accepts.add(msg.sender_id)
                    if len(self.accepts) >= self.quorum:
                        self.decided = True
                        self.final_value = self.candidate_value
                        self.send_message(MessageFactory.create("PAXOS_DECIDE", node_id, -1, proposal_num=number, content=self.final_value, certificate=sorted(self.accepts)))
            elif msg is not None and msg.msg_type == "PAXOS_DECIDE":
                if msg.get_extra("content") is not None:
                    self.decided = True
                    self.final_value = msg.get_extra("content")

    def is_consensus_reached(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("decided", False))

    def get_final_value(self, node_id):
        return self.nodes.get(node_id, {}).get("final_value")
