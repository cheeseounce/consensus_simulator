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
            mod_id="dyn_consensus_consensus_0_0_039076",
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
            # Check for high-ballot attacks
            if msg.msg_type == 'HIGH_BALLOT':
                # Increase the quorum to handle high-ballot attacks
                self.quorum += 10

            # Process the message
            if msg is not None:
                msg_id = msg.msg_id
                if msg_id in self.processed_messages:
                    return  # Ignore duplicate messages
                self.processed_messages.add(msg_id)

                # Handle different message types
                if msg.msg_type == 'PREPARE':
                    # Send PAXOS_PREPARE promise
                    self.send_message(MessageFactory.create(PAXOS_PREPARE, msg.sender_id, msg.get_extra('key', default)))
                    self.promises[msg_id] = current_time_ms
                elif msg.msg_type == 'PROMISE':
                    # Collect a quorum and send PAXOS_ACCEPT
                    if len(self.promises) >= self.quorum:
                        self.send_message(MessageFactory.create(PAXOS_ACCEPT, msg.sender_id, msg.get_extra('key', default)))
                elif msg.msg_type == 'ACCEPT':
                    # Accept when number >= promised_number
                    if current_time_ms - self.promises[msg_id] >= self.promised_number:
                        self.accepts.add(msg.sender_id)
                        self.promises.pop(msg_id)
                elif msg.msg_type == 'ACCEPTED':
                    # Count matching accepts and decide at quorum
                    if len(self.accepts) >= self.quorum:
                        self.decided = True
                        self.final_value = value
                        self.decide()
                elif msg.msg_type == 'DECIDE':
                    # Finalize the consensus
                    self.decide()

    def is_consensus_reached(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("decided", False))

    def get_final_value(self, node_id):
        return self.nodes.get(node_id, {}).get("final_value")
