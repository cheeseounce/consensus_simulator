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
            mod_id="dyn_consensus_consensus_1_0_039076",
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
        # dynamic consensus mechanism implementation
        def step(self, node_id, msg, value, current_time_ms):
            if msg is not None:
                msg_type = msg.msg_type
                sender_id = msg.sender_id
                extra = msg.get_extra('key', default)
                self.send_message(MessageFactory.create(msg_type, sender_id, extra))

            if node_id == self.total_nodes - 1:  # last node in the cluster
                if self.quorum > self.promised_number:  # quorum is greater than promised number
                    self.active_proposal = value  # set active proposal to current value
                    self.promised_number += 1  # increment promised number
                    self.processed_messages.add(msg.msg_id)  # add message ID to processed messages
                    self.send_message(MessageFactory.create('PAXOS_PREPARE', sender_id, value))  # send PAXOS_PREPARE

            if self.phase == 'PAXOS_PREPARE':
                if self.quorum > self.promised_number:  # quorum is greater than promised number
                    self.active_proposal = value  # set active proposal to current value
                    self.promised_number += 1  # increment promised number
                    self.processed_messages.add(msg.msg_id)  # add message ID to processed messages
                    self.send_message(MessageFactory.create('PAXOS_PREPARE', sender_id, value))  # send PAXOS_PREPARE

            if self.phase == 'PAXOS_PROMISE':
                if self.quorum > self.promised_number:  # quorum is greater than promised number
                    self.active_proposal = value  # set active proposal to current value
                    self.promised_number += 1  # increment promised number
                    self.processed_messages.add(msg.msg_id)  # add message ID to processed messages
                    self.send_message(MessageFactory.create('PAXOS_PROMISE', sender_id, value))  # send PAXOS_PROMISE

            if self.phase == 'PAXOS_ACCEPT':
                if self.quorum > self.promised_number:  # quorum is greater than promised number
                    self.active_proposal = value  # set active proposal to current value
                    self.promised_number += 1  # increment promised number
                    self.processed_messages.add(msg.msg_id)  # add message ID to processed messages
                    self.send_message(MessageFactory.create('PAXOS_ACCEPT', sender_id, value))  # send PAXOS_ACCEPT

            if self.phase == 'PAXOS_ACCEPTED':
                if self.quorum > self.promised_number:  # quorum is greater than promised number
                    self.active_proposal = value  # set active proposal to current value
                    self.promised_number += 1  # increment promised number
                    self.processed_messages.add(msg.msg_id)  # add message ID to processed messages
                    self.send_message(MessageFactory.create('PAXOS_ACCEPTED', sender_id, value))  # send PAXOS_ACCEPTED

    def is_consensus_reached(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("decided", False))

    def get_final_value(self, node_id):
        return self.nodes.get(node_id, {}).get("final_value")
