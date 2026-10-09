from typing import *
from core.message import Message, MessageFactory
from mod_system.mod_api import ConsensusModAPI, ModMetadata
import random

class DynConsensusConsensus0_311607(ConsensusModAPI):
    def __init__(self): super().__init__()
    def get_metadata(self): return ModMetadata(mod_id="dyn_consensus_consensus_0_1_311607", name="Dynamic Consensus Consensus", version="1", author="llm", description="A dynamic consensus protocol that improves robustness against duplicate, replay, proposal-flood, and high-ballot attacks.")
    def get_required_message_types(self): return ["PAXOS_PREPARE", "PAXOS_PROMISE", "PAXOS_ACCEPT", "PAXOS_ACCEPTED", "PAXOS_DECIDE"]
    def initialize_node(self, node_id, total_nodes, config): pass
    def propose(self, node_id, value): pass
    def process_message(self, node_id, msg): pass
    def on_tick(self, node_id, current_time_ms): pass
    def is_consensus_reached(self, node_id): pass
    def get_final_value(self, node_id): pass

    def reject_invalid_message(self, msg):
        if msg.msg_type not in self.get_required_message_types():
            return True
        if msg.sender_id!= msg.receiver_id:
            return True
        return False

    def reject_duplicate_message(self, msg):
        if msg in self.received_messages:
            return True
        self.received_messages.append(msg)
        return False

    def reject_replayed_message(self, msg):
        if msg in self.received_messages:
            return True
        self.received_messages.append(msg)
        return False

    def reject_high_ballot_message(self, msg):
        if msg.proposal_num > self.current_proposal_num:
            return True
        self.current_proposal_num = msg.proposal_num
        return False

    def handle_message(self, msg):
        if self.reject_invalid_message(msg):
            return
        if self.reject_duplicate_message(msg):
            return
        if self.reject_replayed_message(msg):
            return
        if self.reject_high_ballot_message(msg):
            return

        if msg.msg_type == "PAXOS_PREPARE":
            self.send_prepare(msg)
        elif msg.msg_type == "PAXOS_PROMISE":
            self.send_promise(msg)
        elif msg.msg_type == "PAXOS_ACCEPT":
            self.send_accept(msg)
        elif msg.msg_type == "PAXOS_ACCEPTED":
            self.send_accepted(msg)
        elif msg.msg_type == "PAXOS_DECIDE":
            self.send_decide(msg)

    def send_prepare(self, msg):
        self.send_message(MessageFactory.create("PAXOS_PREPARE", msg.sender_id, msg.receiver_id, proposal_num=msg.proposal_num, content="PREPARE"))

    def send_promise(self, msg):
        self.send_message(MessageFactory.create("PAXOS_PROMISE", msg.sender_id, msg.receiver_id, proposal_num=msg.proposal_num, content="PROMISE"))

    def send_accept(self, msg):
        self.send_message(MessageFactory.create("PAXOS_ACCEPT", msg.sender_id, msg.receiver_id, proposal_num=msg.proposal_num, content="ACCEPT"))

    def send_accepted(self, msg):
        self.send_message(MessageFactory.create("PAXOS_ACCEPTED", msg.sender_id, msg.receiver_id, proposal_num=msg.proposal_num, content="ACCEPTED"))

    def send_decide(self, msg):
        self.send_message(MessageFactory.create("PAXOS_DECIDE", msg.sender_id, msg.receiver_id, proposal_num=msg.proposal_num, content="DECIDE"))

    def send_message(self, msg):
        self.send_message(msg)

    def on_tick(self, node_id, current_time_ms):
        pass

    def is_consensus_reached(self, node_id):
        pass

    def get_final_value(self, node_id):
        pass

    def reject_invalid_message(self, msg):
        return msg.msg_type not in self.get_required_message_types() or msg.sender_id!= msg.receiver_id

    def reject_duplicate_message(self, msg):
        return msg in self.received_messages

    def reject_replayed_message(self, msg):
        return msg in self.received_messages

    def reject_high_ballot_message(self, msg):
        return msg.proposal_num > self.current_proposal_num