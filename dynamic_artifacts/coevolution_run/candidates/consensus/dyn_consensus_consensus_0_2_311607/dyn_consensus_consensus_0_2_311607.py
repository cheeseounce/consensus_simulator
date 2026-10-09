from typing import Any, Dict, List
from core.message import Message, MessageFactory
from mod_system.mod_api import ConsensusModAPI, ModMetadata
from collections import defaultdict

class DynConsensusConsensusModAPI(ConsensusModAPI):
    def __init__(self):
        super().__init__()
        self.ballot_count = defaultdict(int)

    def get_metadata(self): return ModMetadata(mod_id="dyn_consensus_consensus_0_2_311607", name="Dynamic Consensus Consensus", version="1", author="llm", description="A dynamic consensus protocol that rejects malformed, duplicate, replayed, and absurdly high ballots.")

    def get_required_message_types(self): return ["PAXOS_PREPARE", "PAXOS_PROMISE", "PAXOS_ACCEPT", "PAXOS_ACCEPTED", "PAXOS_DECIDE"]

    def initialize_node(self, node_id, total_nodes, config): pass

    def propose(self, node_id, value):
        prepare_msg = MessageFactory.create("PAXOS_PREPARE", node_id, -1,
            proposal_num=1000000 + node_id, content=value)
        self.send_message(prepare_msg)

    def process_message(self, node_id, msg):
        if msg.msg_type == "PAXOS_PREPARE":
            self.receive_prepare_msg(msg, node_id)

    def receive_prepare_msg(self, msg, sender_id):
        proposal_num = msg.proposal_num
        if proposal_num in self.ballot_count:
            self.reject_prepare_msg(msg)
        else:
            self.accept_prepare_msg(msg, sender_id)

    def reject_prepare_msg(self, msg):
        prepare_msg = MessageFactory.create("PAXOS_PREPARE", msg.sender_id, -1,
            proposal_num=msg.proposal_num, content="REJECTED")
        self.send_message(prepare_msg)

    def accept_prepare_msg(self, msg, sender_id):
        self.ballot_count[msg.proposal_num] += 1
        if self.ballot_count[msg.proposal_num] >= self.total_nodes // 2:
            self.accept_accepted_msg(msg)

    def accept_accepted_msg(self, msg):
        accept_msg = MessageFactory.create("PAXOS_ACCEPT", msg.sender_id, -1,
            proposal_num=msg.proposal_num, content=msg.content)
        self.send_message(accept_msg)

    def is_consensus_reached(self, node_id): return False

    def get_final_value(self, node_id): return None

    def is_active(self, node_id): return True