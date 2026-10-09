from typing import Any, Dict
from core.message import Message, MessageFactory
from mod_system.mod_api import MaliciousModAPI, ModMetadata
import random

class DynAttackMaliciousMod(MaliciousModAPI):
    def __init__(self, malicious_node_id, total_nodes, config):
        super().__init__()
        self.malicious_node_id = malicious_node_id
        self.total_nodes = total_nodes
        self.config = config
        self.current_time_ms = 0
        self.proposal_messages = []
        self.accept_messages = []

    def get_metadata(self): return ModMetadata(mod_id="dyn_attack_malicious_1_0_311607_fix0", name="Dynamic Attack", version="1", author="LLM", description="Increase consensus latency while avoiding the current fixed proposal-flood pattern")

    def initialize_node(self, node_id, total_nodes, config):...
    def execute_attack(self, node_id, value):...
    def process_message(self, node_id, msg):...
    def on_tick(self, node_id, current_time_ms):...
    def is_active(self, node_id):...

    def send_message(self, message):
        self.send_message(message)

    def create_broadcast(self, receiver_id=-1):
        return MessageFactory.create("PAXOS_PREPARE", sender_id=self.malicious_node_id, receiver_id=receiver_id)

    def flood_high_ballot_prepare_messages(self):
        for i in range(1, self.total_nodes):
            if i!= self.malicious_node_id:
                self.send_message(self.create_broadcast(receiver_id=i))

    def on_tick(self, node_id, current_time_ms):
        self.current_time_ms = current_time_ms
        if self.current_time_ms % 100 == 0:
            self.flood_high_ballot_prepare_messages()
            self.process_accept_messages()

    def process_accept_messages(self):
        for accept_msg in self.accept_messages:
            self.send_message(accept_msg)

    def add_accept_message(self, accept_msg):
        self.accept_messages.append(accept_msg)