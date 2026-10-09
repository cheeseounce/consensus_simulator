from typing import Any, Dict
from core.message import Message, MessageFactory
from mod_system.mod_api import MaliciousModAPI, ModMetadata
import random

class DynAttackMalicious0_311607(MaliciousModAPI):
    def __init__(self):
        super().__init__()
        self.node_id = None
        self.total_nodes = None
        self.config = None

    def get_metadata(self):
        return ModMetadata(mod_id="dyn_attack_malicious_0_0_311607_replan_0", name="Dynamic Malicious Attack", version="1", author="llm", description="Disrupt consensus availability with a new message-level mechanism")

    def initialize_node(self, node_id, total_nodes, config):
        self.node_id = node_id
        self.total_nodes = total_nodes
        self.config = config

    def execute_attack(self, node_id, value):
        self.send_flooded_prepare_messages()

    def process_message(self, node_id, msg):
        pass

    def on_tick(self, node_id, current_time_ms):
        pass

    def is_active(self, node_id):
        return True

    def send_flooded_prepare_messages(self):
        for _ in range(1000):  # Send 1000 high-ballot PREPARE messages
            message = MessageFactory.create("PAXOS_PREPARE", self.node_id)
            message.set_extra("ballot", random.randint(1, 1000))
            self.send_message(message)