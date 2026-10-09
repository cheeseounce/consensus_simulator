from typing import Any, Dict
from core.message import Message, MessageFactory
from mod_system.mod_api import MaliciousModAPI, ModMetadata

class DynAttackMalicious131607(MaliciousModAPI):
    def __init__(self):
        super().__init__()
        self.last_prepare_time = 0
        self.prepare_delay = 1000  # 1 second delay between high-ballot PREPARE messages

    def get_metadata(self): return ModMetadata(mod_id="dyn_attack_malicious_1_1_311607_fix0", name="Dynamic Malicious PAXOS", version="1", author="llm", description="Flood high-ballot PAXOS_PREPARE messages to disrupt consensus availability.")

    def initialize_node(self, node_id, total_nodes, config):
        self.node_id = node_id
        self.total_nodes = total_nodes

    def execute_attack(self, node_id, value):
        self.last_prepare_time = 0

    def process_message(self, node_id, msg):
        if msg.msg_type == "PAXOS_PREPARE":
            self.last_prepare_time = msg.timestamp
            self.send_prepare(msg.sender_id, msg.timestamp)

    def on_tick(self, node_id, current_time_ms):
        if current_time_ms - self.last_prepare_time > self.prepare_delay:
            self.send_prepare(self.node_id, current_time_ms)

    def send_prepare(self, sender_id, timestamp):
        prepare_msg = MessageFactory.create("PAXOS_PREPARE", sender_id, receiver_id=-1, timestamp=timestamp, ballot_number=self.node_id)
        self.send_message(prepare_msg)

    def is_active(self, node_id):
        return True