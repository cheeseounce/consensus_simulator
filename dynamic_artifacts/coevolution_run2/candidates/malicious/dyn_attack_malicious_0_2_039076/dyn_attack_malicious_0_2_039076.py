from typing import Any, Dict

from core.message import Message, MessageFactory
from mod_system.mod_api import MaliciousModAPI, ModMetadata


class GeneratedAttack(MaliciousModAPI):
    def __init__(self):
        super().__init__()
        self.nodes = {}
        self.current_time_ms = 0

    def get_metadata(self):
        return ModMetadata(
            mod_id="dyn_attack_malicious_0_2_039076",
            name="Generated Attack",
            version="1",
            author="llm",
            description="LLM-generated structured consensus-message attack.",
        )

    def set_current_time(self, current_time_ms):
        self.current_time_ms = current_time_ms

    def initialize_node(self, node_id, total_nodes, config):
        self.nodes[node_id] = {
            "total_nodes": total_nodes,
            "sent": 0,
            "next_ms": 0,
            "active": True,
        }

    def execute_attack(self, node_id, value):
        self.step(node_id, None, value, 0)
        return True

    def process_message(self, node_id, msg):
        self.step(node_id, msg, None, self.current_time_ms)

    def on_tick(self, node_id, current_time_ms):
        self.step(node_id, None, None, current_time_ms)

    def step(self, node_id, msg, value, current_time_ms):
        # only the indented body of step; no class, no imports
        if msg is not None:
            if msg.msg_type == 'PAXOS_PREPARE':
                if msg.receiver_id == -1:
                    if msg.proposal_num >= 1000000:
                        # Send high-ballot PAXOS_PREPARE messages
                        self.send_message(MessageFactory.create(...))
                        self.current_time_ms += 10  # Increase current time by 10 ms

    def is_active(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("active", True))
