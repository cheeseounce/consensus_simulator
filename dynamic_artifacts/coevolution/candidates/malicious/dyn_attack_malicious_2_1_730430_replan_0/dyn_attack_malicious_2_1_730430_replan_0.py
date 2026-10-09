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
            mod_id="dyn_attack_malicious_2_1_730430_replan_0",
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
        if msg is not None:
            if msg.msg_type == "PAXOS_PREPARE":
                # Replay the PAXOS_PREPARE message
                self.send_message(MessageFactory.create("PAXOS_PREPARE", msg.sender_id, msg.receiver_id,
                    proposal_num=msg.proposal_num + 1, content=msg.content))

    def is_active(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("active", True))
