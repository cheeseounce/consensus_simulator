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
            mod_id="dyn_consensus_consensus_1_1_039076",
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
            # Initialize variables
            promised_number = 3  # Number of nodes required for a quorum
            accepted_number = 0
            active_proposal = None
            candidate_value = value
            local_value = None
            promises = {}
            accepts = set()
            processed_messages = set()
            phase = "PREPARE"
            decided = False
            final_value = None

            # Check for duplicate messages
            if msg is not None and msg.msg_id in processed_messages:
                return

            # Process the message
            if msg is not None:
                msg_type = msg.msg_type
                sender_id = msg.sender_id
                extra = msg.get_extra('key', default)
                processed_messages.add(msg.msg_id)

                # Handle different message types
                if msg_type == "PREPARE":
                    # Check if the proposal is valid
                    if current_time_ms - msg.timestamp_ms >= 100:
                        self.send_message(MessageFactory.create("PROMISE", sender_id, None))
                        promises[msg.msg_id] = current_time_ms
                    else:
                        print(f"Invalid PREPARE message from {sender_id}")

                elif msg_type == "PROMISE":
                    # Collect a quorum
                    if msg.msg_id in promises and promises[msg.msg_id] >= current_time_ms - 100:
                        if len(promises) >= promised_number:
                            active_proposal = msg.value
                            self.send_message(MessageFactory.create("ACCEPT", sender_id, None))
                            promises[msg.msg_id] = current_time_ms
                    else:
                        print(f"Invalid PROMISE message from {sender_id}")

                elif msg_type == "ACCEPT":
                    # Count matching accepts
                    if msg.value == active_proposal:
                        accepted_number += 1
                        accepts.add(msg.msg_id)
                        if accepted_number >= promised_number:
                            phase = "ACCEPTED"
                            self.send_message(MessageFactory.create("DECIDE", sender_id, None))
                    else:
                        print(f"Invalid ACCEPT message from {sender_id}")

                elif msg_type == "DECIDE":
                    # Count matching accepts
                    if msg.value == active_proposal:
                        final_value = active_proposal
                        decided = True
                        self.send_message(MessageFactory.create("FINAL_VALUE", sender_id, final_value))
                    else:
                        print(f"Invalid DECIDE message from {sender_id}")

                else:
                    print(f"Unknown message type: {msg_type}")

            # Print current state
            print(f"Node ID: {node_id}, Phase: {phase}, Final Value: {final_value}")

    def is_consensus_reached(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("decided", False))

    def get_final_value(self, node_id):
        return self.nodes.get(node_id, {}).get("final_value")
