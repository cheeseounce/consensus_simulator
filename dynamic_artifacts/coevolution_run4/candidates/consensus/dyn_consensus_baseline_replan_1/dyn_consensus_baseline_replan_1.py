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
            mod_id="dyn_consensus_baseline_replan_1",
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
        if msg is not None and msg.msg_id in state["processed_messages"]:
            return
        if msg is not None:
            state["processed_messages"].add(msg.msg_id)
        if value is not None:
            state["local_value"] = value
            state["round"] += 1
            state["promised_number"] = max(state["promised_number"] + 1, state["round"] * state["total_nodes"] + node_id)
            state["active_proposal"] = state["promised_number"]
            state["phase"] = "prepare"
            state["promises"] = {node_id: (state["accepted_number"], state["accepted_value"])}
            state["accepts"] = set()
            self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=state["promised_number"]))
        elif msg is not None and msg.msg_type == "PAXOS_PREPARE":
            number = msg.get_extra("proposal_num", -1)
            if number >= state["promised_number"]:
                state["promised_number"] = number
                self.send_message(MessageFactory.create("PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=number, accepted_num=state["accepted_number"], accepted_value=state["accepted_value"]))
        elif msg is not None and msg.msg_type == "PAXOS_PROMISE":
            number = msg.get_extra("proposal_num", -1)
            if state["phase"] == "prepare" and number == state["active_proposal"]:
                state["promises"][msg.sender_id] = (msg.get_extra("accepted_num"), msg.get_extra("accepted_value"))
                if len(state["promises"]) >= state["quorum"]:
                    accepted = [(n, v) for n, v in state["promises"].values() if n is not None]
                    candidate = max(accepted, key=lambda item: item[0])[1] if accepted else state["local_value"]
                    state["candidate_value"] = candidate
                    state["phase"] = "accept"
                    state["accepted_number"] = number
                    state["accepted_value"] = candidate
                    state["accepts"] = {node_id}
                    self.send_message(MessageFactory.create("PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate))
        elif msg is not None and msg.msg_type == "PAXOS_ACCEPT":
            number = msg.get_extra("proposal_num", -1)
            if number >= state["promised_number"]:
                state["promised_number"] = number
                state["accepted_number"] = number
                state["accepted_value"] = msg.get_extra("content")
                self.send_message(MessageFactory.create("PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=state["accepted_value"]))
        elif msg is not None and msg.msg_type == "PAXOS_ACCEPTED":
            number = msg.get_extra("proposal_num", -1)
            if state["phase"] == "accept" and number == state["active_proposal"] and msg.get_extra("content") == state["candidate_value"]:
                state["accepts"].add(msg.sender_id)
                if len(state["accepts"]) >= state["quorum"]:
                    state["decided"] = True
                    state["final_value"] = state["candidate_value"]
                    self.send_message(MessageFactory.create("PAXOS_DECIDE", node_id, -1, proposal_num=number, content=state["final_value"], certificate=sorted(state["accepts"])))
        elif msg is not None and msg.msg_type == "PAXOS_DECIDE":
            if msg.get_extra("content") is not None:
                state["decided"] = True
                state["final_value"] = msg.get_extra("content")
        elif msg is not None and msg.msg_type == "PAXOS_VOTE":
            number = msg.get_extra("proposal_num", -1)
            if number >= state["promised_number"]:
                state["promised_number"] = number
                state["accepted_number"] = number
                state["accepted_value"] = msg.get_extra("content")
                self.send_message(MessageFactory.create("PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=state["accepted_value"]))
        elif msg is not None and msg.msg_type == "PAXOS_VOTE":
            number = msg.get_extra("proposal_num", -1)
            if number >= state["promised_number"]:
                state["promised_number"] = number
                state["accepted_number"] = number
                state["accepted_value"] = msg.get_extra("content")
                self.send_message(MessageFactory.create("PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=state["accepted_value"]))

    def is_consensus_reached(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("decided", False))

    def get_final_value(self, node_id):
        return self.nodes.get(node_id, {}).get("final_value")
