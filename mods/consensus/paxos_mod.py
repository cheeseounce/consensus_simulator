"""Crash-recoverable single-decree Paxos with directly verified learning.

Transport authenticates sender IDs. Verified announcements do not turn
crash-fault Paxos into a Byzantine agreement protocol.
"""
from collections import deque
import random
from typing import Any, Dict, List

from core.message import Message, MessageFactory
from core.values import clone_value, value_key
from mod_system.mod_api import ConsensusModAPI, ModMetadata


class PaxosConsensusMod(ConsensusModAPI):
    def __init__(self):
        super().__init__()
        self.node_states: Dict[int, Dict[str, Any]] = {}
        self.current_time_ms = 0
        self.random = {}

    def set_current_time(self, current_time_ms: int):
        self.current_time_ms = current_time_ms

    def get_metadata(self) -> ModMetadata:
        return ModMetadata(
            mod_id="paxos_basic", name="Single-Decree Paxos", version="3.0.0",
            author="Consensus Simulator Team",
            description="Recoverable Paxos with preemption, backoff and verified learning",
        )

    def get_required_message_types(self) -> List[str]:
        return ["PAXOS_PREPARE", "PAXOS_PROMISE", "PAXOS_ACCEPT", "PAXOS_ACCEPTED",
                "PAXOS_DECIDE", "PAXOS_NACK", "PAXOS_LEARN"]

    def initialize_node(self, node_id: int, total_nodes: int, config: Dict[str, Any]):
        if type(total_nodes) is not int or total_nodes < 1 or type(node_id) is not int or not 0 <= node_id < total_nodes:
            raise ValueError("invalid Paxos membership")
        interval, retries = config.get("retry_interval_ms", 300), config.get("max_retries", 5)
        backoff = config.get("max_backoff_ms", interval * 4 if type(interval) is int else 1200)
        seed = config.get("random_seed", 42)
        if any(type(v) is not int or v < 1 for v in (interval, retries, backoff)) or backoff < interval:
            raise ValueError("retry settings must be positive integers; max_backoff_ms >= retry_interval_ms")
        if type(seed) is not int:
            raise ValueError("random_seed must be an integer")
        state = {
            "node_id": node_id, "total_nodes": total_nodes, "quorum": total_nodes // 2 + 1,
            "round": 0, "proposal_number": -1, "active_proposal": None,
            "local_value": None, "has_local_value": False, "candidate_value": None,
            "promised_number": -1, "highest_observed": -1,
            "accepted_number": None, "accepted_value": None, "accepted_history": {},
            "promises": {}, "accepts": set(), "phase": "idle", "decided": False,
            "final_value": None, "decision_number": None, "decision_certificate": [],
            "processed_messages": set(), "processed_order": deque(), "rejected_messages": 0,
            "rejection_reasons": {}, "storage_failed": False,
            "retry_interval_ms": interval, "max_retries": retries, "max_backoff_ms": backoff,
            "retries": 0, "preemptions": 0, "next_retry_ms": self.current_time_ms + interval,
            "pending_decisions": {}, "learn_sequence": 0,
        }
        self._restore(state, self.load_persistent_state(node_id))
        self.node_states[node_id] = state
        self.random[node_id] = random.Random(f"paxos:{seed}:{node_id}:{state['round']}")

    @staticmethod
    def _number(number):
        return type(number) is int and number >= 0

    @staticmethod
    def _certificate(state, certificate):
        return (type(certificate) is list
                and all(type(v) is int and 0 <= v < state["total_nodes"] for v in certificate)
                and len(set(certificate)) == len(certificate)
                and len(certificate) >= state["quorum"])

    def _restore(self, state, snapshot):
        if snapshot is None:
            return
        try:
            if (type(snapshot) is not dict or type(snapshot["version"]) is not int
                    or type(snapshot["node_id"]) is not int or type(snapshot["total_nodes"]) is not int
                    or snapshot["version"] != 1 or snapshot["node_id"] != state["node_id"]
                    or snapshot["total_nodes"] != state["total_nodes"]):
                raise ValueError("snapshot membership/version mismatch")
            for field in ("round", "proposal_number", "promised_number", "highest_observed"):
                number = snapshot[field]
                if type(number) is not int or number < (0 if field == "round" else -1):
                    raise ValueError("invalid persistent ballot")
                state[field] = number
            if (state["highest_observed"] < state["promised_number"]
                    or state["promised_number"] < state["proposal_number"]
                    or state["round"] * state["total_nodes"] + state["node_id"] < state["proposal_number"]):
                raise ValueError("inconsistent persistent ballot")
            if type(snapshot["accepted_history"]) is not list:
                raise ValueError("invalid acceptance history")
            for vote in snapshot["accepted_history"]:
                number, value = vote["number"], vote["value"]
                value_key(value)
                if not self._number(number) or number > state["promised_number"] or number in state["accepted_history"]:
                    raise ValueError("invalid persistent acceptance")
                state["accepted_history"][number] = clone_value(value)
            if state["accepted_history"]:
                state["accepted_number"] = max(state["accepted_history"])
                state["accepted_value"] = clone_value(state["accepted_history"][state["accepted_number"]])
            decision = snapshot["decision"]
            if decision is not None:
                value_key(decision["value"])
                if not self._number(decision["number"]) or not self._certificate(state, decision["certificate"]):
                    raise ValueError("invalid persistent decision")
                state.update(decided=True, phase="decided", final_value=clone_value(decision["value"]),
                             decision_number=decision["number"], decision_certificate=list(decision["certificate"]))
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"Invalid Paxos persistent state for node {state['node_id']}: {exc}") from exc

    def _persist(self, state):
        decision = None
        if state["decided"]:
            decision = {"number": state["decision_number"], "value": state["final_value"],
                        "certificate": state["decision_certificate"]}
        snapshot = {
            "version": 1, "node_id": state["node_id"], "total_nodes": state["total_nodes"],
            "round": state["round"], "proposal_number": state["proposal_number"],
            "promised_number": state["promised_number"], "highest_observed": state["highest_observed"],
            "accepted_history": [{"number": n, "value": v} for n, v in state["accepted_history"].items()],
            "decision": decision,
        }
        try:
            self.save_persistent_state(state["node_id"], snapshot)
        except Exception:
            state["storage_failed"] = True
            raise

    @staticmethod
    def _require_storage(state):
        if state["storage_failed"]:
            raise RuntimeError("Paxos node requires restart after persistent storage failure")

    @staticmethod
    def _reject(state, reason):
        state["rejected_messages"] += 1
        reasons = state["rejection_reasons"]
        reasons[reason] = reasons.get(reason, 0) + 1

    def _send(self, kind, state, receiver=-1, **payload):
        self.send_message(MessageFactory.create(kind, state["node_id"], receiver, **payload))

    def propose(self, node_id: int, value: Any) -> bool:
        state = self.node_states.get(node_id)
        if state is None:
            return False
        self._require_storage(state)
        value_key(value)
        if state["decided"]:
            return True
        state["local_value"] = clone_value(value)
        state["has_local_value"] = True
        highest = max(state["promised_number"], state["highest_observed"])
        state["round"] = max(state["round"] + 1, highest // state["total_nodes"] + 1)
        number = state["round"] * state["total_nodes"] + node_id
        state.update(proposal_number=number, active_proposal=number, promised_number=number,
                     highest_observed=number, phase="prepare", retries=0,
                     next_retry_ms=self.current_time_ms + state["retry_interval_ms"])
        state["promises"] = {node_id: (state["accepted_number"], clone_value(state["accepted_value"]))}
        state["accepts"] = set()
        self._persist(state)
        self._send("PAXOS_PREPARE", state, proposal_num=number)
        self._maybe_accept(state)
        return True

    def _valid_message(self, node_id, state, msg):
        try:
            if not isinstance(msg, Message) or not msg.is_well_formed(state["total_nodes"]) or msg.msg_type not in self.get_required_message_types():
                return False
            if type(msg.msg_id) is not str or not 0 < len(msg.msg_id) <= 128 or type(msg.extra_data) is not dict:
                return False
            if type(msg.sender_id) is not int or not 0 <= msg.sender_id < state["total_nodes"]:
                return False
            if type(msg.receiver_id) is not int or msg.receiver_id not in (-1, node_id):
                return False
            number = msg.get_extra("proposal_num")
            if not self._number(number):
                return False
            if msg.msg_type in ("PAXOS_PREPARE", "PAXOS_ACCEPT") and number % state["total_nodes"] != msg.sender_id:
                return False
            if msg.msg_type == "PAXOS_PROMISE":
                accepted = msg.get_extra("accepted_num")
                if "accepted_num" not in msg.extra_data or "accepted_value" not in msg.extra_data:
                    return False
                if accepted is None:
                    return msg.get_extra("accepted_value") is None
                if not self._number(accepted) or accepted > number:
                    return False
                value_key(msg.get_extra("accepted_value"))
            if msg.msg_type in ("PAXOS_ACCEPT", "PAXOS_ACCEPTED", "PAXOS_DECIDE", "PAXOS_LEARN"):
                if "content" not in msg.extra_data:
                    return False
                value_key(msg.get_extra("content"))
            if msg.msg_type == "PAXOS_DECIDE" and not self._certificate(state, msg.get_extra("certificate")):
                return False
            if msg.msg_type == "PAXOS_NACK":
                promised = msg.get_extra("promised_num")
                if not self._number(promised) or promised <= number:
                    return False
            learn_id = msg.get_extra("learn_id")
            if msg.msg_type == "PAXOS_LEARN" or "learn_id" in msg.extra_data:
                if type(learn_id) is not str or not 0 < len(learn_id) <= 128:
                    return False
            return True
        except (TypeError, ValueError, RecursionError):
            return False

    def process_message(self, node_id: int, msg: Message):
        state = self.node_states.get(node_id)
        if state is None:
            return
        self._require_storage(state)
        if not self._valid_message(node_id, state, msg):
            self._reject(state, "invalid_message")
            return
        identity = (msg.sender_id, msg.msg_id)
        if identity in state["processed_messages"]:
            return
        state["processed_messages"].add(identity)
        state["processed_order"].append(identity)
        if len(state["processed_order"]) > 2048:
            state["processed_messages"].discard(state["processed_order"].popleft())
        kind = msg.msg_type
        if kind == "PAXOS_LEARN":
            number = msg.get_extra("proposal_num")
            if number in state["accepted_history"] and value_key(state["accepted_history"][number]) == value_key(msg.get_extra("content")):
                self._send("PAXOS_ACCEPTED", state, msg.sender_id, proposal_num=number,
                           content=state["accepted_history"][number], learn_id=msg.get_extra("learn_id"))
        elif state["decided"]:
            if kind in ("PAXOS_PREPARE", "PAXOS_ACCEPT"):
                self._send_decision(state, msg.sender_id)
                # A missing/crashed certificate voter must not prevent a live
                # majority from re-establishing the already chosen value.
                if kind == "PAXOS_PREPARE":
                    self._handle_prepare(state, msg)
                elif value_key(msg.get_extra("content")) == value_key(state["final_value"]):
                    self._handle_accept(state, msg)
        elif kind == "PAXOS_PREPARE":
            self._handle_prepare(state, msg)
        elif kind == "PAXOS_PROMISE":
            self._handle_promise(state, msg)
        elif kind == "PAXOS_ACCEPT":
            self._handle_accept(state, msg)
        elif kind == "PAXOS_ACCEPTED":
            self._handle_accepted(state, msg)
        elif kind == "PAXOS_DECIDE":
            self._learn_decision(state, msg)
        elif kind == "PAXOS_NACK" and msg.get_extra("proposal_num") == state["active_proposal"]:
            self._observe_higher(state, msg.get_extra("promised_num"))

    def _observe_higher(self, state, number):
        if number <= state["highest_observed"]:
            return False
        state["highest_observed"] = number
        self._persist(state)
        if state["active_proposal"] is not None and number > state["active_proposal"]:
            state["preemptions"] += 1
            ceiling = min(state["max_backoff_ms"], state["retry_interval_ms"] * 2 ** min(state["preemptions"], 8))
            delay = self.random[state["node_id"]].randint(state["retry_interval_ms"], ceiling)
            state["next_retry_ms"] = self.current_time_ms + delay
        return True

    def _nack(self, state, msg):
        self._send("PAXOS_NACK", state, msg.sender_id, proposal_num=msg.get_extra("proposal_num"),
                   promised_num=state["promised_number"])

    def _handle_prepare(self, state, msg):
        number = msg.get_extra("proposal_num")
        if number < state["promised_number"]:
            self._nack(state, msg)
            return
        changed = number != state["promised_number"]
        state["promised_number"] = number
        if not self._observe_higher(state, number) and changed:
            self._persist(state)
        self._send("PAXOS_PROMISE", state, msg.sender_id, proposal_num=number,
                   accepted_num=state["accepted_number"], accepted_value=state["accepted_value"])

    def _handle_promise(self, state, msg):
        if state["phase"] != "prepare" or msg.get_extra("proposal_num") != state["active_proposal"]:
            return
        state["promises"][msg.sender_id] = (msg.get_extra("accepted_num"), clone_value(msg.get_extra("accepted_value")))
        self._maybe_accept(state)

    def _maybe_accept(self, state):
        number = state["active_proposal"]
        if len(state["promises"]) < state["quorum"] or state["promised_number"] > number or state["highest_observed"] > number:
            return
        accepted = [(n, v) for n, v in state["promises"].values() if n is not None]
        candidate = max(accepted, key=lambda pair: pair[0])[1] if accepted else state["local_value"]
        if accepted:
            highest = max(n for n, _ in accepted)
            if len({value_key(v) for n, v in accepted if n == highest}) != 1:
                self._reject(state, "conflicting_promises")
                return
        state["candidate_value"] = clone_value(candidate)
        state.update(phase="accept", retries=0, next_retry_ms=self.current_time_ms + state["retry_interval_ms"])
        self._record_accept(state, number, candidate)
        state["accepts"] = {state["node_id"]}
        self._send("PAXOS_ACCEPT", state, proposal_num=number, content=candidate)
        self._maybe_decide(state)

    def _record_accept(self, state, number, value):
        state["promised_number"] = number
        state["highest_observed"] = max(state["highest_observed"], number)
        state["accepted_number"] = number
        state["accepted_value"] = clone_value(value)
        state["accepted_history"][number] = clone_value(value)
        self._persist(state)

    def _handle_accept(self, state, msg):
        number, value = msg.get_extra("proposal_num"), msg.get_extra("content")
        if number < state["promised_number"]:
            self._nack(state, msg)
            return
        if number in state["accepted_history"] and value_key(state["accepted_history"][number]) != value_key(value):
            self._reject(state, "conflicting_accept")
            return
        self._observe_higher(state, number)
        self._record_accept(state, number, value)
        self._send("PAXOS_ACCEPTED", state, msg.sender_id, proposal_num=number, content=value)

    def _handle_accepted(self, state, msg):
        number, value = msg.get_extra("proposal_num"), msg.get_extra("content")
        learn_id = msg.get_extra("learn_id")
        if learn_id is not None:
            pending = state["pending_decisions"].get((number, value_key(value)))
            if pending and pending["learn_id"] == learn_id and msg.sender_id in pending["voters"]:
                pending["confirmed"].add(msg.sender_id)
                if len(pending["confirmed"]) >= state["quorum"]:
                    self._decide(state, value, number, sorted(pending["confirmed"]))
            return
        if state["phase"] == "accept" and number == state["active_proposal"] and value_key(value) == value_key(state["candidate_value"]):
            state["accepts"].add(msg.sender_id)
            self._maybe_decide(state)

    def _maybe_decide(self, state):
        if len(state["accepts"]) >= state["quorum"]:
            self._decide(state, state["candidate_value"], state["active_proposal"], sorted(state["accepts"]))
            self._send_decision(state)

    def _learn_decision(self, state, msg):
        number, value = msg.get_extra("proposal_num"), msg.get_extra("content")
        key = (number, value_key(value))
        pending = state["pending_decisions"].get(key)
        if pending is None:
            if len(state["pending_decisions"]) >= 64:
                oldest = next(iter(state["pending_decisions"]))
                del state["pending_decisions"][oldest]
            state["learn_sequence"] += 1
            pending = {"number": number, "value": clone_value(value), "voters": set(), "confirmed": set(),
                       "learn_id": f"{state['node_id']}:{state['round']}:{state['learn_sequence']}", "next_retry_ms": 0}
            state["pending_decisions"][key] = pending
        new_voters = set(msg.get_extra("certificate")) - pending["voters"]
        pending["voters"].update(new_voters)
        if new_voters:
            self._request_evidence(state, pending)

    def _request_evidence(self, state, pending):
        pending["next_retry_ms"] = self.current_time_ms + state["retry_interval_ms"]
        for voter in sorted(pending["voters"] - pending["confirmed"]):
            self._send("PAXOS_LEARN", state, voter, proposal_num=pending["number"],
                       content=pending["value"], learn_id=pending["learn_id"])

    def _send_decision(self, state, receiver=-1):
        self._send("PAXOS_DECIDE", state, receiver, proposal_num=state["decision_number"],
                   content=state["final_value"], certificate=state["decision_certificate"])

    def _decide(self, state, value, number, certificate):
        if state["decided"]:
            if value_key(state["final_value"]) != value_key(value):
                raise RuntimeError("Paxos safety violation: conflicting verified decisions")
            return
        state.update(decided=True, phase="decided", final_value=clone_value(value),
                     decision_number=number, decision_certificate=list(certificate))
        self._persist(state)
        state["pending_decisions"].clear()

    def on_tick(self, node_id: int, current_time_ms: int):
        self.current_time_ms = current_time_ms
        state = self.node_states.get(node_id)
        if state is None or state["decided"]:
            return
        self._require_storage(state)
        for pending in list(state["pending_decisions"].values()):
            if current_time_ms >= pending["next_retry_ms"]:
                self._request_evidence(state, pending)
        if not state["has_local_value"] or current_time_ms < state["next_retry_ms"]:
            return
        active = state["active_proposal"]
        if active is None or state["highest_observed"] > active or state["retries"] >= state["max_retries"]:
            self.propose(node_id, state["local_value"])
        else:
            state["retries"] += 1
            state["next_retry_ms"] = current_time_ms + state["retry_interval_ms"]
            if state["phase"] == "prepare":
                self._send("PAXOS_PREPARE", state, proposal_num=active)
            elif state["phase"] == "accept":
                self._send("PAXOS_ACCEPT", state, proposal_num=active, content=state["candidate_value"])

    def is_consensus_reached(self, node_id: int) -> bool:
        state = self.node_states.get(node_id, {})
        return bool(state.get("decided", False) and not state.get("storage_failed", False))

    def get_final_value(self, node_id: int) -> Any:
        return clone_value(self.node_states[node_id]["final_value"]) if self.is_consensus_reached(node_id) else None

    def should_continue_after_decision(self, node_id: int) -> bool:
        return True

    def supports_crash_recovery(self) -> bool:
        return True

    def on_enable(self):
        super().on_enable()
        print("[PaxosMod] Recoverable Single-Decree Paxos enabled")
