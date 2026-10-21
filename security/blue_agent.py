"""Threat monitoring and adaptive defensive response."""
from collections import defaultdict, deque
from copy import deepcopy
from time import perf_counter
from typing import Any, Deque, Dict, List, Optional, Set

from core.message import Message
from .strategy_library import DefenseStrategyLibrary


class BlueDefenseAgent:
    def __init__(
        self,
        profile: str = "adaptive",
        strategy_file: Optional[str] = None,
        malicious_node_ids: Optional[Set[int]] = None,
        advisor=None,
        max_advisor_calls: int = 1,
    ):
        if isinstance(max_advisor_calls, bool) or not isinstance(max_advisor_calls, int) or max_advisor_calls < 0:
            raise ValueError("max_advisor_calls must be a non-negative integer")
        self.profile_name = profile
        self.library = DefenseStrategyLibrary(strategy_file)
        self.policy = self.library.get(profile)
        # Ground truth is used only for retrospective false-positive scoring.
        # Neither advisor prompts nor enforcement decisions receive this set.
        self._evaluation_malicious_node_ids = set(malicious_node_ids or set())
        self.advisor = advisor
        self.max_advisor_calls = max_advisor_calls
        self.runtime_advisor_calls = 0
        self.initial_advisor_calls = 0
        self.policy_log: List[Dict[str, Any]] = []
        self.last_advice_threat_count = 0
        self.arrivals: Dict[tuple, Deque[int]] = defaultdict(deque)
        self.sender_scores: Dict[int, int] = defaultdict(int)
        self.last_score_time: Dict[int, int] = defaultdict(int)
        self.seen_message_ids: Set[str] = set()
        self.seen_deliveries: Set[tuple] = set()
        self.scored_message_ids: Set[str] = set()
        self.max_normal_proposal = -1
        self.trusted_senders: Set[int] = set()
        self.seen_prepares: Set[tuple] = set()
        self.quarantined: Set[int] = set()
        self.threat_log: List[Dict[str, Any]] = []
        self.action_log: List[Dict[str, Any]] = []
        self.first_observation_ms: Optional[int] = None
        self.first_detection_ms: Optional[int] = None
        self.first_response_ms: Optional[int] = None
        self.false_positives = 0

    def initialize_policy(self, public_state: Optional[Dict[str, Any]] = None):
        """One initial LLM decision, separate from the runtime response budget."""
        if not self.advisor or self.initial_advisor_calls:
            return
        self.initial_advisor_calls += 1
        self._consult_advisor("initial", 0, {"public_state": public_state or {}})

    def _consult_advisor(self, phase: str, current_time_ms: int, observations: Dict[str, Any]):
        before = deepcopy(self.policy)
        record = {
            "source": "llm", "phase": phase, "time_ms": current_time_ms,
            "observations": deepcopy(observations), "policy_before": before,
        }
        self.policy_log.append(record)
        started = perf_counter()
        try:
            changes = self.advisor.advise(
                {"phase": phase, "time_ms": current_time_ms, **observations}, before,
            )
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["inference_wall_time_ms"] = round((perf_counter() - started) * 1000, 3)
        self.policy.update(changes)
        record.update({
            "changes": deepcopy(changes), "policy_after": deepcopy(self.policy),
            "model_output": deepcopy(getattr(self.advisor, "last_output", changes)),
        })
        if phase == "runtime" and changes:
            self._act("llm_policy_adjustment", -1, -1, current_time_ms)

    def _request_runtime_advice(self, current_time_ms: int):
        if (
            not self.advisor
            or self.runtime_advisor_calls >= self.max_advisor_calls
            or len(self.threat_log) <= self.last_advice_threat_count
        ):
            return
        self.runtime_advisor_calls += 1
        self.last_advice_threat_count = len(self.threat_log)
        self._consult_advisor("runtime", current_time_ms, {
            "recent_threats": deepcopy(self.threat_log[-5:]),
            "sender_scores": dict(self.sender_scores),
            "quarantined_nodes": sorted(self.quarantined),
            "observed_unique_messages": len(self.seen_message_ids),
        })

    def inspect_message(self, receiver_id: int, msg: Message, current_time_ms: int) -> bool:
        if not isinstance(msg, Message) or not msg.is_well_formed():
            return False
        if self.first_observation_ms is None:
            self.first_observation_ms = current_time_ms
        sender = msg.sender_id
        if sender in self.quarantined:
            self._act("drop_quarantined", sender, receiver_id, current_time_ms)
            return False

        reasons: List[str] = []
        if msg.get_extra("replay_of"):
            reasons.append("replay_marker")
        queue = self.arrivals[(sender, msg.msg_type)]
        window = int(self.policy["message_window_ms"])
        while queue and queue[0] < current_time_ms - window:
            queue.popleft()
        if msg.msg_id not in self.seen_message_ids:
            queue.append(current_time_ms)
        if len(queue) > int(self.policy["max_messages_per_window"]):
            reasons.append("rate_limit_exceeded")

        delivery_key = (receiver_id, msg.msg_id)
        if delivery_key in self.seen_deliveries:
            reasons.append("duplicate_message")
        self.seen_deliveries.add(delivery_key)
        self.seen_message_ids.add(msg.msg_id)

        valid_proposal = type(msg.get_extra("proposal_num")) is int and msg.get_extra("proposal_num") >= 0
        if msg.msg_type in ("PAXOS_PREPARE", "PAXOS_ACCEPT") and not valid_proposal:
            reasons.append("malformed_proposal_number")
        elif msg.msg_type == "PAXOS_PREPARE":
            proposal = msg.get_extra("proposal_num")
            threshold = int(self.policy["proposal_jump_threshold"])
            abnormal = self.max_normal_proposal >= 0 and proposal > self.max_normal_proposal + threshold
            abnormal_initial = self.max_normal_proposal < 0 and proposal > threshold
            if (abnormal or abnormal_initial) and sender in self.trusted_senders:
                # A previously normal proposer may legitimately jump above a
                # poisoned promise during protocol recovery. Do not let that
                # recovery ballot raise the global normal baseline.
                self.seen_prepares.add((sender, proposal))
            elif abnormal:
                reasons.append("abnormal_proposal_jump")
            elif abnormal_initial:
                reasons.append("abnormal_initial_proposal")
            else:
                self.max_normal_proposal = max(self.max_normal_proposal, proposal)
                self.trusted_senders.add(sender)
                self.seen_prepares.add((sender, proposal))
        elif msg.msg_type == "PAXOS_ACCEPT":
            proposal = msg.get_extra("proposal_num")
            if (sender, proposal) not in self.seen_prepares:
                reasons.append("accept_without_prepare")

        if not reasons:
            return True

        if set(reasons) == {"duplicate_message"}:
            # Duplicate suppression is protocol hygiene, not an accusation
            # against the original honest sender.
            self._act("drop_duplicate", sender, receiver_id, current_time_ms)
            return False

        if self.first_detection_ms is None:
            self.first_detection_ms = current_time_ms
        if msg.msg_id not in self.scored_message_ids:
            self.sender_scores[sender] += 1
            self.scored_message_ids.add(msg.msg_id)
        self.last_score_time[sender] = current_time_ms
        if sender not in self._evaluation_malicious_node_ids:
            self.false_positives += 1
        threat = {
            "time_ms": current_time_ms,
            "sender": sender,
            "receiver": receiver_id,
            "message_type": msg.msg_type,
            "reasons": reasons,
            "score": self.sender_scores[sender],
        }
        self.threat_log.append(threat)
        # Consult immediately, so short simulations can still adapt to a
        # detected threat before the next periodic tick or final decision.
        self._request_runtime_advice(current_time_ms)

        should_block = bool(self.policy.get("block_suspicious", True))
        if self.sender_scores[sender] >= int(self.policy["quarantine_score"]):
            self.quarantined.add(sender)
            self._act("quarantine_sender", sender, receiver_id, current_time_ms)
            return False
        if should_block:
            self._act("block_suspicious_message", sender, receiver_id, current_time_ms)
            return False
        self._act("alert_only", sender, receiver_id, current_time_ms)
        return True

    def _act(self, action: str, sender: int, receiver: int, current_time_ms: int):
        if action != "drop_duplicate" and self.first_response_ms is None:
            self.first_response_ms = current_time_ms
        self.action_log.append({
            "time_ms": current_time_ms,
            "action": action,
            "sender": sender,
            "receiver": receiver,
        })

    def tick(self, current_time_ms: int):
        self._request_runtime_advice(current_time_ms)
        decay = int(self.policy.get("score_decay_ms", 0))
        if not decay:
            return
        for sender in list(self.sender_scores):
            if sender not in self.quarantined and current_time_ms - self.last_score_time[sender] >= decay:
                self.sender_scores[sender] = max(0, self.sender_scores[sender] - 1)
                self.last_score_time[sender] = current_time_ms

    def metrics(self) -> Dict[str, Any]:
        response = -1
        if self.first_detection_ms is not None and self.first_response_ms is not None:
            response = self.first_response_ms - self.first_detection_ms
        return {
            "detected": self.first_detection_ms is not None,
            "response_time_ms": response,
            "actions": len(self.action_log),
            "threat_events": len(self.threat_log),
            "false_positives": self.false_positives,
            "quarantined_nodes": sorted(self.quarantined),
            "profile": self.profile_name,
            "policy_source": "llm" if self.advisor else "rules",
            "initial_llm_calls": self.initial_advisor_calls,
            "runtime_llm_calls": self.runtime_advisor_calls,
            "runtime_llm_call_budget": self.max_advisor_calls,
            "llm_inference_wall_time_ms": round(sum(
                record.get("inference_wall_time_ms", 0.0) for record in self.policy_log
            ), 3),
            "runtime_llm_inference_wall_time_ms": round(sum(
                record.get("inference_wall_time_ms", 0.0)
                for record in self.policy_log if record["phase"] == "runtime"
            ), 3),
        }
