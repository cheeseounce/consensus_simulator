"""Trusted, message-derived checks for the supported single-value protocols.

This is a bounded execution monitor, not a proof of protocol correctness. A
candidate cannot supply its own quorum threshold or make a certificate valid
merely by listing node IDs: votes must have been observed on the message path.
"""
from collections import defaultdict
from copy import deepcopy
import json


CONTRACT_VERSION = "single-value-v1"


def proposal_values(seed, count):
    """Reproducible, varied inputs independent of the network random stream."""
    import random
    rng = random.Random(f"consensus-proposals:{seed}")
    values = [f"proposal-{rng.getrandbits(128):032x}" for _ in range(count)]
    rng.shuffle(values)
    return values


class ConsensusMonitor:
    def __init__(self, protocol, proposals, num_malicious_nodes=0, initial_leader=0):
        self.protocol = protocol
        self.proposals = deepcopy(proposals)
        self.count = len(proposals)
        self.num_malicious_nodes = num_malicious_nodes
        self.quorum = (min(self.count, 2 * ((self.count - 1) // 3) + 1)
                       if protocol == "pbft" else self.count // 2 + 1)
        self.promises = defaultdict(set)
        self.requests = {}
        self.sent_votes = set()
        self.votes = defaultdict(set)
        self.certified = defaultdict(list)
        self.learned = defaultdict(set)
        self.preprepared = set()
        self.prepares = defaultdict(set)
        self.commits = defaultdict(set)
        self.elections = defaultdict(set)
        self.election_requests = set()
        self.election_votes = set()
        self.elected = {(initial_leader, 1)}
        self.decisions = {}
        self.violations = []

    @staticmethod
    def infer_protocol(message_types):
        families = {name.split("_", 1)[0].lower() for name in message_types}
        return next(iter(families)) if len(families) == 1 and families <= {"paxos", "raft", "pbft"} else "unsupported"

    @staticmethod
    def _value_key(value):
        # Structured values are supported; arbitrary objects are not evidence.
        try:
            return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError):
            return None

    def _round(self, msg):
        field = {"paxos": "proposal_num", "raft": "term", "pbft": "view"}.get(self.protocol)
        value = msg.get_extra(field) if field else None
        return value if type(value) is int and value >= 0 else None

    def _vote(self, leader, epoch, key, sender):
        voters = self.votes[(leader, epoch, key)]
        previous_count = len(voters)
        voters.add(sender)
        if len(voters) >= self.quorum and len(voters) > previous_count:
            self.learned[leader].add((epoch, key))
            self.certified[(epoch, key)].append(frozenset(voters))

    def observe_message(self, msg, receiver=None):
        """Observe outgoing messages or deliveries immediately before processing."""
        if not 0 <= msg.sender_id < self.count:
            return
        epoch = self._round(msg)
        if epoch is None:
            return
        key = self._value_key(msg.get_extra("content"))
        sender = msg.sender_id
        local = sender if receiver is None else receiver
        sent = receiver is None
        if self.protocol == "paxos":
            if msg.msg_type == "PAXOS_PREPARE" and sent:
                self.promises[(sender, epoch)].add(sender)
            elif msg.msg_type == "PAXOS_PROMISE" and not sent:
                # Only replies to a locally initiated ballot count.
                if (local, epoch) in self.promises:
                    self.promises[(local, epoch)].add(sender)
            elif msg.msg_type == "PAXOS_ACCEPT" and key is not None:
                if sent:
                    if len(self.promises[(sender, epoch)]) >= self.quorum:
                        self._vote(sender, epoch, key, sender)
                else:
                    self.requests[(local, sender, epoch)] = key
            elif msg.msg_type == "PAXOS_ACCEPTED" and key is not None:
                leader = msg.receiver_id
                vote = (sender, leader, epoch, key)
                if sent and self.requests.get((sender, leader, epoch)) == key:
                    self.sent_votes.add(vote)
                elif not sent and local == leader and vote in self.sent_votes:
                    self._vote(leader, epoch, key, sender)
            elif msg.msg_type == "PAXOS_DECIDE" and not sent:
                self._learn_certificate(local, epoch, key, msg)
        elif self.protocol == "raft":
            if msg.get_extra("index") != 1 and msg.msg_type in {"RAFT_APPEND", "RAFT_ACK", "RAFT_COMMIT"}:
                return
            if msg.msg_type == "RAFT_REQUEST_VOTE":
                if sent:
                    self.elections[(sender, epoch)].add(sender)
                else:
                    self.election_requests.add((local, sender, epoch))
            elif msg.msg_type == "RAFT_VOTE":
                candidate = msg.receiver_id
                vote = (sender, candidate, epoch)
                if sent and vote in self.election_requests:
                    self.election_votes.add(vote)
                elif not sent and local == candidate and vote in self.election_votes:
                    self.elections[(candidate, epoch)].add(sender)
                    if len(self.elections[(candidate, epoch)]) >= self.quorum:
                        self.elected.add((candidate, epoch))
            elif msg.msg_type == "RAFT_APPEND" and key is not None and (sender, epoch) in self.elected:
                if sent:
                    self._vote(sender, epoch, key, sender)
                else:
                    self.requests[(local, sender, epoch)] = key
            elif msg.msg_type == "RAFT_ACK":
                leader = msg.receiver_id
                request_key = self.requests.get((sender, leader, epoch))
                vote = (sender, leader, epoch, request_key)
                if sent and request_key is not None:
                    self.sent_votes.add(vote)
                elif not sent and local == leader and vote in self.sent_votes:
                    self._vote(leader, epoch, request_key, sender)
            elif msg.msg_type == "RAFT_COMMIT" and not sent:
                self._learn_certificate(local, epoch, key, msg)
        elif self.protocol == "pbft" and key is not None and msg.get_extra("sequence") == 1:
            phase = (local, epoch, key)
            if msg.msg_type == "PBFT_PREPREPARE" and sender == epoch % self.count:
                self.preprepared.add(phase)
            elif msg.msg_type == "PBFT_PREPARE" and phase in self.preprepared:
                self.prepares[phase].add(sender)
            elif msg.msg_type == "PBFT_COMMIT":
                vote = (sender, epoch, key)
                if sent and len(self.prepares[phase]) >= self.quorum:
                    self.sent_votes.add(vote)
                if vote in self.sent_votes and phase in self.preprepared:
                    self.commits[phase].add(sender)
                # Each counted commit already has a witnessed prepare quorum
                # at its sender. A learner may receive commits before prepares.
                if len(self.commits[phase]) >= self.quorum:
                    self.learned[local].add((epoch, key))

    def _learn_certificate(self, node_id, epoch, key, msg):
        certificate = msg.get_extra("certificate", [])
        if not isinstance(certificate, list) or not all(type(voter) is int and 0 <= voter < self.count for voter in certificate):
            return
        voters = set(certificate)
        if len(voters) != len(certificate) or len(voters) < self.quorum:
            return
        if any(voters <= observed for observed in self.certified[(epoch, key)]):
            self.learned[node_id].add((epoch, key))

    def _violation(self, kind, node_id, time_ms):
        if not any(item["kind"] == kind and item["node_id"] == node_id for item in self.violations):
            self.violations.append({"kind": kind, "node_id": node_id, "time_ms": time_ms})

    def observe_state(self, node_id, decided, value, time_ms):
        if node_id < self.num_malicious_nodes:
            return
        if node_id in self.decisions:
            if not decided or value != self.decisions[node_id]:
                self._violation("decision_reversal", node_id, time_ms)
            return
        if not decided:
            return
        self.decisions[node_id] = deepcopy(value)
        if value is None or value == "TIMEOUT" or not any(value == proposal for proposal in self.proposals):
            self._violation("invalid_value", node_id, time_ms)
        if any(value != previous for previous in self.decisions.values()):
            self._violation("agreement_violation", node_id, time_ms)
        key = self._value_key(value)
        if self.protocol == "unsupported":
            self._violation("unsupported_contract", node_id, time_ms)
        elif not any(candidate_key == key for _, candidate_key in self.learned[node_id]):
            self._violation("missing_quorum_evidence", node_id, time_ms)

    def summary(self):
        return {
            "contract_version": CONTRACT_VERSION,
            "protocol": self.protocol,
            "quorum": self.quorum,
            "passed": self.protocol != "unsupported" and not self.violations,
            "violations": deepcopy(self.violations),
        }
