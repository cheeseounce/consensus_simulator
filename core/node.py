"""Synchronous node wrapper for the event-driven simulator."""
from typing import Any, Optional

from .config import SimulatorConfig
from .message import Message


class Node:
    def __init__(
        self,
        node_id: int,
        total_nodes: int,
        proposal: Any,
        config: SimulatorConfig,
        is_malicious: bool = False,
    ):
        self.node_id = node_id
        self.total_nodes = total_nodes
        self.proposal = proposal
        self.config = config
        self.is_malicious = is_malicious
        self.final_value: Optional[Any] = None
        self.running = False
        self.algorithm = None
        self.send_message_callback = None
        self.receive_messages_callback = None
        self.started_at_ms = 0
        self.completed_at_ms: Optional[int] = None
        self.processed_messages = 0
        # Kept for source compatibility with old callers.  The deterministic
        # engine no longer creates worker threads.
        self.thread = None

    def set_algorithm(self, algorithm):
        self.algorithm = algorithm
        if hasattr(algorithm, "set_send_callback"):
            algorithm.set_send_callback(self._send_message)

    def _send_message(self, msg):
        if msg.sender_id != self.node_id:
            raise ValueError(
                f"Node {self.node_id} attempted to spoof sender {msg.sender_id}"
            )
        if self.send_message_callback:
            self.send_message_callback(msg)

    def set_callbacks(self, send_callback, receive_callback=None):
        self.send_message_callback = send_callback
        self.receive_messages_callback = receive_callback

    def start(self, current_time_ms: int = 0):
        if not self.algorithm:
            raise RuntimeError(f"Node {self.node_id} has no algorithm")
        self.running = True
        if hasattr(self.algorithm, "set_current_time"):
            self.algorithm.set_current_time(current_time_ms)
        self.started_at_ms = current_time_ms
        if self.config.enable_detailed_logging:
            role = "malicious" if self.is_malicious else "honest"
            print(f"[Node {self.node_id}] start ({role}), proposal={self.proposal!r}")
        if self.is_malicious:
            self.algorithm.execute_attack(self.node_id, self.proposal)
        else:
            self.algorithm.propose(self.node_id, self.proposal)
        self.refresh_state(current_time_ms)

    def process_message(self, msg: Message, current_time_ms: int):
        if not self.running or not self.algorithm:
            return
        if hasattr(self.algorithm, "set_current_time"):
            self.algorithm.set_current_time(current_time_ms)
        self.algorithm.process_message(self.node_id, msg)
        self.processed_messages += 1
        self.refresh_state(current_time_ms)

    def tick(self, current_time_ms: int):
        if not self.running or not self.algorithm:
            return
        if hasattr(self.algorithm, "set_current_time"):
            self.algorithm.set_current_time(current_time_ms)
        callback = getattr(self.algorithm, "on_tick", None)
        if callback:
            callback(self.node_id, current_time_ms)
        self.refresh_state(current_time_ms)

    def refresh_state(self, current_time_ms: int):
        if self.is_malicious:
            if not self.algorithm.is_active(self.node_id):
                self.final_value = "MALICIOUS_STOPPED"
                self.completed_at_ms = current_time_ms
                self.running = False
        elif self.algorithm.is_consensus_reached(self.node_id):
            self.final_value = self.algorithm.get_final_value(self.node_id)
            if self.completed_at_ms is None:
                self.completed_at_ms = current_time_ms
            # Recording a decision and stopping protocol service are separate:
            # some algorithms must still help peers learn the chosen value.
            if not self.algorithm.should_continue_after_decision(self.node_id):
                self.running = False

    def mark_timeout(self, current_time_ms: int):
        if self.final_value is None:
            self.final_value = "TIMEOUT"
        self.completed_at_ms = current_time_ms
        self.running = False

    def stop(self):
        self.running = False

    def get_final_value(self) -> Any:
        return self.final_value

    def get_proposal(self) -> Any:
        return self.proposal
