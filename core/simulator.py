"""Event-driven consensus-message simulator and security instrumentation."""
from datetime import datetime
from time import perf_counter
from typing import Any, Dict, List, Optional

from .config import SimulationResult, SimulatorConfig
from .correctness import ConsensusMonitor
from .message import Message
from .network import NetworkLayer
from .node import Node
from .storage import MemoryStateStore, node_state_store
from mod_system.mod_loader import mod_loader


class Simulator:
    def __init__(self, config: SimulatorConfig, blue_agent=None, red_agent=None, metrics_collector=None, state_store=None):
        config.validate()
        self.config = config
        configured_policies = {
            "consensus": config.active_consensus_mod,
            "malicious": config.active_malicious_mod,
            "propagation": config.active_propagation_mod,
        }
        for policy_type, mod_id in configured_policies.items():
            if mod_id and not mod_loader.set_active_policy(policy_type, mod_id):
                raise RuntimeError(f"Configured {policy_type} Mod is not loaded: {mod_id}")
        if blue_agent is None and config.enable_defense:
            from security.blue_agent import BlueDefenseAgent
            blue_agent = BlueDefenseAgent(
                profile=config.defense_profile,
                strategy_file=config.defense_strategy_file,
                malicious_node_ids=set(range(config.num_malicious_nodes)),
            )
        if red_agent is None and config.num_malicious_nodes:
            from security.attack_chain import RedAgent
            red_agent = RedAgent(config.attack_goal)
        self.network = NetworkLayer(config)
        topology_mod = mod_loader.get_active_policy("topology")
        if topology_mod:
            self.network.apply_topology(topology_mod.build_topology(config.num_nodes))
        self.nodes: List[Node] = []
        self.blue_agent = blue_agent
        self.red_agent = red_agent
        self.metrics_collector = metrics_collector
        self.timeline: List[Dict[str, Any]] = []
        self.processed_messages = 0
        self._event_count = 0
        self._consensus_hook_emitted = False
        self.correctness_monitor = None
        self.state_store = state_store if state_store is not None else MemoryStateStore()
        self._node_mod_configs = {}
        mod_loader.get_hooks().trigger("on_simulator_init", self)

    def _record(self, event: str, **data):
        item = {"time_ms": self.network.current_time_ms, "event": event, **data}
        if len(self.timeline) < 5_000:
            self.timeline.append(item)
        if self.metrics_collector:
            self.metrics_collector.record(item)

    def setup_nodes(self, proposals: List[Any]):
        if len(proposals) != self.config.num_nodes:
            raise ValueError("Number of proposals must match number of nodes")
        consensus_mod = mod_loader.get_active_policy("consensus")
        malicious_mod = mod_loader.get_active_policy("malicious")
        if not consensus_mod:
            raise RuntimeError("No consensus mod activated")
        if self.config.num_malicious_nodes and not malicious_mod:
            raise RuntimeError("Malicious nodes requested but no malicious mod is active")

        self.nodes.clear()
        protocol = self.config.consensus_contract
        if protocol == "auto":
            protocol = ConsensusMonitor.infer_protocol(consensus_mod.get_required_message_types())
        consensus_config = self.config.get_mod_config(consensus_mod.get_metadata().mod_id)
        self.correctness_monitor = ConsensusMonitor(
            protocol, proposals, self.config.num_malicious_nodes,
            initial_leader=int(consensus_config.get("leader_id", 0)),
        )
        for node_id in range(self.config.num_nodes):
            is_malicious = node_id < self.config.num_malicious_nodes
            algorithm_template = malicious_mod if is_malicious else consensus_mod
            # Every node owns an isolated algorithm instance.  This prevents a
            # shared send callback/state from crossing node trust boundaries.
            algorithm = type(algorithm_template)()
            mod_config = self.config.get_mod_config(algorithm_template.get_metadata().mod_id)
            if is_malicious and self.red_agent and hasattr(self.red_agent, "mod_config"):
                mod_config.update(self.red_agent.mod_config())
            mod_config.setdefault(
                "retry_interval_ms",
                max(300, self.config.tick_interval_ms * 3, self.config.network_condition.max_latency * 3),
            )
            mod_config.setdefault("max_retries", 10)
            mod_config.setdefault("random_seed", self.config.random_seed)
            if not is_malicious:
                algorithm.set_state_store(node_state_store(self.state_store, node_id))
            algorithm.initialize_node(node_id, self.config.num_nodes, mod_config)
            self._node_mod_configs[node_id] = dict(mod_config)

            node = Node(node_id, self.config.num_nodes, proposals[node_id], self.config, is_malicious)
            node.set_algorithm(algorithm)
            node.state_observer = self.correctness_monitor.observe_state
            node.set_callbacks(self._send_message, self._receive_messages)
            self.nodes.append(node)
            mod_loader.get_hooks().trigger("on_node_created", node)
        self._record("nodes_created", malicious_nodes=self.config.num_malicious_nodes)

    def _send_message(self, msg: Message):
        if not isinstance(msg, Message) or not msg.is_well_formed(self.config.num_nodes):
            self._record("message_rejected", reason="invalid_envelope")
            return
        if not mod_loader.get_hooks().trigger("before_send_message", msg):
            return
        self.correctness_monitor.observe_message(msg)
        propagation_mod = mod_loader.get_active_policy("propagation")
        if msg.receiver_id == -1 and propagation_mod:
            propagation_mod.broadcast_message(msg, self.network)
        else:
            self.network.send_message(msg)
        self._record(
            "message_sent",
            message_type=msg.msg_type,
            sender=msg.sender_id,
            receiver=msg.receiver_id,
        )
        mod_loader.get_hooks().trigger("after_send_message", msg)

    def _receive_messages(self, node_id: int) -> List[Message]:
        return self.network.receive_messages(node_id)

    def _all_honest_decided(self) -> bool:
        honest = [node for node in self.nodes if not node.is_malicious]
        return bool(honest) and all(node.has_decided for node in honest)

    def _tick_nodes(self, current_time_ms: int):
        for node in self.nodes:
            if node.running:
                node.tick(current_time_ms)
        if self.blue_agent and hasattr(self.blue_agent, "tick"):
            self.blue_agent.tick(current_time_ms)
        if self.red_agent and hasattr(self.red_agent, "tick"):
            self.red_agent.tick(current_time_ms)

    def run(self) -> SimulationResult:
        if not self.nodes:
            raise RuntimeError("setup_nodes must be called before run")
        wall_start = perf_counter()
        if self.config.enable_detailed_logging:
            self._print_config()
        mod_loader.get_hooks().trigger("on_simulator_start", self)
        if self.config.network_condition.enable_partition:
            mod_loader.get_hooks().trigger(
                "on_network_partition",
                self,
                set(self.config.network_condition.partition_nodes),
            )

        if self.red_agent and hasattr(self.red_agent, "start"):
            self.red_agent.start(self)
        for node in self.nodes:
            if not node.is_malicious:
                mod_loader.get_hooks().trigger("on_proposal_started", node, node.proposal)
            node.start(0)
            mod_loader.get_hooks().trigger("on_node_started", node)
        next_tick = self.config.tick_interval_ms
        reason = "quiescent"
        all_decided_at = None
        while self.network.current_time_ms <= self.config.max_simulation_time:
            if self._all_honest_decided():
                if all_decided_at is None:
                    all_decided_at = self.network.current_time_ms
                if self.network.current_time_ms >= all_decided_at + self.config.decision_observation_ms:
                    reason = "all_honest_decided"
                    break
            if self._event_count >= self.config.max_events:
                reason = "event_limit"
                break

            delivery_time = self.network.next_delivery_time()
            if delivery_time is None or next_tick <= delivery_time:
                self.network.current_time_ms = next_tick
                self._tick_nodes(next_tick)
                next_tick += self.config.tick_interval_ms
                # Once all protocol retry budgets and attacks are exhausted,
                # waiting to the time limit cannot create new work.
                if not self.network.has_pending_messages() and not any(node.running for node in self.nodes):
                    reason = "quiescent"
                    break
                continue

            item = self.network.pop_next_message()
            if item is None:
                continue
            receiver_id, msg = item
            self._event_count += 1
            if self.network.current_time_ms > self.config.max_simulation_time:
                reason = "time_limit"
                break

            receiver = self.nodes[receiver_id]
            allowed = True
            if self.blue_agent and not receiver.is_malicious:
                allowed = self.blue_agent.inspect_message(
                    receiver_id, msg, self.network.current_time_ms
                )
            if not allowed:
                self.network.record_defense_block()
                self._record("message_blocked", sender=msg.sender_id, receiver=receiver_id, message_type=msg.msg_type)
                continue
            if not receiver.running:
                continue
            if not mod_loader.get_hooks().trigger("before_process_message", receiver, msg):
                continue
            self.correctness_monitor.observe_message(msg, receiver_id)
            receiver.process_message(msg, self.network.current_time_ms)
            self.processed_messages += 1
            self._record("message_processed", sender=msg.sender_id, receiver=receiver_id, message_type=msg.msg_type)
            mod_loader.get_hooks().trigger("after_process_message", receiver, msg)

        else:
            reason = "time_limit"

        end_time = min(self.network.current_time_ms, self.config.max_simulation_time)
        for node in self.nodes:
            if not node.has_decided and node.final_value is None:
                node.mark_timeout(end_time)
            node.stop()
            mod_loader.get_hooks().trigger("on_node_stopped", node)

        result = self._collect_results(reason, int((perf_counter() - wall_start) * 1000))
        hook_name = "on_consensus_reached" if result.consensus_reached else "on_consensus_failed"
        mod_loader.get_hooks().trigger(hook_name, self, result)
        mod_loader.get_hooks().trigger("on_simulator_end", self, result)
        if self.config.enable_detailed_logging:
            self._print_results(result)
        return result

    def _collect_results(self, reason: str, wall_time_ms: int) -> SimulationResult:
        result = SimulationResult(
            num_nodes=self.config.num_nodes,
            num_malicious_nodes=self.config.num_malicious_nodes,
            random_seed=self.config.random_seed,
            termination_reason=reason,
            processed_messages=self.processed_messages,
            simulated_time_ms=int(min(self.network.current_time_ms, self.config.max_simulation_time)),
            wall_time_ms=wall_time_ms,
            timeline=list(self.timeline),
        )
        stats = self.network.get_statistics()
        for key, value in stats.items():
            setattr(result, key, value)

        honest = [node for node in self.nodes if not node.is_malicious]
        decided = [node for node in honest if node.has_decided]
        value_counts = []
        for node in decided:
            for entry in value_counts:
                if ConsensusMonitor._value_key(entry[0]) == ConsensusMonitor._value_key(node.final_value):
                    entry[1] += 1
                    break
            else:
                value_counts.append([node.final_value, 1])
        correctness = self.correctness_monitor.summary()
        result.correctness_passed = correctness["passed"]
        result.correctness_violations = correctness["violations"]
        result.extra_metrics["correctness"] = correctness
        result.safety_violation = len(value_counts) > 1 or bool(result.correctness_violations)
        quorum = correctness["quorum"]
        if value_counts:
            value, count = max(value_counts, key=lambda item: item[1])
            result.final_consensus_value = value
            result.agreement_rate = count / len(honest)
            result.consensus_reached = count >= quorum and result.correctness_passed
            completion_times = [
                node.completed_at_ms for node in decided
                if ConsensusMonitor._value_key(node.final_value) == ConsensusMonitor._value_key(value) and node.completed_at_ms is not None
            ]
            if completion_times:
                # Time at which a quorum first knew the decision.
                ordered = sorted(completion_times)
                result.consensus_latency_ms = int(ordered[min(quorum, len(ordered)) - 1])

        result.attack_success = bool(
            self.config.num_malicious_nodes
            and (
                not result.consensus_reached
                or result.safety_violation
                or result.consensus_latency_ms > self.config.consensus_latency_sla_ms
            )
        )
        if self.red_agent and hasattr(self.red_agent, "metrics"):
            red_metrics = self.red_agent.metrics()
            result.attack_stage_count = int(red_metrics.get("completed_stages", 0))
            result.extra_metrics["attack_chain"] = red_metrics
        if self.blue_agent and hasattr(self.blue_agent, "metrics"):
            metrics = self.blue_agent.metrics()
            result.defense_detected = bool(metrics.get("detected", False))
            result.defense_response_time_ms = int(metrics.get("response_time_ms", -1))
            result.defense_actions = int(metrics.get("actions", 0))
            result.quarantined_nodes = list(metrics.get("quarantined_nodes", []))
            result.extra_metrics["threat_events"] = metrics.get("threat_events", 0)
            result.extra_metrics["false_positives"] = metrics.get("false_positives", 0)
        result.reward = self._calculate_reward(result)
        result.extra_metrics.update({
            "event_count": self._event_count,
            "honest_nodes_decided": len(decided),
            "quorum": quorum,
        })
        return result

    @staticmethod
    def _calculate_reward(result: SimulationResult) -> float:
        if result.safety_violation or not result.correctness_passed:
            return -100.0
        reward = 50.0 if result.consensus_reached else -50.0
        if result.consensus_latency_ms >= 0:
            reward -= min(20.0, result.consensus_latency_ms / 100.0)
        reward -= min(10.0, result.total_messages_sent / 100.0)
        reward += 10.0 if result.defense_detected and not result.attack_success else 0.0
        reward -= result.extra_metrics.get("false_positives", 0) * 2.0
        return round(max(-100.0, min(100.0, reward)), 3)

    def _print_config(self):
        print("\nStarting consensus simulation")
        print(
            f"  nodes={self.config.num_nodes}, malicious={self.config.num_malicious_nodes}, "
            f"topology={self.config.topology.value}, propagation={self.config.propagation_model.value}, "
            f"seed={self.config.random_seed}, defense={bool(self.blue_agent)}"
        )

    def _print_results(self, result: SimulationResult):
        status = "PASS" if result.consensus_reached else "FAIL"
        print(
            f"Simulation {status}: value={result.final_consensus_value!r}, "
            f"latency={result.consensus_latency_ms}ms, messages={result.total_messages_sent}, "
            f"attack_success={result.attack_success}, reward={result.reward}"
        )

    def reset(self):
        self.nodes.clear()
        self.timeline.clear()

    def _recoverable_node(self, node_id):
        if type(node_id) is not int or not 0 <= node_id < len(self.nodes):
            raise ValueError("invalid node ID")
        node = self.nodes[node_id]
        if node.is_malicious or not node.algorithm.supports_crash_recovery():
            raise ValueError("this node's protocol does not support crash recovery")
        return node

    def crash_node(self, node_id):
        node = self._recoverable_node(node_id)
        node.stop()
        node.crashed = True
        self._record("node_crashed", node_id=node_id)

    def restart_node(self, node_id):
        node = self._recoverable_node(node_id)
        if not node.crashed:
            raise ValueError("only a crashed node can be restarted")
        algorithm = type(node.algorithm)()
        algorithm.set_state_store(node_state_store(self.state_store, node_id))
        if hasattr(algorithm, "set_current_time"):
            algorithm.set_current_time(self.network.current_time_ms)
        algorithm.initialize_node(node_id, self.config.num_nodes, self._node_mod_configs[node_id])
        node.set_algorithm(algorithm)
        node.start(self.network.current_time_ms)
        self._record("node_restarted", node_id=node_id)

    def partition_network(self, node_ids):
        self.config.network_condition.enable_partition = True
        self.config.network_condition.partition_nodes = set(node_ids)
        self._record("network_partition", nodes=sorted(node_ids))
        mod_loader.get_hooks().trigger("on_network_partition", self, set(node_ids))

    def heal_network(self):
        previous = set(self.config.network_condition.partition_nodes)
        self.config.network_condition.enable_partition = False
        self.config.network_condition.partition_nodes.clear()
        self._record("network_healed", nodes=sorted(previous))
        mod_loader.get_hooks().trigger("on_network_heal", self, previous)
