"""Continuous red/blue games with bandit optimisation and rule distillation."""
import json
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import NetworkCondition, PropagationModel, SimulatorConfig, TopologyType
from core.simulator import Simulator
from evaluation.comparison import compare_with_baseline
from mod_system.mod_loader import mod_loader
from security.attack_chain import AttackIntentParser, RedAgent
from security.blue_agent import BlueDefenseAgent
from .strategy_repository import StrategyRepository


DEFAULT_ATTACK_GOALS = [
    "disrupt consensus availability",
    "increase consensus latency",
    "replay consensus messages",
    "create conflicting consensus results",
]


class EpsilonGreedyBandit:
    def __init__(self, actions: List[str], epsilon: float = 0.2, seed: int = 42):
        self.actions = list(actions)
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.values = {action: 0.0 for action in actions}
        self.counts = {action: 0 for action in actions}

    def choose(self) -> str:
        unseen = [action for action in self.actions if self.counts[action] == 0]
        if unseen:
            return unseen[0]
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return max(self.actions, key=lambda action: self.values[action])

    def update(self, action: str, reward: float):
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]


class RuleDistiller:
    """Turns episode outcomes into small, auditable defensive rules."""

    def distill(self, result: Dict[str, Any], policy: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if result.get("attack_success"):
            return {
                "condition": "attack_success",
                "action": "tighten_detection",
                "changes": {
                    "max_messages_per_window": max(3, int(policy["max_messages_per_window"]) - 1),
                    "proposal_jump_threshold": max(20, int(policy["proposal_jump_threshold"] * 0.8)),
                },
            }
        false_positives = result.get("extra_metrics", {}).get("false_positives", 0)
        if false_positives:
            return {
                "condition": "false_positive",
                "action": "relax_detection",
                "changes": {
                    "max_messages_per_window": int(policy["max_messages_per_window"]) + 1,
                    "proposal_jump_threshold": int(policy["proposal_jump_threshold"] * 1.1),
                },
            }
        return None


class RedBlueEvolution:
    def __init__(
        self,
        repository_path: str = "knowledge/strategy_repository.json",
        seed: int = 42,
        epsilon: float = 0.2,
        llm_client=None,
        llm_max_defense_calls: int = 1,
        strategy_file: Optional[str] = None,
        defense_profile: Optional[str] = None,
    ):
        if (
            isinstance(llm_max_defense_calls, bool)
            or not isinstance(llm_max_defense_calls, int)
            or llm_max_defense_calls < 0
        ):
            raise ValueError("llm_max_defense_calls must be a non-negative integer")
        self.seed = seed
        self.strategy_file = strategy_file
        if strategy_file and not Path(strategy_file).is_file():
            raise FileNotFoundError(strategy_file)
        self.repository = StrategyRepository(repository_path)
        self.llm_client = llm_client
        self.llm_max_defense_calls = llm_max_defense_calls
        self.llm_policy_overrides: Dict[str, Any] = {}
        self.llm_planner = None
        self.llm_advisor = None
        self.llm_distiller = None
        if llm_client is not None:
            from security.llm_adapters import LLMAttackPlanner, LLMDefenseAdvisor, LLMReflectionDistiller
            self.llm_planner = LLMAttackPlanner(llm_client)
            self.llm_advisor = LLMDefenseAdvisor(llm_client)
            self.llm_distiller = LLMReflectionDistiller(llm_client)
        self._next_round = 1 + max(
            (int(episode.get("round", -1)) for episode in self.repository.data.get("episodes", [])),
            default=-1,
        )
        profiles = [defense_profile] if defense_profile else ["monitor_only", "balanced", "adaptive", "strict"]
        # Validate externally selected policies before starting any simulation.
        for profile in profiles:
            BlueDefenseAgent(profile, strategy_file=strategy_file)
        self.bandit = EpsilonGreedyBandit(profiles, epsilon, seed)
        self.red_bandit = EpsilonGreedyBandit(DEFAULT_ATTACK_GOALS, epsilon, seed + 1)
        self.distiller = RuleDistiller()
        self.policy_overrides: Dict[str, Dict[str, Any]] = {}
        self.round_results: List[Dict[str, Any]] = []
        self._ensure_mods()
        self._restore_knowledge()

    def _restore_knowledge(self):
        """Inject distilled rules and historical policy value into a new generation."""
        aggregates: Dict[str, List[float]] = {}
        for record in self.repository.data.get("blue_strategies", {}).values():
            profile = record.get("strategy", {}).get("profile")
            if profile in self.bandit.values and record.get("uses", 0):
                weighted = aggregates.setdefault(profile, [0.0, 0.0])
                weighted[0] += float(record["mean_reward"]) * int(record["uses"])
                weighted[1] += int(record["uses"])
        for profile, (reward_sum, count) in aggregates.items():
            self.bandit.counts[profile] = int(count)
            self.bandit.values[profile] = reward_sum / count
        red_aggregates: Dict[str, List[float]] = {}
        for record in self.repository.data.get("red_strategies", {}).values():
            goal = record.get("strategy", {}).get("goal")
            if goal in self.red_bandit.values and record.get("uses", 0):
                weighted = red_aggregates.setdefault(goal, [0.0, 0.0])
                weighted[0] += float(record["mean_reward"]) * int(record["uses"])
                weighted[1] += int(record["uses"])
        for goal, (reward_sum, count) in red_aggregates.items():
            self.red_bandit.counts[goal] = int(count)
            self.red_bandit.values[goal] = reward_sum / count
        for rule in self.repository.data.get("distilled_rules", []):
            if rule.get("source") == "llm_reflection" and rule.get("scope") == "all_profiles":
                self.llm_policy_overrides.update(rule.get("changes", {}))
                continue
            profile = rule.get("profile")
            if profile in self.bandit.values:
                self.policy_overrides.setdefault(profile, {}).update(rule.get("changes", {}))

    @staticmethod
    def _ensure_mods():
        root = Path(__file__).resolve().parent.parent
        if "paxos_basic" not in mod_loader.loaded_mods:
            mod_loader.add_mod_directory(str(root / "mods" / "consensus"))
            mod_loader.add_mod_directory(str(root / "mods" / "malicious"))
            mod_loader.load_all_mods()
        if not mod_loader.set_active_policy("consensus", "paxos_basic"):
            raise RuntimeError("paxos_basic could not be activated")
        if not mod_loader.set_active_policy("malicious", "dos_attack"):
            raise RuntimeError("dos_attack could not be activated")

    def _config(self, round_index: int, attack_config: Dict[str, Any]) -> SimulatorConfig:
        config = SimulatorConfig(
            num_nodes=5,
            num_malicious_nodes=1,
            max_simulation_time=10_000,
            random_seed=self.seed + round_index,
            enable_detailed_logging=False,
            topology=[TopologyType.FULLY_CONNECTED, TopologyType.STAR, TopologyType.P2P][round_index % 3],
            propagation_model=[PropagationModel.DIRECT, PropagationModel.GOSSIP, PropagationModel.FLOODING][round_index % 3],
            network_condition=NetworkCondition(
                min_latency=10,
                max_latency=100,
                packet_loss_rate=0.02 * (round_index % 3),
                duplicate_rate=0.01,
            ),
        )
        config.set_mod_config("dos_attack", attack_config)
        return config

    @staticmethod
    def _public_scenario(config: SimulatorConfig) -> Dict[str, Any]:
        """Topology and transport configuration; no private attacker identity."""
        return {
            "num_nodes": config.num_nodes,
            "protocol": "paxos_basic",
            "topology": config.topology.value,
            "propagation": config.propagation_model.value,
            "packet_loss_rate": config.network_condition.packet_loss_rate,
            "min_latency_ms": config.network_condition.min_latency,
            "max_latency_ms": config.network_condition.max_latency,
            "simulation_time_limit_ms": config.max_simulation_time,
        }

    def _history_context(self, for_blue: bool = False) -> Dict[str, Any]:
        # Explicit summaries avoid recursively embedding previous LLM prompts.
        result_keys = (
            "consensus_reached", "consensus_latency_ms", "safety_violation", "reward",
            "total_messages_sent", "defense_detected", "defense_profile",
            "baseline_latency_ms", "baseline_messages", "termination_reason",
        )
        recent = []
        for episode in self.repository.data.get("episodes", [])[-3:]:
            result = episode.get("result", {})
            item = {"round": episode["round"], **{
                key: deepcopy(result[key]) for key in result_keys if key in result
            }}
            if not for_blue:
                item["attack_goal"] = result.get("attack_goal")
                item["attack_success"] = result.get("attack_success")
                strategy = self.repository.data["red_strategies"].get(
                    episode.get("red_strategy_id"), {},
                ).get("strategy", {})
                item["red_strategy"] = {
                    "intent": strategy.get("intent"),
                    "stages": [{"action": stage.get("action"), "parameters": stage.get("parameters", {})}
                               for stage in strategy.get("stages", [])[:6]],
                }
            recent.append(item)
        memories = []
        for reflection in self.repository.data.get("llm_reflections", [])[-3:]:
            memory = {
                "round": reflection["round"],
                "lessons": [text[:300] for text in reflection.get("lessons", [])[:3]],
                "blue_policy_changes": deepcopy(reflection.get("blue_policy_changes", {})),
            }
            if not for_blue:
                memory["red_suggestions"] = [text[:300] for text in reflection.get("red_suggestions", [])[:3]]
            memories.append(memory)
        return {
            "recent_episodes": recent,
            "distilled_rules": deepcopy(self.repository.data.get("distilled_rules", [])[-5:]),
            "llm_reflections": memories,
        }

    def run(self, rounds: int = 6, goals: Optional[List[str]] = None, save: bool = True) -> Dict[str, Any]:
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        if goals and goals != self.red_bandit.actions:
            self.red_bandit = EpsilonGreedyBandit(goals, self.red_bandit.epsilon, self.seed + 1)
        proposals = ["Value A", "Value A", "Value A", "Value B", "Value B"]
        for _ in range(rounds):
            round_index = self._next_round
            goal = self.red_bandit.choose()
            profile = self.bandit.choose()
            config = self._config(round_index, {})
            public_scenario = self._public_scenario(config)
            if self.llm_client is not None:
                print(f"[LLM game] Round {round_index}: planning with {len(self.repository.data.get('episodes', []))} saved episodes", flush=True)
                self.llm_planner.set_context({
                    "round": round_index, "scenario": public_scenario,
                    **self._history_context(),
                })
                self.llm_advisor.set_context({
                    "round": round_index, "scenario": public_scenario,
                    **self._history_context(for_blue=True),
                })
            red = RedAgent(goal, AttackIntentParser(self.llm_planner))
            generation = round_index // max(1, len(self.red_bandit.actions))
            if generation and self.llm_client is None:
                red.mutate(generation)
            blue = BlueDefenseAgent(
                profile, strategy_file=self.strategy_file, malicious_node_ids={0}, advisor=self.llm_advisor,
                max_advisor_calls=self.llm_max_defense_calls,
            )
            if not self.strategy_file and profile in self.policy_overrides:
                blue.policy.update(self.policy_overrides[profile])
            if self.llm_client is not None:
                blue.policy.update(self.llm_policy_overrides)
                blue.initialize_policy(public_scenario)
            initial_blue_policy = deepcopy(blue.policy)
            config.set_mod_config("dos_attack", red.mod_config())
            config.attack_goal = goal
            baseline_config = deepcopy(config)
            baseline_config.num_malicious_nodes = 0
            baseline_simulator = Simulator(baseline_config)
            baseline_simulator.setup_nodes(proposals)
            baseline = baseline_simulator.run()
            simulator = Simulator(config, blue_agent=blue, red_agent=red)
            simulator.setup_nodes(proposals)
            result = simulator.run()
            compare_with_baseline(result, baseline)
            payload = result.to_dict()
            payload.pop("timeline", None)
            payload["round"] = round_index
            payload["attack_goal"] = goal
            payload["defense_profile"] = profile
            payload["baseline_latency_ms"] = baseline.consensus_latency_ms
            payload["baseline_messages"] = baseline.total_messages_sent
            payload["strategy_source"] = "llm" if self.llm_client is not None else "rules"
            payload["initial_blue_policy"] = initial_blue_policy
            if self.llm_client is not None:
                outcome = {key: deepcopy(payload[key]) for key in (
                    "round", "attack_goal", "defense_profile", "consensus_reached",
                    "consensus_latency_ms", "safety_violation", "attack_success",
                    "defense_detected", "baseline_latency_ms", "reward",
                    "total_messages_sent", "total_messages_blocked", "attack_stage_count",
                ) if key in payload}
                outcome["false_positives"] = payload["extra_metrics"].get("false_positives", 0)
                outcome["executed_stages"] = [{
                    "action": stage["action"], "status": stage["status"],
                    "receipts": [{key: value for key, value in receipt.items()
                                  if key in {"status", "reason", "messages_sent", "armed"}}
                                 for receipt in stage.get("nodes", {}).values()],
                } for stage in payload["extra_metrics"].get("attack_chain", {}).get("stages", [])]
                # Executor receipts can identify the simulated attacker. Keep
                # the postmortem feedback aggregate; its lessons will also be
                # supplied to the next blue agent.
                outcome["extra_metrics"] = {
                    key: deepcopy(payload.get("extra_metrics", {}).get(key)) for key in (
                        "false_positives", "threat_events", "event_count", "honest_nodes_decided", "quorum",
                    ) if key in payload.get("extra_metrics", {})
                }
                reflection = self.llm_distiller.reflect({
                    "round": round_index, "scenario": public_scenario,
                    "attack_chain": red.chain.to_dict(), "outcome": outcome,
                    "initial_blue_policy": initial_blue_policy,
                    "final_blue_policy": deepcopy(blue.policy),
                    "observed_threats": deepcopy(blue.threat_log[-10:]),
                    "defense_actions": deepcopy(blue.action_log[-10:]),
                    **self._history_context(),
                })
                memory = {"round": round_index, "source": "llm", **deepcopy(reflection)}
                self.repository.data.setdefault("llm_reflections", []).append(memory)
                changes = reflection["blue_policy_changes"]
                if changes:
                    self.llm_policy_overrides.update(changes)
                    self.repository.add_distilled_rule({
                        "source": "llm_reflection", "scope": "all_profiles",
                        "round": round_index, "condition": "previous_round_feedback",
                        "action": "apply_reviewed_policy", "changes": deepcopy(changes),
                    })
                payload["llm"] = {
                    "source": "llm", "attack_chain": red.chain.to_dict(),
                    "attack_model_output": deepcopy(getattr(self.llm_planner, "last_output", {})),
                    "initial_blue_policy": initial_blue_policy,
                    "final_blue_policy": deepcopy(blue.policy),
                    "defense_policy_log": deepcopy(blue.policy_log),
                    "defense_actions": deepcopy(blue.action_log),
                    "defense_metrics": blue.metrics(), "reflection": memory,
                }
            self.bandit.update(profile, result.reward)
            self.red_bandit.update(goal, -result.reward)

            red_strategy = red.chain.to_dict()
            blue_strategy = {"profile": profile, **blue.policy}
            episode = self.repository.record_episode(red_strategy, blue_strategy, payload, round_index)
            payload["red_novelty"] = episode["red_novelty"]
            payload["blue_novelty"] = episode["blue_novelty"]
            rule = self.distiller.distill(payload, blue.policy) if self.llm_client is None and not self.strategy_file else None
            if rule:
                self.policy_overrides.setdefault(profile, {}).update(rule["changes"])
                self.repository.add_distilled_rule({"profile": profile, **rule})
            self.round_results.append(payload)
            self._next_round = round_index + 1
            # Preserve completed rounds if a later model call fails.
            if save:
                self.repository.save()
            if self.llm_client is not None:
                print(f"[LLM game] Round {round_index} saved: consensus={result.consensus_reached}, "
                      f"attack_success={result.attack_success}, reward={result.reward}", flush=True)

        if save:
            self.repository.save()
        return self.summary()

    def summary(self) -> Dict[str, Any]:
        results = self.round_results
        return {
            "rounds": len(results),
            "consensus_success_rate": (
                sum(item["consensus_reached"] for item in results) / len(results) if results else 0.0
            ),
            "attack_success_rate": (
                sum(item["attack_success"] for item in results) / len(results) if results else 0.0
            ),
            "detection_rate": (
                sum(item["defense_detected"] for item in results) / len(results) if results else 0.0
            ),
            "mean_reward": (
                sum(item["reward"] for item in results) / len(results) if results else 0.0
            ),
            "bandit_values": dict(self.bandit.values),
            "bandit_counts": dict(self.bandit.counts),
            "red_bandit_values": dict(self.red_bandit.values),
            "red_bandit_counts": dict(self.red_bandit.counts),
            "distilled_rules": list(self.repository.data["distilled_rules"]),
            "llm": {
                "enabled": self.llm_client is not None,
                "max_runtime_defense_calls_per_round": self.llm_max_defense_calls,
                "reflections": deepcopy(self.repository.data.get("llm_reflections", [])),
                "client": (
                    self.llm_client.summary()
                    if callable(getattr(self.llm_client, "summary", None)) else {}
                ),
                "model": (
                    self.llm_client.metadata()
                    if callable(getattr(self.llm_client, "metadata", None)) else {}
                ),
            },
            "results": results,
        }

    def save_summary(self, path: str):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf-8")
