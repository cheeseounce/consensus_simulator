"""CPU-only policy search with matched scenarios and a held-out promotion gate."""
from copy import deepcopy
import json
from pathlib import Path

from core.config import NetworkCondition, PropagationModel, SimulatorConfig, TopologyType
from core.correctness import CONTRACT_VERSION, proposal_values
from core.simulator import Simulator
from evaluation.comparison import compare_with_baseline
from game.evolution import DEFAULT_ATTACK_GOALS, RedBlueEvolution
from security.attack_chain import RedAgent
from security.blue_agent import BlueDefenseAgent


class PolicyOptimizer:
    """Search a bounded neighbourhood; validation never participates in selection."""

    NETWORKS = (
        (TopologyType.FULLY_CONNECTED, PropagationModel.DIRECT, 0.0),
        (TopologyType.STAR, PropagationModel.GOSSIP, 0.02),
        (TopologyType.P2P, PropagationModel.FLOODING, 0.04),
    )

    def __init__(self, seed=42, train_seeds=None, validation_seeds=None):
        self.train_seeds = list(train_seeds if train_seeds is not None else [seed, seed + 1])
        self.validation_seeds = list(validation_seeds if validation_seeds is not None
                                     else [seed + 10_000, seed + 10_001])
        for seeds in (self.train_seeds, self.validation_seeds):
            if not seeds or any(type(value) is not int for value in seeds) or len(set(seeds)) != len(seeds):
                raise ValueError("seed groups must contain distinct integers and must not be empty")
        if set(self.train_seeds) & set(self.validation_seeds):
            raise ValueError("training and validation seeds must be disjoint")
        self.baselines = {}
        self.simulation_runs = 0

    @staticmethod
    def candidates():
        base = BlueDefenseAgent("adaptive").policy
        policies = {"adaptive": base}
        for name in ("balanced", "strict"):
            policies[name] = BlueDefenseAgent(name).policy
        for key, values in (
            ("max_messages_per_window", (5, 12, 20)),
            ("proposal_jump_threshold", (20, 50, 200, 500)),
            ("quarantine_score", (1, 3, 5)),
        ):
            for value in values:
                policies[f"{key}={value}"] = {**base, key: value}
        return policies

    def _simulate(self, config, proposals, policy=None, goal=None):
        blue = None
        if policy is not None:
            blue = BlueDefenseAgent("adaptive", malicious_node_ids={0} if goal else set())
            blue.policy = deepcopy(policy)
        simulator = Simulator(config, blue_agent=blue, red_agent=RedAgent(goal) if goal else None)
        simulator.setup_nodes(proposals)
        self.simulation_runs += 1
        return simulator.run()

    def evaluate(self, policy, seeds):
        rows = []
        for seed in seeds:
            proposals = proposal_values(seed, 5)
            for topology, propagation, loss in self.NETWORKS:
                config = SimulatorConfig(
                    num_nodes=5, random_seed=seed, max_simulation_time=5_000,
                    decision_observation_ms=600, enable_detailed_logging=False,
                    topology=topology, propagation_model=propagation,
                    network_condition=NetworkCondition(packet_loss_rate=loss, duplicate_rate=0.01),
                )
                key = (seed, topology.value, propagation.value)
                if key not in self.baselines:
                    self.baselines[key] = self._simulate(config, proposals)
                baseline = self.baselines[key]
                for goal in [None, *DEFAULT_ATTACK_GOALS]:
                    scenario_config = deepcopy(config)
                    scenario_config.num_malicious_nodes = 1 if goal else 0
                    if goal:
                        scenario_config.attack_goal = goal
                    result = self._simulate(scenario_config, proposals, policy, goal)
                    compare_with_baseline(result, baseline)
                    rows.append({
                        "case": [*key, goal], "clean": goal is None,
                        "baseline_valid": baseline.consensus_reached and baseline.correctness_passed
                                          and not baseline.safety_violation,
                        "consensus_reached": result.consensus_reached,
                        "correctness_passed": result.correctness_passed and not result.safety_violation,
                        "attack_success": result.attack_success, "reward": result.reward,
                        "latency_ms": result.consensus_latency_ms,
                        "messages": result.total_messages_sent,
                        "false_positives": result.extra_metrics.get("false_positives", 0),
                    })
        return {"metrics": self.aggregate(rows), "cases": rows}

    @staticmethod
    def aggregate(rows):
        clean = [row for row in rows if row["clean"]]
        attacked = [row for row in rows if not row["clean"]]
        comparable = [row for row in attacked if row["baseline_valid"]]
        return {
            "cases": len(rows),
            "consensus_success_rate": sum(row["consensus_reached"] for row in rows) / len(rows),
            "clean_success_rate": sum(row["consensus_reached"] for row in clean) / len(clean),
            "attack_success_rate": (sum(row["attack_success"] for row in comparable) / len(comparable)
                                    if comparable else None),
            "comparable_attack_cases": len(comparable),
            "incomparable_attack_cases": len(attacked) - len(comparable),
            "correctness_failures": sum(not row["correctness_passed"] for row in rows),
            "false_positives": sum(row["false_positives"] for row in rows),
            "mean_reward": round(sum(row["reward"] for row in rows) / len(rows), 6),
            "mean_messages": round(sum(row["messages"] for row in rows) / len(rows), 3),
        }

    @staticmethod
    def promotion_gate(candidate, incumbent):
        reasons = []
        cases, controls = candidate["cases"], incumbent["cases"]
        if not cases or [row["case"] for row in cases] != [row["case"] for row in controls]:
            return {"passed": False, "reasons": ["scenario_mismatch"]}
        if any(not row["correctness_passed"] for row in cases):
            reasons.append("correctness_failure")
        if any(control["consensus_reached"] and not row["consensus_reached"]
               for row, control in zip(cases, controls)):
            reasons.append("consensus_regression")
        if any(row["attack_success"] and not control["attack_success"]
               for row, control in zip(cases, controls)):
            reasons.append("attack_success_regression")
        if any(row["clean"] and row["baseline_valid"] and not row["consensus_reached"] for row in cases):
            reasons.append("clean_consensus_failure")
        if any(row["clean"] and row["false_positives"] > control["false_positives"]
               for row, control in zip(cases, controls)):
            reasons.append("clean_false_positive_regression")
        metrics, reference = candidate["metrics"], incumbent["metrics"]
        if metrics["false_positives"] > reference["false_positives"]:
            reasons.append("false_positive_regression")
        if metrics["mean_reward"] <= reference["mean_reward"] + 1e-6:
            reasons.append("no_reward_improvement")
        return {"passed": not reasons, "reasons": reasons}

    def run(self):
        RedBlueEvolution._ensure_mods()
        self.baselines.clear()
        self.simulation_runs = 0
        policies = self.candidates()
        incumbent = self.evaluate(policies["adaptive"], self.train_seeds)
        training = {"adaptive": {"policy": policies["adaptive"], **incumbent}}
        best_name, best = "adaptive", incumbent
        for name, policy in policies.items():
            if name == "adaptive":
                continue
            evaluation = self.evaluate(policy, self.train_seeds)
            gate = self.promotion_gate(evaluation, incumbent)
            training[name] = {"policy": policy, **evaluation, "gate": gate}
            if gate["passed"] and evaluation["metrics"]["mean_reward"] > best["metrics"]["mean_reward"]:
                best_name, best = name, evaluation

        # Freeze the winner before looking at any validation outcomes.
        control = self.evaluate(policies["adaptive"], self.validation_seeds)
        challenger = (self.evaluate(policies[best_name], self.validation_seeds)
                      if best_name != "adaptive" else control)
        gate = self.promotion_gate(challenger, control)
        promoted = best_name != "adaptive" and gate["passed"]
        selected = best_name if promoted else "adaptive"
        return {
            "method": "bounded_rule_search_v1", "correctness_contract_version": CONTRACT_VERSION,
            "train_seeds": self.train_seeds, "validation_seeds": self.validation_seeds,
            "training": training, "training_winner": best_name,
            "validation": {"incumbent": control, "challenger": challenger, "gate": gate},
            "promoted": promoted, "selected": selected, "simulation_runs": self.simulation_runs,
            "profiles": {"optimized": deepcopy(policies[selected])},
        }

    @staticmethod
    def save(report, path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
