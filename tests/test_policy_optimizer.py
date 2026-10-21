"""Offline regressions for rule optimization, causal scoring and recovery traffic."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from core.config import SimulationResult
from core.message import MessageFactory
from evaluation.comparison import compare_with_baseline
from game.evolution import RedBlueEvolution
from game.policy_optimizer import PolicyOptimizer
from security.blue_agent import BlueDefenseAgent


class PolicyOptimizationTests(unittest.TestCase):
    def test_trusted_recovery_ballot_allows_its_accept_without_raising_baseline(self):
        blue = BlueDefenseAgent("strict")
        prepare = MessageFactory.create("PAXOS_PREPARE", 1, proposal_num=1)
        recovery = MessageFactory.create("PAXOS_PREPARE", 1, proposal_num=10001)
        accept = MessageFactory.create("PAXOS_ACCEPT", 1, proposal_num=10001, value="A")
        for message in (prepare, recovery, accept):
            self.assertTrue(blue.inspect_message(2, message, 100))
        self.assertEqual(blue.max_normal_proposal, 1)
        self.assertEqual(blue.false_positives, 0)
        self.assertEqual(blue.quarantined, set())
        attacker = MessageFactory.create("PAXOS_PREPARE", 0, proposal_num=10002)
        self.assertFalse(blue.inspect_message(2, attacker, 101))

    def test_failed_baseline_does_not_count_network_failure_as_attack_success(self):
        baseline = SimulationResult(correctness_passed=True)
        result = SimulationResult(num_malicious_nodes=1, correctness_passed=True)
        comparison = compare_with_baseline(result, baseline)
        self.assertFalse(result.attack_success)
        self.assertFalse(comparison["availability_comparable"])
        baseline.consensus_reached = True
        baseline.consensus_latency_ms = 100
        compare_with_baseline(result, baseline)
        self.assertTrue(result.attack_success)
        result.consensus_reached = True
        result.consensus_latency_ms = 400
        compare_with_baseline(result, baseline)
        self.assertTrue(result.attack_success)
        baseline.consensus_reached = False
        result.safety_violation = True
        compare_with_baseline(result, baseline)
        self.assertTrue(result.attack_success)

    def test_gate_rejects_regression_even_with_higher_reward(self):
        rows = [{"case": [1, "network", None], "clean": True, "baseline_valid": True,
                 "consensus_reached": True, "correctness_passed": True, "attack_success": False,
                 "reward": 40, "false_positives": 0, "messages": 100},
                {"case": [1, "network", "attack"], "clean": False, "baseline_valid": True,
                 "consensus_reached": True, "correctness_passed": True, "attack_success": False,
                 "reward": 40, "false_positives": 0, "messages": 100}]
        incumbent = {"cases": rows, "metrics": PolicyOptimizer.aggregate(rows)}
        for key, value, reason in (
            ("consensus_reached", False, "consensus_regression"),
            ("correctness_passed", False, "correctness_failure"),
            ("false_positives", 1, "false_positive_regression"),
        ):
            with self.subTest(key=key):
                changed = deepcopy(rows)
                changed[0].update({key: value, "reward": 100})
                candidate = {"cases": changed, "metrics": PolicyOptimizer.aggregate(changed)}
                gate = PolicyOptimizer.promotion_gate(candidate, incumbent)
                self.assertFalse(gate["passed"])
                self.assertIn(reason, gate["reasons"])
        self.assertFalse(PolicyOptimizer.promotion_gate(incumbent, incumbent)["passed"])

    def test_seed_groups_reject_leakage_and_empty_evaluation(self):
        for kwargs in ({"train_seeds": []}, {"validation_seeds": []},
                       {"train_seeds": [1, 1]}, {"train_seeds": [1], "validation_seeds": [1]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PolicyOptimizer(**kwargs)

    def test_validation_rejects_training_winner_without_trying_other_candidates(self):
        class ControlledSearch(PolicyOptimizer):
            def __init__(self, regress):
                super().__init__(train_seeds=[1], validation_seeds=[2])
                self.calls = []
                self.regress = regress

            @staticmethod
            def candidates():
                return {"adaptive": {"variant": 0}, "winner": {"variant": 1}, "runner_up": {"variant": 2}}

            def evaluate(self, policy, seeds):
                variant = policy["variant"]
                self.calls.append((variant, tuple(seeds)))
                reward = {0: 30, 1: 50, 2: 40}[variant]
                rows = [{"case": [seeds[0], goal], "clean": goal is None, "baseline_valid": True,
                         "consensus_reached": True, "correctness_passed": True,
                         "attack_success": False, "false_positives": 0,
                         "reward": reward, "messages": 100} for goal in (None, "attack")]
                if self.regress and seeds == [2] and variant == 1:
                    rows[1]["attack_success"] = True
                return {"cases": rows, "metrics": self.aggregate(rows)}

        for regress in (False, True):
            with self.subTest(regress=regress):
                search = ControlledSearch(regress)
                report = search.run()
                self.assertEqual(report["training_winner"], "winner")
                self.assertEqual(report["promoted"], not regress)
                self.assertEqual(report["selected"], "adaptive" if regress else "winner")
                self.assertEqual(report["profiles"]["optimized"]["variant"], 0 if regress else 1)
                self.assertEqual(search.calls, [(0, (1,)), (1, (1,)), (2, (1,)), (0, (2,)), (1, (2,))])
                if regress:
                    self.assertIn("attack_success_regression", report["validation"]["gate"]["reasons"])

    def test_inconclusive_baselines_are_excluded_from_attack_rate(self):
        rows = [{"case": [1, goal], "clean": goal is None, "baseline_valid": goal is None,
                 "consensus_reached": False, "correctness_passed": True, "attack_success": False,
                 "false_positives": 0, "reward": -50, "messages": 100} for goal in (None, "attack")]
        metrics = PolicyOptimizer.aggregate(rows)
        self.assertIsNone(metrics["attack_success_rate"])
        self.assertEqual(metrics["incomparable_attack_cases"], 1)

    def test_real_search_exports_policy_and_fixed_replay_ignores_old_rules(self):
        class SmallSearch(PolicyOptimizer):
            NETWORKS = PolicyOptimizer.NETWORKS[:1]

            @staticmethod
            def candidates():
                return {name: BlueDefenseAgent(name).policy for name in ("adaptive", "strict")}

        report = SmallSearch(train_seeds=[9], validation_seeds=[10009]).run()
        self.assertEqual(report["training"]["adaptive"]["metrics"]["cases"], 5)
        self.assertEqual(report["validation"]["incumbent"]["metrics"]["cases"], 5)
        self.assertEqual(report["simulation_runs"], 22 if report["training_winner"] != "adaptive" else 17)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "policy.json"
            repository = Path(directory) / "memory.json"
            PolicyOptimizer.save(report, output)
            repository.write_text(json.dumps({"distilled_rules": [
                {"profile": "optimized", "changes": {"proposal_jump_threshold": 1}}
            ]}), encoding="utf-8")
            replay = RedBlueEvolution(str(repository), seed=9, strategy_file=str(output),
                                      defense_profile="optimized")
            result = replay.run(1, save=False)["results"][0]
            self.assertEqual(result["initial_blue_policy"], report["profiles"]["optimized"])
            self.assertEqual(result["defense_profile"], "optimized")
            self.assertEqual(len(replay.repository.data["distilled_rules"]), 1)


if __name__ == "__main__":
    unittest.main()
