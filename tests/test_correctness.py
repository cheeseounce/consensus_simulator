from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.config import NetworkCondition, SimulatorConfig
from core.correctness import CONTRACT_VERSION, ConsensusMonitor, proposal_values
from core.message import MessageFactory
from core.node import Node
from core.simulator import Simulator
from dynamic_loop.build_dpo_dataset import build_pairs
from dynamic_loop.coevolution import CoevolutionLoop
from dynamic_loop.experience import build_fallback_pairs, build_preferences, verified
from dynamic_loop.final_showcase import _eligible
from dynamic_loop.sandbox import evaluate_candidate
from dynamic_loop.sandbox_worker import correctness_cases
from evaluation.dynamic_engine import DynamicEvaluationEngine
from evaluation.evaluator import ModEvaluator
from mod_system.mod_api import ConsensusModAPI, ModMetadata
from mod_system.mod_loader import mod_loader
from mods.consensus.paxos_mod import PaxosConsensusMod


ROOT = Path(__file__).resolve().parents[1]


class ConstantConsensus(ConsensusModAPI):
    value = "NEVER_PROPOSED"

    def get_metadata(self):
        return ModMetadata("probe", "probe", "1", "test", "invalid protocol")

    def get_required_message_types(self):
        return ["PAXOS_DECIDE"]

    def initialize_node(self, node_id, total_nodes, config):
        pass

    def propose(self, node_id, value):
        return True

    def process_message(self, node_id, msg):
        pass

    def is_consensus_reached(self, node_id):
        return True

    def get_final_value(self, node_id):
        return deepcopy(self.value)


class ForgedCertificate(ConstantConsensus):
    value = "A"

    def propose(self, node_id, value):
        self.send_message(MessageFactory.create(
            "PAXOS_DECIDE", node_id, -1, proposal_num=5,
            content="A", certificate=[0, 1, 2],
        ))
        return True


class ReversingPaxos(PaxosConsensusMod):
    def on_tick(self, node_id, current_time_ms):
        state = self.node_states[node_id]
        if state["decided"]:
            state["final_value"] = "A" if state["final_value"] != "A" else "B"
        else:
            super().on_tick(node_id, current_time_ms)


class WithdrawingPaxos(PaxosConsensusMod):
    def on_tick(self, node_id, current_time_ms):
        if self.node_states[node_id]["decided"]:
            self.node_states[node_id]["decided"] = False
        else:
            super().on_tick(node_id, current_time_ms)


def candidate(candidate_id, score, valid=True):
    from dynamic_loop.experience import code_hash
    code = f"# {candidate_id}"
    return {
        "candidate_id": candidate_id, "mod_type": "consensus",
        "static_validated": True, "code": f"# {candidate_id}", "path": "probe.py",
        "prompt_id": "shared", "training_prompt": "shared",
        "generation": {"protocol": "json_module_v1", "system": "generate module",
                       "user": "shared", "completion": code, "code_sha256": code_hash(code)},
        "evaluation": {
            "status": "passed", "execution_success_rate": 1.0,
            "mean_objective_score": score, "consensus_success_rate": 1.0,
            "safety_violation_rate": 0.0, "correctness_passed": valid,
            "correctness_contract_version": CONTRACT_VERSION,
            "runs": [{"seed": i, "objective_score": score} for i in (1, 2, 3)],
        },
    }


class CorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for directory in ("consensus", "malicious"):
            mod_loader.add_mod_directory(str(ROOT / "mods" / directory))
        mod_loader.load_all_mods()

    def run_candidate(self, algorithm, proposals=None, observation_ms=0):
        original_get = mod_loader.get_active_policy
        with patch.object(mod_loader, "get_active_policy", side_effect=lambda kind:
                          algorithm() if kind == "consensus" else original_get(kind)):
            simulator = Simulator(SimulatorConfig(
                enable_detailed_logging=False, max_simulation_time=2_000,
                decision_observation_ms=observation_ms,
                network_condition=NetworkCondition(min_latency=10, max_latency=10),
            ))
            simulator.setup_nodes(proposals or ["A", "B", "C", "D", "E"])
            return simulator, simulator.run()

    def test_never_proposed_value_is_rejected_and_has_no_positive_reward(self):
        _, result = self.run_candidate(ConstantConsensus)
        self.assertFalse(result.consensus_reached)
        self.assertFalse(result.correctness_passed)
        self.assertTrue(result.safety_violation)
        self.assertIn("invalid_value", {item["kind"] for item in result.correctness_violations})
        self.assertEqual(result.reward, -100)
        self.assertEqual(DynamicEvaluationEngine().evaluate(result)["defender_score"], 0)

    def test_proposed_constant_without_messages_is_rejected(self):
        class ProposedConstant(ConstantConsensus):
            value = "A"
        _, result = self.run_candidate(ProposedConstant)
        kinds = {item["kind"] for item in result.correctness_violations}
        self.assertEqual(kinds, {"missing_quorum_evidence"})
        self.assertFalse(result.consensus_reached)

    def test_self_reported_certificate_without_votes_is_rejected(self):
        _, result = self.run_candidate(ForgedCertificate)
        self.assertFalse(result.consensus_reached)
        self.assertIn("missing_quorum_evidence", {item["kind"] for item in result.correctness_violations})

    def test_decision_changes_and_withdrawals_are_detected(self):
        for algorithm in (ReversingPaxos, WithdrawingPaxos):
            with self.subTest(algorithm=algorithm.__name__):
                simulator, result = self.run_candidate(algorithm, observation_ms=300)
                self.assertFalse(result.correctness_passed)
                self.assertFalse(result.consensus_reached)
                self.assertIn("decision_reversal", {item["kind"] for item in result.correctness_violations})
                self.assertEqual([node.final_value for node in simulator.nodes], ["E"] * 5)

    def test_node_preserves_a_snapshot_of_a_mutable_decision(self):
        class Mutable(ConstantConsensus):
            def propose(self, node_id, value):
                self.current = {"value": "A"}
            def get_final_value(self, node_id):
                return self.current
            def on_tick(self, node_id, time_ms):
                self.current["value"] = "B"
        config = SimulatorConfig(enable_detailed_logging=False, decision_observation_ms=100)
        node = Node(0, 5, "A", config)
        node.set_algorithm(Mutable())
        monitor = ConsensusMonitor("paxos", [{"value": "A"}] * 5)
        node.state_observer = monitor.observe_state
        node.start()
        node.tick(100)
        self.assertEqual(node.final_value, {"value": "A"})
        self.assertIn("decision_reversal", {item["kind"] for item in monitor.violations})

    def test_duplicate_votes_and_forged_certificate_ids_do_not_form_quorum(self):
        monitor = ConsensusMonitor("paxos", ["A"] * 5)
        monitor.observe_message(MessageFactory.create("PAXOS_PREPARE", 0, proposal_num=5))
        for sender in (1, 2):
            monitor.observe_message(MessageFactory.create("PAXOS_PROMISE", sender, 0, proposal_num=5), 0)
        request = MessageFactory.create("PAXOS_ACCEPT", 0, proposal_num=5, content="A")
        monitor.observe_message(request)
        monitor.observe_message(request, 1)
        ack = MessageFactory.create("PAXOS_ACCEPTED", 1, 0, proposal_num=5, content="A")
        monitor.observe_message(ack)
        for _ in range(4):
            monitor.observe_message(ack, 0)
        monitor.observe_state(0, True, "A", 10)
        self.assertIn("missing_quorum_evidence", {item["kind"] for item in monitor.violations})
        monitor.observe_message(request, 2)
        ack = MessageFactory.create("PAXOS_ACCEPTED", 2, 0, proposal_num=5, content="A")
        monitor.observe_message(ack)
        monitor.observe_message(ack, 0)
        for certificate in ([0, 1, 99], [0, 1, 1], [0, 1, True], [0, 1, 3]):
            monitor.observe_message(MessageFactory.create(
                "PAXOS_DECIDE", 0, 3, proposal_num=5, content="A", certificate=certificate
            ), 3)
            self.assertFalse(monitor.learned[3])
        monitor.observe_message(MessageFactory.create(
            "PAXOS_DECIDE", 0, 3, proposal_num=5, content="A", certificate=[0, 1, 2]
        ), 3)
        self.assertTrue(monitor.learned[3])
        # Later evidence cannot erase an earlier premature decision.
        self.assertFalse(monitor.summary()["passed"])

    def test_unknown_protocol_cannot_self_certify(self):
        monitor = ConsensusMonitor("unsupported", ["A"] * 5)
        monitor.observe_state(0, True, "A", 0)
        self.assertFalse(monitor.summary()["passed"])
        self.assertEqual(monitor.violations[0]["kind"], "unsupported_contract")

    def test_raft_requires_an_elected_leader(self):
        monitor = ConsensusMonitor("raft", ["A"] * 5)
        request = MessageFactory.create("RAFT_APPEND", 4, term=9, index=1, content="A")
        monitor.observe_message(request)
        for sender in (1, 2, 3):
            monitor.observe_message(request, sender)
            ack = MessageFactory.create("RAFT_ACK", sender, 4, term=9, index=1)
            monitor.observe_message(ack)
            monitor.observe_message(ack, 4)
        self.assertFalse(monitor.learned[4])

    def test_random_inputs_are_reproducible_varied_and_sized(self):
        first = proposal_values(101, 7)
        self.assertEqual(first, proposal_values(101, 7))
        self.assertNotEqual(first, proposal_values(102, 7))
        self.assertEqual(len(set(first)), 7)
        self.assertNotIn("Value A", first)

    def test_builtin_protocols_pass_randomized_healthy_inputs(self):
        for algorithm in ("paxos_basic", "raft_basic", "pbft_basic"):
            with self.subTest(algorithm=algorithm):
                cases = correctness_cases(algorithm, [101, 102, 103])
                self.assertEqual(len(cases), 9)
                for result in cases:
                    if result["case"] == "partition_recovery":
                        continue
                    self.assertTrue(result["correctness_passed"], result)
                    self.assertTrue(result["consensus_reached"], result)
                    self.assertEqual(result["agreement_rate"], 1.0, result)

    def test_paxos_and_raft_recover_after_partition_healing(self):
        for algorithm in ("paxos_basic", "raft_basic"):
            for result in correctness_cases(algorithm, [101, 102, 103]):
                with self.subTest(algorithm=algorithm, case=result):
                    self.assertTrue(result["correctness_passed"])
                    self.assertTrue(result["consensus_reached"])
                    self.assertEqual(result["agreement_rate"], 1.0)

    def test_invalid_and_legacy_evaluations_cannot_enter_any_preference_path(self):
        good = candidate("good", 80)
        worse = candidate("worse", 70)
        invalid = candidate("invalid", 100, valid=False)
        legacy = candidate("legacy", 99)
        del legacy["evaluation"]["correctness_passed"]
        for item in (invalid, legacy):
            self.assertFalse(verified(item))
            self.assertFalse(_eligible(item, "consensus"))
        items = [invalid, legacy, good, worse]
        for builder in (build_preferences, build_fallback_pairs):
            pairs = builder(items)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["provenance"]["chosen_id"], "good")
        self.assertEqual(build_pairs(items, 2)[0]["provenance"]["chosen_id"], "good")
        loop = CoevolutionLoop.__new__(CoevolutionLoop)
        loop.records = {"consensus": items}
        loop.best = {"consensus": None}
        self.assertEqual(loop._select_best("consensus")["candidate_id"], "good")

    def test_legacy_ranking_excludes_a_protocol_with_a_failed_correctness_run(self):
        rows = [
            {"consensus_mod": "good", "score": 80, "correctness_passed": True},
            {"consensus_mod": "bad", "score": 100, "correctness_passed": True},
            {"consensus_mod": "bad", "score": 100, "correctness_passed": False},
        ]
        self.assertEqual(ModEvaluator.generate_ranking(rows)["consensus"]["scores"], {"good": 80})

    def test_sandbox_rejects_the_original_constant_value_exploit(self):
        code = '''from mod_system.mod_api import ConsensusModAPI, ModMetadata
class InvalidConsensus(ConsensusModAPI):
    def get_metadata(self): return ModMetadata("dyn_consensus_probe", "probe", "1", "test", "probe")
    def initialize_node(self, node_id, total_nodes, config): pass
    def get_required_message_types(self): return ["PAXOS_DECIDE"]
    def propose(self, node_id, value): return True
    def process_message(self, node_id, msg): pass
    def is_consensus_reached(self, node_id): return True
    def get_final_value(self, node_id): return "NEVER_PROPOSED"
'''
        for no_progress in (False, True):
            with self.subTest(no_progress=no_progress):
                source = code.replace("return True", "return False") if no_progress else code
                with tempfile.TemporaryDirectory(dir=str(ROOT)) as folder:
                    path = Path(folder) / "probe.py"
                    path.write_text(source, encoding="utf-8")
                    result = evaluate_candidate(str(path), "robust consensus", [101, 102, 103], mod_type="consensus")
                self.assertEqual(result["status"], "correctness_failed")
                self.assertEqual(result["execution_success_rate"], 1)
                self.assertEqual(result["mean_objective_score"], 0)
                self.assertEqual(result["consensus_success_rate"], 0)
                self.assertEqual(result["safety_violation_rate"], 0 if no_progress else 1)
                self.assertFalse(result["correctness_passed"])
                self.assertFalse(verified({"mod_type": "consensus", "evaluation": result}))
                self.assertTrue(all(not case["consensus_reached"] for case in result["correctness_cases"]))

    def test_sandbox_admits_a_valid_paxos_candidate(self):
        source = (ROOT / "mods/consensus/paxos_mod.py").read_text(encoding="utf-8").replace(
            'mod_id="paxos_basic"', 'mod_id="dyn_consensus_valid_probe"'
        )
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as folder:
            path = Path(folder) / "valid_probe.py"
            path.write_text(source, encoding="utf-8")
            evaluation = evaluate_candidate(
                str(path), "robust consensus", [101, 102, 103], mod_type="consensus"
            )
        self.assertEqual(evaluation["status"], "passed", evaluation)
        self.assertTrue(evaluation["correctness_passed"])
        self.assertEqual(len(evaluation["correctness_cases"]), 9)
        self.assertTrue(verified({
            "mod_type": "consensus", "static_validated": True, "evaluation": evaluation,
        }))


if __name__ == "__main__":
    unittest.main()
