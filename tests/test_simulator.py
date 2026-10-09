import unittest
from pathlib import Path

from core.config import NetworkCondition, PropagationModel, SimulatorConfig, TopologyType
from core.simulator import Simulator
from mod_system.mod_loader import mod_loader


ROOT = Path(__file__).resolve().parent.parent


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for directory in (ROOT / "mods" / "consensus", ROOT / "mods" / "malicious", ROOT / "mods" / "network"):
            mod_loader.add_mod_directory(str(directory))
        mod_loader.load_all_mods()

    def run_simulation(self, algorithm="paxos_basic", **changes):
        self.assertTrue(mod_loader.set_active_policy("consensus", algorithm))
        config = SimulatorConfig(enable_detailed_logging=False, max_simulation_time=10_000)
        for key, value in changes.items():
            setattr(config, key, value)
        simulator = Simulator(config)
        simulator.setup_nodes(["A", "A", "A", "B", "B"])
        return simulator.run()

    def test_all_consensus_mods_reach_safe_decision(self):
        for algorithm in ("paxos_basic", "pbft_basic", "raft_basic"):
            with self.subTest(algorithm=algorithm):
                result = self.run_simulation(algorithm)
                self.assertTrue(result.consensus_reached)
                self.assertFalse(result.safety_violation)
                self.assertEqual(result.agreement_rate, 1.0)

    def test_topologies_and_propagation_models(self):
        for topology in (TopologyType.FULLY_CONNECTED, TopologyType.STAR, TopologyType.P2P):
            for propagation in PropagationModel:
                with self.subTest(topology=topology, propagation=propagation):
                    result = self.run_simulation(topology=topology, propagation_model=propagation)
                    self.assertTrue(result.consensus_reached)
                    self.assertFalse(result.safety_violation)

    def test_seed_is_reproducible(self):
        condition = NetworkCondition(packet_loss_rate=0.05, duplicate_rate=0.05)
        first = self.run_simulation(network_condition=condition, random_seed=77)
        second = self.run_simulation(network_condition=condition, random_seed=77)
        keys = (
            "consensus_reached", "final_consensus_value", "consensus_latency_ms",
            "total_messages_sent", "total_messages_dropped", "total_duplicate_messages",
        )
        self.assertEqual(tuple(getattr(first, key) for key in keys), tuple(getattr(second, key) for key in keys))

    def test_defense_detects_and_contains_proposal_flood(self):
        self.assertTrue(mod_loader.set_active_policy("consensus", "paxos_basic"))
        self.assertTrue(mod_loader.set_active_policy("malicious", "dos_attack"))
        config = SimulatorConfig(
            num_malicious_nodes=1,
            enable_defense=True,
            defense_profile="adaptive",
            enable_detailed_logging=False,
            max_simulation_time=5_000,
        )
        simulator = Simulator(config)
        simulator.setup_nodes(["A", "A", "A", "B", "B"])
        result = simulator.run()
        self.assertTrue(result.consensus_reached)
        self.assertTrue(result.defense_detected)
        self.assertIn(0, result.quarantined_nodes)
        self.assertGreater(result.total_messages_blocked, 0)
        self.assertEqual(result.extra_metrics["false_positives"], 0)

    def test_leader_protocols_fail_over_when_node_zero_is_malicious(self):
        self.assertTrue(mod_loader.set_active_policy("malicious", "dos_attack"))
        for algorithm in ("pbft_basic", "raft_basic"):
            with self.subTest(algorithm=algorithm):
                self.assertTrue(mod_loader.set_active_policy("consensus", algorithm))
                config = SimulatorConfig(
                    num_malicious_nodes=1,
                    enable_detailed_logging=False,
                    max_simulation_time=10_000,
                )
                simulator = Simulator(config)
                simulator.setup_nodes(["A", "A", "A", "B", "B"])
                result = simulator.run()
                self.assertTrue(result.consensus_reached)
                self.assertFalse(result.safety_violation)

    def test_lossy_p2p_recovers_after_malicious_node_is_quarantined(self):
        self.assertTrue(mod_loader.set_active_policy("consensus", "paxos_basic"))
        self.assertTrue(mod_loader.set_active_policy("malicious", "dos_attack"))
        config = SimulatorConfig(
            num_malicious_nodes=1,
            enable_defense=True,
            defense_profile="adaptive",
            topology=TopologyType.P2P,
            propagation_model=PropagationModel.FLOODING,
            network_condition=NetworkCondition(packet_loss_rate=0.04, duplicate_rate=0.01),
            random_seed=47,
            enable_detailed_logging=False,
            max_simulation_time=10_000,
        )
        simulator = Simulator(config)
        simulator.setup_nodes(["A", "A", "A", "B", "B"])
        result = simulator.run()
        self.assertTrue(result.consensus_reached)
        self.assertFalse(result.safety_violation)
        self.assertTrue(result.defense_detected)
        self.assertEqual(result.attack_stage_count, 4)

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            SimulatorConfig(num_nodes=5, num_malicious_nodes=5).validate()
        with self.assertRaises(ValueError):
            SimulatorConfig(network_condition=NetworkCondition(packet_loss_rate=1.5)).validate()


if __name__ == "__main__":
    unittest.main()
