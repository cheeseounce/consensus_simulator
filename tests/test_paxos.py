import unittest
from pathlib import Path
from unittest.mock import patch

from core.config import NetworkCondition, SimulatorConfig
from core.message import MessageFactory
from core.node import Node
from core.simulator import Simulator
from mod_system.mod_loader import mod_loader
from mods.consensus.paxos_mod import PaxosConsensusMod


ROOT = Path(__file__).resolve().parent.parent


class PaxosRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mod_loader.add_mod_directory(str(ROOT / "mods" / "consensus"))
        mod_loader.load_all_mods()

    def test_lagging_node_recovers_after_losing_decide(self):
        for lose_first_reply, stop_proposer in ((False, False), (True, False), (True, True)):
            with self.subTest(lose_first_reply=lose_first_reply, stop_proposer=stop_proposer):
                config = SimulatorConfig(
                    active_consensus_mod="paxos_basic",
                    enable_detailed_logging=False,
                    max_simulation_time=2_000,
                    network_condition=NetworkCondition(min_latency=10, max_latency=10),
                )
                simulator = Simulator(config)
                simulator.setup_nodes(["A", "B", "C", "D", "E"])
                original_send = simulator.network.send_message
                initial_decisions = []
                recovery_replies = []
                completion_times = {}

                def send_with_decide_loss(msg):
                    if msg.msg_type == "PAXOS_DECIDE" and msg.receiver_id == -1:
                        initial_decisions.append(msg.clone())
                        # Only node 0 misses the initial decision announcement.
                        for receiver_id in range(config.num_nodes):
                            if receiver_id not in (0, msg.sender_id):
                                forwarded = msg.clone()
                                forwarded.receiver_id = receiver_id
                                original_send(forwarded)
                        if stop_proposer and len(initial_decisions) == 1:
                            simulator.nodes[msg.sender_id].stop()
                        return
                    if msg.msg_type == "PAXOS_DECIDE" and msg.receiver_id == 0:
                        for node in simulator.nodes[1:]:
                            completion_times.setdefault(node.node_id, node.completed_at_ms)
                        recovery_replies.append(msg.clone())
                        if lose_first_reply and len(recovery_replies) == 1:
                            return
                    original_send(msg)

                with patch.object(simulator.network, "send_message", side_effect=send_with_decide_loss):
                    result = simulator.run()

                self.assertTrue(result.consensus_reached)
                self.assertFalse(result.safety_violation)
                self.assertEqual(result.agreement_rate, 1.0)
                self.assertEqual(result.termination_reason, "all_honest_decided")
                self.assertEqual([node.final_value for node in simulator.nodes], ["E"] * 5)
                self.assertTrue(all(not node.running for node in simulator.nodes))
                self.assertGreaterEqual(len(initial_decisions), 1)
                self.assertGreaterEqual(len(recovery_replies), 2 if lose_first_reply else 1)
                initial = initial_decisions[0]
                for reply in recovery_replies:
                    self.assertEqual(reply.get_extra("content"), initial.get_extra("content"))
                    self.assertGreaterEqual(reply.get_extra("proposal_num"), initial.get_extra("proposal_num"))
                    certificate = reply.get_extra("certificate")
                    self.assertGreaterEqual(len(set(certificate)), config.num_nodes // 2 + 1)
                    self.assertTrue(set(certificate) <= set(range(config.num_nodes)))
                    if stop_proposer:
                        self.assertNotEqual(reply.sender_id, initial.sender_id)
                for node_id, completed_at_ms in completion_times.items():
                    self.assertIsNotNone(completed_at_ms)
                    self.assertEqual(simulator.nodes[node_id].completed_at_ms, completed_at_ms)
                self.assertLess(result.simulated_time_ms, config.max_simulation_time)

    def test_decided_node_answers_requests_without_changing_its_decision(self):
        mod = PaxosConsensusMod()
        mod.initialize_node(1, 5, {})
        node = Node(1, 5, "LOCAL", SimulatorConfig(enable_detailed_logging=False))
        node.set_algorithm(mod)
        sent = []
        node.set_callbacks(sent.append)
        node.start()
        sent.clear()
        decision = MessageFactory.create(
            "PAXOS_DECIDE", 4, 1, proposal_num=9, content="CHOSEN", certificate=[1, 2, 4]
        )
        node.process_message(decision, 50)
        # A node ID list is an announcement, not evidence. Confirm directly.
        for request in list(sent):
            node.process_message(MessageFactory.create(
                "PAXOS_ACCEPTED", request.receiver_id, 1, proposal_num=9,
                content="CHOSEN", learn_id=request.get_extra("learn_id"),
            ), 60)
        sent.clear()
        state = mod.node_states[1]
        acceptor_state = (state["promised_number"], state["accepted_number"], state["accepted_value"])
        self.assertTrue(node.running)

        # Both stale and higher ballots should learn the existing decision.
        for msg_type in ("PAXOS_PREPARE", "PAXOS_ACCEPT"):
            for number in (0, 100):
                node.process_message(MessageFactory.create(
                    msg_type, 0, 1, proposal_num=number, content="OTHER"
                ), 100)

        replies = [msg for msg in sent if msg.msg_type == "PAXOS_DECIDE"]
        self.assertEqual(len(replies), 4)
        for reply in replies:
            self.assertEqual((reply.msg_type, reply.sender_id, reply.receiver_id), ("PAXOS_DECIDE", 1, 0))
            self.assertEqual(reply.extra_data, decision.extra_data)
        self.assertEqual(node.final_value, "CHOSEN")
        self.assertEqual(node.completed_at_ms, 60)
        self.assertEqual(state["phase"], "decided")
        self.assertEqual(
            (state["accepted_number"], state["accepted_value"]),
            acceptor_state[1:],
        )

        # Learning the same decision again and ticking must not start broadcasts.
        sent.clear()
        node.process_message(decision.clone(preserve_id=False), 150)
        node.tick(600)
        self.assertEqual(sent, [])
        self.assertEqual(node.completed_at_ms, 60)


if __name__ == "__main__":
    unittest.main()
