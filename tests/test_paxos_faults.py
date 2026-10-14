from collections import deque
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.config import NetworkCondition, SimulatorConfig
from core.correctness import ConsensusMonitor
from core.message import MessageFactory
from core.simulator import Simulator
from core.storage import FileStateStore, MemoryStateStore, node_state_store
from core.values import value_key
from mod_system.mod_loader import mod_loader
from mods.consensus.paxos_mod import PaxosConsensusMod
from security.blue_agent import BlueDefenseAgent


ROOT = Path(__file__).resolve().parents[1]


def make_mod(node=0, total=3, store=None, config=None):
    mod = PaxosConsensusMod()
    if store is not None:
        mod.set_state_store(store)
    mod.initialize_node(node, total, config or {})
    messages = []
    mod.set_send_callback(messages.append)
    return mod, messages


def drain(mods, queue):
    for _ in range(2000):
        if not queue:
            return
        msg = queue.popleft()
        targets = [node for node in mods if node != msg.sender_id] if msg.receiver_id == -1 else [msg.receiver_id]
        for node in targets:
            if node in mods:
                packet = msg.clone()
                packet.receiver_id = node
                mods[node].process_message(node, packet)
    raise AssertionError("message exchange did not quiesce")


class PaxosFaultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mod_loader.add_mod_directory(str(ROOT / "mods" / "consensus"))
        mod_loader.load_all_mods()

    def simulator(self, values, **changes):
        config = SimulatorConfig(num_nodes=len(values), active_consensus_mod="paxos_basic",
                                 enable_detailed_logging=False, max_simulation_time=8000,
                                 network_condition=NetworkCondition(min_latency=10, max_latency=10))
        for key, value in changes.items():
            setattr(config, key, value)
        simulator = Simulator(config)
        simulator.setup_nodes(values)
        return simulator

    def test_singleton_and_structured_values_have_real_quorum_evidence(self):
        values = [None, "TIMEOUT", {"nested": [None, True, 1, {"x": "A"}]}, ["A", "B"], False, 0]
        for count in (1, 5):
            for value in values:
                with self.subTest(count=count, value=value):
                    simulator = self.simulator([value] * count)
                    result = simulator.run()
                    self.assertTrue(result.consensus_reached, result.correctness_violations)
                    self.assertTrue(result.correctness_passed)
                    self.assertEqual(result.agreement_rate, 1)
                    self.assertEqual(result.final_consensus_value, value)
                    self.assertTrue(all(node.has_decided and node.final_value == value for node in simulator.nodes))

    def test_json_value_identity_distinguishes_boolean_and_number(self):
        self.assertNotEqual(value_key(True), value_key(1))
        self.assertNotEqual(value_key(False), value_key(0))
        monitor = ConsensusMonitor("paxos", [True, 1, "A"])
        monitor.observe_state(0, True, True, 0)
        monitor.observe_state(1, True, 1, 0)
        self.assertIn("agreement_violation", {v["kind"] for v in monitor.violations})

    def test_remote_nack_advances_a_ballot_without_receiving_higher_prepare(self):
        proposer, sent = make_mod()
        acceptor, replies = make_mod(1)
        acceptor.process_message(1, MessageFactory.create("PAXOS_PREPARE", 2, 1, proposal_num=101))
        replies.clear()
        proposer.propose(0, "A")
        acceptor.process_message(1, sent[0])
        nack = replies[-1]
        self.assertEqual(nack.msg_type, "PAXOS_NACK")
        self.assertEqual(proposer.node_states[0]["promised_number"], 3)
        proposer.process_message(0, nack)
        queue = deque()
        for mod in (proposer, acceptor):
            mod.set_send_callback(queue.append)
        proposer.on_tick(0, proposer.node_states[0]["next_retry_ms"])
        self.assertGreater(proposer.node_states[0]["active_proposal"], 101)
        drain({0: proposer, 1: acceptor}, queue)
        self.assertEqual(proposer.get_final_value(0), "A")
        self.assertTrue(acceptor.is_consensus_reached(1))

    def test_prepare_and_accept_rejections_report_promised_number(self):
        for kind in ("PAXOS_PREPARE", "PAXOS_ACCEPT"):
            with self.subTest(kind=kind):
                mod, sent = make_mod(1)
                mod.process_message(1, MessageFactory.create("PAXOS_PREPARE", 2, 1, proposal_num=101))
                mod.process_message(1, MessageFactory.create(kind, 0, 1, proposal_num=3, content="A"))
                self.assertEqual(sent[-1].msg_type, "PAXOS_NACK")
                self.assertEqual(sent[-1].get_extra("promised_num"), 101)

    def test_network_recovers_after_the_original_total_retry_budget(self):
        simulator = self.simulator(["A", "B", "C", "D", "E"])
        send = simulator.network.send_message
        def outage(msg):
            if simulator.network.current_time_ms >= 3200:
                send(msg)
        with patch.object(simulator.network, "send_message", side_effect=outage):
            result = simulator.run()
        self.assertTrue(result.consensus_reached)
        self.assertTrue(result.correctness_passed)
        self.assertEqual(result.agreement_rate, 1)
        self.assertGreaterEqual(result.simulated_time_ms, 3200)
        self.assertTrue(any(node.algorithm.node_states[node.node_id]["round"] > 1 for node in simulator.nodes))

    def test_global_simulation_limit_still_bounds_permanent_message_loss(self):
        simulator = self.simulator(["A"] * 3, max_simulation_time=1000)
        with patch.object(simulator.network, "send_message"):
            result = simulator.run()
        self.assertFalse(result.consensus_reached)
        self.assertTrue(result.correctness_passed)
        self.assertEqual(result.termination_reason, "time_limit")
        self.assertEqual(result.simulated_time_ms, 1000)
        self.assertTrue(all(not node.has_decided for node in simulator.nodes))

    def test_idle_acceptor_does_not_invent_a_none_proposal(self):
        mod, sent = make_mod()
        mod.on_tick(0, 10000)
        self.assertEqual(sent, [])
        self.assertIsNone(mod.node_states[0]["active_proposal"])

    def test_highest_accepted_value_is_recovered_after_missing_all_decide_messages(self):
        mods = {node: make_mod(node)[0] for node in range(3)}
        queue = deque()
        for mod in mods.values():
            mod.set_send_callback(queue.append)
        for node in (0, 1):
            mods[node].process_message(node, MessageFactory.create("PAXOS_ACCEPT", 0, node, proposal_num=3, content="CHOSEN"))
        queue.clear()  # the first proposer's acknowledgements are lost
        mods[2].propose(2, "OTHER")
        drain(mods, queue)
        for node, mod in mods.items():
            self.assertTrue(mod.is_consensus_reached(node))
            self.assertEqual(mod.get_final_value(node), "CHOSEN")

    def test_duplicate_senders_cannot_form_prepare_or_accept_quorum(self):
        mod, sent = make_mod(total=5)
        mod.propose(0, "A")
        number = mod.node_states[0]["active_proposal"]
        for _ in range(5):
            mod.process_message(0, MessageFactory.create("PAXOS_PROMISE", 1, 0,
                proposal_num=number, accepted_num=None, accepted_value=None))
        self.assertEqual(mod.node_states[0]["phase"], "prepare")
        mod.process_message(0, MessageFactory.create("PAXOS_PROMISE", 2, 0,
            proposal_num=number, accepted_num=None, accepted_value=None))
        for _ in range(5):
            mod.process_message(0, MessageFactory.create("PAXOS_ACCEPTED", 1, 0, proposal_num=number, content="A"))
        self.assertFalse(mod.is_consensus_reached(0))
        mod.process_message(0, MessageFactory.create("PAXOS_ACCEPTED", 2, 0, proposal_num=number, content="A"))
        self.assertTrue(mod.is_consensus_reached(0))

    def test_forged_decisions_require_independent_matching_confirmations(self):
        mod, sent = make_mod(1)
        mod.process_message(1, MessageFactory.create("PAXOS_DECIDE", 0, 1,
            proposal_num=3, content="FORGED", certificate=[0, 2]))
        self.assertFalse(mod.is_consensus_reached(1))
        request = sent[0]
        learn_id = request.get_extra("learn_id")
        for number, value, token in ((6, "FORGED", learn_id), (3, "OTHER", learn_id), (3, "FORGED", "wrong")):
            mod.process_message(1, MessageFactory.create("PAXOS_ACCEPTED", 0, 1,
                proposal_num=number, content=value, learn_id=token))
        for _ in range(4):
            mod.process_message(1, MessageFactory.create("PAXOS_ACCEPTED", 0, 1,
                proposal_num=3, content="FORGED", learn_id=learn_id))
        self.assertFalse(mod.is_consensus_reached(1))
        mod.process_message(1, MessageFactory.create("PAXOS_ACCEPTED", 2, 1,
            proposal_num=3, content="FORGED", learn_id=learn_id))
        self.assertTrue(mod.is_consensus_reached(1))

    def test_one_liar_cannot_make_honest_nodes_confirm_fabricated_decisions(self):
        mods = {node: make_mod(node)[0] for node in (1, 2)}
        queue = deque()
        for mod in mods.values():
            mod.set_send_callback(queue.append)
        for node, value in ((1, "FORGED_A"), (2, "FORGED_B")):
            mods[node].process_message(node, MessageFactory.create("PAXOS_DECIDE", 0, node,
                proposal_num=3, content=value, certificate=[0, 1, 2]))
        requests = list(queue)
        drain(mods, queue)
        for request in requests:
            if request.receiver_id == 0:
                mods[request.sender_id].process_message(request.sender_id, MessageFactory.create(
                    "PAXOS_ACCEPTED", 0, request.sender_id, proposal_num=3,
                    content=request.get_extra("content"), learn_id=request.get_extra("learn_id")))
        self.assertTrue(all(not mod.is_consensus_reached(node) for node, mod in mods.items()))

    def test_acceptor_verifies_old_ballot_from_durable_acceptance_history(self):
        mod, sent = make_mod(1)
        for number, value in ((3, "A"), (6, "B")):
            mod.process_message(1, MessageFactory.create("PAXOS_ACCEPT", 0, 1, proposal_num=number, content=value))
        sent.clear()
        mod.process_message(1, MessageFactory.create("PAXOS_LEARN", 2, 1,
            proposal_num=3, content="B", learn_id="bad"))
        self.assertEqual(sent, [])
        mod.process_message(1, MessageFactory.create("PAXOS_LEARN", 2, 1,
            proposal_num=3, content="A", learn_id="good"))
        self.assertEqual(sent[0].get_extra("content"), "A")
        self.assertEqual(sent[0].get_extra("proposal_num"), 3)

    def test_same_ballot_cannot_overwrite_an_accepted_value(self):
        mod, sent = make_mod(1)
        for value in (True, 1):
            mod.process_message(1, MessageFactory.create("PAXOS_ACCEPT", 0, 1, proposal_num=3, content=value))
        self.assertIs(mod.node_states[1]["accepted_value"], True)
        self.assertEqual(len(sent), 1)

    def test_malformed_messages_are_rejected_before_protocol_state_changes(self):
        cases = [
            ("PAXOS_PREPARE", {"proposal_num": value}) for value in (None, "bad", -1, True, [], {})
        ] + [
            ("PAXOS_PROMISE", {"proposal_num": 3}),
            ("PAXOS_PROMISE", {"proposal_num": 3, "accepted_num": 6, "accepted_value": "A"}),
            ("PAXOS_ACCEPT", {"proposal_num": 3}),
            ("PAXOS_ACCEPT", {"proposal_num": 3, "content": float("nan")}),
            ("PAXOS_ACCEPT", {"proposal_num": 3, "content": {1: "A"}}),
            ("PAXOS_LEARN", {"proposal_num": 3, "content": "A"}),
            ("PAXOS_NACK", {"proposal_num": 3, "promised_num": 2}),
        ] + [("PAXOS_DECIDE", {"proposal_num": 3, "content": "A", "certificate": certificate})
             for certificate in (None, {}, [0, 0], [0, True], [0, 99], [[0], 1], [0])]
        for kind, payload in cases:
            with self.subTest(kind=kind, payload=payload):
                mod, sent = make_mod(1)
                mod.process_message(1, MessageFactory.create(kind, 0, 1, **payload))
                self.assertEqual(mod.node_states[1]["promised_number"], -1)
                self.assertIsNone(mod.node_states[1]["accepted_number"])
                self.assertFalse(mod.is_consensus_reached(1))
                self.assertEqual(sent, [])
                self.assertEqual(mod.node_states[1]["rejected_messages"], 1)
        for attribute, value in (("sender_id", True), ("sender_id", 99), ("receiver_id", 2),
                                 ("extra_data", None), ("msg_id", []), ("ttl", "bad")):
            mod, sent = make_mod(1)
            msg = MessageFactory.create("PAXOS_PREPARE", 0, 1, proposal_num=3)
            setattr(msg, attribute, value)
            mod.process_message(1, msg)
            self.assertEqual(sent, [])

    def test_defense_and_monitor_handle_malformed_proposals(self):
        for number in (None, "bad", [], True):
            agent = BlueDefenseAgent()
            msg = MessageFactory.create("PAXOS_PREPARE", 0, 1, proposal_num=number)
            self.assertFalse(agent.inspect_message(1, msg, 0))
            ConsensusMonitor("paxos", ["A"] * 3).observe_message(msg)

    def test_values_and_messages_are_snapshots(self):
        mod, sent = make_mod(total=1)
        value = {"nested": ["A"]}
        mod.propose(0, value)
        value["nested"][0] = "CHANGED"
        result = mod.get_final_value(0)
        result["nested"].clear()
        self.assertEqual(mod.get_final_value(0), {"nested": ["A"]})
        packet = MessageFactory.create("PAXOS_ACCEPT", 0, content=value)
        copy = packet.clone()
        copy.get_extra("content")["nested"].clear()
        self.assertEqual(packet.get_extra("content"), {"nested": ["CHANGED"]})

    def test_invalid_proposal_values_and_configurations_fail_explicitly(self):
        mod, sent = make_mod()
        for value in (float("nan"), float("inf"), {1: "A"}, object()):
            with self.assertRaises(ValueError):
                mod.propose(0, value)
        for config in ({"max_retries": 0}, {"retry_interval_ms": True}, {"retry_interval_ms": "300"},
                       {"max_backoff_ms": 1}, {"random_seed": []}):
            with self.assertRaises(ValueError):
                make_mod(config=config)

    def test_reinitialization_retains_promises_acceptances_and_ballot_counter(self):
        store = MemoryStateStore()
        mod, sent = make_mod(1, store=store)
        mod.process_message(1, MessageFactory.create("PAXOS_ACCEPT", 0, 1, proposal_num=3, content="A"))
        mod.propose(1, "B")
        first = mod.node_states[1]["active_proposal"]
        restored, replies = make_mod(1, store=store)
        self.assertEqual(restored.node_states[1]["accepted_value"], "A")
        restored.process_message(1, MessageFactory.create("PAXOS_ACCEPT", 0, 1, proposal_num=3, content="B"))
        self.assertEqual(replies[-1].msg_type, "PAXOS_NACK")
        restored.propose(1, "C")
        self.assertGreater(restored.node_states[1]["active_proposal"], first)

    def test_disk_store_survives_a_new_store_and_mod_instance(self):
        with tempfile.TemporaryDirectory() as folder:
            mod, sent = make_mod(total=1, store=FileStateStore(folder))
            mod.propose(0, {"value": None})
            restored, replies = make_mod(total=1, store=FileStateStore(folder))
            self.assertTrue(restored.is_consensus_reached(0))
            self.assertEqual(restored.get_final_value(0), {"value": None})
            self.assertEqual(len(list(Path(folder).glob("*.json"))), 1)
            self.assertEqual(len(list(Path(folder).glob(".paxos-*"))), 0)

    def test_injected_storage_is_scoped_to_one_node_and_returns_snapshots(self):
        backing = MemoryStateStore()
        scoped = node_state_store(backing, 1)
        scoped.save(1, {"value": ["A"]})
        scoped.load(1)["value"].clear()
        self.assertEqual(backing.load(1), {"value": ["A"]})
        for invalid in (0, 2, True):
            with self.assertRaises(ValueError):
                scoped.load(invalid)
            with self.assertRaises(ValueError):
                scoped.save(invalid, {})

    def test_corrupt_or_incompatible_persistent_state_is_not_reset_silently(self):
        store = MemoryStateStore()
        mod, sent = make_mod(store=store)
        mod.propose(0, "A")
        snapshot = store.load(0)
        for field, value in (("total_nodes", 5), ("promised_number", -5), ("version", 99), ("version", True)):
            damaged = dict(snapshot)
            damaged[field] = value
            store.save(0, damaged)
            with self.assertRaises(ValueError):
                make_mod(store=store)
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "paxos-node-0.json").write_text("broken", encoding="utf-8")
            with self.assertRaises(ValueError):
                make_mod(store=FileStateStore(folder))

    def test_proposer_crash_before_receiving_acceptances_preserves_the_chosen_value(self):
        class Restart:
            restarted = False
            def start(self, simulator):
                self.simulator = simulator
            def tick(self, time_ms):
                if time_ms >= 600 and not self.restarted:
                    self.simulator.restart_node(4)
                    self.restarted = True
        controller = Restart()
        simulator = self.simulator(["A", "B", "C", "D", "E"])
        simulator.red_agent = controller
        node = simulator.nodes[4]
        original_process = node.process_message
        before = node.algorithm
        interrupted = []
        def crash_before_ack(msg, time_ms):
            if not interrupted and msg.msg_type == "PAXOS_ACCEPTED":
                self.assertFalse(before.is_consensus_reached(4))
                simulator.crash_node(4)
                interrupted.append(True)
                return
            original_process(msg, time_ms)
        with patch.object(node, "process_message", side_effect=crash_before_ack):
            result = simulator.run()
        self.assertTrue(interrupted)
        self.assertTrue(controller.restarted)
        self.assertIsNot(node.algorithm, before)
        self.assertGreater(node.algorithm.node_states[4]["proposal_number"], before.node_states[4]["proposal_number"])
        self.assertTrue(result.correctness_passed, result.correctness_violations)
        self.assertEqual(result.agreement_rate, 1)
        self.assertEqual([node.final_value for node in simulator.nodes], ["E"] * 5)

    def test_storage_failure_prevents_sending_promise_or_acceptance(self):
        class FailedStore(MemoryStateStore):
            def save(self, node_id, state):
                raise OSError("disk full")
        for kind in ("PAXOS_PREPARE", "PAXOS_ACCEPT"):
            mod, sent = make_mod(1, store=FailedStore())
            with self.assertRaises(OSError):
                mod.process_message(1, MessageFactory.create(kind, 0, 1, proposal_num=3, content="A"))
            with self.assertRaisesRegex(RuntimeError, "requires restart"):
                mod.process_message(1, MessageFactory.create(kind, 0, 1, proposal_num=3, content="A"))
            self.assertEqual(sent, [])

    def test_crashed_acceptor_restarts_with_persisted_state(self):
        class Restart:
            crashed = False
            restarted = False
            def start(self, simulator):
                self.simulator = simulator
            def tick(self, time_ms):
                if time_ms >= 100 and not self.crashed:
                    node = self.simulator.nodes[1]
                    self.accepted = node.algorithm.node_states[1]["accepted_number"]
                    self.before = node.algorithm
                    self.simulator.crash_node(1)
                    self.crashed = True
                if time_ms >= 600 and not self.restarted:
                    self.simulator.restart_node(1)
                    self.after = self.simulator.nodes[1].algorithm
                    self.restarted = True
        controller = Restart()
        simulator = self.simulator(["A"] * 5, decision_observation_ms=1000)
        simulator.red_agent = controller
        result = simulator.run()
        self.assertTrue(controller.restarted)
        self.assertIsNot(controller.before, controller.after)
        self.assertIsNotNone(controller.accepted)
        self.assertEqual(controller.after.node_states[1]["accepted_number"], controller.accepted)
        self.assertTrue(result.correctness_passed, result.correctness_violations)
        self.assertEqual(result.agreement_rate, 1)
        self.assertEqual({event["event"] for event in result.timeline} & {"node_crashed", "node_restarted"},
                         {"node_crashed", "node_restarted"})


if __name__ == "__main__":
    unittest.main()
