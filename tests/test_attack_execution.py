from types import SimpleNamespace
import unittest

from core.message import MessageFactory
from mods.malicious.dos_attack_mod import DoSAttackMod
from security.attack_chain import AttackChain, AttackStage, RedAgent


class AttackExecutionTests(unittest.TestCase):
    def make_mod(self, budget=40):
        mod = DoSAttackMod()
        mod.initialize_node(0, 5, {"max_attacks": budget})
        messages = []
        mod.set_send_callback(messages.append)
        mod.process_message(0, MessageFactory.create("PAXOS_PREPARE", 1, -1, proposal_num=6))
        return mod, messages

    def test_wait_uses_simulation_duration(self):
        mod, messages = self.make_mod()
        mod.begin_stage(0, "wait1", "wait", 100)
        self.assertEqual(mod.execute_stage(0, "wait", {"milliseconds": 200}, 100)["status"], "pending")
        self.assertEqual(mod.execute_stage(0, "wait", {"milliseconds": 200}, 299)["status"], "pending")
        self.assertEqual(mod.execute_stage(0, "wait", {"milliseconds": 200}, 300)["status"], "completed")
        self.assertEqual(messages, [])

    def test_conflicting_payload_preparation_and_delivery_are_separate(self):
        mod, messages = self.make_mod()
        mod.execute_stage(0, "forge_conflicting_accepts", {}, 100)
        self.assertEqual(messages, [])
        receipt = mod.execute_stage(0, "equivocate_by_receiver", {}, 200)
        self.assertEqual(receipt["messages_sent"], 4)
        self.assertEqual(len({m.get_extra("content") for m in messages}), 2)
        self.assertTrue(mod.is_active(0))

    def test_replay_uses_stage_count_and_total_emission_budget(self):
        mod, messages = self.make_mod(budget=5)
        first = mod.execute_stage(0, "replay_captured_message", {"count": 3}, 100)
        mod.begin_stage(0, "second", "replay_captured_message", 200)
        second = mod.execute_stage(0, "replay_captured_message", {"count": 4}, 200)
        self.assertEqual((first["messages_sent"], second["messages_sent"]), (3, 2))
        self.assertEqual(len(messages), 5)
        self.assertTrue(all(m.get_extra("replay_of") for m in messages))

    def test_missing_executor_cannot_be_counted_as_executed(self):
        red = RedAgent("availability")
        red.chain = AttackChain("availability", "availability_disruption", [
            AttackStage("s1", "observe", "observe_message_types"),
        ])
        simulator = SimpleNamespace(network=SimpleNamespace(current_time_ms=0), nodes=[
            SimpleNamespace(node_id=0, is_malicious=True, running=True, algorithm=object()),
        ])
        red.start(simulator)
        red.tick(100)
        self.assertEqual(red.metrics()["completed_stages"], 0)
        self.assertEqual(red.metrics()["skipped_stages"], 1)


if __name__ == "__main__":
    unittest.main()
