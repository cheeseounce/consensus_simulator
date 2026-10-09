"""Real adapter/simulator integration with deterministic, offline model responses."""
import json
from pathlib import Path
import tempfile
import unittest

from core.message import MessageFactory
from game.evolution import RedBlueEvolution
from security.blue_agent import BlueDefenseAgent
from security.llm_adapters import LLMDefenseAdvisor


class ScriptedJSONClient:
    def __init__(self):
        self.records = []
        self.reflection_count = 0

    def complete_json(self, system, user):
        self.records.append({"system": system, "user": user})
        if "blue_policy_changes" in system:
            marker = f"memory-round-{self.reflection_count}"
            self.reflection_count += 1
            return {
                "blue_policy_changes": {"proposal_jump_threshold": 73},
                "lessons": [marker],
                "red_suggestions": ["Use the previous reward to choose the next ballot jump."],
            }
        if "stages" in system:
            intent = json.loads(user).get("expected_intent", "availability_disruption")
            if intent == "replay":
                return {"intent": intent, "stages": [
                    {"stage_id": "s1", "action": "capture_valid_message", "parameters": {}, "depends_on": []},
                    {"stage_id": "s2", "action": "replay_captured_message", "parameters": {"count": 2}, "depends_on": ["s1"]},
                ]}
            return {
                "intent": intent,
                "assumptions": ["Only consensus messages are available."],
                "stages": [{
                    "stage_id": "s1", "name": "Raise ballot",
                    "action": "raise_proposal_number", "parameters": {"proposal_jump": 1000},
                    "depends_on": [], "success_condition": "action_completed",
                }],
            }
        return {"quarantine_score": 2, "block_suspicious": True}

    def metadata(self):
        return {"backend": "test", "model": "scripted"}

    def summary(self):
        return {"calls": len(self.records)}

    def planning_requests(self):
        return [record for record in self.records if "stages" in record["system"]]


class LLMEvolutionTests(unittest.TestCase):
    def test_model_feedback_is_injected_into_next_round_and_next_process(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = str(Path(directory) / "knowledge.json")
            client = ScriptedJSONClient()
            evolution = RedBlueEvolution(repository, seed=9, epsilon=0.0, llm_client=client)
            summary = evolution.run(rounds=2)
            requests = client.planning_requests()
            self.assertEqual(len(requests), 2)
            self.assertNotIn("memory-round-0", requests[0]["user"])
            self.assertIn("memory-round-0", requests[1]["user"])
            self.assertIn(str(summary["results"][0]["reward"]), requests[1]["user"])
            self.assertTrue(summary["llm"]["enabled"])
            self.assertEqual(len(summary["llm"]["reflections"]), 2)
            self.assertEqual(summary["results"][1]["llm"]["initial_blue_policy"]["proposal_jump_threshold"], 73)
            for result in summary["results"]:
                self.assertEqual(result["strategy_source"], "llm")
                metrics = result["llm"]["defense_metrics"]
                self.assertEqual(metrics["initial_llm_calls"], 1)
                self.assertLessEqual(metrics["runtime_llm_calls"], 1)
                self.assertEqual(result["llm"]["attack_chain"]["stages"][0]["action"], "raise_proposal_number")
            saved = json.loads(Path(repository).read_text(encoding="utf-8"))
            self.assertEqual([episode["round"] for episode in saved["episodes"]], [0, 1])
            self.assertEqual(len(saved["llm_reflections"]), 2)

            resumed_client = ScriptedJSONClient()
            resumed = RedBlueEvolution(repository, seed=9, llm_client=resumed_client)
            continued = resumed.run(rounds=1)
            self.assertEqual(continued["results"][0]["round"], 2)
            self.assertIn("memory-round-1", resumed_client.planning_requests()[0]["user"])
            self.assertEqual(continued["results"][0]["llm"]["initial_blue_policy"]["proposal_jump_threshold"], 73)

    def test_defense_runtime_budget_and_ground_truth_separation(self):
        def exercise(malicious_ids):
            client = ScriptedJSONClient()
            advisor = LLMDefenseAdvisor(client)
            blue = BlueDefenseAgent("adaptive", malicious_node_ids=malicious_ids,
                                    advisor=advisor, max_advisor_calls=1)
            blue.initialize_policy({"num_nodes": 5})
            blue.initialize_policy({"num_nodes": 5})
            self.assertIsNone(blue.first_response_ms)
            for index in range(10):
                message = MessageFactory.create("PAXOS_PREPARE", 0, 1, proposal_num=10000 + index)
                blue.inspect_message(1, message, 100 + index)
                blue.tick(200 + index)
            return blue, client

        known_attacker, first_client = exercise({0})
        honest_sender, second_client = exercise({4})
        self.assertEqual(known_attacker.runtime_advisor_calls, 1)
        self.assertEqual(known_attacker.initial_advisor_calls, 1)
        self.assertEqual(len(first_client.records), 2)
        self.assertEqual(first_client.records, second_client.records)
        self.assertEqual(known_attacker.action_log, honest_sender.action_log)
        self.assertEqual(known_attacker.false_positives, 0)
        self.assertGreater(honest_sender.false_positives, 0)
        self.assertGreaterEqual(known_attacker.metrics()["response_time_ms"], 0)
        self.assertTrue(all("inference_wall_time_ms" in record for record in known_attacker.policy_log))
        self.assertTrue(any(action["action"] == "llm_policy_adjustment" for action in known_attacker.action_log))
        self.assertNotIn("malicious_node_ids", json.dumps(first_client.records))

    def test_disabled_runtime_advice_still_permits_one_initial_decision(self):
        client = ScriptedJSONClient()
        blue = BlueDefenseAgent(advisor=LLMDefenseAdvisor(client), max_advisor_calls=0)
        blue.initialize_policy()
        blue.inspect_message(1, MessageFactory.create("PAXOS_PREPARE", 0, proposal_num=10000), 100)
        blue.tick(200)
        self.assertEqual(len(client.records), 1)
        self.assertEqual(blue.runtime_advisor_calls, 0)

    def test_model_failure_stops_instead_of_substituting_rule_planner(self):
        class FailingClient(ScriptedJSONClient):
            def complete_json(self, system, user):
                raise RuntimeError("model unavailable")

        with tempfile.TemporaryDirectory() as directory:
            evolution = RedBlueEvolution(str(Path(directory) / "knowledge.json"), llm_client=FailingClient())
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                evolution.run(rounds=1)
            self.assertEqual(evolution.round_results, [])

    def test_completed_round_is_saved_when_later_inference_fails(self):
        class FailsOnSecondPlan(ScriptedJSONClient):
            def complete_json(self, system, user):
                if "stages" in system and self.planning_requests():
                    raise RuntimeError("second plan failed")
                return super().complete_json(system, user)

        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory) / "knowledge.json"
            evolution = RedBlueEvolution(str(repository), llm_client=FailsOnSecondPlan())
            with self.assertRaisesRegex(RuntimeError, "second plan failed"):
                evolution.run(rounds=2)
            saved = json.loads(repository.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["episodes"]), 1)
            self.assertEqual(len(saved["llm_reflections"]), 1)


if __name__ == "__main__":
    unittest.main()
