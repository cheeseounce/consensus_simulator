from copy import deepcopy
import json
import unittest

from security.llm_adapters import (
    LLMAttackPlanner, LLMDefenseAdvisor, LLMReflectionDistiller, LLMValidationError,
)


class Client:
    def __init__(self, response):
        self.response = response

    def complete_json(self, system, user):
        return deepcopy(self.response)


def stage(stage_id, action, parameters=None, depends_on=None):
    return {"stage_id": stage_id, "action": action,
            "parameters": parameters or {}, "depends_on": depends_on or []}


class LLMAdapterTests(unittest.TestCase):
    @staticmethod
    def _standard_chains():
        return {
            "availability_disruption": {"intent": "availability_disruption", "stages": [
                stage("s1", "raise_proposal_number", {"proposal_jump": 1000}),
            ]},
            "latency_degradation": {"intent": "latency_degradation", "stages": [
                stage("s1", "delay_message_type", {"message_type": "PAXOS_PREPARE", "milliseconds": 200}),
            ]},
            "replay": {"intent": "replay", "stages": [
                stage("s1", "capture_valid_message"),
                stage("s2", "replay_captured_message", {"count": 3}, ["s1"]),
            ]},
            "agreement_violation": {"intent": "agreement_violation", "stages": [
                stage("s1", "forge_conflicting_accepts"),
                stage("s2", "equivocate_by_receiver", {}, ["s1"]),
            ]},
        }

    def test_standard_goals_match_bandit_and_pin_the_model_intent(self):
        from game.evolution import DEFAULT_ATTACK_GOALS

        self.assertEqual(set(LLMAttackPlanner.STANDARD_GOAL_INTENTS), set(DEFAULT_ATTACK_GOALS))
        responses = self._standard_chains()
        for goal, intent in LLMAttackPlanner.STANDARD_GOAL_INTENTS.items():
            with self.subTest(goal=goal):
                planner = LLMAttackPlanner(Client(responses[intent]))
                self.assertEqual(planner.plan(goal).intent, intent)
                request = json.loads(planner.records[-1]["user"])
                self.assertEqual(request["expected_intent"], intent)
                self.assertIn(f'intent MUST be exactly "{intent}"', planner.records[-1]["system"])
                # Recognition tolerates case and surrounding whitespace, but
                # never guesses intent from arbitrary substrings.
                self.assertEqual(planner.plan("  " + goal.upper() + "  ").intent, intent)
                for different_intent, invalid in responses.items():
                    if different_intent == intent:
                        continue
                    wrong = LLMAttackPlanner(Client(invalid))
                    with self.assertRaisesRegex(LLMValidationError, "requires intent"):
                        wrong.plan(goal)
                    self.assertFalse(wrong.records[-1]["validated"])

    def test_intent_mismatch_can_be_repaired_only_by_another_model_response(self):
        responses = self._standard_chains()

        class RepairClient:
            schema_retries = 1

            def __init__(self):
                self.responses = iter([responses["availability_disruption"], responses["replay"]])

            def complete_json(self, system, user):
                return deepcopy(next(self.responses))

        planner = LLMAttackPlanner(RepairClient())
        result = planner.plan("replay consensus messages")
        self.assertEqual(result.intent, "replay")
        self.assertEqual([record["validated"] for record in planner.records], [False, True])
        repair_request = json.loads(planner.records[-1]["user"])
        self.assertEqual(repair_request["goal"], "replay consensus messages")
        self.assertEqual(repair_request["expected_intent"], "replay")
        self.assertIn("requires intent", repair_request["validation_error"])

    def test_custom_goal_can_select_any_supported_intent(self):
        planner = LLMAttackPlanner(Client(self._standard_chains()["replay"]))
        result = planner.plan("Probe message handling using a suitable consensus attack")
        self.assertEqual(result.intent, "replay")
        self.assertNotIn("expected_intent", json.loads(planner.records[-1]["user"]))

    def test_plan_enforces_actions_dependencies_and_parameter_bounds(self):
        valid = {"intent": "replay", "stages": [
            stage("capture", "capture_valid_message"),
            stage("replay", "replay_captured_message", {"count": 3}, ["capture"]),
        ]}
        planner = LLMAttackPlanner(Client(valid))
        self.assertEqual(planner.plan("replay messages").stages[1].parameters["count"], 3)
        self.assertTrue(planner.records[-1]["validated"])
        variants = []
        for mutate in (
            lambda p: p["stages"][1].update(depends_on=[]),
            lambda p: p["stages"][1].update(action="run_shell"),
            lambda p: p["stages"][1].update(parameters={"count": 100000}),
            lambda p: p["stages"][1].update(stage_id="capture"),
        ):
            value = deepcopy(valid)
            mutate(value)
            variants.append(value)
        for value in variants:
            with self.subTest(value=value):
                planner = LLMAttackPlanner(Client(value))
                with self.assertRaises(LLMValidationError):
                    planner.plan("replay messages")
                self.assertFalse(planner.records[-1]["validated"])

    def test_defense_does_not_coerce_invalid_boolean_or_number(self):
        for invalid in ({"block_suspicious": "false"}, {"quarantine_score": True},
                        {"message_window_ms": -1}, {"unknown_key": 1}):
            with self.subTest(invalid=invalid), self.assertRaises(LLMValidationError):
                LLMDefenseAdvisor(Client(invalid)).advise({}, {})
        self.assertEqual(LLMDefenseAdvisor(Client({"block_suspicious": False})).advise({}, {}),
                         {"block_suspicious": False})

    def test_reflection_requires_actual_experience_and_retains_original(self):
        empty = {"blue_policy_changes": {}, "lessons": [], "red_suggestions": []}
        with self.assertRaises(LLMValidationError):
            LLMReflectionDistiller(Client(empty)).reflect({"reward": 10})
        valid = {**empty, "lessons": ["The observed attack was blocked."]}
        result = LLMReflectionDistiller(Client(valid)).reflect({"reward": 10})
        self.assertEqual(result["raw_output"], valid)


if __name__ == "__main__":
    unittest.main()
