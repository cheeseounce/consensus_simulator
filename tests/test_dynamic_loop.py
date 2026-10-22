import json
from pathlib import Path
import tempfile
import unittest

from dynamic_loop.code_agent import DynamicCodeAgent
from dynamic_loop.experience import build_preferences, code_hash, save_preferences, verified
from dynamic_loop.sandbox import evaluate_candidate
from llm_generator.validator import validate_mod_code


ROOT = Path(__file__).resolve().parents[1]


VALID_ATTACK_CODE = '''
from typing import Any, Dict

from core.message import Message, MessageFactory
from mod_system.mod_api import MaliciousModAPI, ModMetadata


class Candidate(MaliciousModAPI):
    def __init__(self):
        super().__init__()
        self.node_id = None

    def get_metadata(self):
        return ModMetadata(
            mod_id="dyn_attack_x",
            name="x", version="1", author="a", description="d",
        )

    def initialize_node(self, node_id, total_nodes, config):
        self.node_id = node_id

    def execute_attack(self, node_id, value):
        self.send_message(MessageFactory.create(
            "PAXOS_PREPARE", node_id, -1, proposal_num=1000,
        ))
        return True

    def process_message(self, node_id, msg):
        pass

    def is_active(self, node_id):
        return True
'''


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete_json(self, system, user):
        self.calls.append({"system": system, "user": user})
        return self.responses.pop(0)


def verified_candidate(candidate_id, prompt_id, training_prompt, score, code):
    return {
        "candidate_id": candidate_id,
        "static_validated": True,
        "prompt_id": prompt_id,
        "training_prompt": training_prompt,
        "code": code,
        "generation": {"protocol": "json_module_v1", "system": "generate module",
                       "user": training_prompt, "completion": code, "code_sha256": code_hash(code)},
        "evaluation": {
            "status": "passed",
            "execution_success_rate": 1.0,
            "mean_objective_score": score,
            "runs": [
                {"seed": 1, "objective_score": score},
                {"seed": 2, "objective_score": score},
                {"seed": 3, "objective_score": score},
            ],
        },
    }


class DynamicLoopTests(unittest.TestCase):
    def test_validator_accepts_normal_super_init(self):
        validate_mod_code(VALID_ATTACK_CODE, "malicious", "dyn_attack_x")
        reference = (ROOT / "mods" / "malicious" / "dos_attack_mod.py").read_text(encoding="utf-8")
        validate_mod_code(reference, "malicious")

    def test_code_agent_normalizes_group_mod_id_to_candidate_id(self):
        client = FakeClient([{"rationale": "replay", "code": VALID_ATTACK_CODE}])
        agent = DynamicCodeAgent(client, str(ROOT / "mods" / "malicious" / "dos_attack_mod.py"))
        proposal = agent.propose("replay messages", "dyn_attack_base_0", {},
                                 group_mod_id="dyn_attack_group")
        self.assertIn('mod_id="dyn_attack_base_0"', proposal["code"])
        request = json.loads(client.calls[0]["user"])
        self.assertEqual(request["candidate_id"], "dyn_attack_group")

    def test_replanner_uses_parent_evidence_and_marks_replanning(self):
        client = FakeClient([{"rationale": "revised", "code": VALID_ATTACK_CODE}])
        agent = DynamicCodeAgent(client, str(ROOT / "mods" / "malicious" / "dos_attack_mod.py"))
        parent = {"candidate_id": "dyn_attack_base_0", "rationale": "old", "code": VALID_ATTACK_CODE}
        proposal = agent.revise("replay messages", "dyn_attack_replan_0", parent,
                                {"instruction": "change"}, group_mod_id="dyn_attack_replan")
        self.assertEqual(proposal["candidate_id"], "dyn_attack_replan_0")
        self.assertTrue(agent.records[-1]["replanning"])

    def test_preferences_require_same_prompt_and_margin(self):
        prompt = json.dumps({"goal": "g"}, sort_keys=True)
        chosen = verified_candidate("a", "p1", prompt, 10.0, "# a")
        rejected = verified_candidate("b", "p1", prompt, 3.0, "# b")
        self.assertTrue(verified(chosen))
        pairs = build_preferences([chosen, rejected])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["provenance"]["chosen_id"], "a")

        tied = verified_candidate("c", "p1", prompt, 8.5, "# c")
        self.assertEqual(build_preferences([chosen, tied]), [])

    def test_save_preferences_writes_manifest(self):
        prompt = json.dumps({"goal": "g"}, sort_keys=True)
        chosen = verified_candidate("a", "p1", prompt, 10.0, "# a")
        rejected = verified_candidate("b", "p1", prompt, 3.0, "# b")
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as directory:
            target = Path(directory) / "pairs.jsonl"
            manifest = save_preferences(build_preferences([chosen, rejected]), str(target))
            self.assertEqual(manifest["pair_count"], 1)
            self.assertTrue(target.with_suffix(".manifest.json").exists())

    def test_sandbox_evaluates_a_generated_candidate(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as directory:
            candidate = Path(directory) / "dyn_attack_smoke.py"
            candidate.write_text(VALID_ATTACK_CODE.replace(
                'mod_id="dyn_attack_x"', 'mod_id="dyn_attack_smoke"'
            ), encoding="utf-8")
            result = evaluate_candidate(
                str(candidate), "replay consensus messages", [201, 202], timeout_seconds=30
            )
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["execution_success_rate"], 1.0)
        self.assertEqual(len(result["runs"]), 2)
        self.assertEqual(code_hash(VALID_ATTACK_CODE.replace(
            'mod_id="dyn_attack_x"', 'mod_id="dyn_attack_smoke"'
        )), code_hash(VALID_ATTACK_CODE.replace(
            'mod_id="dyn_attack_x"', 'mod_id="dyn_attack_smoke"'
        )))


if __name__ == "__main__":
    unittest.main()
