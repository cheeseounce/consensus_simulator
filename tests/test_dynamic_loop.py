import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from dynamic_loop.code_agent import DynamicCodeAgent
from dynamic_loop.experience import build_preferences, code_hash, save_preferences, verified
from dynamic_loop.sandbox import evaluate_candidate
from llm_generator.validator import validate_mod_code
from training.train_dpo_direct import encode_pair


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
    def test_dpo_preserves_long_answers_and_masks_only_prompt(self):
        class Tokenizer:
            bos_token_id, eos_token_id = 1, 2

            def __call__(self, text, **kwargs):
                return SimpleNamespace(input_ids=list(map(ord, text)))

        tokenizer = Tokenizer()
        pair = {"prompt": "p" * 1100, "chosen": "a" * 1100 + "yes",
                "rejected": "a" * 1100 + "no"}
        chosen, rejected = encode_pair(tokenizer, pair, 4096)
        for side, encoded in (("chosen", chosen), ("rejected", rejected)):
            self.assertEqual(encoded["input_ids"],
                             [1] + list(map(ord, pair["prompt"] + pair[side])) + [2])
            self.assertEqual(encoded["labels"],
                             [-100] * 1101 + list(map(ord, pair[side])) + [2])
        self.assertNotEqual(chosen["input_ids"], rejected["input_ids"])
        with self.assertRaisesRegex(ValueError, "chosen requires.*exceeding"):
            encode_pair(tokenizer, pair, len(chosen["input_ids"]) - 1)
        pair["rejected"] += "x" * 100
        with self.assertRaisesRegex(ValueError, "rejected requires.*exceeding"):
            encode_pair(tokenizer, pair, len(chosen["input_ids"]))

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

    def test_code_agent_handles_indented_step_body_and_stdlib_imports(self):
        raw = (
            "RATIONALE: Increment ballots reactively with random jitter.\n\n"
            "```python\n"
            "    state = self.nodes[node_id]\n"
            "    if msg is not None and msg.msg_type == 'PAXOS_PREPARE':\n"
            "        jitter = random.randint(1, 3)\n"
            "        num = msg.get_extra('proposal_num', 0) + jitter\n"
            "        self.send_message(MessageFactory.create('PAXOS_PREPARE', node_id, -1, proposal_num=num))\n"
            "```\n"
        )
        rationale, body = DynamicCodeAgent._extract_code(raw)
        self.assertIn("Increment ballots reactively", rationale)
        self.assertTrue(body.startswith("state = self.nodes[node_id]"))

        agent = DynamicCodeAgent(FakeClient([]), mod_type="malicious")
        code = agent._assemble_module("dyn_attack_indent_ok", body)
        validate_mod_code(code, "malicious", "dyn_attack_indent_ok")
        self.assertIn("import random", code)
        self.assertIn("import math", code)
        self.assertIn("import collections", code)

        # Also handle an accidental `def step(...)` wrapper
        wrapped = "def step(self, node_id, msg, value, current_time_ms):\n    pass\n"
        wrapped_code = agent._assemble_module("dyn_attack_wrapped_ok", wrapped)
        validate_mod_code(wrapped_code, "malicious", "dyn_attack_wrapped_ok")

        # Handle allowlisted import preceding an indented `def step(...)` wrapper
        import_wrapped = (
            "import random\n\n"
            "# comment\n"
            "    def step(self, node_id, msg, value, current_time_ms):\n"
            "        state = self.nodes[node_id]\n"
            "        _ = random.randint(1, 2)\n"
        )
        import_wrapped_code = agent._assemble_module("dyn_attack_imp_wrapped", import_wrapped)
        validate_mod_code(import_wrapped_code, "malicious", "dyn_attack_imp_wrapped")

        # Banned import before `def step(...)` must still be rejected by validator
        banned_wrapped = "import heapq\n    def step(self, node_id, msg, value, current_time_ms):\n        pass\n"
        banned_code = agent._assemble_module("dyn_attack_banned", banned_wrapped)
        with self.assertRaisesRegex(ValueError, "import is not allowlisted: heapq"):
            validate_mod_code(banned_code, "malicious", "dyn_attack_banned")

        # Comment-only body must fail cleanly instead of producing invalid syntax
        with self.assertRaisesRegex(ValueError, "no executable statements"):
            agent._assemble_module("dyn_attack_empty", "# only a comment\n")

        # Body using pre-bound `state` directly must assemble and validate
        prebound_body = "if msg is None:\n    state['sent'] += 1\n"
        prebound_code = agent._assemble_module("dyn_attack_prebound", prebound_body)
        validate_mod_code(prebound_code, "malicious", "dyn_attack_prebound")
        self.assertIn("state = self.nodes[node_id]", prebound_code)


if __name__ == "__main__":
    unittest.main()
