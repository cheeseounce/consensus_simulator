"""Scripted LLM interactions exercise code/data/training contracts without weights."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from core.correctness import CONTRACT_VERSION
from dynamic_loop.code_agent import DynamicCodeAgent
from dynamic_loop.coevolution import CoevolutionLoop
from dynamic_loop.experience import (
    build_fallback_pairs, build_preferences, code_hash, save_preferences, training_fields, verified,
)
from dynamic_loop.orchestrator import DynamicLoop
from dynamic_loop.promotion import compare_adapters, validate_holdout_seeds
from dynamic_loop.sandbox import evaluate_candidate
from training.train_dpo_direct import encode_pair, load_pairs
from training.train_dynamic import validate_dataset


ROOT = Path(__file__).resolve().parents[1]
BODY = '''RATIONALE: Bounded proposal pressure for an offline fixture.
```python
state = self.nodes[node_id]
if state["sent"] < 3:
    state["sent"] += 1
    self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=1000))
```'''
OTHER_BODY = BODY.replace('state["sent"] < 3', 'state["sent"] < 2')


class ScriptedTextClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.validations = []

    def complete_text(self, system, user):
        self.calls.append({"system": system, "user": user})
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response

    def record_validation(self, role, valid, error=None):
        self.validations.append((role, valid, error))
        return len(self.calls)


class ChatTokenizer:
    """Character tokens make chat boundaries visible, without a tokenizer model."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "".join(f"<{turn['role']}>{turn['content']}</{turn['role']}>\n" for turn in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return [ord(char) for char in text]


def measured_record(candidate_id, score, completion=BODY, mod_type="malicious", seeds=(1, 2, 3)):
    # Scores here are explicit test inputs, never represented as model results.
    proposal = DynamicCodeAgent(ScriptedTextClient([completion])).propose(
        "offline fixture", candidate_id, {}, group_mod_id="dyn_attack_shared"
    )
    record = {**proposal, **training_fields(proposal), "mod_type": mod_type, "static_validated": True,
              "evaluation": {"status": "passed", "execution_success_rate": 1.0,
                             "mean_objective_score": score, "opponent_mod": "fixed_reference",
                             "runs": [{"seed": seed, "objective_score": score} for seed in seeds]}}
    if mod_type == "consensus":
        record["evaluation"].update(correctness_passed=True, correctness_contract_version=CONTRACT_VERSION,
                                     consensus_success_rate=1.0, safety_violation_rate=0.0)
    return record


class LLMTrainingFlowTests(unittest.TestCase):
    def pair(self):
        return build_preferences([measured_record("dyn_attack_a", 10),
                                  measured_record("dyn_attack_b", 3, OTHER_BODY)])[0]

    def test_code_validation_failure_is_repaired_with_exact_interaction_and_audit(self):
        for invalid in ("```python\nif broken\n```", "```python\nimport os\n```", "no code"):
            with self.subTest(invalid=invalid):
                client = ScriptedTextClient([invalid, BODY])
                agent = DynamicCodeAgent(client)
                proposal = agent.propose("offline fixture", "dyn_attack_repaired", {})
                self.assertEqual([item[1] for item in client.validations], [False, True])
                self.assertIn(invalid, client.calls[1]["user"])
                self.assertEqual(proposal["generation"]["user"], client.calls[1]["user"])
                self.assertEqual(proposal["generation"]["completion"], BODY)
                self.assertEqual(proposal["generation"]["code_sha256"], code_hash(proposal["code"]))
                self.assertTrue(agent.records[-1]["attempts"][-1]["validated"])

    def test_repair_is_bounded_and_transport_error_never_calls_again(self):
        client = ScriptedTextClient(["no code", "still no code", BODY])
        with self.assertRaises(ValueError):
            DynamicCodeAgent(client).propose("offline fixture", "dyn_attack_failed", {})
        self.assertEqual(len(client.calls), 2)
        self.assertEqual([item[1] for item in client.validations], [False, False])
        client = ScriptedTextClient([RuntimeError("inference failed"), BODY])
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            DynamicCodeAgent(client).propose("offline fixture", "dyn_attack_failed", {})
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.validations, [])

    def test_preferences_contain_model_body_response_instead_of_assembled_module(self):
        pair = self.pair()
        self.assertEqual(pair["output"], BODY)
        self.assertEqual(pair["rejected"], OTHER_BODY)
        self.assertNotIn("class GeneratedAttack", pair["output"])
        self.assertIn("step", pair["instruction"])
        self.assertTrue(pair["system"])
        self.assertEqual(pair["provenance"]["response_protocol"], "text_body_v1")

    def test_pairs_reject_different_context_even_if_prompt_ids_claim_to_match(self):
        chosen = measured_record("dyn_attack_a", 10)
        for field in ("system", "user", "protocol", "seeds", "opponent_mod", "mod_type"):
            with self.subTest(field=field):
                rejected = measured_record("dyn_attack_b", 3, OTHER_BODY)
                rejected["prompt_id"] = chosen["prompt_id"]
                if field in ("system", "user"):
                    rejected["generation"][field] += " different"
                elif field == "protocol":
                    rejected["generation"][field] = "json_module_v1"
                elif field == "seeds":
                    for run in rejected["evaluation"]["runs"]:
                        run["seed"] += 10
                elif field == "opponent_mod":
                    rejected["evaluation"][field] = "different_reference"
                else:
                    rejected[field] = "consensus"
                    rejected["evaluation"].update(correctness_passed=True,
                        correctness_contract_version=CONTRACT_VERSION, consensus_success_rate=1.0,
                        safety_violation_rate=0.0)
                for builder in (build_preferences, build_fallback_pairs):
                    self.assertEqual(builder([chosen, rejected]), [])

    def test_missing_trace_changed_artifact_and_nonfinite_scores_are_ineligible(self):
        chosen = measured_record("dyn_attack_a", 10)
        for mutation in ("missing", "code_changed", float("nan"), float("inf"), True):
            with self.subTest(mutation=mutation):
                rejected = measured_record("dyn_attack_b", 3, OTHER_BODY)
                if mutation == "missing":
                    del rejected["generation"]
                elif mutation == "code_changed":
                    rejected["code"] += "\n# modified after evaluation"
                else:
                    rejected["evaluation"]["mean_objective_score"] = mutation
                    self.assertFalse(verified(rejected))
                self.assertEqual(build_preferences([chosen, rejected]), [])

    def test_chat_encoding_masks_prompt_and_preserves_full_answer_and_history(self):
        pair = {"system": "system rules", "prompt": "current task", "history": [["old task", "old answer"]],
                "chosen": "chosen body", "rejected": "rejected body"}
        chosen, rejected = encode_pair(ChatTokenizer(), pair, 4096)
        prompt = "".join(chr(token) for token, label in zip(chosen["input_ids"], chosen["labels"]) if label == -100)
        completion = "".join(chr(label) for label in chosen["labels"] if label != -100)
        self.assertIn("<system>system rules", prompt)
        self.assertIn("old answer", prompt)
        self.assertTrue(prompt.endswith("<assistant>"))
        self.assertEqual(completion, "chosen body</assistant>\n")
        self.assertNotEqual(chosen["input_ids"], rejected["input_ids"])
        with self.assertRaisesRegex(ValueError, "exceeding max_length"):
            encode_pair(ChatTokenizer(), pair, len(chosen["input_ids"]) - 1)
        pair["rejected"] = "a" * 5000
        with self.assertRaisesRegex(ValueError, "rejected requires"):
            encode_pair(ChatTokenizer(), pair, 4096)

    def test_chat_encoding_rejects_a_template_with_incompatible_prompt_boundary(self):
        class BrokenTemplate(ChatTokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                result = super().apply_chat_template(messages, tokenize, add_generation_prompt)
                return [999, *result] if add_generation_prompt else result
        with self.assertRaisesRegex(ValueError, "prompt boundary"):
            encode_pair(BrokenTemplate(), {"prompt": "task", "chosen": "a", "rejected": "b"}, 4096)

    def test_manifest_validation_and_dynamic_training_dry_run_need_no_model(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "pairs.jsonl"
            save_preferences([self.pair()], str(target))
            rows = validate_dataset(target)
            self.assertEqual(rows[0]["chosen"], BODY)
            result = subprocess.run([
                sys.executable, str(ROOT / "training/train_dynamic.py"), "--model", "missing-model",
                "--dataset-file", str(target), "--output", str(Path(directory) / "adapter"), "--dry-run",
            ], capture_output=True, text=True, cwd=str(ROOT), check=True)
            self.assertIn("tokenizer and model were not loaded", result.stdout)
            self.assertFalse((Path(directory) / "adapter").exists())
            target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash"):
                validate_dataset(target)
            manifest = save_preferences([self.pair()], str(target))
            manifest["format_version"] = 1
            target.with_suffix(".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "legacy"):
                validate_dataset(target)
            pair = self.pair()
            pair["provenance"]["chosen_completion_sha256"] = "wrong hash"
            save_preferences([pair], str(target))
            with self.assertRaisesRegex(ValueError, "provenance"):
                validate_dataset(target)

    def test_loader_keeps_system_input_history_and_rejects_malformed_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "pairs.jsonl"
            pair = {"system": "rules", "instruction": "task", "input": "context",
                    "history": [["old task", "old answer"]], "output": "chosen", "rejected": "rejected"}
            target.write_text(json.dumps(pair), encoding="utf-8")
            row = load_pairs(str(target))[0]
            self.assertEqual(row["system"], "rules")
            self.assertEqual(row["prompt"], "task\ncontext")
            self.assertEqual(row["history"], pair["history"])
            for key, value in (("output", ""), ("rejected", "chosen"), ("system", None), ("history", ["lost roles"])):
                with self.subTest(key=key):
                    target.write_text(json.dumps({**pair, key: value}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_pairs(str(target))

    def test_holdout_gate_rejects_failed_baseline_prompt_changes_and_role_regression(self):
        base = {role: measured_record(f"dyn_attack_base_{role}", 30, mod_type=role)
                for role in ("malicious", "consensus")}
        adapted = {role: measured_record(f"dyn_attack_adapted_{role}", 35, OTHER_BODY, role)
                   for role in base}
        self.assertTrue(compare_adapters(base, adapted, [1, 2, 3], 2)["promoted"])
        adapted["consensus"]["evaluation"]["mean_objective_score"] = 29
        gate = compare_adapters(base, adapted, [1, 2, 3], 2)
        self.assertFalse(gate["promoted"])
        self.assertIn("consensus_regression", gate["reasons"])
        adapted["consensus"]["evaluation"]["mean_objective_score"] = 35
        adapted["malicious"]["generation"]["user"] += " different task"
        self.assertIn("malicious_prompt_mismatch", compare_adapters(base, adapted, [1, 2, 3], 2)["reasons"])
        base["malicious"]["evaluation"] = {"status": "worker_failed"}
        gate = compare_adapters(base, adapted, [1, 2, 3], 2)
        self.assertFalse(gate["promoted"])
        self.assertIsNone(gate["observed_margin"])

    def test_invalid_base_stops_before_training_subprocess_in_both_loops(self):
        for kind in (DynamicLoop, CoevolutionLoop):
            with self.subTest(kind=kind):
                loop = kind.__new__(kind)
                loop.seeds = [101, 102, 103]
                loop.client = object()
                loop.run_id = "offline_fixture"
                loop._generate_group = lambda *args, **kwargs: [{"evaluation": {"status": "failed"}}]
                loop._holdout_pair = lambda *args, **kwargs: ({}, {})
                pairs = {"attack_pairs": ["fixture"], "consensus_pairs": []} if kind is CoevolutionLoop else ["fixture"]
                with patch("subprocess.run") as train, self.assertRaisesRegex(RuntimeError, "invalid base holdout"):
                    loop.train_and_gate(pairs, [901, 902, 903], 2)
                train.assert_not_called()

    def test_holdout_seed_leakage_and_invalid_margins_are_rejected(self):
        for holdout, margin in (([1, 2, 3], 2), ([901, 901, 902], 2),
                                ([901], 2), ([901, 902, 903], float("nan")), ([901, 902, 903], -1)):
            with self.subTest(holdout=holdout, margin=margin), self.assertRaises(ValueError):
                validate_holdout_seeds([1, 2, 3], holdout, margin)

    def test_coevolution_holdout_uses_identical_group_prompt_for_both_models(self):
        loop = CoevolutionLoop.__new__(CoevolutionLoop)
        calls = []
        def capture(*args, **kwargs):
            calls.append(kwargs["group_mod_id"])
            return [{}]
        loop._generate_group = capture
        loop._holdout_pair(ScriptedTextClient([]), [901, 902, 903], "base")
        loop._holdout_pair(ScriptedTextClient([]), [901, 902, 903], "adapted")
        self.assertEqual(calls[:2], calls[2:])

    def test_scripted_body_generation_executes_in_real_consensus_sandbox(self):
        proposal = DynamicCodeAgent(ScriptedTextClient([BODY])).propose(
            "offline fixture", "dyn_attack_body_smoke", {}
        )
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as directory:
            candidate = Path(directory) / "dyn_attack_body_smoke.py"
            candidate.write_text(proposal["code"], encoding="utf-8")
            result = evaluate_candidate(str(candidate), "offline fixture", [201, 202, 203])
        self.assertTrue(verified({**proposal, "static_validated": True, "evaluation": result}), result)

    def test_dynamic_loop_preserves_generation_context_through_real_evaluation(self):
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as directory:
            loop = DynamicLoop.__new__(DynamicLoop)
            loop.output = Path(directory)
            loop.run_id = "offline_fixture"
            loop.seeds = [201, 202, 203]
            loop.timeout_seconds = 30
            records = loop._generate_group(DynamicCodeAgent(ScriptedTextClient([BODY])),
                                           "offline fixture", 0, 1, {})
            self.assertEqual(len(records), 1)
            self.assertTrue(verified(records[0]), records[0])
            self.assertEqual(records[0]["generation"]["completion"], BODY)
            self.assertEqual(records[0]["training_prompt"], records[0]["generation"]["user"])
            self.assertEqual(records[0]["prompt_id"], training_fields(records[0])["prompt_id"])


if __name__ == "__main__":
    unittest.main()
