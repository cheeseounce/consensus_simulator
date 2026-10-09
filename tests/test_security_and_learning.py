import json
import os
from pathlib import Path
import tempfile
import unittest

from game.evolution import RedBlueEvolution
from llm_generator.validator import ModValidationError, normalize_mod_id, validate_mod_code
from security.attack_chain import AttackIntentParser
from training.generate_preference_dataset import PreferenceDatasetGenerator


SAFE_MOD = '''
from mod_system.mod_api import ConsensusModAPI, ModMetadata
class Candidate(ConsensusModAPI):
    def get_metadata(self): return ModMetadata(mod_id="old", name="x", version="1", author="a", description="d")
    def initialize_node(self, node_id, total_nodes, config): pass
    def propose(self, node_id, value): return True
    def process_message(self, node_id, msg): pass
    def is_consensus_reached(self, node_id): return False
    def get_final_value(self, node_id): return None
'''


class SecurityAndLearningTests(unittest.TestCase):
    def test_intent_parser_builds_ordered_executable_chains(self):
        parser = AttackIntentParser()
        intents = {
            "破坏共识可用性": "availability_disruption",
            "重放共识消息": "replay",
            "提高消息延迟": "latency_degradation",
            "制造冲突结果": "agreement_violation",
        }
        for goal, expected in intents.items():
            chain = parser.parse(goal)
            self.assertEqual(chain.intent, expected)
            self.assertGreaterEqual(len(chain.stages), 3)
            self.assertTrue(chain.chain_id)

    def test_generated_mod_validation_and_id_normalization(self):
        normalized = normalize_mod_id(SAFE_MOD, "candidate_1")
        validate_mod_code(normalized, "consensus", "candidate_1")
        with self.assertRaises(ModValidationError):
            validate_mod_code("import os\n" + normalized, "consensus", "candidate_1")

    def test_preferences_only_compare_same_prompt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "generated_mods" / "consensus").mkdir(parents=True)
            for mod_id in ("a", "b", "c"):
                (root / "generated_mods" / "consensus" / f"{mod_id}.py").write_text(f"# {mod_id}", encoding="utf-8")
            ranking = {
                "consensus": {"top_50": ["a"], "bottom_50": ["b", "c"], "scores": {"a": 90, "b": 60, "c": 10}},
                "malicious": {"top_50": [], "bottom_50": [], "scores": {}},
            }
            log = {
                "consensus": [
                    {"mod_id": "a", "innovation": "same", "prompt_id": "p1"},
                    {"mod_id": "b", "innovation": "same", "prompt_id": "p1"},
                    {"mod_id": "c", "innovation": "different", "prompt_id": "p2"},
                ],
                "malicious": [],
            }
            (root / "ranking.json").write_text(json.dumps(ranking), encoding="utf-8")
            (root / "log.json").write_text(json.dumps(log), encoding="utf-8")
            previous = Path.cwd()
            try:
                os.chdir(root)
                generator = PreferenceDatasetGenerator("ranking.json", "log.json")
                pairs = generator.create_preference_pairs("consensus")
            finally:
                os.chdir(previous)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0]["chosen_mod_id"], "a")
            self.assertEqual(pairs[0]["rejected_mod_id"], "b")

    def test_preference_generator_explains_missing_generation_log(self):
        with tempfile.TemporaryDirectory() as directory:
            ranking = Path(directory) / "ranking.json"
            ranking.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "pipeline.py generate"):
                PreferenceDatasetGenerator(str(ranking), str(Path(directory) / "missing.json"))

    def test_multi_round_evolution_persists_knowledge(self):
        with tempfile.TemporaryDirectory() as directory:
            repository = str(Path(directory) / "knowledge.json")
            evolution = RedBlueEvolution(repository, seed=9, epsilon=0.0)
            summary = evolution.run(rounds=2)
            self.assertEqual(summary["rounds"], 2)
            self.assertTrue(Path(repository).exists())
            self.assertEqual(sum(summary["bandit_counts"].values()), 2)
            payload = json.loads(Path(repository).read_text(encoding="utf-8"))
            self.assertEqual(len(payload["episodes"]), 2)


if __name__ == "__main__":
    unittest.main()
