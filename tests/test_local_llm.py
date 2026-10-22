import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from security.local_llm import LLaMAFactoryClient, parse_json_object
from security.llm_adapters import LLMDefenseAdvisor
from dynamic_loop.code_agent import DynamicCodeAgent


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return list(range(10))


class FakeChat:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.engine = SimpleNamespace(tokenizer=FakeTokenizer())

    def chat(self, *args, **kwargs):
        return [SimpleNamespace(response_text=next(self.responses), prompt_length=10,
                                response_length=5, finish_reason="stop")]


class LocalLLMTests(unittest.TestCase):
    def test_text_repairs_have_separate_audit_and_cannot_pollute_json_sft_export(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "config.json").write_text("{}", encoding="utf-8")
            client = LLaMAFactoryClient({"model_name_or_path": directory}, str(model / "trace.jsonl"))
            client._chat_model = FakeChat(["```python\nif broken\n```", "```python\nreturn\n```"])
            proposal = DynamicCodeAgent(client).propose("offline", "dyn_attack_audit", {})
            self.assertEqual(proposal["generation"]["user"], client.records[-1]["user"])
            self.assertEqual(client.summary()["text_successful_calls"], 2)
            self.assertEqual(client.summary()["json_successful_calls"], 0)
            self.assertEqual(client.summary()["schema_rejected_calls"], 1)
            self.assertEqual(client.summary()["schema_validated_calls"], 1)
            self.assertEqual(client.export_instruction_data(str(model / "instructions.jsonl")), 0)

    def test_json_protocol_is_not_executable_and_requires_an_object(self):
        self.assertEqual(parse_json_object('```json\n{"ok": true}\n```'), {"ok": True})
        for value in ("[1, 2]", "{'ok': True}", "__import__('os')", '```json\n{"ok": true}'):
            with self.assertRaises(ValueError):
                parse_json_object(value)

    def test_json_retry_is_audited_and_failure_never_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "config.json").write_text("{}", encoding="utf-8")
            trace = model / "trace.jsonl"
            client = LLaMAFactoryClient({"model_name_or_path": directory, "json_retries": 1}, str(trace))
            client._chat_model = FakeChat(["not json", '{"ok": true}'])
            self.assertEqual(client.complete_json("Test", "User"), {"ok": True})
            records = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["success"] for r in records], [False, True])
            self.assertIn("previous response was invalid", records[1]["user"])
            self.assertEqual(client.summary()["successful_calls"], 1)
            client._chat_model = FakeChat(["invalid", "still invalid"])
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                client.complete_json("Test", "User")
            self.assertEqual(client.summary()["successful_calls"], 1)

    def test_schema_repair_audit_and_export_exclude_rejected_and_unchecked_output(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "config.json").write_text("{}", encoding="utf-8")
            client = LLaMAFactoryClient({"model_name_or_path": directory}, str(model / "trace.jsonl"))
            client._chat_model = FakeChat([
                '{"block_suspicious": "true"}', '{"block_suspicious": true}', '{"unchecked": true}',
            ])
            advisor = LLMDefenseAdvisor(client)
            self.assertEqual(advisor.advise({}, {}), {"block_suspicious": True})
            client.complete_json("Test", "Unchecked output")
            audit = [json.loads(line) for line in client.validation_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([event["schema_validated"] for event in audit], [False, True])
            self.assertIn("JSON boolean", audit[0]["schema_error"])
            self.assertEqual([r["client_call_id"] for r in advisor.records], [1, 2])
            self.assertEqual(client.summary()["json_successful_calls"], 3)
            self.assertEqual(client.summary()["schema_validated_calls"], 1)
            self.assertEqual(client.summary()["schema_rejected_calls"], 1)
            target = model / "instructions.jsonl"
            self.assertEqual(client.export_instruction_data(str(target)), 1)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["source_call_id"], 2)


if __name__ == "__main__":
    unittest.main()
