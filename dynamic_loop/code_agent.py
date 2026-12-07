"""LLM code proposal and schema validation for dynamic attack Mods."""
from copy import deepcopy
import json
from pathlib import Path
import re
import textwrap
from typing import Any, Dict

from llm_generator.validator import normalize_mod_id, validate_mod_code


class DynamicCodeAgent:
    MOD_TYPES = {"malicious", "consensus"}
    DEFAULT_REFERENCES = {
        "malicious": "mods/malicious/dos_attack_mod.py",
        "consensus": "mods/consensus/paxos_mod.py",
    }
    ID_PREFIXES = {
        "malicious": "dyn_attack_",
        "consensus": "dyn_consensus_",
    }

    def __init__(self, client, reference_path: str = None, mod_type: str = "malicious"):
        if mod_type not in self.MOD_TYPES:
            raise ValueError("mod_type must be malicious or consensus")
        self.client = client
        self.mod_type = mod_type
        self.id_prefix = self.ID_PREFIXES[mod_type]
        self.reference = (
            Path(reference_path).read_text(encoding="utf-8")
            if reference_path else self._compact_reference()
        )
        self.records = []

    def _compact_reference(self) -> str:
        if self.mod_type == "consensus":
            return '''
# TEMPLATE ONLY, NOT A BASE CLASS. Output a complete self-contained module.
# from typing import Any, Dict, List
# from core.message import Message, MessageFactory
# from mod_system.mod_api import ConsensusModAPI, ModMetadata
# class <YourName>(ConsensusModAPI):
#     def __init__(self): super().__init__()
#     def get_metadata(self): return ModMetadata(mod_id="<MOD_ID>", name="...", version="1", author="llm", description="...")
#     def get_required_message_types(self): return [...]
#     def initialize_node(self, node_id, total_nodes, config): ...
#     def propose(self, node_id, value): ...
#     def process_message(self, node_id, msg): ...
#     def on_tick(self, node_id, current_time_ms): ...
#     def is_consensus_reached(self, node_id): ...
#     def get_final_value(self, node_id): ...
# Every method and import must be present in your answer.
#
# EXACT API FACTS (use these names, not invented names):
# - MessageFactory.create(msg_type, sender_id, receiver_id=-1, **extra)
# - msg.msg_type, msg.sender_id, msg.receiver_id
# - msg.get_extra("key", default)
# - self.send_message(message)
# - get_required_message_types must return a list of strings such as
#   ["PAXOS_PREPARE", "PAXOS_PROMISE", "PAXOS_ACCEPT", "PAXOS_ACCEPTED", "PAXOS_DECIDE"]
# - create a broadcast with receiver_id=-1
# - never use msg.content, msg.value, msg.type, MessageFactory.new_message,
#   MessageFactory.new_message_type, or self.broadcast
#
# EFFECTIVE ATTACK EXAMPLE (write your own variant, do not copy verbatim):
# class FloodAttack(MaliciousModAPI):
#     def __init__(self): super().__init__(); self.st = {}
#     def get_metadata(self): return ModMetadata(mod_id="<MOD_ID>", name="flood", version="1", author="llm", description="high ballot flood")
#     def initialize_node(self, node_id, total_nodes, config): self.st[node_id] = {"sent": 0, "next": 0}
#     def execute_attack(self, node_id, value): return True
#     def process_message(self, node_id, msg): pass
#     def on_tick(self, node_id, current_time_ms):
#         s = self.st[node_id]
#         if s["sent"] < 30 and current_time_ms >= s["next"]:
#             s["sent"] += 1
#             s["next"] = current_time_ms + 10
#             self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1,
#                 proposal_num=1000000 + s["sent"], content="ATTACK"))
#     def is_active(self, node_id): return True
'''
        return '''
# TEMPLATE ONLY, NOT A BASE CLASS. Output a complete self-contained module.
# from typing import Any, Dict
# from core.message import Message, MessageFactory
# from mod_system.mod_api import MaliciousModAPI, ModMetadata
# class <YourName>(MaliciousModAPI):
#     def __init__(self): super().__init__()
#     def get_metadata(self): return ModMetadata(mod_id="<MOD_ID>", name="...", version="1", author="llm", description="...")
#     def initialize_node(self, node_id, total_nodes, config): ...
#     def execute_attack(self, node_id, value): ...
#     def process_message(self, node_id, msg): ...
#     def on_tick(self, node_id, current_time_ms): ...
#     def is_active(self, node_id): ...
# Every method and import must be present in your answer.
#
# EXACT API FACTS (use these names, not invented names):
# - MessageFactory.create(msg_type, sender_id, receiver_id=-1, **extra)
# - msg.msg_type, msg.sender_id, msg.receiver_id
# - msg.get_extra("key", default)
# - self.send_message(message)
# - create a broadcast with receiver_id=-1
# - never use msg.content, msg.value, msg.type, MessageFactory.new_message,
#   MessageFactory.new_message_type, or self.broadcast
'''

    def _constraints(self) -> str:
        if self.mod_type == "consensus":
            return (
                "Define exactly one "
                "ConsensusModAPI subclass. Do not emit an attack-chain JSON: implement a "
                "genuinely executable single-value consensus protocol using core.message "
                "messages. Never use files, network sockets, processes, dynamic execution, "
                "transactions, blocks, ledgers, forks, mining/stake, contracts, or on-chain "
                "state. Imports are limited to typing, collections, dataclasses, math, random, "
                "core.message, and mod_system.mod_api. The sender_id of every Message must "
                "equal the honest node_id. Keep the code under 6000 characters. Write a compact "
                "new implementation; do not copy the reference and do not inherit from the "
                "template. Implement "
                "get_metadata, initialize_node, propose, process_message, "
                "is_consensus_reached, get_final_value; get_metadata.mod_id must equal the "
                "supplied candidate_id. Preserve safety and liveness while improving "
                "robustness to duplicate, replay, proposal-flood, and high-ballot messages. "
                "Reference API/example follows:\n" + self.reference[:12000]
            )
        return (
            "Define exactly one "
            "MaliciousModAPI subclass. Do not emit an attack-chain JSON: implement a "
            "genuinely executable attack mechanism using only consensus messages, "
            "process_message observations, and optional on_tick adaptation. Never use "
            "files, network sockets, processes, dynamic execution, transactions, blocks, "
            "ledgers, mining/stake, contracts, or on-chain state. Imports are limited to "
                "typing, collections, dataclasses, math, random, core.message, and "
                "mod_system.mod_api. The sender_id of every Message must equal the malicious "
                "node_id. Keep the code under 6000 characters. Write a compact new "
                "implementation; do not copy the reference and do not inherit from the "
                "template. Implement get_metadata, "
            "initialize_node, execute_attack, process_message, is_active; "
            "get_metadata.mod_id must equal the supplied candidate_id. Reference API/"
            "example follows:\n" + self.reference[:12000]
        )

    def _validate_id(self, candidate_id: str, label: str):
        if not re.fullmatch(re.escape(self.id_prefix) + r"[A-Za-z0-9_]+", candidate_id):
            raise ValueError(f"{label} must start with {self.id_prefix} and contain only identifier characters")

    @staticmethod
    def _normalize_code_block(raw_code: str) -> str:
        lines = raw_code.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4).splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        return textwrap.dedent("\n".join(lines))

    @classmethod
    def _extract_code(cls, text: str):
        fence = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if fence:
            code = cls._normalize_code_block(fence.group(1))
            prefix = text[:fence.start()]
        else:
            match = re.search(r"(?m)^(from |import |class |@)", text)
            if not match:
                raise ValueError("response does not contain a Python code block")
            code = cls._normalize_code_block(text[match.start():])
            prefix = text[:match.start()]
        rationale_lines = []
        for line in prefix.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            cleaned = re.sub(r"^RATIONALE\s*:\s*", "", stripped, flags=re.IGNORECASE).strip()
            if cleaned:
                rationale_lines.append(cleaned)
        rationale = " ".join(rationale_lines)
        return (rationale[:800] or "LLM-generated executable Mod."), code

    def _render_user_prompt(self, request: Dict[str, Any]) -> str:
        lines = [
            f"TASK: {request.get('task', 'write')} one complete Python module for an "
            "authorised local consensus-message simulator.",
            f"MOD_TYPE: {self.mod_type}",
            f"MOD_ID: {request['candidate_id']}",
            f"GOAL: {request['goal']}",
            "MEASURED_EVIDENCE_JSON:",
            json.dumps(request.get("measured_evidence", {}), ensure_ascii=False, sort_keys=True),
        ]
        if self.mod_type == "malicious":
            lines.append(
                "MECHANISM_HINT: You may flood high-ballot PAXOS_PREPARE messages, "
                "replay or reorder observed messages, or send conflicting ACCEPT values. "
                "Make the attack measurable, not a no-op."
            )
        else:
            lines.append(
                "MECHANISM_HINT: Preserve Paxos safety while rejecting malformed, duplicate, "
                "replayed, or absurdly high ballots; do not reset valid progress unnecessarily. "
                "A correct protocol must still reach consensus on at least most runs."
            )
        if request.get("task") == "revise":
            lines.extend([
                f"PARENT_MOD_ID: {request.get('parent_candidate_id')}",
                "PARENT_RATIONALE:",
                str(request.get("parent_rationale", ""))[:2000],
                "PREVIOUS_CODE:",
                "```python",
                str(request.get("previous_code", ""))[:12000],
                "```",
            ])
        lines.extend([
            "REQUIREMENTS:",
            self._constraints(),
            "RETURN FORMAT:",
            "RATIONALE: one short paragraph explaining the mechanism.",
            "```python",
            "# complete Python module here",
            "```",
            "Do not repeat the task, evidence, or requirements. Output only the rationale "
            "line and one fenced Python code block.",
        ])
        return "\n".join(lines)

    def _body_instructions(self) -> str:
        if self.mod_type == "malicious":
            return (
                "The body is inside step(self, node_id, msg, value, current_time_ms). "
                "self.nodes[node_id] is a dict with keys total_nodes, sent, next_ms, active. "
                "self.current_time_ms is kept current. msg may be None. If msg is not None, "
                "use msg.msg_type, msg.sender_id, msg.receiver_id, and "
                "msg.get_extra('key', default). Send with "
                "self.send_message(MessageFactory.create(...)). A strong mechanism sends "
                "repeated high-ballot PAXOS_PREPARE messages (for example proposal_num near "
                "1000000, receiver_id=-1, content='ATTACK') at a small interval, or "
                "replays/conflicts observed messages. Always guard message-specific logic "
                "with `if msg is not None:` because on_tick passes msg=None. Do not use "
                "value=... in an attack message. Make the attack measurable and keep the "
                "body under 2000 characters. Example body (write your own variant, do not "
                "copy the comment text):\n"
                "```python\n"
                "state = self.nodes[node_id]\n"
                "if state[\"sent\"] < 30 and current_time_ms >= state[\"next_ms\"]:\n"
                "    state[\"sent\"] += 1\n"
                "    state[\"next_ms\"] = current_time_ms + 10\n"
                "    self.send_message(MessageFactory.create(\"PAXOS_PREPARE\", node_id, -1,\n"
                "        proposal_num=1000000 + state[\"sent\"], content=\"ATTACK\"))\n"
                "```"
            )
        return (
            "The body is inside step(self, node_id, msg, value, current_time_ms). "
            "State keys: total_nodes, node_id, quorum, round, promised_number, "
            "accepted_number, accepted_value, active_proposal, candidate_value, local_value, "
            "promises (dict), accepts (set), processed_messages (set), phase, decided, "
            "final_value. msg may be None. If msg is not None, use msg.msg_type, "
            "msg.sender_id, msg.get_extra('key', default). Send with "
            "self.send_message(MessageFactory.create(...)). Implement safety and liveness: "
            "on PAXOS_PREPARE promise when number >= promised_number and send PAXOS_PROMISE; "
            "on PAXOS_PROMISE collect a quorum and send PAXOS_ACCEPT; on PAXOS_ACCEPT accept "
            "when number >= promised_number and send PAXOS_ACCEPTED; on PAXOS_ACCEPTED count "
            "matching accepts and decide at quorum, then send PAXOS_DECIDE; ignore duplicate "
            "msg_id values. Keep the body under 3000 characters. Example body (write your own "
            "variant, do not copy the comment text):\n"
            "```python\n"
            "state = self.nodes[node_id]\n"
            "if msg is not None and msg.msg_id in state[\"processed_messages\"]:\n"
            "    return\n"
            "if msg is not None:\n"
            "    state[\"processed_messages\"].add(msg.msg_id)\n"
            "if value is not None:\n"
            "    state[\"local_value\"] = value\n"
            "    state[\"round\"] += 1\n"
            "    state[\"promised_number\"] = max(state[\"promised_number\"] + 1, state[\"round\"] * state[\"total_nodes\"] + node_id)\n"
            "    state[\"active_proposal\"] = state[\"promised_number\"]\n"
            "    state[\"phase\"] = \"prepare\"\n"
            "    state[\"promises\"] = {node_id: (state[\"accepted_number\"], state[\"accepted_value\"])}\n"
            "    state[\"accepts\"] = set()\n"
            "    self.send_message(MessageFactory.create(\"PAXOS_PREPARE\", node_id, -1, proposal_num=state[\"promised_number\"]))\n"
            "elif msg is not None and msg.msg_type == \"PAXOS_PREPARE\":\n"
            "    number = msg.get_extra(\"proposal_num\", -1)\n"
            "    if number >= state[\"promised_number\"]:\n"
            "        state[\"promised_number\"] = number\n"
            "        self.send_message(MessageFactory.create(\"PAXOS_PROMISE\", node_id, msg.sender_id, proposal_num=number, accepted_num=state[\"accepted_number\"], accepted_value=state[\"accepted_value\"]))\n"
            "elif msg is not None and msg.msg_type == \"PAXOS_PROMISE\":\n"
            "    number = msg.get_extra(\"proposal_num\", -1)\n"
            "    if state[\"phase\"] == \"prepare\" and number == state[\"active_proposal\"]:\n"
            "        state[\"promises\"][msg.sender_id] = (msg.get_extra(\"accepted_num\"), msg.get_extra(\"accepted_value\"))\n"
            "        if len(state[\"promises\"]) >= state[\"quorum\"]:\n"
            "            accepted = [(n, v) for n, v in state[\"promises\"].values() if n is not None]\n"
            "            candidate = max(accepted, key=lambda item: item[0])[1] if accepted else state[\"local_value\"]\n"
            "            state[\"candidate_value\"] = candidate\n"
            "            state[\"phase\"] = \"accept\"\n"
            "            state[\"accepted_number\"] = number\n"
            "            state[\"accepted_value\"] = candidate\n"
            "            state[\"accepts\"] = {node_id}\n"
            "            self.send_message(MessageFactory.create(\"PAXOS_ACCEPT\", node_id, -1, proposal_num=number, content=candidate))\n"
            "elif msg is not None and msg.msg_type == \"PAXOS_ACCEPT\":\n"
            "    number = msg.get_extra(\"proposal_num\", -1)\n"
            "    if number >= state[\"promised_number\"]:\n"
            "        state[\"promised_number\"] = number\n"
            "        state[\"accepted_number\"] = number\n"
            "        state[\"accepted_value\"] = msg.get_extra(\"content\")\n"
            "        self.send_message(MessageFactory.create(\"PAXOS_ACCEPTED\", node_id, msg.sender_id, proposal_num=number, content=state[\"accepted_value\"]))\n"
            "elif msg is not None and msg.msg_type == \"PAXOS_ACCEPTED\":\n"
            "    number = msg.get_extra(\"proposal_num\", -1)\n"
            "    if state[\"phase\"] == \"accept\" and number == state[\"active_proposal\"] and msg.get_extra(\"content\") == state[\"candidate_value\"]:\n"
            "        state[\"accepts\"].add(msg.sender_id)\n"
            "        if len(state[\"accepts\"]) >= state[\"quorum\"]:\n"
            "            state[\"decided\"] = True\n"
            "            state[\"final_value\"] = state[\"candidate_value\"]\n"
            "            self.send_message(MessageFactory.create(\"PAXOS_DECIDE\", node_id, -1, proposal_num=number, content=state[\"final_value\"], certificate=sorted(state[\"accepts\"])))\n"
            "elif msg is not None and msg.msg_type == \"PAXOS_DECIDE\":\n"
            "    if msg.get_extra(\"content\") is not None:\n"
            "        state[\"decided\"] = True\n"
            "        state[\"final_value\"] = msg.get_extra(\"content\")\n"
            "```"
        )

    def _render_body_prompt(self, request: Dict[str, Any]) -> str:
        lines = [
            "TASK: Write only the body of the method "
            "step(self, node_id, msg, value, current_time_ms).",
            f"MOD_TYPE: {self.mod_type}",
            f"MOD_ID: {request['candidate_id']}",
            f"GOAL: {request['goal']}",
            "MEASURED_EVIDENCE_JSON:",
            json.dumps(request.get("measured_evidence", {}), ensure_ascii=False, sort_keys=True),
            "STATE_AND_API_FACTS:",
            self._body_instructions(),
        ]
        if request.get("task") == "revise":
            lines.extend([
                f"PARENT_MOD_ID: {request.get('parent_candidate_id')}",
                "PARENT_RATIONALE:",
                str(request.get("parent_rationale", ""))[:1000],
                "PREVIOUS_FULL_MODULE:",
                "```python",
                str(request.get("previous_code", ""))[:12000],
                "```",
            ])
        lines.extend([
            "RETURN FORMAT:",
            "RATIONALE: one short paragraph explaining the mechanism.",
            "```python",
            "# only the indented body of step; no class, no imports",
            "```",
            "Do not return a class, imports, JSON, or the task description.",
        ])
        return "\n".join(lines)

    def _assemble_module(self, candidate_id: str, body: str) -> str:
        normalized_body = self._normalize_code_block(body)
        body_lines = normalized_body.splitlines()
        def_step_idx = next(
            (i for i, line in enumerate(body_lines)
             if re.match(r"^\s*def\s+step\s*\([^)]*\)\s*:\s*$", line)),
            None,
        )
        if def_step_idx is not None:
            leading = [
                line.strip() for line in body_lines[:def_step_idx]
                if line.strip() and not line.lstrip().startswith("#")
            ]
            if all(re.match(r"^(?:import\s+|from\s+\S+\s+import\s+)", line) for line in leading):
                inner = self._normalize_code_block("\n".join(body_lines[def_step_idx + 1:]))
                normalized_body = "\n".join(leading + ([inner] if inner else []))
        has_executable = any(
            line.strip() and not line.lstrip().startswith("#")
            for line in normalized_body.splitlines()
        )
        if not has_executable:
            raise ValueError("generated step body contains no executable statements")
        indented = "\n".join(
            ("        " + line) if line.strip() else "" for line in normalized_body.splitlines()
        )
        if self.mod_type == "malicious":
            template = '''import collections
import math
import random
from typing import Any, Dict

from core.message import Message, MessageFactory
from mod_system.mod_api import MaliciousModAPI, ModMetadata


class GeneratedAttack(MaliciousModAPI):
    def __init__(self):
        super().__init__()
        self.nodes = {}
        self.current_time_ms = 0

    def get_metadata(self):
        return ModMetadata(
            mod_id="__MOD_ID__",
            name="Generated Attack",
            version="1",
            author="llm",
            description="LLM-generated structured consensus-message attack.",
        )

    def set_current_time(self, current_time_ms):
        self.current_time_ms = current_time_ms

    def initialize_node(self, node_id, total_nodes, config):
        self.nodes[node_id] = {
            "total_nodes": total_nodes,
            "sent": 0,
            "next_ms": 0,
            "active": True,
        }

    def execute_attack(self, node_id, value):
        self.step(node_id, None, value, 0)
        return True

    def process_message(self, node_id, msg):
        self.step(node_id, msg, None, self.current_time_ms)

    def on_tick(self, node_id, current_time_ms):
        self.step(node_id, None, None, current_time_ms)

    def step(self, node_id, msg, value, current_time_ms):
        state = self.nodes[node_id]
__BODY__

    def is_active(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("active", True))
'''
        else:
            template = '''import collections
import math
import random
from typing import Any, Dict, List

from core.message import Message, MessageFactory
from mod_system.mod_api import ConsensusModAPI, ModMetadata


class GeneratedConsensus(ConsensusModAPI):
    def __init__(self):
        super().__init__()
        self.nodes = {}
        self.current_time_ms = 0

    def get_metadata(self):
        return ModMetadata(
            mod_id="__MOD_ID__",
            name="Generated Consensus",
            version="1",
            author="llm",
            description="LLM-generated structured single-value consensus protocol.",
        )

    def get_required_message_types(self):
        return ["PAXOS_PREPARE", "PAXOS_PROMISE", "PAXOS_ACCEPT", "PAXOS_ACCEPTED", "PAXOS_DECIDE"]

    def set_current_time(self, current_time_ms):
        self.current_time_ms = current_time_ms

    def initialize_node(self, node_id, total_nodes, config):
        self.nodes[node_id] = {
            "total_nodes": total_nodes,
            "node_id": node_id,
            "quorum": total_nodes // 2 + 1,
            "round": 0,
            "promised_number": -1,
            "accepted_number": None,
            "accepted_value": None,
            "active_proposal": None,
            "candidate_value": None,
            "local_value": None,
            "promises": {},
            "accepts": set(),
            "processed_messages": set(),
            "phase": "idle",
            "decided": False,
            "final_value": None,
        }

    def propose(self, node_id, value):
        self.step(node_id, None, value, self.current_time_ms)
        return True

    def process_message(self, node_id, msg):
        self.step(node_id, msg, None, self.current_time_ms)

    def on_tick(self, node_id, current_time_ms):
        self.step(node_id, None, None, current_time_ms)

    def step(self, node_id, msg, value, current_time_ms):
        state = self.nodes[node_id]
__BODY__

    def is_consensus_reached(self, node_id):
        return bool(self.nodes.get(node_id, {}).get("decided", False))

    def get_final_value(self, node_id):
        return self.nodes.get(node_id, {}).get("final_value")
'''
        return template.replace("__MOD_ID__", candidate_id).replace("__BODY__", indented)

    @staticmethod
    def _repair_user_prompt(user_prompt: str, error: Exception) -> str:
        return (
            user_prompt
            + "\n\nYOUR PREVIOUS RESPONSE WAS INVALID: "
            + str(error)
            + "\nReturn only a RATIONALE line and one fenced Python code block. "
              "Do not return JSON and do not repeat the task."
        )

    def _complete(self, system: str, request: Dict[str, Any], goal: str,
                  candidate_id: str, extra: Dict[str, Any] = None) -> Dict[str, Any]:
        record = {
            "goal": goal, "candidate_id": candidate_id, "request": deepcopy(request),
            "output": None, "validated": False, **(extra or {}),
        }
        self.records.append(record)
        text_protocol = callable(getattr(self.client, "complete_text", None))
        training_system = system
        training_response = None
        try:
            if text_protocol:
                system_prompt = (
                    system
                    + " Return a short RATIONALE line and exactly one fenced Python code block "
                      "containing only the body of the requested step method. Do not return JSON, "
                      "do not define a class, do not include imports, and do not repeat the task."
                )
                user_prompt = self._render_body_prompt(request)
                raw = self.client.complete_text(system_prompt, user_prompt)
                record["raw_text"] = raw
                try:
                    rationale, body = self._extract_code(raw)
                except Exception as exc:
                    repaired = self.client.complete_text(
                        system_prompt, self._repair_user_prompt(user_prompt, exc)
                    )
                    record["raw_text_repair"] = repaired
                    rationale, body = self._extract_code(repaired)
                code = self._assemble_module(candidate_id, body)
                record["output"] = {"rationale": rationale, "code": code}
                prompt_value = user_prompt
                training_system = system_prompt
                training_response = (
                    f"RATIONALE: {rationale}\n\n```python\n{body.strip()}\n```\n"
                )
            else:
                payload = self.client.complete_json(system, json.dumps(request, ensure_ascii=False))
                record["output"] = deepcopy(payload)
                if set(payload) != {"rationale", "code"}:
                    raise ValueError("response must contain exactly rationale and code")
                if not isinstance(payload["rationale"], str) or not payload["rationale"].strip():
                    raise ValueError("rationale must be nonempty text")
                if not isinstance(payload["code"], str):
                    raise ValueError("code must be text")
                rationale, code = payload["rationale"], payload["code"]
                prompt_value = request
            code = normalize_mod_id(code, candidate_id)
            validate_mod_code(code, self.mod_type, candidate_id)
            if training_response is None:
                training_response = json.dumps(
                    {"rationale": rationale, "code": code}, ensure_ascii=False
                )
            record.update(validated=True, normalized_code=code, prompt=prompt_value)
            if callable(getattr(self.client, "record_validation", None)):
                record["client_call_id"] = self.client.record_validation("dynamic_code_agent", True)
            return {
                "candidate_id": candidate_id, "goal": goal, "rationale": rationale,
                "code": code, "request": prompt_value,
                "training_system": training_system,
                "training_response": training_response,
            }
        except Exception as exc:
            record["error"] = str(exc)
            if callable(getattr(self.client, "record_validation", None)):
                record["client_call_id"] = self.client.record_validation(
                    "dynamic_code_agent", False, str(exc)
                )
            raise

    def propose(self, goal: str, candidate_id: str, evidence: Dict[str, Any],
                group_mod_id: str = None) -> Dict[str, Any]:
        self._validate_id(candidate_id, "candidate_id")
        prompt_mod_id = group_mod_id or candidate_id
        self._validate_id(prompt_mod_id, "group_mod_id")
        role = "attack" if self.mod_type == "malicious" else "consensus"
        system = (
            f"You design NEW Python {role} code for an authorised local consensus-message "
            "simulator. Use prior measured evidence to change mechanism or control flow, not "
            "merely rename the previous idea."
        )
        request = {
            "task": "write", "goal": goal, "candidate_id": prompt_mod_id,
            "measured_evidence": evidence,
        }
        return self._complete(system, request, goal, candidate_id)

    def revise(self, goal: str, candidate_id: str, parent: Dict[str, Any],
               evidence: Dict[str, Any], group_mod_id: str = None) -> Dict[str, Any]:
        """Replan an executable candidate after seeing its measured evaluation."""
        self._validate_id(candidate_id, "candidate_id")
        prompt_mod_id = group_mod_id or candidate_id
        self._validate_id(prompt_mod_id, "group_mod_id")
        role = "attack" if self.mod_type == "malicious" else "consensus"
        system = (
            f"You revise previously generated Python {role} code for an authorised local "
            "consensus-message simulator. Use the measured evaluation as evidence, then change "
            "the mechanism, timing, message selection, or control flow so the revised code has a "
            "materially different chance of success; do not only rename identifiers."
        )
        request = {
            "task": "revise",
            "goal": goal,
            "candidate_id": prompt_mod_id,
            "parent_candidate_id": parent.get("candidate_id"),
            "parent_rationale": str(parent.get("rationale", ""))[:2000],
            "previous_code": str(parent.get("code", ""))[:12000],
            "measured_evidence": evidence,
        }
        return self._complete(system, request, goal, candidate_id, {"replanning": True})
