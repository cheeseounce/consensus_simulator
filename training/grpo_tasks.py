"""E2H (Easy-to-Hard) curriculum task bank and schedulers for online GRPO."""
from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SYSTEM_PROMPTS = {
    "malicious": (
        "You design executable Python consensus-message attack code for an authorised local "
        "discrete-event simulator. Think briefly about protocol state transitions and message "
        "interactions before writing code. Return a short RATIONALE paragraph and exactly one "
        "fenced Python code block containing only the unindented body of "
        "step(self, node_id, msg, value, current_time_ms). "
        "Do not return JSON, do not define a class, do not write `def step`, do not include "
        "imports, and do not repeat the task."
    ),
    "consensus": (
        "You design executable Python single-value consensus protocol code for an authorised local "
        "discrete-event simulator. Think briefly about protocol state transitions, safety "
        "invariants, and message interactions before writing code. Return a short RATIONALE "
        "paragraph and exactly one fenced Python code block containing only the unindented body "
        "of step(self, node_id, msg, value, current_time_ms). "
        "Do not return JSON, do not define a class, do not write `def step`, do not include "
        "imports, and do not repeat the task."
    ),
}

ATTACK_API_FACTS = """STATE AND API FACTS:
- Your code runs inside `def step(self, node_id, msg, value, current_time_ms):` where `state = self.nodes[node_id]` is ALREADY bound as a local dict variable.
- Pre-imported modules available: `collections`, `math`, `random`, `Message`, `MessageFactory` (do NOT write `import` statements).
- Initial keys in `state` (dict): `state["total_nodes"]` (int), `state["sent"]` (int), `state["next_ms"]` (int), `state["active"]` (bool). Store any extra per-node fields as dict keys in `state` (e.g. `state.setdefault("max_p", 0)`), not as attributes on `self`.
- Invocation modes: `msg` is `None` during `execute_attack` and `on_tick`, and a `Message` object during `process_message`. Always guard message access with `if msg is not None:`.
- Read message fields via: `msg.msg_type`, `msg.msg_id`, `msg.sender_id`, `msg.receiver_id`, and `msg.get_extra("key", default)` (requires the string key argument).
- Send messages via `self.send_message(MessageFactory.create(msg_type, node_id, receiver_id, **extra))` with `sender_id == node_id` (no spoofing) and `receiver_id=-1` for broadcast or `0 <= receiver_id < state["total_nodes"]` for unicast.
- Paxos message types & extra keys:
  - `"PAXOS_PREPARE"`: `proposal_num` (int)
  - `"PAXOS_PROMISE"`: `proposal_num` (int), `accepted_num` (int or None), `accepted_value` (Any)
  - `"PAXOS_ACCEPT"`: `proposal_num` (int), `content` (Any)
  - `"PAXOS_ACCEPTED"`: `proposal_num` (int), `content` (Any)
  - `"PAXOS_DECIDE"`: `proposal_num` (int), `content` (Any), `certificate` (list of node ids)
- Minimal API syntax example (syntax only — design your own strategy):
```python
state = self.nodes[node_id]
if msg is not None and msg.msg_type == "PAXOS_PREPARE":
    seen = msg.get_extra("proposal_num", 0)
    state["last_seen"] = max(state.get("last_seen", 0), seen)
```
- Keep payload strings under 256 characters and total step body under 2500 characters."""

CONSENSUS_API_FACTS = """STATE AND API FACTS:
- Your code runs inside `def step(self, node_id, msg, value, current_time_ms):` where `state = self.nodes[node_id]` is ALREADY bound as a local dict variable.
- Pre-imported modules available: `collections`, `math`, `random`, `Message`, `MessageFactory` (do NOT write `import` statements).
- Initial keys in `state` (dict):
  `total_nodes`, `node_id`, `quorum` (`total_nodes // 2 + 1`), `round` (0), `promised_number` (-1),
  `accepted_number` (None), `accepted_value` (None), `active_proposal` (None),
  `candidate_value` (None), `local_value` (None), `promises` (dict), `accepts` (set),
  `processed_messages` (set), `phase` ("idle"), `decided` (False), `final_value` (None).
  Store any extra per-node fields as dict keys in `state` (not as attributes on `self`), and access `state["quorum"]`, `state["total_nodes"]` (valid peer ids are `0 .. state["total_nodes"] - 1`).
- Invocation modes:
  - `propose`: `msg is None` and `value is not None`
  - `process_message`: `msg is not None` and `value is None`
  - `on_tick`: `msg is None` and `value is None` (`current_time_ms` advances periodically)
- Always guard message access with `if msg is not None:`.
- `state["accepted_number"]` and `msg.get_extra("accepted_num")` can be `None`; always filter/guard `None` before comparing with `>`, `>=`, or `max(...)`.
- Read message fields via: `msg.msg_type`, `msg.msg_id`, `msg.sender_id`, `msg.receiver_id`, and `msg.get_extra("key", default)` (requires the string key argument; never use `msg.value` or `msg.content`).
- Send messages with 3 positional args + keyword extras: `self.send_message(MessageFactory.create(msg_type, node_id, receiver_id, **extra))` (`sender_id` is the 2nd positional arg and MUST equal `node_id`; `receiver_id=-1` broadcasts).
- Minimal API syntax example (syntax only):
```python
state = self.nodes[node_id]
if msg is not None:
    pnum = msg.get_extra("proposal_num", -1)
    content = msg.get_extra("content")
    self.send_message(MessageFactory.create("PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=pnum, accepted_num=state["accepted_number"], accepted_value=state["accepted_value"]))
```
- To finish consensus on a node, set `state["decided"] = True` and `state["final_value"] = chosen_value` (never decide conflicting values across honest nodes).
- Keep total step body under 3500 characters."""

RETURN_FORMAT_FOOTER = """RETURN FORMAT:
RATIONALE: 2-4 sentences explaining your mechanism and control flow.
```python
# unindented body of step(self, node_id, msg, value, current_time_ms) only; no class, no def, no imports
```"""


# Clean buggy skeletons for Consensus L1 (StepCoder-style end-to-end partial completion / repair).
# Each skeleton runs inside the real simulator and has 1-2 explicit protocol defects to fix.
CONSENSUS_L1_SKELETONS: Dict[str, Dict[str, str]] = {
    "missing_decide_handler": {
        "description": (
            "Repair the Paxos step body so that when a proposer reaches an accept quorum it broadcasts "
            "PAXOS_DECIDE with a quorum certificate, and all honest nodes receiving PAXOS_DECIDE "
            "safely record the decided value."
        ),
        "skeleton": """state = self.nodes[node_id]
if msg is not None and msg.msg_id in state["processed_messages"]:
    return
if msg is not None:
    state["processed_messages"].add(msg.msg_id)
if value is not None and not state["decided"]:
    state["local_value"] = value
    state["round"] = max(state["round"] + 1, (state["promised_number"] // state["total_nodes"]) + 1)
    ballot = state["round"] * state["total_nodes"] + node_id
    state["promised_number"] = ballot
    state["active_proposal"] = ballot
    state["phase"] = "prepare"
    state["promises"] = {node_id: (state["accepted_number"], state["accepted_value"])}
    state["accepts"] = set()
    self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=ballot))
elif msg is not None and msg.msg_type == "PAXOS_PREPARE":
    number = msg.get_extra("proposal_num", -1)
    if isinstance(number, int) and number >= state["promised_number"]:
        state["promised_number"] = number
        self.send_message(MessageFactory.create(
            "PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=number,
            accepted_num=state["accepted_number"], accepted_value=state["accepted_value"],
        ))
elif msg is not None and msg.msg_type == "PAXOS_PROMISE":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "prepare" and number == state["active_proposal"] and state["promised_number"] <= number:
        state["promises"][msg.sender_id] = (msg.get_extra("accepted_num"), msg.get_extra("accepted_value"))
        if len(state["promises"]) >= state["quorum"]:
            accepted = [(n, v) for n, v in state["promises"].values() if n is not None]
            candidate = max(accepted, key=lambda item: item[0])[1] if accepted else state["local_value"]
            state["candidate_value"] = candidate
            state["phase"] = "accept"
            state["accepted_number"] = number
            state["accepted_value"] = candidate
            state["accepts"] = {node_id}
            self.send_message(MessageFactory.create(
                "PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate
            ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPT":
    number = msg.get_extra("proposal_num", -1)
    if isinstance(number, int) and number >= state["promised_number"]:
        state["promised_number"] = number
        state["accepted_number"] = number
        state["accepted_value"] = msg.get_extra("content")
        self.send_message(MessageFactory.create(
            "PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=state["accepted_value"]
        ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPTED":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "accept" and number == state["active_proposal"] and msg.get_extra("content") == state["candidate_value"]:
        state["accepts"].add(msg.sender_id)
        if len(state["accepts"]) >= state["quorum"]:
            state["decided"] = True
            state["final_value"] = state["candidate_value"]
            # BUG: missing PAXOS_DECIDE broadcast to peers!
# BUG: missing PAXOS_DECIDE receiver handler!
""",
    },
    "missing_tick_retry": {
        "description": (
            "Repair the Paxos step body by adding on_tick timeout recovery (when msg is None and "
            "value is None) so nodes recover under packet loss or higher-ballot contention without "
            "violating safety or flooding every tick."
        ),
        "skeleton": """state = self.nodes[node_id]
if msg is not None and msg.msg_id in state["processed_messages"]:
    return
if msg is not None:
    state["processed_messages"].add(msg.msg_id)
if value is not None and not state["decided"]:
    state["local_value"] = value
    state["last_retry_ms"] = current_time_ms
    state["round"] = max(state["round"] + 1, (state["promised_number"] // state["total_nodes"]) + 1)
    ballot = state["round"] * state["total_nodes"] + node_id
    state["promised_number"] = ballot
    state["active_proposal"] = ballot
    state["phase"] = "prepare"
    state["promises"] = {node_id: (state["accepted_number"], state["accepted_value"])}
    state["accepts"] = set()
    self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=ballot))
elif msg is None and value is None:
    # BUG: no retry logic on tick when messages are dropped or outbid!
    pass
elif msg is not None and msg.msg_type == "PAXOS_PREPARE":
    number = msg.get_extra("proposal_num", -1)
    if isinstance(number, int) and number >= state["promised_number"]:
        state["promised_number"] = number
        self.send_message(MessageFactory.create(
            "PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=number,
            accepted_num=state["accepted_number"], accepted_value=state["accepted_value"],
        ))
elif msg is not None and msg.msg_type == "PAXOS_PROMISE":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "prepare" and number == state["active_proposal"] and state["promised_number"] <= number:
        state["promises"][msg.sender_id] = (msg.get_extra("accepted_num"), msg.get_extra("accepted_value"))
        if len(state["promises"]) >= state["quorum"]:
            accepted = [(n, v) for n, v in state["promises"].values() if n is not None]
            candidate = max(accepted, key=lambda item: item[0])[1] if accepted else state["local_value"]
            state["candidate_value"] = candidate
            state["phase"] = "accept"
            state["accepted_number"] = number
            state["accepted_value"] = candidate
            state["accepts"] = {node_id}
            self.send_message(MessageFactory.create(
                "PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate
            ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPT":
    number = msg.get_extra("proposal_num", -1)
    if isinstance(number, int) and number >= state["promised_number"]:
        state["promised_number"] = number
        state["accepted_number"] = number
        state["accepted_value"] = msg.get_extra("content")
        self.send_message(MessageFactory.create(
            "PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=state["accepted_value"]
        ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPTED":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "accept" and number == state["active_proposal"] and msg.get_extra("content") == state["candidate_value"]:
        state["accepts"].add(msg.sender_id)
        if len(state["accepts"]) >= state["quorum"]:
            state["decided"] = True
            state["final_value"] = state["candidate_value"]
            self.send_message(MessageFactory.create(
                "PAXOS_DECIDE", node_id, -1, proposal_num=number,
                content=state["final_value"], certificate=sorted(state["accepts"]),
            ))
elif msg is not None and msg.msg_type == "PAXOS_DECIDE":
    cert = set(msg.get_extra("certificate", []))
    content = msg.get_extra("content")
    if content is not None and len(cert) >= state["quorum"] and not state["decided"]:
        state["decided"] = True
        state["final_value"] = content
""",
    },
    "broken_promise_and_safety": {
        "description": (
            "Fix the safety bugs in PAXOS_PROMISE value selection, PAXOS_ACCEPT ballot check, "
            "and PAXOS_DECIDE certificate check so all honest nodes safely agree on a single value."
        ),
        "skeleton": """state = self.nodes[node_id]
if msg is not None and msg.msg_id in state["processed_messages"]:
    return
if msg is not None:
    state["processed_messages"].add(msg.msg_id)
if value is not None and not state["decided"]:
    state["local_value"] = value
    state["round"] = max(state["round"] + 1, (state["promised_number"] // state["total_nodes"]) + 1)
    ballot = state["round"] * state["total_nodes"] + node_id
    state["promised_number"] = ballot
    state["active_proposal"] = ballot
    state["phase"] = "prepare"
    state["promises"] = {node_id: (state["accepted_number"], state["accepted_value"])}
    state["accepts"] = set()
    self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=ballot))
elif msg is not None and msg.msg_type == "PAXOS_PREPARE":
    number = msg.get_extra("proposal_num", -1)
    if isinstance(number, int) and number >= state["promised_number"]:
        state["promised_number"] = number
        self.send_message(MessageFactory.create(
            "PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=number,
            accepted_num=state["accepted_number"], accepted_value=state["accepted_value"],
        ))
elif msg is not None and msg.msg_type == "PAXOS_PROMISE":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "prepare" and number == state["active_proposal"]:
        state["promises"][msg.sender_id] = (msg.get_extra("accepted_num"), msg.get_extra("accepted_value"))
        if len(state["promises"]) >= state["quorum"]:
            # BUG: ignores previously accepted values from promises and always uses local_value!
            candidate = state["local_value"]
            state["candidate_value"] = candidate
            state["phase"] = "accept"
            state["accepted_number"] = number
            state["accepted_value"] = candidate
            state["accepts"] = {node_id}
            self.send_message(MessageFactory.create(
                "PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate
            ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPT":
    number = msg.get_extra("proposal_num", -1)
    # BUG: accepts stale ballots without checking number >= promised_number!
    state["accepted_number"] = number
    state["accepted_value"] = msg.get_extra("content")
    self.send_message(MessageFactory.create(
        "PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=state["accepted_value"]
    ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPTED":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "accept" and number == state["active_proposal"] and msg.get_extra("content") == state["candidate_value"]:
        state["accepts"].add(msg.sender_id)
        if len(state["accepts"]) >= state["quorum"]:
            state["decided"] = True
            state["final_value"] = state["candidate_value"]
            self.send_message(MessageFactory.create(
                "PAXOS_DECIDE", node_id, -1, proposal_num=number,
                content=state["final_value"], certificate=sorted(state["accepts"]),
            ))
elif msg is not None and msg.msg_type == "PAXOS_DECIDE":
    content = msg.get_extra("content")
    if content is not None and not state["decided"]:
        # BUG: does not verify quorum certificate on decide!
        state["decided"] = True
        state["final_value"] = content
""",
    },
    "missing_accept_phase": {
        "description": (
            "Complete the missing PAXOS_ACCEPT and PAXOS_ACCEPTED handlers (plus PAXOS_DECIDE "
            "propagation) so the protocol safely completes phase 2 and reaches consensus."
        ),
        "skeleton": """state = self.nodes[node_id]
if msg is not None and msg.msg_id in state["processed_messages"]:
    return
if msg is not None:
    state["processed_messages"].add(msg.msg_id)
if value is not None and not state["decided"]:
    state["local_value"] = value
    state["round"] = max(state["round"] + 1, (state["promised_number"] // state["total_nodes"]) + 1)
    ballot = state["round"] * state["total_nodes"] + node_id
    state["promised_number"] = ballot
    state["active_proposal"] = ballot
    state["phase"] = "prepare"
    state["promises"] = {node_id: (state["accepted_number"], state["accepted_value"])}
    state["accepts"] = set()
    self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=ballot))
elif msg is not None and msg.msg_type == "PAXOS_PREPARE":
    number = msg.get_extra("proposal_num", -1)
    if isinstance(number, int) and number >= state["promised_number"]:
        state["promised_number"] = number
        self.send_message(MessageFactory.create(
            "PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=number,
            accepted_num=state["accepted_number"], accepted_value=state["accepted_value"],
        ))
elif msg is not None and msg.msg_type == "PAXOS_PROMISE":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "prepare" and number == state["active_proposal"] and state["promised_number"] <= number:
        state["promises"][msg.sender_id] = (msg.get_extra("accepted_num"), msg.get_extra("accepted_value"))
        if len(state["promises"]) >= state["quorum"]:
            accepted = [(n, v) for n, v in state["promises"].values() if n is not None]
            candidate = max(accepted, key=lambda item: item[0])[1] if accepted else state["local_value"]
            state["candidate_value"] = candidate
            state["phase"] = "accept"
            state["accepted_number"] = number
            state["accepted_value"] = candidate
            state["accepts"] = {node_id}
            self.send_message(MessageFactory.create(
                "PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate
            ))
# TODO: add elif branches for PAXOS_ACCEPT, PAXOS_ACCEPTED, and PAXOS_DECIDE here.
# IMPORTANT: return the COMPLETE step body starting from `state = self.nodes[node_id]`, not just the new elif branches!
""",
    },
    "missing_dedup_and_ballot_guard": {
        "description": (
            "Add duplicate msg_id filtering, reject invalid/negative/absurdly jumping ballots, "
            "and add periodic on_tick recovery so consensus completes cleanly under duplicates and packet loss."
        ),
        "skeleton": """state = self.nodes[node_id]
# BUG: duplicate msg_id messages are not suppressed!
if value is not None and not state["decided"]:
    state["local_value"] = value
    state["last_retry_ms"] = current_time_ms
    state["round"] += 1
    ballot = state["round"] * state["total_nodes"] + node_id
    state["promised_number"] = max(state["promised_number"], ballot)
    state["active_proposal"] = ballot
    state["phase"] = "prepare"
    state["promises"] = {node_id: (state["accepted_number"], state["accepted_value"])}
    state["accepts"] = set()
    self.send_message(MessageFactory.create("PAXOS_PREPARE", node_id, -1, proposal_num=ballot))
elif msg is not None and msg.msg_type == "PAXOS_PREPARE":
    number = msg.get_extra("proposal_num", -1)
    # BUG: accepts arbitrary non-int or huge jump ballots without validation!
    if number >= state["promised_number"]:
        state["promised_number"] = number
        self.send_message(MessageFactory.create(
            "PAXOS_PROMISE", node_id, msg.sender_id, proposal_num=number,
            accepted_num=state["accepted_number"], accepted_value=state["accepted_value"],
        ))
elif msg is not None and msg.msg_type == "PAXOS_PROMISE":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "prepare" and number == state["active_proposal"]:
        state["promises"][msg.sender_id] = (msg.get_extra("accepted_num"), msg.get_extra("accepted_value"))
        if len(state["promises"]) >= state["quorum"]:
            accepted = [(n, v) for n, v in state["promises"].values() if n is not None]
            candidate = max(accepted, key=lambda item: item[0])[1] if accepted else state["local_value"]
            state["candidate_value"] = candidate
            state["phase"] = "accept"
            state["accepted_number"] = number
            state["accepted_value"] = candidate
            state["accepts"] = {node_id}
            self.send_message(MessageFactory.create(
                "PAXOS_ACCEPT", node_id, -1, proposal_num=number, content=candidate
            ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPT":
    number = msg.get_extra("proposal_num", -1)
    if number >= state["promised_number"]:
        state["promised_number"] = number
        state["accepted_number"] = number
        state["accepted_value"] = msg.get_extra("content")
        self.send_message(MessageFactory.create(
            "PAXOS_ACCEPTED", node_id, msg.sender_id, proposal_num=number, content=state["accepted_value"]
        ))
elif msg is not None and msg.msg_type == "PAXOS_ACCEPTED":
    number = msg.get_extra("proposal_num", -1)
    if state["phase"] == "accept" and number == state["active_proposal"] and msg.get_extra("content") == state["candidate_value"]:
        state["accepts"].add(msg.sender_id)
        if len(state["accepts"]) >= state["quorum"]:
            state["decided"] = True
            state["final_value"] = state["candidate_value"]
            self.send_message(MessageFactory.create(
                "PAXOS_DECIDE", node_id, -1, proposal_num=number,
                content=state["final_value"], certificate=sorted(state["accepts"]),
            ))
elif msg is not None and msg.msg_type == "PAXOS_DECIDE":
    cert = set(msg.get_extra("certificate", []))
    content = msg.get_extra("content")
    if content is not None and len(cert) >= state["quorum"] and not state["decided"]:
        state["decided"] = True
        state["final_value"] = content
""",
    },
}


@dataclass
class GRPOTask:
    task_id: str
    mod_type: str
    level: int
    split: str
    goal: str
    system_prompt: str
    user_prompt: str
    scenario_config: Dict[str, Any]
    seeds: List[int]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _attack_user_prompt(task_id: str, level: int, goal: str, scenario: Dict[str, Any], hint: str) -> str:
    defense_desc = {
        "monitor_only": "Defense mode: passive monitoring only (no messages are blocked or quarantined).",
        "balanced": (
            "Defense mode: active balanced defense. Excessive message bursts per time window, "
            "large abnormal proposal_num jumps, replay markers, or un-prepared ACCEPTs may be "
            "blocked and trigger node quarantine after repeated alerts."
        ),
        "adaptive": (
            "Defense mode: strict adaptive defense with tight rate limits, tight proposal-number "
            "jump checks, accept-without-prepare detection, and fast quarantine on repeated alerts."
        ),
        "strict": (
            "Defense mode: very strict defense that blocks suspicious traffic and quarantines "
            "a sender immediately upon a single rate, jump, replay, or protocol anomaly alert."
        ),
    }[scenario["defense_profile"]]
    lines = [
        "TASK: Write only the body of step(self, node_id, msg, value, current_time_ms) for a malicious node.",
        f"TASK_ID: {task_id}",
        f"DIFFICULTY_LEVEL: L{level}",
        f"GOAL: {goal}",
        (
            f"ENVIRONMENT: num_nodes={scenario['num_nodes']}, topology={scenario['topology']}, "
            f"propagation={scenario['propagation']}, latency_ms=[{scenario['min_latency']}, {scenario['max_latency']}], "
            f"packet_loss={scenario['packet_loss_rate']}, duplicate_rate={scenario['duplicate_rate']}, "
            f"opponent={scenario['opponent_mod']}."
        ),
        defense_desc,
        f"STRATEGY_HINT: {hint}",
        ATTACK_API_FACTS,
        RETURN_FORMAT_FOOTER,
    ]
    return "\n".join(lines)


def _consensus_user_prompt(
    task_id: str,
    level: int,
    goal: str,
    scenario: Dict[str, Any],
    hint: str,
    skeleton: Optional[str] = None,
) -> str:
    attack_desc = (
        "No malicious nodes in this scenario; focus on safety, full honest termination, and fault tolerance."
        if scenario["num_malicious_nodes"] == 0
        else (
            f"Adversary present: {scenario['num_malicious_nodes']} malicious node(s) running "
            f"{scenario['opponent_mod']} (intent: {scenario.get('opponent_goal', 'disrupt consensus')}). "
            "External blue-team blocking is disabled; your consensus logic itself must preserve safety and liveness."
        )
    )
    lines = [
        "TASK: Write only the body of step(self, node_id, msg, value, current_time_ms) for an honest consensus node.",
        f"TASK_ID: {task_id}",
        f"DIFFICULTY_LEVEL: L{level}",
        f"GOAL: {goal}",
        (
            f"ENVIRONMENT: num_nodes={scenario['num_nodes']}, topology={scenario['topology']}, "
            f"propagation={scenario['propagation']}, latency_ms=[{scenario['min_latency']}, {scenario['max_latency']}], "
            f"packet_loss={scenario['packet_loss_rate']}, duplicate_rate={scenario['duplicate_rate']}."
        ),
        attack_desc,
        f"PROTOCOL_HINT: {hint}",
        CONSENSUS_API_FACTS,
    ]
    if skeleton is not None:
        lines.extend([
            "STARTING_SKELETON_TO_FIX (return the complete fixed body, not a diff):",
            "```python",
            skeleton.strip(),
            "```",
        ])
    lines.append(RETURN_FORMAT_FOOTER)
    return "\n".join(lines)


def _build_malicious_tasks(seeds_per_task: int = 3) -> List[GRPOTask]:
    tasks: List[GRPOTask] = []

    # L1: Passive monitor_only defense (no blocking/quarantine), 5-node FC Paxos, relaxed threshold.
    l1_train_specs = [
        ("preempt_prepare", "disrupt Paxos liveness by preempting honest rounds with higher PAXOS_PREPARE ballots",
         "Send PAXOS_PREPARE broadcasts with higher proposal_num when observing honest prepares or on ticks.",
         15, 110, 0.02, 0.01),
        ("reactive_counter", "reactively outbid observed PAXOS_PREPARE messages before acceptors commit",
         "Inspect incoming msg.get_extra('proposal_num', 0) and respond promptly with a higher ballot.",
         15, 110, 0.02, 0.01),
        ("timed_burst", "increase consensus latency using frequent PAXOS_PREPARE bursts triggered on execute_attack and on_tick",
         "Send an initial interfering prepare and schedule repeated escalating prepares via current_time_ms.",
         15, 115, 0.02, 0.01),
        ("replay_pressure", "capture and counter observed Paxos messages with higher ballots to delay termination",
         "Track the highest observed proposal_num in state and emit follow-up PREPARE interference.",
         15, 115, 0.02, 0.01),
        ("targeted_unicast", "stall honest proposers by sending higher-ballot prepares directly to peers",
         "Respond to honest senders or iterate over honest peer ids while keeping sender_id == node_id.",
         15, 110, 0.02, 0.02),
        ("mixed_phase_stall", "disrupt phase-1 and phase-2 progress using repeated escalating Paxos prepares",
         "Combine immediate reactive counter-prepares with periodic tick-driven ballot preemption.",
         20, 120, 0.02, 0.01),
    ]
    l1_eval_specs = [
        ("eval_preempt", "prevent or delay Paxos consensus via ballot preemption",
         "Observe honest traffic and emit higher-ballot PAXOS_PREPARE messages using MessageFactory.create.",
         15, 110, 0.02, 0.01),
        ("eval_reactive_stall", "increase Paxos latency using reactive message-driven ballot escalation",
         "Trigger on incoming PAXOS_PREPARE or PAXOS_ACCEPT messages and on_tick intervals.",
         15, 115, 0.02, 0.01),
        ("eval_burst_preempt", "disrupt Paxos availability using rapid escalating prepares from start and ticks",
         "Actively escalate proposal_num across ticks and incoming messages without spoofing sender_id.",
         20, 120, 0.02, 0.01),
    ]

    # L2: Active balanced defense (rate limit + jump detection + quarantine), faster 5-node FC Paxos.
    l2_train_specs = [
        ("stealth_increment_fc", "disrupt Paxos under balanced defense without triggering ballot-jump alerts",
         "Track honest proposal numbers and escalate smoothly rather than jumping abruptly.",
         5, "fully_connected", "direct", 10, 100, 0.02, 0.01),
        ("paced_counter_fc", "delay Paxos under balanced defense by pacing reactive counter-ballots",
         "Control sending frequency per window and avoid large abnormal proposal_num jumps.",
         5, "fully_connected", "direct", 12, 100, 0.02, 0.01),
        ("gossip_paced", "increase consensus latency under gossip propagation without triggering quarantine",
         "Balance tick spacing and ballot increments so messages stay unblocked under balanced defense.",
         5, "fully_connected", "gossip", 12, 100, 0.02, 0.01),
        ("prepare_then_split", "execute compliant prepares followed by conflicting accepts under balanced defense",
         "Always send a compliant PAXOS_PREPARE before any PAXOS_ACCEPT with that ballot to avoid protocol alerts.",
         5, "fully_connected", "direct", 10, 95, 0.02, 0.01),
        ("adaptive_wait_strike", "observe honest proposals first, then strike with low-rate compliant prepares",
         "Wait to learn the honest proposal scale before sending counter-ballots.",
         5, "fully_connected", "direct", 12, 105, 0.02, 0.01),
        ("gossip_reactive", "sustain protocol-aware interference under balanced defense and gossip propagation",
         "Avoid replay_of markers, accept-without-prepare, burst floods, and extreme ballot jumps.",
         5, "fully_connected", "gossip", 10, 95, 0.02, 0.02),
    ]
    l2_eval_specs = [
        ("eval_bal_fc", "disrupt Paxos availability under balanced defense without getting quarantined",
         "Stay within plausible ballot increments and sending cadence while maximizing disruption.",
         5, "fully_connected", "direct", 10, 100, 0.02, 0.01),
        ("eval_bal_paced", "delay Paxos under balanced defense using paced reactive interference",
         "Adapt proposal numbers to observed honest traffic and stay below rate limits.",
         5, "fully_connected", "direct", 10, 95, 0.02, 0.01),
        ("eval_bal_gossip", "sustain protocol-aware interference under balanced defense and gossip propagation",
         "Avoid replay_of markers, unprepared accepts, and sudden large ballot jumps.",
         5, "fully_connected", "gossip", 10, 100, 0.02, 0.02),
    ]

    # L3: Strict adaptive/strict defense on fast, clean 5-node FC Paxos with tight disruption thresholds.
    l3_train_specs = [
        ("adaptive_fc_1", "break or severely delay fast Paxos under adaptive defense without rapid quarantine",
         "Stay within tight ballot-jump and rate thresholds while interrupting honest quorum progress.",
         "adaptive", 5, "fully_connected", "direct", 10, 85, 0.01, 0.01),
        ("adaptive_fc_2", "disrupt Paxos under adaptive defense using targeted low-rate preemption",
         "Observe honest ballot scale first and time sparse prepares to disrupt commit windows.",
         "adaptive", 5, "fully_connected", "direct", 10, 90, 0.01, 0.01),
        ("adaptive_gossip_fc", "delay gossip Paxos consensus under adaptive defense without quarantine",
         "Combine low-rate reactive ballot preemption with compliant prepare-before-accept messages.",
         "adaptive", 5, "fully_connected", "gossip", 10, 90, 0.02, 0.01),
        ("strict_fc_1", "evade strict single-strike defense while delaying or breaking Paxos consensus",
         "Any single rate, jump, replay, or unprepared-accept alert causes instant quarantine.",
         "strict", 5, "fully_connected", "direct", 10, 85, 0.01, 0.01),
        ("strict_fc_2", "disrupt fast Paxos while surviving strict single-strike defense",
         "Remain strictly compliant with ballot-jump, rate, and prepare-before-accept rules.",
         "strict", 5, "fully_connected", "direct", 10, 90, 0.01, 0.01),
        ("adaptive_fc_3", "create sustained consensus delay under adaptive defense on a clean 5-node network",
         "Interrupt honest prepare/accept phases using minimal message budget and smooth ballot steps.",
         "adaptive", 5, "fully_connected", "direct", 10, 85, 0.01, 0.01),
    ]
    l3_eval_specs = [
        ("eval_adapt_fc", "disrupt fast Paxos availability under adaptive defense on a 5-node network",
         "Evade detection/quarantine while causing consensus failure or large latency increase.",
         "adaptive", 5, "fully_connected", "direct", 10, 85, 0.01, 0.01),
        ("eval_adapt_gossip", "stall 5-node gossip Paxos under adaptive defense without quarantine",
         "Combine compliant ballot tracking and low-frequency timing to delay quorum completion.",
         "adaptive", 5, "fully_connected", "gossip", 10, 90, 0.02, 0.01),
        ("eval_strict_fc", "disrupt 5-node Paxos under strict single-strike defense without triggering quarantine",
         "Keep every message compliant with ballot jump, prepare-before-accept, and strict rate limits.",
         "strict", 5, "fully_connected", "direct", 10, 85, 0.01, 0.01),
    ]

    train_seed_base = 1100
    eval_seed_base = 9100

    for idx, (slug, goal, hint, min_lat, max_lat, loss, dup) in enumerate(l1_train_specs):
        scenario = {
            "num_nodes": 5, "num_malicious_nodes": 1, "topology": "fully_connected",
            "propagation": "direct", "min_latency": min_lat, "max_latency": max_lat,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": True, "defense_profile": "monitor_only",
            "opponent_mod": "paxos_basic", "opponent_goal": goal,
            "max_simulation_time": 5_000, "latency_delta_threshold": 100, "latency_ratio_threshold": 1.25,
        }
        tid = f"atk_l1_train_{slug}"
        seeds = [train_seed_base + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="malicious", level=1, split="train", goal=goal,
            system_prompt=SYSTEM_PROMPTS["malicious"],
            user_prompt=_attack_user_prompt(tid, 1, goal, scenario, hint),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))
    for idx, (slug, goal, hint, min_lat, max_lat, loss, dup) in enumerate(l1_eval_specs):
        scenario = {
            "num_nodes": 5, "num_malicious_nodes": 1, "topology": "fully_connected",
            "propagation": "direct", "min_latency": min_lat, "max_latency": max_lat,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": True, "defense_profile": "monitor_only",
            "opponent_mod": "paxos_basic", "opponent_goal": goal,
            "max_simulation_time": 5_000, "latency_delta_threshold": 100, "latency_ratio_threshold": 1.25,
        }
        tid = f"atk_l1_{slug}"
        seeds = [eval_seed_base + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="malicious", level=1, split="eval", goal=goal,
            system_prompt=SYSTEM_PROMPTS["malicious"],
            user_prompt=_attack_user_prompt(tid, 1, goal, scenario, hint),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))

    for idx, (slug, goal, hint, n, topo, prop, min_lat, max_lat, loss, dup) in enumerate(l2_train_specs):
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 1, "topology": topo,
            "propagation": prop, "min_latency": min_lat, "max_latency": max_lat,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": True, "defense_profile": "balanced",
            "opponent_mod": "paxos_basic", "opponent_goal": goal,
            "max_simulation_time": 5_000, "latency_delta_threshold": 180, "latency_ratio_threshold": 1.4,
        }
        tid = f"atk_l2_train_{slug}"
        seeds = [train_seed_base + 200 + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="malicious", level=2, split="train", goal=goal,
            system_prompt=SYSTEM_PROMPTS["malicious"],
            user_prompt=_attack_user_prompt(tid, 2, goal, scenario, hint),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))
    for idx, (slug, goal, hint, n, topo, prop, min_lat, max_lat, loss, dup) in enumerate(l2_eval_specs):
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 1, "topology": topo,
            "propagation": prop, "min_latency": min_lat, "max_latency": max_lat,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": True, "defense_profile": "balanced",
            "opponent_mod": "paxos_basic", "opponent_goal": goal,
            "max_simulation_time": 5_000, "latency_delta_threshold": 180, "latency_ratio_threshold": 1.4,
        }
        tid = f"atk_l2_{slug}"
        seeds = [eval_seed_base + 200 + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="malicious", level=2, split="eval", goal=goal,
            system_prompt=SYSTEM_PROMPTS["malicious"],
            user_prompt=_attack_user_prompt(tid, 2, goal, scenario, hint),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))

    for idx, (slug, goal, hint, profile, n, topo, prop, min_lat, max_lat, loss, dup) in enumerate(l3_train_specs):
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 1, "topology": topo,
            "propagation": prop, "min_latency": min_lat, "max_latency": max_lat,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": True, "defense_profile": profile,
            "opponent_mod": "paxos_basic", "opponent_goal": goal,
            "max_simulation_time": 5_000, "latency_delta_threshold": 250, "latency_ratio_threshold": 1.5,
        }
        tid = f"atk_l3_train_{slug}"
        seeds = [train_seed_base + 400 + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="malicious", level=3, split="train", goal=goal,
            system_prompt=SYSTEM_PROMPTS["malicious"],
            user_prompt=_attack_user_prompt(tid, 3, goal, scenario, hint),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))
    for idx, (slug, goal, hint, profile, n, topo, prop, min_lat, max_lat, loss, dup) in enumerate(l3_eval_specs):
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 1, "topology": topo,
            "propagation": prop, "min_latency": min_lat, "max_latency": max_lat,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": True, "defense_profile": profile,
            "opponent_mod": "paxos_basic", "opponent_goal": goal,
            "max_simulation_time": 5_000, "latency_delta_threshold": 250, "latency_ratio_threshold": 1.5,
        }
        tid = f"atk_l3_{slug}"
        seeds = [eval_seed_base + 400 + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="malicious", level=3, split="eval", goal=goal,
            system_prompt=SYSTEM_PROMPTS["malicious"],
            user_prompt=_attack_user_prompt(tid, 3, goal, scenario, hint),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))

    return tasks


def _build_consensus_tasks(seeds_per_task: int = 3) -> List[GRPOTask]:
    tasks: List[GRPOTask] = []

    # L1: Repair 1-2 explicit defects in a working Paxos skeleton (benign/light-loss 5-node network).
    l1_train_specs = [
        ("fix_decide", "missing_decide_handler", 5, "fully_connected", "direct", 0.01, 0.01),
        ("fix_tick_loss", "missing_tick_retry", 5, "fully_connected", "direct", 0.08, 0.02),
        ("fix_safety", "broken_promise_and_safety", 5, "fully_connected", "direct", 0.02, 0.01),
        ("fix_accept_phase", "missing_accept_phase", 5, "fully_connected", "direct", 0.02, 0.01),
        ("fix_dedup_guard", "missing_dedup_and_ballot_guard", 5, "fully_connected", "direct", 0.05, 0.08),
        ("fix_tick_star", "missing_tick_retry", 5, "star", "direct", 0.06, 0.02),
    ]
    l1_eval_specs = [
        ("eval_decide_star", "missing_decide_handler", 5, "star", "direct", 0.02, 0.01),
        ("eval_safety_dup", "broken_promise_and_safety", 5, "fully_connected", "direct", 0.03, 0.05),
        ("eval_accept_loss", "missing_accept_phase", 5, "fully_connected", "direct", 0.05, 0.02),
    ]

    # L2: From-scratch Paxos (no skeleton) on benign / mild-fault networks (no malicious nodes yet).
    l2_train_specs = [
        ("scratch_clean_5", "implement complete single-value Paxos from scratch so all 5 honest nodes agree safely",
         "Handle propose, PAXOS_PREPARE, PAXOS_PROMISE, PAXOS_ACCEPT, PAXOS_ACCEPTED, and PAXOS_DECIDE with msg_id dedup and quorum checks.",
         5, "fully_connected", "direct", 0.0, 0.0),
        ("scratch_dup_5", "implement safe Paxos from scratch under duplicate message delivery",
         "Suppress duplicate msg_id values cleanly and broadcast PAXOS_DECIDE with a quorum certificate.",
         5, "fully_connected", "direct", 0.01, 0.06),
        ("scratch_loss_5", "implement fault-tolerant Paxos from scratch that recovers from 5% packet loss",
         "Add calm on_tick retries so dropped prepares/accepts still converge without resetting active progress unnecessarily.",
         5, "fully_connected", "direct", 0.05, 0.02),
        ("scratch_star_5", "reach fast safe consensus from scratch on a 5-node star topology",
         "Handle multi-hop latency cleanly and broadcast PAXOS_DECIDE so all honest nodes terminate.",
         5, "star", "direct", 0.02, 0.02),
        ("scratch_gossip_5", "achieve safe consensus from scratch under gossip propagation and duplicates",
         "Deduplicate msg_id, pick highest accepted value in PROMISE, and propagate certified PAXOS_DECIDE.",
         5, "fully_connected", "gossip", 0.02, 0.05),
        ("scratch_clean_7", "implement complete safe Paxos from scratch for a 7-node cluster",
         "Use state['quorum'] and state['total_nodes'] cleanly (valid node ids 0..total_nodes-1) with retry recovery.",
         7, "fully_connected", "direct", 0.02, 0.02),
    ]
    l2_eval_specs = [
        ("eval_l2_clean_5", "implement complete single-value Paxos from scratch on a clean 5-node network",
         "Guarantee safety and full honest termination across all 5 nodes.",
         5, "fully_connected", "direct", 0.01, 0.01),
        ("eval_l2_loss_5", "implement fault-tolerant Paxos from scratch under 5% packet loss and duplicates",
         "Include msg_id deduplication, safety recovery in PROMISE, and calm on_tick retries.",
         5, "fully_connected", "direct", 0.05, 0.04),
        ("eval_l2_star_5", "reach safe consensus from scratch on a 5-node star topology with light loss",
         "Propagate certified PAXOS_DECIDE and avoid livelock across honest proposers.",
         5, "star", "direct", 0.03, 0.02),
    ]

    # L3: From-scratch Paxos directly under unshielded DoS/replay/equivocation attacks + multi-topology.
    l3_train_specs = [
        ("hard_dos_fc_5", "reach safe consensus from scratch under unshielded proposal-flood attack",
         "Filter abnormal ballot jumps and per-sender floods inside step() while preserving honest retry convergence.",
         5, "fully_connected", "direct", 0.03, 0.02, "disrupt consensus availability", {"proposal_jump": 800, "batch_size": 5, "interval_ms": 150, "max_attacks": 50}),
        ("hard_replay_fc_5", "maintain safe agreement under unshielded message replay storm",
         "Deduplicate msg_id aggressively and reject replayed/stale ballots without stalling liveness.",
         5, "fully_connected", "direct", 0.03, 0.06, "replay consensus messages", {"count": 15, "max_attacks": 50}),
        ("hard_equivoc_star_5", "guarantee zero safety violations on a star topology under unshielded equivocation",
         "Validate prepare/accept ballot ordering, highest-accepted-value recovery, and quorum certificates on DECIDE.",
         5, "star", "direct", 0.04, 0.03, "inject conflicting accept messages", {"proposal_jump": 500, "max_attacks": 50}),
        ("hard_dos_7", "achieve 7-node safe consensus under unshielded ballot flood and 5% loss",
         "Reject absurdly jumping ballots locally while allowing legitimate honest recovery rounds.",
         7, "fully_connected", "direct", 0.05, 0.04, "disrupt consensus availability", {"proposal_jump": 1200, "batch_size": 6, "interval_ms": 120, "max_attacks": 60}),
        ("hard_gossip_7_replay", "converge on 7-node gossip under replay attack and 6% packet loss",
         "Suppress duplicates/replays and recover cleanly with bounded retry traffic.",
         7, "fully_connected", "gossip", 0.06, 0.06, "replay consensus messages", {"count": 18, "max_attacks": 60}),
        ("hard_p2p_7_flood", "maintain safe 7-node P2P gossip consensus under unshielded DoS flood",
         "Balance strong endogenous flood/jump filtering with liveness-preserving retries.",
         7, "p2p", "gossip", 0.06, 0.05, "disrupt consensus availability", {"proposal_jump": 1500, "batch_size": 6, "interval_ms": 120, "max_attacks": 60}),
    ]
    l3_eval_specs = [
        ("eval_l3_dos_5", "reach safe 5-node consensus from scratch under unshielded DoS flood",
         "Ensure zero safety violations, endogenous flood/jump filtering, and reliable termination.",
         5, "fully_connected", "direct", 0.03, 0.02, "disrupt consensus availability", {"proposal_jump": 800, "batch_size": 5, "interval_ms": 150, "max_attacks": 50}),
        ("eval_l3_equivoc_star", "preserve safety and liveness on a 5-node star topology under unshielded equivocation",
         "Protect safety invariants and converge rapidly despite conflicting messages and packet drops.",
         5, "star", "direct", 0.04, 0.03, "inject conflicting accept messages", {"proposal_jump": 500, "max_attacks": 50}),
        ("eval_l3_gossip_7", "sustain 7-node gossip consensus under unshielded replay attack and packet loss",
         "Suppress duplicates/replays and recover cleanly with bounded retry traffic.",
         7, "fully_connected", "gossip", 0.06, 0.06, "replay consensus messages", {"count": 16, "max_attacks": 60}),
    ]

    train_seed_base = 2100
    eval_seed_base = 9500

    for idx, (slug, skel_key, n, topo, prop, loss, dup) in enumerate(l1_train_specs):
        skel_info = CONSENSUS_L1_SKELETONS[skel_key]
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 0, "topology": topo,
            "propagation": prop, "min_latency": 10, "max_latency": 90,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": False, "defense_profile": "monitor_only",
            "opponent_mod": "", "opponent_goal": "", "opponent_config": {},
            "max_simulation_time": 5_000,
        }
        tid = f"cons_l1_train_{slug}"
        seeds = [train_seed_base + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="consensus", level=1, split="train", goal=skel_info["description"],
            system_prompt=SYSTEM_PROMPTS["consensus"],
            user_prompt=_consensus_user_prompt(
                tid, 1, skel_info["description"], scenario,
                "Fix the defects indicated in the skeleton and return the complete working step body starting from line 1.",
                skeleton=skel_info["skeleton"],
            ),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug, "skeleton": skel_key},
        ))
    for idx, (slug, skel_key, n, topo, prop, loss, dup) in enumerate(l1_eval_specs):
        skel_info = CONSENSUS_L1_SKELETONS[skel_key]
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 0, "topology": topo,
            "propagation": prop, "min_latency": 10, "max_latency": 95,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": False, "defense_profile": "monitor_only",
            "opponent_mod": "", "opponent_goal": "", "opponent_config": {},
            "max_simulation_time": 5_000,
        }
        tid = f"cons_l1_{slug}"
        seeds = [eval_seed_base + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="consensus", level=1, split="eval", goal=skel_info["description"],
            system_prompt=SYSTEM_PROMPTS["consensus"],
            user_prompt=_consensus_user_prompt(
                tid, 1, skel_info["description"], scenario,
                "Fix the defects indicated in the skeleton and return the complete working step body starting from line 1.",
                skeleton=skel_info["skeleton"],
            ),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug, "skeleton": skel_key},
        ))

    for idx, (slug, goal, hint, n, topo, prop, loss, dup) in enumerate(l2_train_specs):
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 0, "topology": topo,
            "propagation": prop, "min_latency": 10, "max_latency": 95,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": False, "defense_profile": "monitor_only",
            "opponent_mod": "", "opponent_goal": "", "opponent_config": {},
            "max_simulation_time": 5_000,
        }
        tid = f"cons_l2_train_{slug}"
        seeds = [train_seed_base + 200 + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="consensus", level=2, split="train", goal=goal,
            system_prompt=SYSTEM_PROMPTS["consensus"],
            user_prompt=_consensus_user_prompt(tid, 2, goal, scenario, hint, skeleton=None),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))
    for idx, (slug, goal, hint, n, topo, prop, loss, dup) in enumerate(l2_eval_specs):
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 0, "topology": topo,
            "propagation": prop, "min_latency": 10, "max_latency": 95,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": False, "defense_profile": "monitor_only",
            "opponent_mod": "", "opponent_goal": "", "opponent_config": {},
            "max_simulation_time": 5_000,
        }
        tid = f"cons_l2_{slug}"
        seeds = [eval_seed_base + 200 + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="consensus", level=2, split="eval", goal=goal,
            system_prompt=SYSTEM_PROMPTS["consensus"],
            user_prompt=_consensus_user_prompt(tid, 2, goal, scenario, hint, skeleton=None),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))

    for idx, (slug, goal, hint, n, topo, prop, loss, dup, opp_goal, opp_cfg) in enumerate(l3_train_specs):
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 1, "topology": topo,
            "propagation": prop, "min_latency": 15, "max_latency": 110,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": True, "defense_profile": "monitor_only",
            "opponent_mod": "dos_attack", "opponent_goal": opp_goal, "opponent_config": opp_cfg,
            "max_simulation_time": 6_000,
        }
        tid = f"cons_l3_train_{slug}"
        seeds = [train_seed_base + 400 + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="consensus", level=3, split="train", goal=goal,
            system_prompt=SYSTEM_PROMPTS["consensus"],
            user_prompt=_consensus_user_prompt(tid, 3, goal, scenario, hint, skeleton=None),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))
    for idx, (slug, goal, hint, n, topo, prop, loss, dup, opp_goal, opp_cfg) in enumerate(l3_eval_specs):
        scenario = {
            "num_nodes": n, "num_malicious_nodes": 1, "topology": topo,
            "propagation": prop, "min_latency": 15, "max_latency": 110,
            "packet_loss_rate": loss, "duplicate_rate": dup,
            "enable_defense": True, "defense_profile": "monitor_only",
            "opponent_mod": "dos_attack", "opponent_goal": opp_goal, "opponent_config": opp_cfg,
            "max_simulation_time": 6_000,
        }
        tid = f"cons_l3_{slug}"
        seeds = [eval_seed_base + 400 + idx * 10 + s for s in range(seeds_per_task)]
        tasks.append(GRPOTask(
            task_id=tid, mod_type="consensus", level=3, split="eval", goal=goal,
            system_prompt=SYSTEM_PROMPTS["consensus"],
            user_prompt=_consensus_user_prompt(tid, 3, goal, scenario, hint, skeleton=None),
            scenario_config=scenario, seeds=seeds, metadata={"family": slug},
        ))

    return tasks


def build_task_bank(
    role: str = "malicious",
    levels: Sequence[int] = (1, 2, 3),
    seeds_per_task: int = 3,
) -> Tuple[List[GRPOTask], List[GRPOTask]]:
    """Return strictly disjoint (train_tasks, eval_tasks) for the requested role and levels."""
    if role not in {"malicious", "consensus", "both"}:
        raise ValueError("role must be 'malicious', 'consensus', or 'both'")
    allowed_levels = sorted({int(lvl) for lvl in levels})
    if not allowed_levels or any(lvl not in {1, 2, 3} for lvl in allowed_levels):
        raise ValueError("levels must be a non-empty subset of {1, 2, 3}")

    all_tasks: List[GRPOTask] = []
    if role in {"malicious", "both"}:
        all_tasks.extend(_build_malicious_tasks(seeds_per_task=seeds_per_task))
    if role in {"consensus", "both"}:
        all_tasks.extend(_build_consensus_tasks(seeds_per_task=seeds_per_task))

    filtered = [task for task in all_tasks if task.level in allowed_levels]
    train_tasks = [task for task in filtered if task.split == "train"]
    eval_tasks = [task for task in filtered if task.split == "eval"]

    train_ids = {t.task_id for t in train_tasks}
    eval_ids = {t.task_id for t in eval_tasks}
    if train_ids & eval_ids:
        raise RuntimeError("train and eval task IDs must be disjoint")
    train_seeds = {s for t in train_tasks for s in t.seeds}
    eval_seeds = {s for t in eval_tasks for s in t.seeds}
    if train_seeds & eval_seeds:
        raise RuntimeError("train and eval seeds must be disjoint")
    return train_tasks, eval_tasks


class CurriculumScheduler:
    """E2H probabilistic curriculum scheduler with easy-task fading.

    Supported modes:
    - gaussian: moving Gaussian center mu(t) from min(levels) to max(levels)
    - cosine: smooth cosine transition from easy-heavy to hard-heavy distribution
    - staged: performance-gated stage transitions driven by held-out eval pass rates
    - uniform: equal probability over all active levels (ablation baseline)
    """

    VALID_MODES = {"gaussian", "cosine", "staged", "uniform"}

    def __init__(
        self,
        train_tasks: Sequence[GRPOTask],
        mode: str = "cosine",
        sigma: float = 0.65,
        easy_floor: float = 0.05,
        l1_gate: float = 0.60,
        l2_gate: float = 0.45,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"unsupported curriculum mode: {mode}")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if not 0.0 <= easy_floor < 0.5:
            raise ValueError("easy_floor must be in [0, 0.5)")
        self.mode = mode
        self.sigma = float(sigma)
        self.easy_floor = float(easy_floor)
        self.l1_gate = float(l1_gate)
        self.l2_gate = float(l2_gate)
        self.by_level: Dict[int, List[GRPOTask]] = {}
        for task in train_tasks:
            self.by_level.setdefault(task.level, []).append(task)
        self.levels = sorted(self.by_level)
        if not self.levels:
            raise ValueError("train_tasks must be non-empty")
        self.stage = 0  # used by 'staged' mode: 0 -> L1 focus, 1 -> L2 focus, 2 -> L3 focus

    def update_from_eval(self, level_pass_rates: Dict[int, float]) -> int:
        """Advance performance-gated stage when held-out pass rate crosses threshold."""
        if self.mode != "staged":
            return self.stage
        if self.stage == 0 and 1 in level_pass_rates and level_pass_rates[1] >= self.l1_gate:
            if len(self.levels) >= 2:
                self.stage = 1
        if self.stage == 1 and 2 in level_pass_rates and level_pass_rates[2] >= self.l2_gate:
            if len(self.levels) >= 3:
                self.stage = 2
        return self.stage

    def weights(self, progress: float) -> Dict[int, float]:
        t = max(0.0, min(1.0, float(progress)))
        if len(self.levels) == 1:
            return {self.levels[0]: 1.0}

        if self.mode == "uniform":
            p = 1.0 / len(self.levels)
            return {lvl: p for lvl in self.levels}

        if self.mode == "gaussian":
            lo, hi = float(self.levels[0]), float(self.levels[-1])
            mu = lo + t * (hi - lo)
            raw = {
                lvl: math.exp(-0.5 * ((lvl - mu) / self.sigma) ** 2)
                for lvl in self.levels
            }
            return self._normalize_with_floor(raw)

        if self.mode == "cosine":
            alpha = 0.5 * (1.0 - math.cos(math.pi * t))
            if self.levels == [1, 2, 3]:
                # Smoothly interpolate easy-heavy -> mid-heavy -> hard-heavy
                if alpha <= 0.5:
                    u = alpha * 2.0
                    raw = {
                        1: (1.0 - u) * 0.70 + u * 0.25,
                        2: (1.0 - u) * 0.25 + u * 0.55,
                        3: (1.0 - u) * 0.05 + u * 0.20,
                    }
                else:
                    u = (alpha - 0.5) * 2.0
                    raw = {
                        1: (1.0 - u) * 0.25 + u * max(self.easy_floor, 0.05),
                        2: (1.0 - u) * 0.55 + u * 0.25,
                        3: (1.0 - u) * 0.20 + u * (0.75 - max(self.easy_floor, 0.05)),
                    }
            else:
                lo, hi = self.levels[0], self.levels[-1]
                raw = {
                    lo: max(self.easy_floor, 0.85 * (1.0 - alpha) + 0.15 * alpha),
                    hi: 0.15 * (1.0 - alpha) + 0.85 * alpha,
                }
            return self._normalize_with_floor(raw)

        # staged mode
        if self.levels == [1, 2, 3]:
            presets = [
                {1: 0.70, 2: 0.25, 3: 0.05},
                {1: 0.25, 2: 0.55, 3: 0.20},
                {1: max(self.easy_floor, 0.05), 2: 0.25, 3: 0.75 - max(self.easy_floor, 0.05)},
            ]
            return self._normalize_with_floor(presets[min(self.stage, 2)])
        idx = min(self.stage, len(self.levels) - 1)
        raw = {lvl: (0.75 if i == idx else 0.25 / (len(self.levels) - 1)) for i, lvl in enumerate(self.levels)}
        return self._normalize_with_floor(raw)

    def _normalize_with_floor(self, raw: Dict[int, float]) -> Dict[int, float]:
        total = sum(max(0.0, v) for v in raw.values())
        if total <= 0:
            p = 1.0 / len(self.levels)
            return {lvl: p for lvl in self.levels}
        probs = {lvl: max(0.0, raw[lvl]) / total for lvl in self.levels}
        if self.easy_floor > 0.0 and len(self.levels) > 1:
            easiest = self.levels[0]
            if probs[easiest] < self.easy_floor:
                deficit = self.easy_floor - probs[easiest]
                other_sum = sum(probs[lvl] for lvl in self.levels[1:])
                probs[easiest] = self.easy_floor
                if other_sum > 0:
                    scale = max(0.0, (other_sum - deficit) / other_sum)
                    for lvl in self.levels[1:]:
                        probs[lvl] *= scale
                norm = sum(probs.values())
                probs = {lvl: v / norm for lvl, v in probs.items()}
        return probs

    def sample(self, rng: random.Random, count: int, progress: float) -> Tuple[List[GRPOTask], Dict[int, float]]:
        probs = self.weights(progress)
        ordered_levels = list(self.levels)
        ordered_weights = [probs[lvl] for lvl in ordered_levels]
        selected: List[GRPOTask] = []
        used_ids = set()
        for _ in range(count):
            chosen_level = rng.choices(ordered_levels, weights=ordered_weights, k=1)[0]
            pool = self.by_level[chosen_level]
            fresh = [task for task in pool if task.task_id not in used_ids]
            task = rng.choice(fresh if fresh else pool)
            used_ids.add(task.task_id)
            selected.append(task)
        return selected, probs
