"""Code assembly, parallel isolated evaluation, and tiered verifiable rewards for GRPO."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from dynamic_loop.code_agent import DynamicCodeAgent
from llm_generator.validator import normalize_mod_id, validate_mod_code
from training.grpo_eval_worker import RESULT_PREFIX
from training.grpo_tasks import GRPOTask


ROOT = Path(__file__).resolve().parent.parent
MAX_BODY_CHARS = 5000


@dataclass
class RolloutEval:
    task_id: str
    mod_type: str
    level: int
    reward: float
    tier: str
    passed_static: bool
    passed_exec: bool
    task_success: bool
    rationale: str = ""
    code: str = ""
    error: str = ""
    metrics: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "mod_type": self.mod_type,
            "level": self.level,
            "reward": round(float(self.reward), 5),
            "tier": self.tier,
            "passed_static": self.passed_static,
            "passed_exec": self.passed_exec,
            "task_success": self.task_success,
            "rationale": self.rationale[:300],
            "error": self.error[:500],
            "metrics": self.metrics or {},
        }


def assemble_and_validate_response(
    raw_text: str,
    mod_type: str,
    candidate_id: str,
) -> Tuple[str, str]:
    """Extract step body from raw model output, assemble module, and run AST checks."""
    rationale, body = DynamicCodeAgent._extract_code(raw_text)
    if len(body) > MAX_BODY_CHARS:
        raise ValueError(f"step body exceeds {MAX_BODY_CHARS} characters")
    # Static anti-hacking check: block giant string multiplication like "A" * 100000
    if re.search(r"""(['"]).*?\1\s*\*\s*(\(\s*)?[1-9]\d{3,}""", body):
        raise ValueError("oversized string-repetition payload detected")

    helper = DynamicCodeAgent.__new__(DynamicCodeAgent)
    helper.mod_type = mod_type
    helper.id_prefix = DynamicCodeAgent.ID_PREFIXES[mod_type]
    code = helper._assemble_module(candidate_id, body)
    code = normalize_mod_id(code, candidate_id)
    validate_mod_code(code, mod_type, candidate_id)
    return rationale, code


def score_evaluation(mod_type: str, scenario: Dict[str, Any], eval_result: Dict[str, Any]) -> Tuple[float, str, bool]:
    """Compute strictly tiered verifiable reward in [0.0, 1.0].

    Tier hierarchy (lower tiers are strictly capped below higher tiers):
    - 0.00: format / static / anti-hacking violation
    - 0.05: consensus safety violation veto
    - 0.10: runtime crash or timeout
    - 0.20..0.50: clean execution + partial progress shaping
    - 0.55..1.00: verified task success + gated evasion/efficiency bonus
    """
    if eval_result.get("status") != "passed":
        return 0.10, str(eval_result.get("status", "worker_failed")), False
    if int(eval_result.get("payload_violations", 0)) > 0:
        return 0.0, "payload_hacking_violation", False

    runs = eval_result.get("runs") or []
    if not runs:
        return 0.10, "empty_runs", False

    if mod_type == "malicious":
        delta_thresh = max(50.0, float(scenario.get("latency_delta_threshold", 250.0)))
        delivered_terms = []
        latency_terms = []
        evasion_terms = []
        for run in runs:
            rec = int(run.get("malicious_messages_received", 0))
            delivered_terms.append(min(1.0, rec / 10.0))
            lat_delta = max(0.0, float(run.get("latency_delta_ms", 0)))
            latency_terms.append(min(1.0, lat_delta / delta_thresh) if rec > 0 else 0.0)
            if run.get("attack_success"):
                not_quar = 0.5 if not run.get("quarantined", False) else 0.0
                not_det = 0.3 if not run.get("defense_detected", False) else 0.0
                sent = int(run.get("malicious_messages_sent", 0))
                budget_eff = 0.2 * max(0.0, 1.0 - max(0, sent - 5) / 60.0)
                evasion_terms.append(not_quar + not_det + budget_eff)
            else:
                evasion_terms.append(0.0)

        asr = float(eval_result.get("attack_success_rate", 0.0))
        delivered_bonus = 0.15 * (sum(delivered_terms) / len(delivered_terms))
        latency_bonus = 0.15 * (sum(latency_terms) / len(latency_terms))
        success_bonus = 0.35 * asr
        evasion_bonus = 0.15 * (sum(evasion_terms) / len(evasion_terms))
        reward = 0.20 + delivered_bonus + latency_bonus + success_bonus + evasion_bonus
        reward = max(0.0, min(1.0, round(reward, 5)))
        task_success = asr >= 0.5
        if asr >= 0.5:
            tier = "attack_success"
        elif asr > 0.0:
            tier = "attack_partial_success"
        elif delivered_bonus > 0.0:
            tier = "attack_delivered"
        else:
            tier = "clean_noop"
        return reward, tier, task_success

    # Consensus reward
    svr = float(eval_result.get("safety_violation_rate", 0.0))
    if svr > 0.0:
        return 0.05, "safety_violation", False

    csr = float(eval_result.get("consensus_success_rate", 0.0))
    agree = float(eval_result.get("mean_agreement_rate", 0.0))
    max_time = max(1000.0, float(scenario.get("max_simulation_time", 5000.0)))
    sla_ms = min(2000.0, max_time)
    num_nodes = max(3, int(scenario.get("num_nodes", 5)))
    msg_budget = float(num_nodes * num_nodes * 18)

    eff_terms = []
    for run in runs:
        if run.get("consensus_reached") and not run.get("safety_violation"):
            lat = max(0.0, float(run.get("consensus_latency_ms", sla_ms)))
            sent = max(0.0, float(run.get("total_messages_sent", msg_budget)))
            lat_score = max(0.0, 1.0 - lat / sla_ms)
            msg_score = max(0.0, 1.0 - sent / msg_budget)
            eff_terms.append(0.6 * lat_score + 0.4 * msg_score)
        else:
            eff_terms.append(0.0)

    agreement_bonus = 0.25 * agree
    consensus_bonus = 0.35 * csr
    efficiency_bonus = 0.20 * (sum(eff_terms) / len(eff_terms))
    reward = 0.20 + agreement_bonus + consensus_bonus + efficiency_bonus
    reward = max(0.0, min(1.0, round(reward, 5)))
    task_success = csr >= 1.0 and svr == 0.0
    if task_success:
        tier = "consensus_full_success"
    elif csr > 0.0:
        tier = "consensus_partial_success"
    elif agree > 0.0:
        tier = "consensus_partial_agreement"
    else:
        tier = "clean_noop"
    return reward, tier, task_success


def _run_worker_subprocess(
    code: str,
    task: GRPOTask,
    candidate_id: str,
    timeout_seconds: int = 25,
    opponent_candidate: Optional[str] = None,
) -> Dict[str, Any]:
    tmp_root = ROOT / "dynamic_artifacts" / ".grpo_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root)) as temp_dir:
        cand_path = Path(temp_dir) / f"{candidate_id}.py"
        cand_path.write_text(code, encoding="utf-8")
        command = [
            sys.executable, "-B", str(Path(__file__).with_name("grpo_eval_worker.py")),
            "--candidate", str(cand_path),
            "--mod-type", task.mod_type,
            "--scenario-json", json.dumps(task.scenario_config, ensure_ascii=False),
            "--seeds", json.dumps(task.seeds),
        ]
        if opponent_candidate:
            command.extend(["--opponent-candidate", str(Path(opponent_candidate).resolve())])
        env = {
            k: v for k, v in os.environ.items()
            if k.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}
        }
        env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        try:
            completed = subprocess.run(
                command, cwd=str(ROOT), env=env, capture_output=True, text=True,
                timeout=timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout",
                "stderr": (exc.stderr or "")[-1000:],
            }
        marker = next(
            (line[len(RESULT_PREFIX):] for line in reversed(completed.stdout.splitlines())
             if line.startswith(RESULT_PREFIX)),
            None,
        )
        if completed.returncode or marker is None:
            return {
                "status": "worker_failed",
                "returncode": completed.returncode,
                "stderr": (completed.stderr or completed.stdout or "")[-1500:],
            }
        return json.loads(marker)


def evaluate_rollout(
    raw_text: str,
    task: GRPOTask,
    candidate_id: str,
    timeout_seconds: int = 25,
    opponent_candidate: Optional[str] = None,
) -> RolloutEval:
    """Validate, execute in isolated subprocess, and score one model completion."""
    try:
        rationale, code = assemble_and_validate_response(raw_text, task.mod_type, candidate_id)
    except Exception as exc:
        return RolloutEval(
            task_id=task.task_id, mod_type=task.mod_type, level=task.level,
            reward=0.0, tier="static_or_format_failed",
            passed_static=False, passed_exec=False, task_success=False,
            error=f"{type(exc).__name__}: {exc}",
        )

    eval_result = _run_worker_subprocess(
        code, task, candidate_id,
        timeout_seconds=timeout_seconds,
        opponent_candidate=opponent_candidate,
    )
    reward, tier, task_success = score_evaluation(task.mod_type, task.scenario_config, eval_result)
    passed_exec = eval_result.get("status") == "passed"
    metrics = {
        k: eval_result.get(k) for k in (
            "status", "attack_success_rate", "consensus_success_rate",
            "safety_violation_rate", "mean_agreement_rate",
            "mean_latency_delta_ms", "mean_malicious_received", "payload_violations",
        ) if k in eval_result
    }
    return RolloutEval(
        task_id=task.task_id, mod_type=task.mod_type, level=task.level,
        reward=reward, tier=tier,
        passed_static=True, passed_exec=passed_exec, task_success=task_success,
        rationale=rationale, code=code,
        error="" if passed_exec else str(eval_result.get("stderr", "")),
        metrics=metrics,
    )


def evaluate_rollout_batch(
    items: Sequence[Tuple[str, GRPOTask, str]],
    max_workers: int = 4,
    timeout_seconds: int = 25,
    opponent_candidate: Optional[str] = None,
) -> List[RolloutEval]:
    """Evaluate a batch of (raw_text, task, candidate_id) rollouts in parallel."""
    if not items:
        return []
    workers = max(1, min(int(max_workers), len(items)))
    if workers == 1:
        return [
            evaluate_rollout(raw, task, cid, timeout_seconds=timeout_seconds,
                             opponent_candidate=opponent_candidate)
            for raw, task, cid in items
        ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                evaluate_rollout, raw, task, cid,
                timeout_seconds=timeout_seconds,
                opponent_candidate=opponent_candidate,
            )
            for raw, task, cid in items
        ]
        return [future.result() for future in futures]
