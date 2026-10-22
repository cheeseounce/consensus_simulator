"""Deterministic experience admission and same-context DPO construction."""
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List
from core.correctness import CONTRACT_VERSION


def consensus_admissible(candidate: Dict[str, Any]) -> bool:
    """Old evaluations without the correctness contract must be rerun."""
    evaluation = candidate.get("evaluation", {})
    return bool(
        evaluation.get("status") == "passed"
        and evaluation.get("correctness_passed") is True
        and evaluation.get("correctness_contract_version") == CONTRACT_VERSION
        and evaluation.get("consensus_success_rate", 0.0) >= 0.5
        and evaluation.get("safety_violation_rate", 1.0) == 0.0
    )


def code_hash(code: str) -> str:
    return sha256(code.encode("utf-8")).hexdigest()


def finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def training_fields(proposal: Dict[str, Any]) -> Dict[str, Any]:
    """Carry the actual model prompt/answer alongside the executable artifact."""
    generation = dict(proposal["generation"])
    context = {key: generation[key] for key in ("protocol", "system", "user")}
    prompt_id = code_hash(json.dumps(context, ensure_ascii=False, sort_keys=True))[:16]
    return {"generation": generation, "prompt_id": prompt_id,
            "training_prompt": generation["user"]}


def generation_valid(candidate: Dict[str, Any]) -> bool:
    generation = candidate.get("generation", {})
    if not isinstance(generation, dict) or not isinstance(candidate.get("code"), str):
        return False
    return bool(
        generation.get("protocol") in {"text_body_v1", "json_module_v1"}
        and all(isinstance(generation.get(key), str) and generation[key].strip()
                for key in ("system", "user", "completion"))
        and generation.get("code_sha256") == code_hash(candidate.get("code", ""))
    )


def verified(candidate: Dict[str, Any], minimum_runs: int = 3) -> bool:
    evaluation = candidate.get("evaluation", {})
    runs = evaluation.get("runs", [])
    basic = bool(
        candidate.get("static_validated")
        and evaluation.get("status") == "passed"
        and evaluation.get("execution_success_rate") == 1.0
        and len(runs) >= minimum_runs
        and finite_number(evaluation.get("mean_objective_score"))
        and all(type(item.get("seed")) is int and finite_number(item.get("objective_score")) for item in runs)
        and len({item.get("seed") for item in runs}) == len(runs)
    )
    if not basic:
        return False
    if candidate.get("mod_type") == "consensus":
        return consensus_admissible(candidate)
    return True


def build_preferences(candidates: Iterable[Dict[str, Any]], margin: float = 2.0,
                      minimum_runs: int = 3) -> List[Dict[str, Any]]:
    if not finite_number(margin) or margin <= 0:
        raise ValueError("preference margin must be finite and positive")
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for candidate in candidates:
        if not verified(candidate, minimum_runs):
            continue
        generation = candidate.get("generation", {})
        if not generation_valid(candidate):
            # Historical assembled modules cannot stand in for missing model answers.
            continue
        evaluation = candidate["evaluation"]
        context = {
            "mod_type": candidate.get("mod_type", "malicious"),
            "protocol": generation["protocol"], "system": generation["system"],
            "user": generation["user"], "goal": candidate.get("goal"),
            "seeds": sorted(run["seed"] for run in evaluation["runs"]),
            "opponent_mod": evaluation.get("opponent_mod"),
            "defense_profile": evaluation.get("defense_profile"),
            "contract": evaluation.get("correctness_contract_version"),
        }
        key = json.dumps(context, ensure_ascii=False, sort_keys=True)
        groups.setdefault(key, []).append(candidate)
    pairs = []
    for items in groups.values():
        ordered = sorted(items, key=lambda item: item["evaluation"]["mean_objective_score"], reverse=True)
        if len(ordered) < 2:
            continue
        chosen, rejected = ordered[0], ordered[-1]
        chosen_score = chosen["evaluation"]["mean_objective_score"]
        rejected_score = rejected["evaluation"]["mean_objective_score"]
        generation = chosen["generation"]
        rejected_generation = rejected["generation"]
        if (chosen_score - rejected_score < margin
                or code_hash(chosen["code"]) == code_hash(rejected["code"])
                or generation["completion"] == rejected_generation["completion"]):
            continue
        pairs.append({
            "system": generation["system"], "instruction": generation["user"], "input": "",
            "output": generation["completion"], "rejected": rejected_generation["completion"], "history": [],
            "provenance": {
                "format_version": 2, "mod_type": chosen.get("mod_type", "malicious"),
                "response_protocol": generation["protocol"],
                "prompt_id": training_fields(chosen)["prompt_id"], "chosen_id": chosen["candidate_id"],
                "rejected_id": rejected["candidate_id"], "chosen_score": chosen_score,
                "rejected_score": rejected_score, "score_margin": round(chosen_score - rejected_score, 3),
                "seeds": [run["seed"] for run in chosen["evaluation"]["runs"]],
                "chosen_sha256": code_hash(chosen["code"]),
                "rejected_sha256": code_hash(rejected["code"]),
                "chosen_completion_sha256": code_hash(generation["completion"]),
                "rejected_completion_sha256": code_hash(rejected_generation["completion"]),
            },
        })
    return pairs


def build_fallback_pairs(candidates: Iterable[Dict[str, Any]], margin: float = 2.0) -> List[Dict[str, Any]]:
    """Compatibility entry point; cross-prompt fallback is deliberately disabled."""
    return build_preferences(candidates, margin)


def save_preferences(pairs: List[Dict[str, Any]], path: str):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs), encoding="utf-8")
    manifest = {
        "format_version": 2,
        "pair_count": len(pairs), "dataset_sha256": sha256(target.read_bytes()).hexdigest(),
        "admission": "static validation + isolated execution + distinct repeated seeds + same prompt + score margin",
    }
    target.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
