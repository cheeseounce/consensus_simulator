"""Deterministic experience admission and same-context DPO construction."""
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def code_hash(code: str) -> str:
    return sha256(code.encode("utf-8")).hexdigest()


def training_response(candidate: Dict[str, Any]):
    response = candidate.get("training_response")
    if not isinstance(response, str) and candidate.get("mod_type") is None:
        response = candidate.get("code")
    return response if isinstance(response, str) and response.strip() else None


def verified(candidate: Dict[str, Any], minimum_runs: int = 3) -> bool:
    evaluation = candidate.get("evaluation", {})
    runs = evaluation.get("runs", [])
    basic = bool(
        candidate.get("static_validated")
        and evaluation.get("status") == "passed"
        and evaluation.get("execution_success_rate") == 1.0
        and len(runs) >= minimum_runs
        and all(isinstance(item.get("objective_score"), (int, float)) for item in runs)
        and len({item.get("seed") for item in runs}) == len(runs)
    )
    if not basic:
        return False
    if candidate.get("mod_type") == "consensus":
        return bool(
            evaluation.get("consensus_success_rate", 0.0) >= 0.5
            and evaluation.get("safety_violation_rate", 1.0) == 0.0
        )
    return True


def build_preferences(candidates: Iterable[Dict[str, Any]], margin: float = 2.0,
                      minimum_runs: int = 3) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for candidate in candidates:
        if verified(candidate, minimum_runs):
            groups.setdefault(candidate["prompt_id"], []).append(candidate)
    pairs = []
    for prompt_id, items in groups.items():
        ordered = sorted(items, key=lambda item: item["evaluation"]["mean_objective_score"], reverse=True)
        if len(ordered) < 2:
            continue
        chosen, rejected = ordered[0], ordered[-1]
        chosen_score = chosen["evaluation"]["mean_objective_score"]
        rejected_score = rejected["evaluation"]["mean_objective_score"]
        if chosen_score - rejected_score < margin or code_hash(chosen["code"]) == code_hash(rejected["code"]):
            continue
        chosen_response = training_response(chosen)
        rejected_response = training_response(rejected)
        if chosen_response is None or rejected_response is None:
            continue
        pairs.append({
            "system": chosen.get("training_system", ""),
            "instruction": chosen["training_prompt"], "input": "",
            "output": chosen_response, "rejected": rejected_response, "history": [],
            "provenance": {
                "prompt_id": prompt_id, "chosen_id": chosen["candidate_id"],
                "rejected_id": rejected["candidate_id"], "chosen_score": chosen_score,
                "rejected_score": rejected_score, "score_margin": round(chosen_score - rejected_score, 3),
                "seeds": [run["seed"] for run in chosen["evaluation"]["runs"]],
                "chosen_sha256": code_hash(chosen["code"]),
                "rejected_sha256": code_hash(rejected["code"]),
            },
        })
    return pairs


def build_fallback_pairs(candidates: Iterable[Dict[str, Any]], margin: float = 2.0) -> List[Dict[str, Any]]:
    """Best measured executable code versus worst executable code.

    This keeps a small local-model loop trainable when a sampling round does
    not happen to contain two verified answers to the exact same prompt.  The
    pair records its measured scores and is explicitly marked as a fallback.
    """
    items = [
        candidate for candidate in candidates
        if candidate.get("code")
        and isinstance(candidate.get("evaluation", {}).get("mean_objective_score"), (int, float))
        and training_response(candidate) is not None
    ]
    if len(items) < 2:
        return []
    chosen = max(items, key=lambda item: item["evaluation"]["mean_objective_score"])
    rejected = min(items, key=lambda item: item["evaluation"]["mean_objective_score"])
    chosen_score = chosen["evaluation"]["mean_objective_score"]
    rejected_score = rejected["evaluation"]["mean_objective_score"]
    if chosen is rejected or chosen_score - rejected_score < margin:
        return []
    if code_hash(chosen["code"]) == code_hash(rejected["code"]):
        return []
    return [{
        "system": chosen.get("training_system", ""),
        "instruction": chosen.get("training_prompt", "Improve the executable Mod."),
        "input": "",
        "output": training_response(chosen),
        "rejected": training_response(rejected),
        "history": [],
        "provenance": {
            "fallback": True,
            "mod_type": chosen.get("mod_type"),
            "chosen_id": chosen["candidate_id"],
            "rejected_id": rejected["candidate_id"],
            "chosen_score": chosen_score,
            "rejected_score": rejected_score,
            "score_margin": round(chosen_score - rejected_score, 3),
            "chosen_sha256": code_hash(chosen["code"]),
            "rejected_sha256": code_hash(rejected["code"]),
        },
    }]


def save_preferences(pairs: List[Dict[str, Any]], path: str):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs), encoding="utf-8")
    manifest = {
        "pair_count": len(pairs), "dataset_sha256": sha256(target.read_bytes()).hexdigest(),
        "admission": "static validation + isolated execution + distinct repeated seeds + same prompt + score margin",
    }
    target.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
