"""Offline-testable admission for LLM adapter comparisons."""
from .experience import finite_number, generation_valid, verified


def validate_holdout_seeds(training_seeds, holdout_seeds, margin):
    if not finite_number(margin) or margin <= 0:
        raise ValueError("promotion margin must be finite and positive")
    for label, seeds in (("training", training_seeds), ("holdout", holdout_seeds)):
        if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError(f"{label} seeds must be distinct integers and must not be empty")
    if len(holdout_seeds) < 3:
        raise ValueError("adapter promotion requires at least three holdout seeds")
    if set(training_seeds) & set(holdout_seeds):
        raise ValueError("training and holdout seeds must be disjoint")


def reference_errors(records, seeds):
    reasons = []
    for role, record in records.items():
        if not verified(record) or not generation_valid(record):
            reasons.append(f"{role}_unverified")
        observed = [run.get("seed") for run in record.get("evaluation", {}).get("runs", [])]
        if len(observed) != len(seeds) or set(observed) != set(seeds):
            reasons.append(f"{role}_seed_mismatch")
    return reasons


def compare_adapters(base, adapted, seeds, margin):
    reasons = [f"base_{reason}" for reason in reference_errors(base, seeds)]
    reasons.extend(f"adapted_{reason}" for reason in reference_errors(adapted, seeds))
    if set(base) != set(adapted) or not base:
        reasons.append("role_mismatch")
    deltas = {}
    for role in set(base) & set(adapted):
        before, after = base[role], adapted[role]
        before_context = {key: before.get("generation", {}).get(key) for key in ("system", "user", "protocol")}
        after_context = {key: after.get("generation", {}).get(key) for key in ("system", "user", "protocol")}
        if before_context != after_context:
            reasons.append(f"{role}_prompt_mismatch")
        if before.get("evaluation", {}).get("opponent_mod") != after.get("evaluation", {}).get("opponent_mod"):
            reasons.append(f"{role}_opponent_mismatch")
        before_score = before.get("evaluation", {}).get("mean_objective_score")
        after_score = after.get("evaluation", {}).get("mean_objective_score")
        if finite_number(before_score) and finite_number(after_score):
            deltas[role] = round(after_score - before_score, 6)
            if after_score < before_score:
                reasons.append(f"{role}_regression")
    valid_scores = all(
        finite_number(record.get("evaluation", {}).get("mean_objective_score"))
        for record in [*base.values(), *adapted.values()]
    ) and bool(base) and bool(adapted)
    base_total = sum(record["evaluation"]["mean_objective_score"] for record in base.values()) if valid_scores else None
    adapted_total = sum(record["evaluation"]["mean_objective_score"] for record in adapted.values()) if valid_scores else None
    observed = adapted_total - base_total if valid_scores else None
    if observed is None or observed < margin:
        reasons.append("insufficient_improvement")
    return {
        "base": base, "adapted": adapted, "base_total": base_total, "adapted_total": adapted_total,
        "observed_margin": round(observed, 6) if observed is not None else None,
        "required_margin": margin, "per_role_margins": deltas,
        "promoted": not reasons, "reasons": reasons,
    }
