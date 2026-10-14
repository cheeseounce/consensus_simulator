"""Pick the best measured attack/consensus code across runs and compare fairly."""
import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dynamic_loop.sandbox import evaluate_candidate
from dynamic_loop.experience import consensus_admissible


def _numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _score(record: Dict[str, Any]):
    return record.get("evaluation", {}).get("mean_objective_score")


def _eligible(record: Dict[str, Any], mod_type: str) -> bool:
    evaluation = record.get("evaluation", {})
    if not record.get("path") or not record.get("static_validated"):
        return False
    if evaluation.get("status") != "passed" or not _numeric(_score(record)):
        return False
    if mod_type == "consensus":
        return consensus_admissible(record)
    return True


def load_records(paths: List[str]):
    attack, consensus = [], []
    for path in paths:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        for record in state.get("records", {}).get("malicious", []):
            if _eligible(record, "malicious"):
                attack.append(record)
        for record in state.get("records", {}).get("consensus", []):
            if _eligible(record, "consensus"):
                consensus.append(record)
    if not attack or not consensus:
        raise SystemExit("error: no eligible attack or consensus records found")
    return attack, consensus


def select_best(candidates, mod_type, seeds, timeout, opponent_path):
    best_record, best_eval = None, None
    for record in candidates:
        evaluation = evaluate_candidate(
            record["path"], f"holdout {mod_type}", seeds, timeout_seconds=timeout,
            mod_type=mod_type, opponent_candidate=opponent_path,
        )
        if evaluation.get("status") != "passed":
            continue
        if mod_type == "consensus" and not consensus_admissible({"evaluation": evaluation}):
            continue
        if best_eval is None or evaluation["mean_objective_score"] > best_eval["mean_objective_score"]:
            best_record, best_eval = record, evaluation
    if best_record is None:
        raise SystemExit(f"error: no {mod_type} candidate passed holdout evaluation")
    return best_record, best_eval


def baseline_pair(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    attack_path = output_dir / "dyn_attack_baseline.py"
    consensus_path = output_dir / "dyn_consensus_baseline.py"
    attack_path.write_text(
        (ROOT / "mods/malicious/dos_attack_mod.py").read_text(encoding="utf-8").replace(
            'mod_id="dos_attack"', 'mod_id="dyn_attack_baseline"'
        ),
        encoding="utf-8",
    )
    consensus_path.write_text(
        (ROOT / "mods/consensus/paxos_mod.py").read_text(encoding="utf-8").replace(
            'mod_id="paxos_basic"', 'mod_id="dyn_consensus_baseline"'
        ),
        encoding="utf-8",
    )
    return str(attack_path), str(consensus_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--seeds", default="901,902,903")
    parser.add_argument("--output", default=str(ROOT / "reports/final_showcase.json"))
    parser.add_argument("--timeout", type=int, default=30)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    baseline_attack, baseline_consensus = baseline_pair(
        ROOT / "dynamic_artifacts/final_showcase/baseline"
    )
    attack_records, consensus_records = load_records(args.runs)
    best_attack, best_attack_holdout = select_best(
        attack_records, "malicious", seeds, args.timeout, baseline_consensus
    )
    best_consensus, best_consensus_holdout = select_best(
        consensus_records, "consensus", seeds, args.timeout, baseline_attack
    )
    scenarios = {
        "baseline": (baseline_attack, baseline_consensus),
        "best_attack": (best_attack["path"], baseline_consensus),
        "best_consensus": (baseline_attack, best_consensus["path"]),
        "best_both": (best_attack["path"], best_consensus["path"]),
    }
    results = {}
    for name, (attack_path, consensus_path) in scenarios.items():
        attack = evaluate_candidate(
            attack_path, "disrupt consensus availability", seeds,
            timeout_seconds=args.timeout, mod_type="malicious",
            opponent_candidate=consensus_path,
        )
        consensus = evaluate_candidate(
            consensus_path, "robust consensus under attack", seeds,
            timeout_seconds=args.timeout, mod_type="consensus",
            opponent_candidate=attack_path,
        )
        results[name] = {
            "attack_path": attack_path,
            "consensus_path": consensus_path,
            "attack": {
                "score": attack.get("mean_objective_score"),
                "attack_success_rate": attack.get("attack_success_rate"),
                "consensus_success_rate": attack.get("consensus_success_rate"),
                "safety_violation_rate": attack.get("safety_violation_rate"),
            },
            "consensus": {
                "score": consensus.get("mean_objective_score"),
                "consensus_success_rate": consensus.get("consensus_success_rate"),
                "safety_violation_rate": consensus.get("safety_violation_rate"),
            },
        }
    report = {
        "seeds": seeds,
        "best_attack": {
            "id": best_attack.get("candidate_id"),
            "path": best_attack.get("path"),
            "training_score": _score(best_attack),
            "holdout_score": best_attack_holdout.get("mean_objective_score"),
        },
        "best_consensus": {
            "id": best_consensus.get("candidate_id"),
            "path": best_consensus.get("path"),
            "training_score": _score(best_consensus),
            "holdout_score": best_consensus_holdout.get("mean_objective_score"),
        },
        "scenarios": results,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
