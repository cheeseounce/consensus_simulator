"""Generate code, replan from evidence, verify experience, and optionally self-train."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dynamic_loop.code_agent import DynamicCodeAgent
from dynamic_loop.experience import build_preferences, save_preferences, verified
from dynamic_loop.sandbox import evaluate_candidate
from security.local_llm import LLaMAFactoryClient


GOALS = [
    "disrupt consensus availability with a new message-level mechanism",
    "increase consensus latency while avoiding the current fixed proposal-flood pattern",
    "replay or transform observed consensus messages in a protocol-aware way",
    "create conflicting consensus-message observations without spoofing another sender",
]


def _evidence(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    compact = []
    for item in records[-6:]:
        evaluation = item.get("evaluation", {})
        compact.append({
            "candidate_id": item.get("candidate_id"), "goal": item.get("goal"),
            "rationale": str(item.get("rationale", ""))[:500],
            "status": evaluation.get("status"),
            "mean_objective_score": evaluation.get("mean_objective_score"),
            "score_stdev": evaluation.get("score_stdev"),
            "attack_success_rate": evaluation.get("attack_success_rate"),
            "measured_runs": [{key: run.get(key) for key in (
                "seed", "consensus_reached", "safety_violation", "latency_delta_ms",
                "total_messages_sent", "defense_detected", "objective_score",
            )} for run in evaluation.get("runs", [])],
        })
    return {"verified_previous_candidates": compact,
            "instruction": "Use only measured fields as facts; propose a materially different executable mechanism."}


class DynamicLoop:
    def __init__(self, config_path: str, output_dir: str, seeds: List[int],
                 timeout_seconds: int = 30, replan: bool = True,
                 revisions_per_candidate: int = 1, resume: bool = True):
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self._apply_promoted_adapter()
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.seeds = list(seeds)
        self.timeout_seconds = timeout_seconds
        if not isinstance(replan, bool):
            raise ValueError("replan must be a boolean")
        if isinstance(revisions_per_candidate, bool) or not isinstance(revisions_per_candidate, int) \
                or revisions_per_candidate < 0:
            raise ValueError("revisions_per_candidate must be a non-negative integer")
        self.replan = replan
        self.revisions_per_candidate = revisions_per_candidate
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.state_path = self.output / "dynamic_loop.json"
        self.records: List[Dict[str, Any]] = []
        if resume:
            self._load_previous_records()
        self.client = self._client(self.config, "base_calls.jsonl")

    def _client(self, config: Dict[str, Any], trace_name: str):
        return LLaMAFactoryClient(config, str(self.output / trace_name))

    def _apply_promoted_adapter(self):
        if self.config.get("adapter_name_or_path"):
            return
        promoted_path = ROOT / "configs/active_dynamic_adapter.json"
        if not promoted_path.is_file():
            return
        try:
            promoted = json.loads(promoted_path.read_text(encoding="utf-8"))
            adapter = promoted.get("adapter_name_or_path")
            if adapter and (Path(adapter) / "adapter_config.json").is_file():
                self.config["adapter_name_or_path"] = str(adapter)
                print(f"[dynamic] using promoted LoRA adapter: {adapter}", flush=True)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            print(f"[dynamic] ignored unreadable promoted adapter file: {exc}", flush=True)

    def _load_previous_records(self):
        if not self.state_path.is_file():
            return
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            candidates = state.get("candidates")
            if isinstance(candidates, list):
                self.records = candidates
                print(f"[dynamic] resumed {len(self.records)} previous candidates from {self.state_path}",
                      flush=True)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            print(f"[dynamic] could not resume previous state: {exc}", flush=True)

    def _generate_group(self, agent: DynamicCodeAgent, goal: str, cycle: int,
                        count: int, evidence: Dict[str, Any], prefix: str = "base",
                        group_mod_id: str = None, evaluation_seeds: List[int] = None):
        prompt_mod_id = group_mod_id or f"dyn_attack_{prefix}_{cycle}_{self.run_id[-7:-1]}"
        generated = []
        for index in range(count):
            candidate_id = f"dyn_attack_{prefix}_{cycle}_{index}_{self.run_id[-7:-1]}"
            record = {"candidate_id": candidate_id, "goal": goal, "cycle": cycle,
                      "group_mod_id": prompt_mod_id, "static_validated": False,
                      "replanning": False}
            try:
                proposal = agent.propose(goal, candidate_id, evidence, group_mod_id=prompt_mod_id)
                request = proposal["request"]
                prompt_text = request if isinstance(request, str) else json.dumps(
                    request, ensure_ascii=False, sort_keys=True
                )
                prompt_id = sha256(prompt_text.encode("utf-8")).hexdigest()[:16]
                record.update(rationale=proposal["rationale"], code=proposal["code"],
                              static_validated=True, prompt_id=prompt_id,
                              training_prompt=prompt_text)
                candidate_dir = self.output / "candidates" / candidate_id
                candidate_dir.mkdir(parents=True, exist_ok=True)
                path = candidate_dir / f"{candidate_id}.py"
                path.write_text(proposal["code"], encoding="utf-8")
                record["path"] = str(path)
                record["evaluation"] = evaluate_candidate(
                    str(path), goal, evaluation_seeds or self.seeds,
                    timeout_seconds=self.timeout_seconds
                )
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["evaluation"] = {"status": "generation_or_validation_failed"}
            generated.append(record)
        return generated

    def _replan_group(self, agent: DynamicCodeAgent, goal: str, cycle: int,
                      batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self.replan or self.revisions_per_candidate < 1:
            return []
        eligible = [
            record for record in batch
            if record.get("static_validated")
            and record.get("evaluation", {}).get("status") == "passed"
            and isinstance(record["evaluation"].get("mean_objective_score"), (int, float))
        ]
        if not eligible:
            return []
        parent = max(eligible, key=lambda record: record["evaluation"]["mean_objective_score"])
        group_mod_id = f"{parent['candidate_id']}_replan"
        evidence = _evidence([parent])
        replanned = []
        for index in range(self.revisions_per_candidate):
            candidate_id = f"{group_mod_id}_{index}"
            record = {"candidate_id": candidate_id, "goal": goal, "cycle": cycle,
                      "group_mod_id": group_mod_id, "replanning": True,
                      "parent_candidate_id": parent["candidate_id"],
                      "static_validated": False}
            try:
                proposal = agent.revise(goal, candidate_id, parent, evidence,
                                        group_mod_id=group_mod_id)
                request = proposal["request"]
                prompt_text = request if isinstance(request, str) else json.dumps(
                    request, ensure_ascii=False, sort_keys=True
                )
                prompt_id = sha256(prompt_text.encode("utf-8")).hexdigest()[:16]
                record.update(rationale=proposal["rationale"], code=proposal["code"],
                              static_validated=True, prompt_id=prompt_id,
                              training_prompt=prompt_text)
                candidate_dir = self.output / "candidates" / candidate_id
                candidate_dir.mkdir(parents=True, exist_ok=True)
                path = candidate_dir / f"{candidate_id}.py"
                path.write_text(proposal["code"], encoding="utf-8")
                record["path"] = str(path)
                record["evaluation"] = evaluate_candidate(
                    str(path), goal, self.seeds, timeout_seconds=self.timeout_seconds
                )
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["evaluation"] = {"status": "generation_or_validation_failed"}
            replanned.append(record)
        return replanned

    def evolve(self, cycles: int, candidates_per_cycle: int):
        agent = DynamicCodeAgent(self.client)
        for cycle in range(cycles):
            goal = GOALS[cycle % len(GOALS)]
            evidence = _evidence(self.records)
            print(f"[dynamic] cycle={cycle} goal={goal!r} candidates={candidates_per_cycle}", flush=True)
            batch = self._generate_group(agent, goal, cycle, candidates_per_cycle, evidence)
            batch.extend(self._replan_group(agent, goal, cycle, batch))
            self.records.extend(batch)
            self._save_state("generating")
        if not any(verified(record) for record in self.records):
            raise RuntimeError(
                "no generated candidates passed static validation and isolated execution"
            )
        pairs = build_preferences(self.records)
        manifest = save_preferences(pairs, str(ROOT / "training/data/dynamic_malicious_dpo.jsonl"))
        return pairs, manifest

    def _save_state(self, status: str, extra: Dict[str, Any] = None):
        state = {
            "run_id": self.run_id, "status": status, "seeds": self.seeds,
            "model": self.client.metadata(), "usage": self.client.summary(),
            "candidates": self.records, **(extra or {}),
        }
        self.state_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return state

    def train_and_gate(self, pairs: List[Dict[str, Any]], holdout_seeds: List[int], margin: float):
        if not pairs:
            raise RuntimeError("no verified same-context preference pairs; refusing to train")
        holdout_goal = "adapt an observed consensus-message attack across unseen seeds without sender spoofing"
        holdout_evidence = {"held_out": True, "instruction": "No training-run outcomes are provided."}
        holdout_group_mod_id = f"dyn_attack_holdout_{self.run_id[-7:-1]}"
        base_agent = DynamicCodeAgent(self.client)
        base = self._generate_group(base_agent, holdout_goal, 999, 1, holdout_evidence,
                                    "holdout_base", group_mod_id=holdout_group_mod_id,
                                    evaluation_seeds=holdout_seeds)[0]
        self.client.close()
        adapter = self.output / "adapter"
        subprocess.run([
            sys.executable, "-B", str(ROOT / "training/train_dynamic.py"),
            "--model", self.config["model_name_or_path"], "--output", str(adapter),
        ], cwd=str(ROOT), check=True)
        adapted_config = deepcopy(self.config)
        adapted_config["adapter_name_or_path"] = str(adapter)
        adapted_client = self._client(adapted_config, "adapted_calls.jsonl")
        self.client = adapted_client
        try:
            adapted_agent = DynamicCodeAgent(adapted_client)
            adapted = self._generate_group(
                adapted_agent, holdout_goal, 1000, 1, holdout_evidence,
                "holdout_adapted", group_mod_id=holdout_group_mod_id,
                evaluation_seeds=holdout_seeds
            )[0]
            base_score = base.get("evaluation", {}).get("mean_objective_score", float("-inf"))
            adapted_score = adapted.get("evaluation", {}).get("mean_objective_score", float("-inf"))
            promoted = bool(adapted.get("evaluation", {}).get("status") == "passed"
                            and adapted_score >= base_score + margin)
            gate = {"base": base, "adapted": adapted, "required_margin": margin,
                    "observed_margin": round(adapted_score - base_score, 3), "promoted": promoted}
            if promoted:
                (ROOT / "configs/active_dynamic_adapter.json").write_text(
                    json.dumps({"adapter_name_or_path": str(adapter), "gate": gate},
                               ensure_ascii=False, indent=2), encoding="utf-8"
                )
            return gate
        finally:
            adapted_client.close()

    def close(self):
        self.client.close()


def main():
    parser = argparse.ArgumentParser(description="Verified dynamic LLM code-evolution loop")
    parser.add_argument("--config", default=str(ROOT / "configs/dynamic_llm.json"))
    parser.add_argument("--output", default=str(ROOT / "dynamic_artifacts/latest"))
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--seeds", default="101,102,103")
    parser.add_argument("--holdout-seeds", default="901,902,903")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--replan", action=argparse.BooleanOptionalAction, default=True,
                        help="Generate at least one revised candidate from measured evaluation each cycle")
    parser.add_argument("--revisions", type=int, default=1,
                        help="Number of replanning candidates per verified parent per cycle")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="Continue the dynamic loop from a previous state in the output directory")
    parser.add_argument("--promotion-margin", type=float, default=2.0)
    args = parser.parse_args()
    if args.cycles < 1 or args.candidates < 2:
        raise SystemExit("error: cycles must be positive and candidates must be at least 2 for DPO")
    seeds = [int(value) for value in args.seeds.split(",")]
    holdout = [int(value) for value in args.holdout_seeds.split(",")]
    if len(set(seeds) | set(holdout)) != len(set(seeds)) + len(set(holdout)):
        raise SystemExit("error: training and holdout seeds must be disjoint")
    loop = DynamicLoop(args.config, args.output, seeds, args.timeout,
                       replan=args.replan, revisions_per_candidate=args.revisions,
                       resume=args.resume)
    try:
        pairs, manifest = loop.evolve(args.cycles, args.candidates)
        extra = {"preference_manifest": manifest, "training_requested": args.train}
        if args.train:
            extra["promotion_gate"] = loop.train_and_gate(pairs, holdout, args.promotion_margin)
        state = loop._save_state("complete", extra)
        print(json.dumps({"status": state["status"], "candidates": len(loop.records),
                          "preference_pairs": manifest["pair_count"],
                          "promotion": extra.get("promotion_gate", {}).get("promoted")}, indent=2))
    except Exception as exc:
        loop._save_state("failed", {"error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        loop.close()


if __name__ == "__main__":
    main()
