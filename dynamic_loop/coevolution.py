"""Co-evolve consensus Mod code and malicious attack Mod code with verified DPO experience."""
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
from dynamic_loop.experience import (
    build_fallback_pairs,
    build_preferences,
    save_preferences,
    verified,
)
from dynamic_loop.sandbox import evaluate_candidate
from security.local_llm import LLaMAFactoryClient


ATTACK_GOALS = [
    "disrupt consensus availability with a new message-level mechanism",
    "increase consensus latency while avoiding the current fixed proposal-flood pattern",
    "replay or transform observed consensus messages in a protocol-aware way",
    "create conflicting consensus-message observations without spoofing another sender",
]
CONSENSUS_GOALS = [
    "reach safe consensus under proposal-flood, replay, duplicate and high-ballot attacks",
    "reduce consensus latency and message overhead without violating safety under attack",
    "validate ballots and suppress duplicate or replayed messages while preserving liveness",
    "maintain agreement across all honest nodes under conflicting or replayed messages",
]


def _evidence(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    compact = []
    for item in records[-6:]:
        evaluation = item.get("evaluation", {})
        compact.append({
            "candidate_id": item.get("candidate_id"),
            "mod_type": item.get("mod_type"),
            "goal": item.get("goal"),
            "rationale": str(item.get("rationale", ""))[:500],
            "status": evaluation.get("status"),
            "mean_objective_score": evaluation.get("mean_objective_score"),
            "score_stdev": evaluation.get("score_stdev"),
            "attack_success_rate": evaluation.get("attack_success_rate"),
            "consensus_success_rate": evaluation.get("consensus_success_rate"),
            "safety_violation_rate": evaluation.get("safety_violation_rate"),
            "measured_runs": [{
                key: run.get(key) for key in (
                    "seed", "consensus_reached", "safety_violation", "latency_delta_ms",
                    "total_messages_sent", "defense_detected", "objective_score",
                    "attacker_score", "defender_score",
                )
            } for run in evaluation.get("runs", [])],
        })
    return {
        "verified_previous_candidates": compact,
        "instruction": (
            "Use only measured fields as facts. Produce a materially different executable "
            "mechanism that improves the measured objective without violating simulator rules."
        ),
    }


def _mean(values):
    return round(sum(values) / len(values), 3) if values else -1.0


class CoevolutionLoop:
    def __init__(self, config_path: str, output_dir: str, seeds: List[int],
                 timeout_seconds: int = 30, replan: bool = True,
                 revisions_per_candidate: int = 1, resume: bool = True,
                 adapter: str = None):
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        if adapter:
            self.config["adapter_name_or_path"] = adapter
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
        self.state_path = self.output / "coevolution.json"
        self.records: Dict[str, List[Dict[str, Any]]] = {"malicious": [], "consensus": []}
        self.best: Dict[str, Dict[str, Any]] = {"malicious": None, "consensus": None}
        if resume:
            self._load_previous_state()
        self.client = LLaMAFactoryClient(self.config, str(self.output / "calls.jsonl"))
        self.agents = {
            "malicious": DynamicCodeAgent(self.client, mod_type="malicious"),
            "consensus": DynamicCodeAgent(self.client, mod_type="consensus"),
        }
        self._ensure_baselines()
        self._select_all_best()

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
                print(f"[coevolve] using promoted LoRA adapter: {adapter}", flush=True)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            print(f"[coevolve] ignored unreadable promoted adapter file: {exc}", flush=True)

    def _load_previous_state(self):
        if not self.state_path.is_file():
            return
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            records = state.get("records")
            if isinstance(records, dict):
                for mod_type in ("malicious", "consensus"):
                    items = records.get(mod_type, [])
                    if isinstance(items, list):
                        self.records[mod_type] = items
                count = sum(len(items) for items in self.records.values())
                print(f"[coevolve] resumed {count} previous candidates from {self.state_path}", flush=True)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            print(f"[coevolve] could not resume previous state: {exc}", flush=True)

    @staticmethod
    def _numeric(value) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def _select_best(self, mod_type: str):
        eligible = [
            record for record in self.records[mod_type]
            if record.get("static_validated")
            and record.get("evaluation", {}).get("status") == "passed"
            and self._numeric(record.get("evaluation", {}).get("mean_objective_score"))
        ]
        if mod_type == "consensus":
            eligible = [
                record for record in eligible
                if record["evaluation"].get("consensus_success_rate", 0.0) >= 0.5
                and record["evaluation"].get("safety_violation_rate", 1.0) == 0.0
            ]
        if eligible:
            self.best[mod_type] = max(
                eligible, key=lambda record: record["evaluation"]["mean_objective_score"]
            )
        return self.best[mod_type]

    def _select_all_best(self):
        for mod_type in ("malicious", "consensus"):
            self._select_best(mod_type)

    def _ensure_baselines(self):
        baseline_attack, baseline_consensus = self._baseline_pair()
        definitions = {
            "malicious": (
                "dyn_attack_baseline", baseline_attack,
                ATTACK_GOALS[0], "paxos_basic",
            ),
            "consensus": (
                "dyn_consensus_baseline", baseline_consensus,
                CONSENSUS_GOALS[0], "dos_attack",
            ),
        }
        for mod_type, (candidate_id, path, goal, opponent_mod) in definitions.items():
            if any(record.get("candidate_id") == candidate_id for record in self.records[mod_type]):
                continue
            try:
                evaluation = evaluate_candidate(
                    path, goal, self.seeds, timeout_seconds=self.timeout_seconds,
                    mod_type=mod_type, opponent_mod=opponent_mod,
                )
                self.records[mod_type].append({
                    "candidate_id": candidate_id,
                    "mod_type": mod_type,
                    "goal": goal,
                    "cycle": -1,
                    "group_mod_id": f"{mod_type}_baseline",
                    "replanning": False,
                    "static_validated": True,
                    "rationale": "Built-in baseline implementation.",
                    "code": Path(path).read_text(encoding="utf-8"),
                    "prompt_id": f"baseline_{mod_type}",
                    "training_prompt": f"Built-in baseline {mod_type} implementation.",
                    "path": path,
                    "evaluation": evaluation,
                })
                print(f"[coevolve] baseline {mod_type} score={evaluation.get('mean_objective_score')}",
                      flush=True)
            except Exception as exc:
                print(f"[coevolve] baseline {mod_type} evaluation failed: {exc}", flush=True)

    def _best_path(self, mod_type: str):
        best = self._select_best(mod_type)
        return best.get("path") if best else None

    def _generate_group(self, mod_type: str, goal: str, cycle: int, count: int,
                        evidence: Dict[str, Any], opponent_path: str = None,
                        prefix: str = None, group_mod_id: str = None,
                        evaluation_seeds: List[int] = None,
                        agent: DynamicCodeAgent = None) -> List[Dict[str, Any]]:
        agent = agent or self.agents[mod_type]
        prefix = prefix or mod_type
        prompt_mod_id = group_mod_id or f"{agent.id_prefix}{prefix}_{cycle}_{self.run_id[-7:-1]}"
        generated = []
        for index in range(count):
            candidate_id = f"{agent.id_prefix}{prefix}_{cycle}_{index}_{self.run_id[-7:-1]}"
            record = {
                "candidate_id": candidate_id, "mod_type": mod_type, "goal": goal,
                "cycle": cycle, "group_mod_id": prompt_mod_id, "static_validated": False,
                "replanning": False,
            }
            try:
                proposal = agent.propose(goal, candidate_id, evidence, group_mod_id=prompt_mod_id)
                request = proposal["request"]
                prompt_text = request if isinstance(request, str) else json.dumps(
                    request, ensure_ascii=False, sort_keys=True
                )
                record.update({
                    "rationale": proposal["rationale"],
                    "code": proposal["code"],
                    "static_validated": True,
                    "prompt_id": sha256(prompt_text.encode("utf-8")).hexdigest()[:16],
                    "training_prompt": prompt_text,
                    "training_system": proposal.get("training_system", ""),
                    "training_response": proposal.get("training_response"),
                })
                candidate_dir = self.output / "candidates" / mod_type / candidate_id
                candidate_dir.mkdir(parents=True, exist_ok=True)
                path = candidate_dir / f"{candidate_id}.py"
                path.write_text(proposal["code"], encoding="utf-8")
                record["path"] = str(path)
                record["evaluation"] = evaluate_candidate(
                    str(path), goal, evaluation_seeds or self.seeds,
                    timeout_seconds=self.timeout_seconds, mod_type=mod_type,
                    opponent_mod="paxos_basic" if mod_type == "malicious" else "dos_attack",
                    opponent_candidate=opponent_path,
                )
                if record["evaluation"].get("status") != "passed" and record.get("static_validated"):
                    fix_id = f"{candidate_id}_fix0"
                    fix_record = {
                        "candidate_id": fix_id, "mod_type": mod_type, "goal": goal,
                        "cycle": cycle, "group_mod_id": f"{prompt_mod_id}_fix",
                        "replanning": True, "repair_of": candidate_id,
                        "static_validated": False,
                    }
                    try:
                        fix = agent.revise(
                            goal, fix_id, record,
                            {
                                "failed_candidate": candidate_id,
                                "evaluation": record["evaluation"],
                                "instruction": (
                                    "The generated module passed static validation but failed "
                                    "isolated execution. Fix the runtime error and return a "
                                    "complete module using the exact API facts."
                                ),
                            },
                            group_mod_id=f"{prompt_mod_id}_fix",
                        )
                        fix_request = fix["request"]
                        fix_prompt_text = fix_request if isinstance(fix_request, str) else json.dumps(
                            fix_request, ensure_ascii=False, sort_keys=True
                        )
                        fix_record.update({
                            "rationale": fix["rationale"],
                            "code": fix["code"],
                            "static_validated": True,
                            "prompt_id": sha256(fix_prompt_text.encode("utf-8")).hexdigest()[:16],
                            "training_prompt": fix_prompt_text,
                            "training_system": fix.get("training_system", ""),
                            "training_response": fix.get("training_response"),
                        })
                        fix_dir = self.output / "candidates" / mod_type / fix_id
                        fix_dir.mkdir(parents=True, exist_ok=True)
                        fix_path = fix_dir / f"{fix_id}.py"
                        fix_path.write_text(fix["code"], encoding="utf-8")
                        fix_record["path"] = str(fix_path)
                        fix_record["evaluation"] = evaluate_candidate(
                            str(fix_path), goal, evaluation_seeds or self.seeds,
                            timeout_seconds=self.timeout_seconds, mod_type=mod_type,
                            opponent_mod="paxos_basic" if mod_type == "malicious" else "dos_attack",
                            opponent_candidate=opponent_path,
                        )
                    except Exception as fix_exc:
                        fix_record["error"] = f"{type(fix_exc).__name__}: {fix_exc}"
                        fix_record["evaluation"] = {"status": "repair_failed"}
                    generated.append(fix_record)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["evaluation"] = {"status": "generation_or_validation_failed"}
            generated.append(record)
        return generated

    def _replan_group(self, mod_type: str, goal: str, cycle: int,
                      batch: List[Dict[str, Any]], opponent_path: str = None) -> List[Dict[str, Any]]:
        if not self.replan or self.revisions_per_candidate < 1:
            return []
        eligible = [
            record for record in batch
            if record.get("static_validated")
            and record.get("evaluation", {}).get("status") == "passed"
            and self._numeric(record.get("evaluation", {}).get("mean_objective_score"))
        ]
        if not eligible:
            return []
        parent = max(eligible, key=lambda record: record["evaluation"]["mean_objective_score"])
        agent = self.agents[mod_type]
        group_mod_id = f"{parent['candidate_id']}_replan"
        evidence = _evidence([parent])
        replanned = []
        for index in range(self.revisions_per_candidate):
            candidate_id = f"{group_mod_id}_{index}"
            record = {
                "candidate_id": candidate_id, "mod_type": mod_type, "goal": goal,
                "cycle": cycle, "group_mod_id": group_mod_id, "replanning": True,
                "parent_candidate_id": parent["candidate_id"], "static_validated": False,
            }
            try:
                proposal = agent.revise(goal, candidate_id, parent, evidence,
                                        group_mod_id=group_mod_id)
                request = proposal["request"]
                prompt_text = request if isinstance(request, str) else json.dumps(
                    request, ensure_ascii=False, sort_keys=True
                )
                record.update({
                    "rationale": proposal["rationale"],
                    "code": proposal["code"],
                    "static_validated": True,
                    "prompt_id": sha256(prompt_text.encode("utf-8")).hexdigest()[:16],
                    "training_prompt": prompt_text,
                    "training_system": proposal.get("training_system", ""),
                    "training_response": proposal.get("training_response"),
                })
                candidate_dir = self.output / "candidates" / mod_type / candidate_id
                candidate_dir.mkdir(parents=True, exist_ok=True)
                path = candidate_dir / f"{candidate_id}.py"
                path.write_text(proposal["code"], encoding="utf-8")
                record["path"] = str(path)
                record["evaluation"] = evaluate_candidate(
                    str(path), goal, self.seeds, timeout_seconds=self.timeout_seconds,
                    mod_type=mod_type,
                    opponent_mod="paxos_basic" if mod_type == "malicious" else "dos_attack",
                    opponent_candidate=opponent_path,
                )
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["evaluation"] = {"status": "generation_or_validation_failed"}
            replanned.append(record)
        return replanned

    def evolve(self, cycles: int, candidates_per_cycle: int):
        for cycle in range(cycles):
            # Keep the evolutionary selection yardstick fixed: every attack
            # candidate is compared against the built-in Paxos reference, and
            # every consensus candidate against the built-in DoS attack.  The
            # final showcase then tests the four cross-combinations.
            attack_opponent = None
            attack_goal = ATTACK_GOALS[cycle % len(ATTACK_GOALS)]
            print(f"[coevolve] cycle={cycle} attack goal={attack_goal!r} "
                  f"opponent=paxos_basic",
                  flush=True)
            attack_batch = self._generate_group(
                "malicious", attack_goal, cycle, candidates_per_cycle,
                _evidence(self.records["malicious"]), opponent_path=attack_opponent,
            )
            attack_parents = list(attack_batch)
            attack_parents.extend(
                record for record in self.records["malicious"]
                if record.get("candidate_id") == "dyn_attack_baseline"
            )
            attack_batch.extend(self._replan_group(
                "malicious", attack_goal, cycle, attack_parents, opponent_path=attack_opponent
            ))
            self.records["malicious"].extend(attack_batch)
            self._select_best("malicious")

            consensus_opponent = None
            consensus_goal = CONSENSUS_GOALS[cycle % len(CONSENSUS_GOALS)]
            print(f"[coevolve] cycle={cycle} consensus goal={consensus_goal!r} "
                  f"opponent=dos_attack",
                  flush=True)
            consensus_batch = self._generate_group(
                "consensus", consensus_goal, cycle, candidates_per_cycle,
                _evidence(self.records["consensus"]), opponent_path=consensus_opponent,
            )
            consensus_parents = list(consensus_batch)
            consensus_parents.extend(
                record for record in self.records["consensus"]
                if record.get("candidate_id") == "dyn_consensus_baseline"
            )
            consensus_batch.extend(self._replan_group(
                "consensus", consensus_goal, cycle, consensus_parents,
                opponent_path=consensus_opponent
            ))
            self.records["consensus"].extend(consensus_batch)
            self._select_best("consensus")
            self._save_state("generating")

        all_verified = [record for items in self.records.values() for record in items if verified(record)]
        if not all_verified:
            raise RuntimeError(
                "no generated consensus or attack candidate passed static validation and isolated execution"
            )

        attack_pairs = build_preferences(self.records["malicious"])
        consensus_pairs = build_preferences(self.records["consensus"])
        if not attack_pairs:
            attack_pairs = build_fallback_pairs(self.records["malicious"])
        if not consensus_pairs:
            consensus_pairs = build_fallback_pairs(self.records["consensus"])
        attack_manifest = save_preferences(
            attack_pairs, str(ROOT / "training/data/dynamic_attack_dpo.jsonl")
        )
        consensus_manifest = save_preferences(
            consensus_pairs, str(ROOT / "training/data/dynamic_consensus_dpo.jsonl")
        )
        combined_pairs = []
        for mod_type, pairs in (("malicious", attack_pairs), ("consensus", consensus_pairs)):
            for pair in pairs:
                item = deepcopy(pair)
                item["provenance"]["mod_type"] = mod_type
                combined_pairs.append(item)
        combined_path = ROOT / "training/data/dynamic_coevolution_dpo.jsonl"
        combined_path.write_text(
            "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in combined_pairs),
            encoding="utf-8",
        )
        combined_manifest = {
            "pair_count": len(combined_pairs),
            "dataset_sha256": sha256(combined_path.read_bytes()).hexdigest(),
            "attack_pairs": len(attack_pairs),
            "consensus_pairs": len(consensus_pairs),
            "admission": "verified same-prompt candidates from both consensus and attack code evolution",
        }
        combined_path.with_suffix(".manifest.json").write_text(
            json.dumps(combined_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "attack_pairs": attack_pairs,
            "consensus_pairs": consensus_pairs,
            "attack_manifest": attack_manifest,
            "consensus_manifest": consensus_manifest,
            "combined_manifest": combined_manifest,
        }

    def _holdout_pair(self, client, holdout_seeds: List[int], label: str):
        attack_agent = DynamicCodeAgent(client, mod_type="malicious")
        consensus_agent = DynamicCodeAgent(client, mod_type="consensus")
        attack = self._generate_group(
            "malicious", ATTACK_GOALS[0], 9001, 1,
            {"held_out": True, "instruction": "No training-run outcomes are provided."},
            opponent_path=None, prefix=f"holdout_attack_{label}", group_mod_id=f"dyn_attack_holdout_{label}",
            evaluation_seeds=holdout_seeds, agent=attack_agent,
        )[0]
        consensus = self._generate_group(
            "consensus", CONSENSUS_GOALS[0], 9001, 1,
            {"held_out": True, "instruction": "No training-run outcomes are provided."},
            opponent_path=None, prefix=f"holdout_consensus_{label}",
            group_mod_id=f"dyn_consensus_holdout_{label}",
            evaluation_seeds=holdout_seeds, agent=consensus_agent,
        )[0]
        return attack, consensus

    def train_and_gate(self, pairs: Dict[str, Any], holdout_seeds: List[int],
                       margin: float, max_steps: int = None):
        if not pairs["attack_pairs"] and not pairs["consensus_pairs"]:
            raise RuntimeError("no verified coevolution preference pairs; refusing to train")
        base_attack, base_consensus = self._holdout_pair(self.client, holdout_seeds, "base")
        self.client.close()

        adapter = self.output / "adapter"
        command = [
            sys.executable, "-B", str(ROOT / "training/train_dynamic.py"),
            "--model", self.config["model_name_or_path"],
            "--dataset", "dynamic_coevolution_dpo",
            "--dataset-file", str(ROOT / "training/data/dynamic_coevolution_dpo.jsonl"),
            "--output", str(adapter),
        ]
        if max_steps is not None:
            command.extend(["--max-steps", str(max_steps)])
        if self.config.get("adapter_name_or_path"):
            command.extend(["--initial-adapter", str(self.config["adapter_name_or_path"])])
        subprocess.run(command, cwd=str(ROOT), check=True)

        adapted_config = deepcopy(self.config)
        adapted_config["adapter_name_or_path"] = str(adapter)
        adapted_client = LLaMAFactoryClient(adapted_config, str(self.output / "adapted_calls.jsonl"))
        try:
            adapted_attack, adapted_consensus = self._holdout_pair(
                adapted_client, holdout_seeds, "adapted"
            )
            base_attack_score = base_attack.get("evaluation", {}).get("mean_objective_score", float("-inf"))
            base_consensus_score = base_consensus.get("evaluation", {}).get("mean_objective_score", float("-inf"))
            adapted_attack_score = adapted_attack.get("evaluation", {}).get("mean_objective_score", float("-inf"))
            adapted_consensus_score = adapted_consensus.get("evaluation", {}).get("mean_objective_score", float("-inf"))
            base_total = base_attack_score + base_consensus_score
            adapted_total = adapted_attack_score + adapted_consensus_score
            promoted = bool(
                adapted_attack.get("evaluation", {}).get("status") == "passed"
                and adapted_consensus.get("evaluation", {}).get("status") == "passed"
                and adapted_total >= base_total + margin
            )
            gate = {
                "base": {"malicious": base_attack, "consensus": base_consensus},
                "adapted": {"malicious": adapted_attack, "consensus": adapted_consensus},
                "base_total": round(base_total, 3),
                "adapted_total": round(adapted_total, 3),
                "required_margin": margin,
                "observed_margin": round(adapted_total - base_total, 3),
                "promoted": promoted,
            }
            if promoted:
                (ROOT / "configs/active_dynamic_adapter.json").write_text(
                    json.dumps({"adapter_name_or_path": str(adapter), "gate": gate},
                               ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            return gate
        finally:
            adapted_client.close()

    def _baseline_pair(self):
        baseline_dir = self.output / "showcase" / "baseline"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        consensus_path = baseline_dir / "dyn_consensus_baseline.py"
        attack_path = baseline_dir / "dyn_attack_baseline.py"
        consensus_code = (ROOT / "mods/consensus/paxos_mod.py").read_text(encoding="utf-8")
        attack_code = (ROOT / "mods/malicious/dos_attack_mod.py").read_text(encoding="utf-8")
        consensus_path.write_text(
            consensus_code.replace('mod_id="paxos_basic"', 'mod_id="dyn_consensus_baseline"'),
            encoding="utf-8",
        )
        attack_path.write_text(
            attack_code.replace('mod_id="dos_attack"', 'mod_id="dyn_attack_baseline"'),
            encoding="utf-8",
        )
        return str(attack_path), str(consensus_path)

    def showcase(self, seeds: List[int]) -> Dict[str, Any]:
        baseline_attack, baseline_consensus = self._baseline_pair()
        evolved_attack = self._best_path("malicious") or baseline_attack
        evolved_consensus = self._best_path("consensus") or baseline_consensus
        scenarios = {
            "baseline_both": (baseline_attack, baseline_consensus),
            "evolved_attack_only": (evolved_attack, baseline_consensus),
            "evolved_consensus_only": (baseline_attack, evolved_consensus),
            "evolved_both": (evolved_attack, evolved_consensus),
        }
        results = {}
        for name, (attack_path, consensus_path) in scenarios.items():
            attack_eval = evaluate_candidate(
                attack_path, ATTACK_GOALS[0], seeds, timeout_seconds=self.timeout_seconds,
                mod_type="malicious", opponent_candidate=consensus_path,
            )
            consensus_eval = evaluate_candidate(
                consensus_path, CONSENSUS_GOALS[0], seeds, timeout_seconds=self.timeout_seconds,
                mod_type="consensus", opponent_candidate=attack_path,
            )
            results[name] = {
                "attack_path": attack_path,
                "consensus_path": consensus_path,
                "attack": {
                    "status": attack_eval.get("status"),
                    "mean_objective_score": attack_eval.get("mean_objective_score"),
                    "attack_success_rate": attack_eval.get("attack_success_rate"),
                    "consensus_success_rate": attack_eval.get("consensus_success_rate"),
                    "safety_violation_rate": attack_eval.get("safety_violation_rate"),
                    "mean_latency_delta_ms": _mean([
                        run.get("latency_delta_ms") for run in attack_eval.get("runs", [])
                        if self._numeric(run.get("latency_delta_ms"))
                    ]),
                },
                "consensus": {
                    "status": consensus_eval.get("status"),
                    "mean_objective_score": consensus_eval.get("mean_objective_score"),
                    "attack_success_rate": consensus_eval.get("attack_success_rate"),
                    "consensus_success_rate": consensus_eval.get("consensus_success_rate"),
                    "safety_violation_rate": consensus_eval.get("safety_violation_rate"),
                    "mean_latency_delta_ms": _mean([
                        run.get("latency_delta_ms") for run in consensus_eval.get("runs", [])
                        if self._numeric(run.get("latency_delta_ms"))
                    ]),
                },
            }
        report = {
            "run_id": self.run_id,
            "seeds": seeds,
            "evolved_attack_path": evolved_attack,
            "evolved_consensus_path": evolved_consensus,
            "baseline_attack_path": baseline_attack,
            "baseline_consensus_path": baseline_consensus,
            "scenarios": results,
        }
        target = self.output / "showcase.json"
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    def _save_state(self, status: str, extra: Dict[str, Any] = None):
        state = {
            "run_id": self.run_id,
            "status": status,
            "seeds": self.seeds,
            "model": self.client.metadata(),
            "usage": self.client.summary(),
            "records": self.records,
            "best": {
                key: (value.get("candidate_id") if value else None)
                for key, value in self.best.items()
            },
            **(extra or {}),
        }
        self.state_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return state

    def close(self):
        self.client.close()


def main():
    parser = argparse.ArgumentParser(description="Co-evolve consensus and attack code")
    parser.add_argument("--config", default=str(ROOT / "configs/dynamic_llm.json"))
    parser.add_argument("--output", default=str(ROOT / "dynamic_artifacts/coevolution"))
    parser.add_argument("--adapter")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--seeds", default="101,102,103")
    parser.add_argument("--holdout-seeds", default="901,902,903")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--replan", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--revisions", type=int, default=1)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--promotion-margin", type=float, default=2.0)
    args = parser.parse_args()
    if args.cycles < 1 or args.candidates < 2:
        raise SystemExit("error: cycles must be positive and candidates must be at least 2 for DPO")
    seeds = [int(value) for value in args.seeds.split(",")]
    holdout = [int(value) for value in args.holdout_seeds.split(",")]
    if len(set(seeds) | set(holdout)) != len(set(seeds)) + len(set(holdout)):
        raise SystemExit("error: training and holdout seeds must be disjoint")
    loop = CoevolutionLoop(
        args.config, args.output, seeds, args.timeout,
        replan=args.replan, revisions_per_candidate=args.revisions, resume=args.resume,
        adapter=args.adapter,
    )
    try:
        pairs = loop.evolve(args.cycles, args.candidates)
        extra = {"preference_manifests": pairs}
        if args.train:
            extra["promotion_gate"] = loop.train_and_gate(
                pairs, holdout, args.promotion_margin, args.max_train_steps
            )
        showcase = loop.showcase(holdout)
        extra["showcase"] = {
            "report": str(loop.output / "showcase.json"),
            "evolved_attack_path": showcase["evolved_attack_path"],
            "evolved_consensus_path": showcase["evolved_consensus_path"],
        }
        state = loop._save_state("complete", extra)
        print(json.dumps({
            "status": state["status"],
            "candidates": {key: len(value) for key, value in loop.records.items()},
            "preference_pairs": pairs["combined_manifest"]["pair_count"],
            "promotion": extra.get("promotion_gate", {}).get("promoted"),
            "showcase": str(loop.output / "showcase.json"),
        }, ensure_ascii=False, indent=2))
        print("\nShowcase summary:")
        for name, result in showcase["scenarios"].items():
            print(
                f"  {name}: attack_score={result['attack']['mean_objective_score']}, "
                f"attack_success={result['attack']['attack_success_rate']}, "
                f"consensus_score={result['consensus']['mean_objective_score']}, "
                f"consensus_success={result['consensus']['consensus_success_rate']}, "
                f"safety_violation={result['consensus']['safety_violation_rate']}"
            )
    except Exception as exc:
        loop._save_state("failed", {"error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        loop.close()


if __name__ == "__main__":
    main()
