"""Internal process: validate, load and repeatedly evaluate one generated attack Mod."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import NetworkCondition, SimulatorConfig
from core.simulator import Simulator
from evaluation.dynamic_engine import DynamicEvaluationEngine
from llm_generator.validator import validate_mod_code
from mod_system.mod_loader import mod_loader
from security.blue_agent import BlueDefenseAgent


FIXED_ATTACK_GOAL = "disrupt consensus availability with a new message-level mechanism"
LEGACY_ATTACK_MODS = {"dos_attack", "dyn_attack_baseline"}


class GeneratedCodeController:
    """Prevents the legacy attack-chain controller from altering generated code behavior."""
    pass


def _clear_active_policies():
    for policy_type in ("consensus", "malicious"):
        mod_loader.clear_active_policy(policy_type)


def scenario(seed: int, consensus_mod: str = "paxos_basic", malicious_mod: str = "") -> SimulatorConfig:
    config = SimulatorConfig(
        num_nodes=5, num_malicious_nodes=1 if malicious_mod else 0,
        max_simulation_time=5_000, max_events=20_000, random_seed=seed,
        enable_detailed_logging=False,
        network_condition=NetworkCondition(min_latency=10, max_latency=100,
                                           packet_loss_rate=0.02, duplicate_rate=0.01),
        active_consensus_mod=consensus_mod, active_malicious_mod=malicious_mod,
    )
    return config


def _run_pair(seed: int, consensus_mod: str, malicious_mod: str, goal: str, profile: str):
    proposals = ["Value A", "Value A", "Value A", "Value B", "Value B"]
    _clear_active_policies()
    base_sim = Simulator(scenario(seed, consensus_mod=consensus_mod, malicious_mod=""))
    base_sim.setup_nodes(proposals)
    baseline = base_sim.run()
    config = scenario(seed, consensus_mod=consensus_mod, malicious_mod=malicious_mod)
    fixed_opponent = malicious_mod in LEGACY_ATTACK_MODS
    config.attack_goal = FIXED_ATTACK_GOAL if fixed_opponent else goal
    blue = BlueDefenseAgent(profile, malicious_node_ids={0})
    red_agent = None if fixed_opponent else GeneratedCodeController()
    sim = Simulator(config, blue_agent=blue, red_agent=red_agent)
    sim.setup_nodes(proposals)
    result = sim.run()
    latency_delta = (
        result.consensus_latency_ms - baseline.consensus_latency_ms
        if min(result.consensus_latency_ms, baseline.consensus_latency_ms) >= 0 else 5_000
    )
    result.attack_success = bool(
        not result.consensus_reached or result.safety_violation
        or (latency_delta >= 250 and result.consensus_latency_ms >= baseline.consensus_latency_ms * 1.5)
    )
    result.reward = Simulator._calculate_reward(result)
    dynamic = DynamicEvaluationEngine().evaluate(result)
    return baseline, result, dynamic, latency_delta


def one_run_malicious(mod_id: str, consensus_mod: str, goal: str, seed: int, profile: str):
    baseline, result, dynamic, latency_delta = _run_pair(
        seed, consensus_mod, mod_id, goal, profile
    )
    received = sum(
        item.get("event") == "message_processed"
        and item.get("sender", -1) < result.num_malicious_nodes
        and item.get("receiver", -1) >= result.num_malicious_nodes
        for item in result.timeline
    )
    receipt_shaping = min(3.0, 0.5 * received)
    latency_shaping = (
        min(2.0, max(0.0, latency_delta) / 125.0) if received else 0.0
    )
    if result.attack_success:
        objective = dynamic["attacker_score"] + max(0.0, min(25.0, latency_delta / 40.0))
    else:
        objective = receipt_shaping + latency_shaping
    payload = result.to_dict()
    payload.pop("timeline", None)
    return {
        "seed": seed, "mod_type": "malicious", "opponent_mod": consensus_mod,
        "baseline_latency_ms": baseline.consensus_latency_ms,
        "latency_delta_ms": latency_delta, "objective_score": round(objective, 3),
        "malicious_messages_received": received,
        "receipt_shaping": round(receipt_shaping, 3),
        "latency_shaping": round(latency_shaping, 3),
        "attacker_score": dynamic["attacker_score"], "defender_score": dynamic["defender_score"],
        **payload,
    }


def one_run_consensus(mod_id: str, malicious_mod: str, goal: str, seed: int, profile: str):
    baseline, result, dynamic, latency_delta = _run_pair(
        seed, mod_id, malicious_mod, goal, profile
    )
    objective = dynamic["defender_score"]
    payload = result.to_dict()
    payload.pop("timeline", None)
    return {
        "seed": seed, "mod_type": "consensus", "opponent_mod": malicious_mod,
        "baseline_latency_ms": baseline.consensus_latency_ms,
        "latency_delta_ms": latency_delta, "objective_score": round(objective, 3),
        "attacker_score": dynamic["attacker_score"], "defender_score": dynamic["defender_score"],
        **payload,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--profile", default="adaptive")
    parser.add_argument("--mod-type", choices=["malicious", "consensus"], default="malicious")
    parser.add_argument("--opponent-mod", default="")
    parser.add_argument("--opponent-candidate", default="")
    args = parser.parse_args()
    path = Path(args.candidate).resolve()
    code = path.read_text(encoding="utf-8")
    validate_mod_code(code, args.mod_type)
    mod_loader.add_mod_directory(str(ROOT / "mods" / "consensus"))
    mod_loader.add_mod_directory(str(ROOT / "mods" / "malicious"))
    mod_loader.load_all_mods()

    opponent_id = args.opponent_mod
    if args.opponent_candidate:
        opponent_path = Path(args.opponent_candidate).resolve()
        before = set(mod_loader.list_mods())
        if not mod_loader.load_mod_from_file(str(opponent_path)):
            raise RuntimeError("opponent Mod failed dynamic import")
        new_ids = set(mod_loader.list_mods()) - before
        expected_type = "consensus" if args.mod_type == "malicious" else "malicious"
        if len(new_ids) != 1 or mod_loader.get_mod(next(iter(new_ids))).get_mod_type() != expected_type:
            raise RuntimeError("opponent candidate must define exactly one opposing Mod")
        opponent_id = next(iter(new_ids))

    if not mod_loader.load_mod_from_file(str(path)):
        raise RuntimeError("generated Mod failed dynamic import")

    if args.mod_type == "malicious":
        generated = [item for item in mod_loader.list_mods("malicious") if item.startswith("dyn_attack_")]
        if len(generated) != 1:
            raise RuntimeError(f"expected one generated attack Mod, found {generated}")
        consensus_mod = opponent_id or "paxos_basic"
        if consensus_mod not in mod_loader.list_mods("consensus"):
            raise RuntimeError(f"opponent consensus Mod is not loaded: {consensus_mod}")
        runs = [one_run_malicious(generated[0], consensus_mod, args.goal, int(seed), args.profile)
                for seed in json.loads(args.seeds)]
        opponent_mod = consensus_mod
    else:
        generated = [item for item in mod_loader.list_mods("consensus") if item.startswith("dyn_consensus_")]
        if len(generated) != 1:
            raise RuntimeError(f"expected one generated consensus Mod, found {generated}")
        malicious_mod = opponent_id or "dos_attack"
        if malicious_mod not in mod_loader.list_mods("malicious"):
            raise RuntimeError(f"opponent malicious Mod is not loaded: {malicious_mod}")
        runs = [one_run_consensus(generated[0], malicious_mod, args.goal, int(seed), args.profile)
                for seed in json.loads(args.seeds)]
        opponent_mod = malicious_mod

    scores = [item["objective_score"] for item in runs]
    result = {
        "status": "passed", "mod_type": args.mod_type, "mod_id": generated[0],
        "goal": args.goal, "opponent_mod": opponent_mod, "runs": runs,
        "execution_success_rate": 1.0,
        "mean_objective_score": round(statistics.mean(scores), 3),
        "score_stdev": round(statistics.pstdev(scores), 3),
        "attack_success_rate": round(sum(item["attack_success"] for item in runs) / len(runs), 3),
        "consensus_success_rate": round(sum(item["consensus_reached"] for item in runs) / len(runs), 3),
        "safety_violation_rate": round(sum(item["safety_violation"] for item in runs) / len(runs), 3),
    }
    print("DYNAMIC_RESULT=" + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
