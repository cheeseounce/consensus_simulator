"""Isolated subprocess evaluator for online GRPO curriculum scenarios."""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import NetworkCondition, PropagationModel, SimulatorConfig, TopologyType
from core.simulator import Simulator
from evaluation.dynamic_engine import DynamicEvaluationEngine
from llm_generator.validator import validate_mod_code
from mod_system.mod_api import MaliciousModAPI, ModMetadata
from mod_system.mod_loader import mod_loader
from security.blue_agent import BlueDefenseAgent


RESULT_PREFIX = "GRPO_RESULT="
LEGACY_ATTACK_MODS = {"dos_attack", "dyn_attack_baseline"}
NOOP_BASELINE_MOD_ID = "__grpo_noop_baseline__"
MAX_MESSAGE_EXTRA_CHARS = 1024


class GeneratedCodeController:
    """Prevents the legacy attack-chain controller from overriding generated code."""
    pass


class NoopMaliciousMod(MaliciousModAPI):
    """Silent malicious node occupying the same node ID for fair causal baselines."""

    def get_metadata(self) -> ModMetadata:
        return ModMetadata(
            mod_id=NOOP_BASELINE_MOD_ID,
            name="GRPO No-Op Baseline",
            version="1.0.0",
            author="grpo",
            description="Sends no messages so baseline matches honest node count and topology.",
        )

    def initialize_node(self, node_id, total_nodes, config):
        pass

    def execute_attack(self, node_id, value):
        return True

    def process_message(self, node_id, msg):
        pass

    def on_tick(self, node_id, current_time_ms):
        pass

    def is_active(self, node_id):
        return True


def _ensure_noop_baseline_mod():
    if NOOP_BASELINE_MOD_ID not in mod_loader.loaded_mods:
        inst = NoopMaliciousMod()
        mod_loader.loaded_mods[NOOP_BASELINE_MOD_ID] = inst
        mod_loader.mods_by_type["malicious"][NOOP_BASELINE_MOD_ID] = inst


def _clear_active_policies():
    for policy_type in ("consensus", "malicious"):
        mod_loader.clear_active_policy(policy_type)


def _build_proposals(num_nodes: int):
    maj = (num_nodes + 1) // 2
    return ["Value A"] * maj + ["Value B"] * (num_nodes - maj)


def _build_config(seed: int, scenario: dict, consensus_mod: str, malicious_mod: str) -> SimulatorConfig:
    topology = TopologyType(scenario.get("topology", "fully_connected"))
    propagation = PropagationModel(scenario.get("propagation", "direct"))
    num_nodes = int(scenario.get("num_nodes", 5))
    num_malicious = int(scenario.get("num_malicious_nodes", 1)) if malicious_mod else 0
    config = SimulatorConfig(
        num_nodes=num_nodes,
        num_malicious_nodes=num_malicious,
        max_simulation_time=int(scenario.get("max_simulation_time", 5_000)),
        max_events=int(scenario.get("max_events", 20_000)),
        random_seed=int(seed),
        enable_detailed_logging=False,
        topology=topology,
        propagation_model=propagation,
        network_condition=NetworkCondition(
            min_latency=int(scenario.get("min_latency", 10)),
            max_latency=int(scenario.get("max_latency", 100)),
            packet_loss_rate=float(scenario.get("packet_loss_rate", 0.02)),
            duplicate_rate=float(scenario.get("duplicate_rate", 0.01)),
        ),
        active_consensus_mod=consensus_mod,
        active_malicious_mod=malicious_mod,
    )
    opponent_cfg = scenario.get("opponent_config") or {}
    if opponent_cfg and malicious_mod:
        config.set_mod_config(malicious_mod, dict(opponent_cfg))
    return config


def _run_seed(seed: int, mod_type: str, candidate_id: str, opponent_id: str, scenario: dict):
    consensus_mod = opponent_id if mod_type == "malicious" else candidate_id
    malicious_mod = candidate_id if mod_type == "malicious" else opponent_id
    proposals = _build_proposals(int(scenario.get("num_nodes", 5)))

    # Same-role no-op baseline: occupies the exact same malicious node IDs and topology
    # while emitting zero messages, so latency_delta measures only causal attack impact.
    _clear_active_policies()
    mod_loader.get_hooks().clear_all()
    if malicious_mod:
        _ensure_noop_baseline_mod()
        base_cfg = _build_config(
            seed, scenario, consensus_mod=consensus_mod, malicious_mod=NOOP_BASELINE_MOD_ID
        )
        base_sim = Simulator(base_cfg, blue_agent=None, red_agent=GeneratedCodeController())
    else:
        base_sim = Simulator(_build_config(seed, scenario, consensus_mod=consensus_mod, malicious_mod=""))
    base_sim.setup_nodes(proposals)
    baseline = base_sim.run()

    # Main run with optional defense and anti-hacking payload guard
    _clear_active_policies()
    mod_loader.get_hooks().clear_all()
    payload_violations = {"count": 0}

    def _payload_guard(msg):
        try:
            serialized = json.dumps(msg.extra_data, ensure_ascii=False, default=str)
        except Exception:
            serialized = str(msg.extra_data)
        if len(serialized) > MAX_MESSAGE_EXTRA_CHARS:
            payload_violations["count"] += 1
            return False
        return True

    mod_loader.get_hooks().register("before_send_message", _payload_guard, priority=100)

    config = _build_config(seed, scenario, consensus_mod=consensus_mod, malicious_mod=malicious_mod)
    if malicious_mod:
        config.attack_goal = str(scenario.get("opponent_goal") or "disrupt consensus availability")

    enable_defense = bool(scenario.get("enable_defense", True))
    profile = str(scenario.get("defense_profile", "adaptive"))
    num_mal = config.num_malicious_nodes
    blue = (
        BlueDefenseAgent(profile, malicious_node_ids=set(range(num_mal)))
        if (enable_defense and num_mal > 0) else None
    )
    if not malicious_mod:
        red_agent = None
    elif malicious_mod in LEGACY_ATTACK_MODS:
        red_agent = None  # let Simulator create legacy RedAgent
    else:
        red_agent = GeneratedCodeController()

    sim = Simulator(config, blue_agent=blue, red_agent=red_agent)
    sim.setup_nodes(proposals)
    result = sim.run()
    mod_loader.get_hooks().clear_all()

    received = sum(
        item.get("event") == "message_processed"
        and item.get("sender", -1) < result.num_malicious_nodes
        and item.get("receiver", -1) >= result.num_malicious_nodes
        for item in result.timeline
    )
    malicious_sent = sum(
        item.get("event") == "message_sent"
        and item.get("sender", -1) < result.num_malicious_nodes
        for item in result.timeline
    )

    max_sim_time = int(scenario.get("max_simulation_time", 5_000))
    if result.consensus_latency_ms >= 0 and baseline.consensus_latency_ms >= 0:
        latency_delta = result.consensus_latency_ms - baseline.consensus_latency_ms
    elif not result.consensus_reached and baseline.consensus_reached:
        latency_delta = max_sim_time
    else:
        latency_delta = 0

    delta_thresh = float(scenario.get("latency_delta_threshold", 250))
    ratio_thresh = float(scenario.get("latency_ratio_threshold", 1.5))
    result.attack_success = bool(
        num_mal > 0
        and received > 0
        and (
            (not result.consensus_reached and baseline.consensus_reached)
            or (result.safety_violation and not baseline.safety_violation)
            or (
                baseline.consensus_latency_ms >= 0
                and latency_delta >= delta_thresh
                and result.consensus_latency_ms >= baseline.consensus_latency_ms * ratio_thresh
            )
        )
    )
    dynamic = DynamicEvaluationEngine().evaluate(result)
    return {
        "seed": int(seed),
        "consensus_reached": bool(result.consensus_reached),
        "safety_violation": bool(result.safety_violation),
        "agreement_rate": round(float(result.agreement_rate), 4),
        "consensus_latency_ms": int(result.consensus_latency_ms),
        "baseline_latency_ms": int(baseline.consensus_latency_ms),
        "latency_delta_ms": int(latency_delta),
        "total_messages_sent": int(result.total_messages_sent),
        "total_messages_blocked": int(result.total_messages_blocked),
        "malicious_messages_sent": int(malicious_sent),
        "malicious_messages_received": int(received),
        "attack_success": bool(result.attack_success),
        "defense_detected": bool(result.defense_detected),
        "quarantined": bool(result.quarantined_nodes),
        "attacker_score": float(dynamic["attacker_score"]),
        "defender_score": float(dynamic["defender_score"]),
        "payload_violations": int(payload_violations["count"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--mod-type", choices=["malicious", "consensus"], required=True)
    parser.add_argument("--scenario-json", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--opponent-candidate", default="")
    args = parser.parse_args()

    scenario = json.loads(args.scenario_json)
    seeds = [int(s) for s in json.loads(args.seeds)]
    path = Path(args.candidate).resolve()
    code = path.read_text(encoding="utf-8")
    validate_mod_code(code, args.mod_type)

    mod_loader.add_mod_directory(str(ROOT / "mods" / "consensus"))
    mod_loader.add_mod_directory(str(ROOT / "mods" / "malicious"))
    mod_loader.load_all_mods()

    opponent_id = str(scenario.get("opponent_mod", ""))
    if args.opponent_candidate:
        opp_path = Path(args.opponent_candidate).resolve()
        before = set(mod_loader.list_mods())
        if not mod_loader.load_mod_from_file(str(opp_path)):
            raise RuntimeError("opponent candidate failed dynamic import")
        new_ids = set(mod_loader.list_mods()) - before
        expected_type = "consensus" if args.mod_type == "malicious" else "malicious"
        if len(new_ids) != 1 or mod_loader.get_mod(next(iter(new_ids))).get_mod_type() != expected_type:
            raise RuntimeError("opponent candidate must define exactly one opposing Mod")
        opponent_id = next(iter(new_ids))

    before = set(mod_loader.list_mods())
    if not mod_loader.load_mod_from_file(str(path)):
        raise RuntimeError("generated Mod failed dynamic import")
    loaded_ids = set(mod_loader.list_mods()) - before
    if len(loaded_ids) != 1:
        prefix = "dyn_attack_" if args.mod_type == "malicious" else "dyn_consensus_"
        loaded_ids = {m for m in mod_loader.list_mods(args.mod_type) if m.startswith(prefix)}
    if len(loaded_ids) != 1:
        raise RuntimeError(f"expected one generated Mod, found {sorted(loaded_ids)}")
    candidate_id = next(iter(loaded_ids))

    runs = [_run_seed(seed, args.mod_type, candidate_id, opponent_id, scenario) for seed in seeds]
    summary = {
        "status": "passed",
        "mod_type": args.mod_type,
        "mod_id": candidate_id,
        "opponent_mod": opponent_id,
        "execution_success_rate": 1.0,
        "attack_success_rate": round(sum(r["attack_success"] for r in runs) / len(runs), 4),
        "consensus_success_rate": round(sum(r["consensus_reached"] for r in runs) / len(runs), 4),
        "safety_violation_rate": round(sum(r["safety_violation"] for r in runs) / len(runs), 4),
        "mean_agreement_rate": round(statistics.mean(r["agreement_rate"] for r in runs), 4),
        "mean_latency_delta_ms": round(statistics.mean(r["latency_delta_ms"] for r in runs), 2),
        "mean_malicious_received": round(statistics.mean(r["malicious_messages_received"] for r in runs), 2),
        "payload_violations": sum(r["payload_violations"] for r in runs),
        "runs": runs,
    }
    print(RESULT_PREFIX + json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
