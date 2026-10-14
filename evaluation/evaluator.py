"""Repeatable multi-dimensional evaluation for consensus and attack Mods."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from core.config import NetworkCondition, SimulatorConfig
from core.correctness import proposal_values, CONTRACT_VERSION
from core.simulator import Simulator
from evaluation.dynamic_engine import DynamicEvaluationEngine, RuntimeMetricCollector
from mod_system.mod_loader import mod_loader
from security.attack_chain import RedAgent
from security.blue_agent import BlueDefenseAgent


class ModEvaluator:
    def __init__(self, config: Optional[SimulatorConfig] = None):
        self.config = config or self._get_default_config()
        self.engine = DynamicEvaluationEngine(self.config.consensus_latency_sla_ms)
        self.results: List[Dict] = []

    @staticmethod
    def _get_default_config() -> SimulatorConfig:
        return SimulatorConfig(
            num_nodes=5,
            max_simulation_time=5_000,
            decision_observation_ms=300,
            enable_detailed_logging=False,
            network_condition=NetworkCondition(
                min_latency=10,
                max_latency=100,
                packet_loss_rate=0.05,
                duplicate_rate=0.02,
            ),
        )

    def load_generated_mods(self, mod_dir: str):
        path = Path(mod_dir)
        if path.exists():
            mod_loader.add_mod_directory(str(path))
            mod_loader.load_all_mods()

    def evaluate_consensus_pair(
        self,
        consensus_mod_id: str,
        malicious_mod_id: Optional[str] = None,
        num_runs: int = 3,
        defense_profile: Optional[str] = None,
    ) -> Dict:
        runs: List[Dict] = []
        for run_index in range(num_runs):
            try:
                if not mod_loader.set_active_policy("consensus", consensus_mod_id):
                    raise RuntimeError(f"Consensus Mod not loaded: {consensus_mod_id}")
                if malicious_mod_id and not mod_loader.set_active_policy("malicious", malicious_mod_id):
                    raise RuntimeError(f"Malicious Mod not loaded: {malicious_mod_id}")
                config = deepcopy(self.config)
                config.random_seed += run_index
                config.num_malicious_nodes = 1 if malicious_mod_id else 0
                proposals = proposal_values(config.random_seed, config.num_nodes)
                baseline = None
                if malicious_mod_id:
                    baseline_config = deepcopy(config)
                    baseline_config.num_malicious_nodes = 0
                    baseline_simulator = Simulator(baseline_config)
                    baseline_simulator.setup_nodes(proposals)
                    baseline = baseline_simulator.run()
                red = RedAgent(config.attack_goal) if malicious_mod_id else None
                blue = None
                if malicious_mod_id and defense_profile:
                    blue = BlueDefenseAgent(defense_profile, malicious_node_ids={0})
                collector = RuntimeMetricCollector()
                simulator = Simulator(config, blue_agent=blue, red_agent=red, metrics_collector=collector)
                simulator.setup_nodes(proposals)
                result = simulator.run()
                if baseline:
                    latency_degraded = bool(
                        baseline.consensus_latency_ms >= 0
                        and result.consensus_latency_ms >= 0
                        and result.consensus_latency_ms - baseline.consensus_latency_ms >= 250
                        and result.consensus_latency_ms >= baseline.consensus_latency_ms * 1.5
                    )
                    result.attack_success = bool(
                        not result.consensus_reached or result.safety_violation or latency_degraded
                    )
                    result.reward = Simulator._calculate_reward(result)
                evaluation = self.engine.evaluate(result)
                payload = result.to_dict()
                payload.pop("timeline", None)
                payload["evaluation"] = evaluation
                payload["run"] = run_index
                payload["success"] = True
                payload["runtime_snapshots"] = collector.snapshot(result.simulated_time_ms)
                if baseline:
                    payload["baseline_latency_ms"] = baseline.consensus_latency_ms
                    payload["baseline_messages"] = baseline.total_messages_sent
                    payload["baseline_correctness_passed"] = baseline.correctness_passed and baseline.consensus_reached
                runs.append(payload)
            except Exception as exc:
                runs.append({"run": run_index, "success": False, "error": str(exc)})

        successful = [item for item in runs if item.get("success")]
        defender_scores = [item["evaluation"]["defender_score"] for item in successful]
        attacker_scores = [item["evaluation"]["attacker_score"] for item in successful]
        return {
            "consensus_mod": consensus_mod_id,
            "malicious_mod": malicious_mod_id,
            "defense_profile": defense_profile,
            "runs": runs,
            "score": round(sum(defender_scores) / len(defender_scores), 3) if defender_scores else 0.0,
            "attacker_score": round(sum(attacker_scores) / len(attacker_scores), 3) if attacker_scores else 0.0,
            "avg_latency": self._average(successful, "consensus_latency_ms", ignore_negative=True),
            "avg_messages": self._average(successful, "total_messages_sent"),
            "consensus_success_rate": self._rate(successful, "consensus_reached", num_runs),
            "attack_success_rate": self._rate(successful, "attack_success", num_runs),
            "detection_rate": self._rate(successful, "defense_detected", num_runs),
            "execution_success_rate": round(len(successful) / num_runs, 3) if num_runs else 0.0,
            "correctness_passed": bool(num_runs) and len(successful) == num_runs and all(
                item["correctness_passed"] and (item.get("baseline_correctness_passed", False)
                                               if malicious_mod_id else item["consensus_reached"] and item["agreement_rate"] == 1.0)
                for item in successful
            ),
            "correctness_contract_version": CONTRACT_VERSION,
        }

    @staticmethod
    def _average(items: List[Dict], key: str, ignore_negative: bool = False) -> float:
        values = [item[key] for item in items if key in item and (not ignore_negative or item[key] >= 0)]
        return round(sum(values) / len(values), 3) if values else -1.0

    @staticmethod
    def _rate(items: List[Dict], key: str, denominator: int) -> float:
        return round(sum(bool(item.get(key)) for item in items) / denominator, 3) if denominator else 0.0

    def evaluate_all_combinations(
        self,
        consensus_mods: List[str],
        malicious_mods: List[str],
        defense_profiles: Optional[List[Optional[str]]] = None,
    ) -> List[Dict]:
        profiles = defense_profiles or [None, "adaptive"]
        results: List[Dict] = []
        for consensus_mod in consensus_mods:
            results.append(self.evaluate_consensus_pair(consensus_mod))
            for malicious_mod in malicious_mods:
                for profile in profiles:
                    results.append(self.evaluate_consensus_pair(consensus_mod, malicious_mod, defense_profile=profile))
        return results

    @staticmethod
    def save_results(results: List[Dict], output_file: str):
        target = Path(output_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def generate_ranking(results: List[Dict]) -> Dict:
        consensus_scores: Dict[str, List[float]] = defaultdict(list)
        malicious_scores: Dict[str, List[float]] = defaultdict(list)
        invalid_consensus = {result["consensus_mod"] for result in results
                             if result.get("correctness_passed") is not True}
        for result in results:
            if result["consensus_mod"] not in invalid_consensus:
                consensus_scores[result["consensus_mod"]].append(float(result["score"]))
            if result.get("malicious_mod"):
                malicious_scores[result["malicious_mod"]].append(float(result["attacker_score"]))

        def rank(values: Dict[str, List[float]]) -> Dict:
            averages = {name: round(sum(scores) / len(scores), 3) for name, scores in values.items()}
            ordered = sorted(averages, key=averages.get, reverse=True)
            split = (len(ordered) + 1) // 2
            return {
                "top_50": ordered[:split],
                "bottom_50": ordered[split:],
                "scores": {name: averages[name] for name in ordered},
            }

        return {"consensus": rank(consensus_scores), "malicious": rank(malicious_scores)}


def main():
    mod_loader.add_mod_directory(str(project_root / "mods" / "consensus"))
    mod_loader.add_mod_directory(str(project_root / "mods" / "malicious"))
    mod_loader.add_mod_directory(str(project_root / "generated_mods" / "consensus"))
    mod_loader.add_mod_directory(str(project_root / "generated_mods" / "malicious"))
    mod_loader.load_all_mods()
    consensus_mods = mod_loader.list_mods("consensus")
    malicious_mods = mod_loader.list_mods("malicious")
    evaluator = ModEvaluator()
    results = evaluator.evaluate_all_combinations(consensus_mods, malicious_mods)
    evaluator.save_results(results, "evaluation/results.json")
    ranking = evaluator.generate_ranking(results)
    Path("evaluation/ranking.json").write_text(
        json.dumps(ranking, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(ranking, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
