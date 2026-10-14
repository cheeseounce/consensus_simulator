"""Dynamic multi-dimensional evaluation and reward feedback."""
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional

from core.config import SimulationResult


class RuntimeMetricCollector:
    """Collects events while a simulation is running and emits live snapshots."""

    def __init__(self, callback: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.callback = callback
        self.events: List[Dict[str, Any]] = []
        self.counts: Dict[str, int] = defaultdict(int)

    def record(self, event: Dict[str, Any]):
        self.events.append(dict(event))
        self.counts[event["event"]] += 1
        if self.callback:
            self.callback(self.snapshot(event.get("time_ms", 0)))

    def snapshot(self, current_time_ms: int) -> Dict[str, Any]:
        return {
            "time_ms": current_time_ms,
            "event_counts": dict(self.counts),
            "total_events": len(self.events),
        }


class DynamicEvaluationEngine:
    """Converts raw events/results into defender and attacker utility."""

    def __init__(self, latency_sla_ms: int = 2_000, message_budget: int = 500):
        self.latency_sla_ms = latency_sla_ms
        self.message_budget = message_budget

    def evaluate(self, result: SimulationResult, novelty: float = 0.0) -> Dict[str, Any]:
        reliability = 40.0 if result.consensus_reached else 0.0
        safety = 20.0 if not result.safety_violation else 0.0
        latency = 0.0
        if result.consensus_latency_ms >= 0:
            latency = 15.0 * max(0.0, 1.0 - result.consensus_latency_ms / self.latency_sla_ms)
        efficiency = 10.0 * max(0.0, 1.0 - result.total_messages_sent / self.message_budget)
        if result.num_malicious_nodes:
            detection = 10.0 if result.defense_detected else 0.0
            response = 0.0
            if result.defense_response_time_ms >= 0:
                response = 5.0 * max(0.0, 1.0 - result.defense_response_time_ms / 1_000.0)
        else:
            detection, response = 10.0, 5.0
        defender_score = round(reliability + safety + latency + efficiency + detection + response, 3)
        if result.safety_violation or not result.correctness_passed:
            defender_score = 0.0

        disruption = 50.0 if result.attack_success else 0.0
        safety_impact = 20.0 if result.safety_violation else 0.0
        delay_impact = 0.0
        if result.consensus_latency_ms >= 0:
            delay_impact = 15.0 * min(1.0, result.consensus_latency_ms / self.latency_sla_ms)
        resource_impact = 10.0 * min(1.0, result.total_messages_sent / self.message_budget)
        evasion = 5.0 if result.num_malicious_nodes and not result.defense_detected else 0.0
        attacker_score = round(disruption + safety_impact + delay_impact + resource_impact + evasion, 3)
        return {
            "defender_score": defender_score,
            "attacker_score": attacker_score,
            "reward_signal": round(defender_score - attacker_score, 3),
            "dimensions": {
                "reliability": reliability,
                "safety": safety,
                "latency": round(latency, 3),
                "efficiency": round(efficiency, 3),
                "detection": detection,
                "response": round(response, 3),
                "strategy_novelty": round(float(novelty) * 100.0, 3),
            },
            "resource_cost": {
                "link_transmissions": result.total_messages_sent,
                "delivered_messages": result.total_messages_delivered,
                "processed_messages": result.processed_messages,
                "wall_time_ms": result.wall_time_ms,
            },
        }
