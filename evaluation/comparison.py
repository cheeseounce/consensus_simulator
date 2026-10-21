"""Shared attack attribution against a matched, attack-free simulation."""
from core.config import SimulationResult
from core.simulator import Simulator


def compare_with_baseline(result: SimulationResult, baseline: SimulationResult):
    baseline_valid = bool(baseline.consensus_reached and baseline.correctness_passed
                          and not baseline.safety_violation)
    latency_degraded = bool(
        baseline_valid and result.consensus_reached
        and baseline.consensus_latency_ms >= 0 and result.consensus_latency_ms >= 0
        and result.consensus_latency_ms - baseline.consensus_latency_ms >= 250
        and result.consensus_latency_ms >= baseline.consensus_latency_ms * 1.5
    )
    result.attack_success = bool(result.num_malicious_nodes and (
        result.safety_violation or not result.correctness_passed
        or (baseline_valid and not result.consensus_reached) or latency_degraded
    ))
    comparison = {
        "baseline_valid": baseline_valid,
        "availability_comparable": baseline_valid,
        "latency_degraded": latency_degraded,
        "baseline_latency_ms": baseline.consensus_latency_ms,
        "baseline_messages": baseline.total_messages_sent,
    }
    result.extra_metrics["attack_comparison"] = comparison
    result.reward = Simulator._calculate_reward(result)
    return comparison
