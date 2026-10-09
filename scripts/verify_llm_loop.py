"""Verify closed-loop evidence from real model traces without calling the model."""
import argparse
import json
from pathlib import Path


def verify(summary_path: str, repository_path: str):
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    repository = json.loads(Path(repository_path).read_text(encoding="utf-8"))
    llm = summary["llm"]
    assert llm["enabled"], "LLM mode was not enabled"
    assert llm["model"]["backend"] == "llamafactory", "Expected real LLaMA-Factory backend"
    assert llm["model"]["device"].startswith("cuda"), "Expected measured CUDA model device"
    run_id = llm["model"]["run_id"]
    trace = [json.loads(line) for line in Path(llm["client"]["trace_path"]).read_text(encoding="utf-8").splitlines()]
    calls = [record for record in trace if record["run_id"] == run_id]
    assert len(calls) == llm["client"]["calls"], "Trace and summary call counts disagree"
    validation_path = llm["client"].get("validation_trace_path")
    assert validation_path, "Rerun with schema auditing enabled before verifying"
    validation = {event["call_id"]: event for event in (
        json.loads(line) for line in Path(validation_path).read_text(encoding="utf-8").splitlines()
    ) if event["run_id"] == run_id}
    accepted = {key for key, event in validation.items() if event["schema_validated"]}
    assert len(accepted) == llm["client"]["schema_validated_calls"]
    instruction_path = Path(summary_path).with_name(Path(summary_path).stem + "_instructions.jsonl")
    examples = [json.loads(line) for line in instruction_path.read_text(encoding="utf-8").splitlines()]
    assert all(e["source_run_id"] == run_id for e in examples)
    assert {e["source_call_id"] for e in examples} == accepted, "Instruction samples must include only schema-accepted calls"
    assert all(record.get("completion_tokens", 0) > 0 for record in calls if record["success"])
    planners = {}
    for record in calls:
        request = json.loads(record["user"])
        if request.get("task") == "red_planner" and record["call_id"] in accepted:
            planners[request["context"]["round"]] = (request, record)
    episodes = {episode["round"]: episode for episode in repository["episodes"]}
    evidence = []
    inherited = 0
    for result in summary["results"]:
        round_id = result["round"]
        request, call = planners[round_id]
        assert call["output"] == result["llm"]["attack_model_output"], "Executed planner differs from model output"
        assert call["output"]["intent"] == request["expected_intent"], "Scored goal and attack intent differ"
        assert result["strategy_source"] == "llm"
        assert episodes[round_id]["result"]["reward"] == result["reward"], "Saved reward differs from evaluated reward"
        assert result["llm"]["defense_metrics"]["initial_llm_calls"] == 1
        assert result["llm"]["defense_metrics"]["runtime_llm_calls"] <= llm["max_runtime_defense_calls_per_round"]
        assert result["llm"]["reflection"]["source"] == "llm"
        previous = sorted(k for k in episodes if k < round_id)
        prior_in_context = False
        if previous:
            last = previous[-1]
            context = request["context"]
            old_results = [e for e in context["recent_episodes"] if e["round"] == last]
            assert old_results and old_results[0]["reward"] == episodes[last]["result"]["reward"]
            memories = [m for m in context["llm_reflections"] if m["round"] == last]
            assert memories, "Previous model reflection is missing from the next prompt"
            inherited += 1
            prior_in_context = True
        evidence.append({"round": round_id, "model_plan_matches_execution": True,
                         "reward_saved": True, "previous_feedback_in_prompt": prior_in_context,
                         "runtime_defense_calls": result["llm"]["defense_metrics"]["runtime_llm_calls"],
                         "completed_stages": result["attack_stage_count"],
                         "consensus_reached": result["consensus_reached"]})
    assert inherited > 0, "Need at least one round receiving previous LLM feedback"
    return {"status": "passed", "run_id": run_id, "backend": "llamafactory",
            "verified_rounds": len(evidence), "feedback_transitions": inherited,
            "physical_model_calls": len(calls), "rounds": evidence,
            "schema_accepted_samples": len(examples), "schema_audit_verified": True,
            "scope": "Verifies real inference, execution, evaluation and prompt-memory feedback; not weight training or effectiveness improvement."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="evaluation_results/llm_evolution_summary.json")
    parser.add_argument("--repository", default="knowledge/llm_strategy_repository.json")
    parser.add_argument("--output", default="reports/llm/closed_loop_verification.json")
    args = parser.parse_args()
    result = verify(args.summary, args.repository)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
