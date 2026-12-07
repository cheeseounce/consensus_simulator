"""Cross-platform pipeline entry point."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def run_local(rounds: int, llm_config=None, repository=None, output=None, seed=42, defense_calls=1):
    from training.build_instruction_dataset import build_examples
    from game.evolution import RedBlueEvolution
    if rounds < 1:
        raise ValueError("rounds must be positive")
    data = ROOT / "training/data/instruction_seed.jsonl"
    data.parent.mkdir(parents=True, exist_ok=True)
    examples = build_examples()
    data.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples), encoding="utf-8")
    mode = "llm_" if llm_config else ""
    repository = repository or str(ROOT / f"knowledge/{mode}strategy_repository.json")
    output = Path(output or ROOT / f"evaluation_results/{mode}evolution_summary.json")
    client = None
    if llm_config:
        from security.local_llm import LLaMAFactoryClient
        client = LLaMAFactoryClient.from_config(
            str(llm_config), str(output.with_name(output.stem + "_calls.jsonl"))
        )
    evolution = None
    try:
        kwargs = {"llm_client": client, "llm_max_defense_calls": defense_calls} if client else {}
        evolution = RedBlueEvolution(repository, seed=seed, **kwargs)
        evolution.run(rounds)
        evolution.save_summary(str(output))
        if client:
            count = client.export_instruction_data(str(output.with_name(output.stem + "_instructions.jsonl")))
            print(f"[LLM] Trace-derived instruction examples: {count}", flush=True)
        summary = evolution.summary()
        print(f"local pipeline complete: {len(examples)} seed examples, {rounds} game rounds; "
              f"mode={'LLM' if client else 'rules'}; consensus={summary['consensus_success_rate']:.1%}")
        print(f"summary: {output}\nrepository: {repository}")
        return summary
    except Exception as exc:
        if client:
            # Preserve completed episodes and an explicit failure artifact.
            # Never replace a last successful summary with a misleading success.
            if evolution is not None:
                evolution.repository.save()
            failure = {
                "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "llm": client.metadata(), "usage": client.summary(),
                "completed_rounds": len(evolution.round_results) if evolution else 0,
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            output.with_name(output.stem + f"_failed_{client.run_id}.json").write_text(
                json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        raise
    finally:
        if client:
            client.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["local", "dynamic", "grpo", "generate", "evaluate", "preferences", "train"])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--llm", action="store_true", help="Use the real local LLaMA-Factory model in every game round")
    parser.add_argument("--llm-config", default=str(ROOT / "configs/local_llm.json"))
    parser.add_argument("--repository", help="Persistent strategy memory (LLM and rule defaults are separate)")
    parser.add_argument("--output", help="Output summary JSON")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-defense-calls", type=int, default=1, help="Maximum runtime blue model calls per round")
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--candidates", type=int, default=2)
    parser.add_argument("--replan", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable in-cycle online replanning for the dynamic stage")
    parser.add_argument("--revisions", type=int, default=1,
                        help="Replanning candidates generated per verified candidate per cycle")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                        help="Resume the dynamic stage from existing output candidates")
    parser.add_argument("--train", "--train-dynamic", dest="train_dynamic",
                        action="store_true", help="Train the dynamic-stage LoRA after generation")
    parser.add_argument("--attack-only", action="store_true",
                        help="Use the legacy attack-only dynamic loop instead of co-evolution")
    args, rest = parser.parse_known_args()
    commands = {
        "generate": [sys.executable, str(ROOT / "llm_generator/mod_generator.py"), *rest],
        "evaluate": [sys.executable, str(ROOT / "evaluation/evaluator.py"), *rest],
        "preferences": [sys.executable, str(ROOT / "training/generate_preference_dataset.py"), *rest],
        "train": [sys.executable, str(ROOT / "training/train.py"), *rest],
        "grpo": [
            sys.executable, "-B", str(ROOT / "training/train_grpo_online.py"),
            *(["--output", args.output] if args.output else []),
            *(["--seed", str(args.seed)] if any(a == "--seed" or a.startswith("--seed=") for a in sys.argv[2:]) else []),
            *rest,
        ],
        "dynamic": [sys.executable, str(ROOT / (
                        "dynamic_loop/orchestrator.py" if args.attack_only
                        else "dynamic_loop/coevolution.py"
                    )), "--cycles", str(args.cycles),
                    "--candidates", str(args.candidates),
                    *(["--replan"] if args.replan else ["--no-replan"]),
                    "--revisions", str(args.revisions),
                    *(["--resume"] if args.resume else ["--no-resume"]),
                    *(["--train"] if args.train_dynamic else []), *rest],
    }
    if args.stage == "local":
        if rest:
            parser.error("unrecognised local options: " + " ".join(rest))
        try:
            run_local(args.rounds, args.llm_config if args.llm else None,
                      args.repository, args.output, args.seed, args.llm_defense_calls)
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            raise SystemExit(f"error: {exc}") from exc
    else:
        subprocess.run(commands[args.stage], cwd=str(ROOT), check=True)


if __name__ == "__main__":
    main()
