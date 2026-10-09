"""Portable wrapper around LLaMA-Factory DPO training."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
from datetime import datetime, timezone
import json


def command(dataset: str, output: str, model: str, adapter: str = "") -> list:
    result = [
        "llamafactory-cli", "train", "--stage", "dpo", "--do_train",
        "--model_name_or_path", model, "--dataset_dir", "training/data",
        "--dataset", dataset, "--template", "qwen", "--finetuning_type", "lora",
        "--lora_target", "all", "--output_dir", output, "--cutoff_len", "2048",
        "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "8",
        "--learning_rate", "5e-5", "--num_train_epochs", "3", "--val_size", "0.1",
        "--logging_steps", "5", "--save_steps", "50", "--fp16",
    ]
    if adapter:
        result.extend(["--adapter_name_or_path", adapter])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.getenv("BASE_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--consensus-base-adapter", default="")
    parser.add_argument("--malicious-base-adapter", default="")
    args = parser.parse_args()
    if not shutil.which("llamafactory-cli") and not args.dry_run:
        raise SystemExit("error: llamafactory-cli is not installed; install requirements-llm.txt first")
    if not args.dry_run:
        missing = [
            str(path) for path in (
                Path("training/data/consensus_dpo.jsonl"),
                Path("training/data/malicious_dpo.jsonl"),
            )
            if not path.exists() or path.stat().st_size == 0
        ]
        if missing:
            raise SystemExit(
                "error: missing or empty DPO data: " + ", ".join(missing)
                + ". Run `python pipeline.py preferences` first."
            )
    jobs = [
        command("consensus_dpo", "training/output/consensus_lora", args.model, args.consensus_base_adapter),
        command("malicious_dpo", "training/output/malicious_lora", args.model, args.malicious_base_adapter),
    ]
    for job in jobs:
        print(" ".join(job))
        if not args.dry_run:
            Path(job[job.index("--output_dir") + 1]).mkdir(parents=True, exist_ok=True)
            subprocess.run(job, check=True)
    if not args.dry_run:
        metadata = {
            "base_model": args.model,
            "consensus_lora_path": "training/output/consensus_lora",
            "malicious_lora_path": "training/output/malicious_lora",
            "training_date": datetime.now(timezone.utc).isoformat(),
            "parent_adapters": {
                "consensus": args.consensus_base_adapter or None,
                "malicious": args.malicious_base_adapter or None,
            },
        }
        Path("training/output/training_metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
