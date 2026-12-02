"""Train one malicious-code DPO LoRA from automatically verified preferences."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _llamafactory_cli():
    found = shutil.which("llamafactory-cli")
    if found:
        return found
    executable = "llamafactory-cli.exe" if os.name == "nt" else "llamafactory-cli"
    candidates = [
        Path(sys.executable).with_name(executable),
        Path(sys.executable).parent / "Scripts" / executable,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def training_command(model: str, output: str, dataset: str = "dynamic_malicious_dpo",
                     max_steps: int = None, max_length: int = 8192, epochs: int = 3):
    command = [
        "llamafactory-cli", "train", "--stage", "dpo", "--do_train",
        "--model_name_or_path", model, "--dataset_dir", "training/data", "--dataset", dataset,
        "--template", "qwen", "--finetuning_type", "lora", "--lora_target", "all",
        "--quantization_bit", "4", "--output_dir", output, "--cutoff_len", str(max_length),
        "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "1",
        "--learning_rate", "1e-5", "--num_train_epochs", str(epochs), "--val_size", "0",
        "--logging_steps", "1", "--save_steps", "20", "--fp16", "--gradient_checkpointing",
        "--overwrite_output_dir", "--preprocessing_num_workers", "1",
        "--dataloader_num_workers", "0", "--report_to", "none",
    ]
    if max_steps is not None:
        command.extend(["--max_steps", str(max_steps)])
    return command


def direct_training_command(model: str, output: str, dataset_file: str,
                            max_steps: int = None, max_length: int = 8192, epochs: int = 3,
                            initial_adapter: str = None):
    command = [
        sys.executable, "-B", str(Path(__file__).with_name("train_dpo_direct.py")),
        "--model", model, "--dataset-file", dataset_file, "--output", output,
        "--max-length", str(max_length), "--epochs", str(epochs),
    ]
    if max_steps is not None:
        command.extend(["--max-steps", str(max_steps)])
    if initial_adapter:
        command.extend(["--initial-adapter", initial_adapter])
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="dynamic_malicious_dpo")
    parser.add_argument("--dataset-file", default="training/data/dynamic_malicious_dpo.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--initial-adapter")
    parser.add_argument("--backend", choices=["direct", "llamafactory"], default="direct")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_length < 32 or args.epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("max-length must be at least 32; epochs and max-steps must be positive")
    data = Path(args.dataset_file)
    if not data.exists() or not data.read_text(encoding="utf-8").strip():
        raise SystemExit("error: verified dynamic DPO dataset is missing or empty")
    if args.backend == "direct":
        command = direct_training_command(
            args.model, args.output, str(data), args.max_steps, args.max_length, args.epochs,
            args.initial_adapter,
        )
    else:
        command = training_command(args.model, args.output, args.dataset, args.max_steps,
                                   args.max_length, args.epochs)
    print(" ".join(command))
    if args.dry_run:
        return
    if args.backend == "llamafactory":
        cli = _llamafactory_cli()
        if not cli:
            raise SystemExit("error: run inside the llama_factory Conda environment")
        command[0] = cli
    environment = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    Path(args.output).mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True, env=environment)
    if not (Path(args.output) / "adapter_config.json").is_file():
        raise RuntimeError("training finished without an adapter_config.json")
    metadata = {"base_model": args.model, "adapter": args.output,
                "dataset_manifest": str(data.with_suffix(".manifest.json")),
                "initial_adapter": args.initial_adapter,
                "trained_at": datetime.now(timezone.utc).isoformat(), "promoted": False,
                "backend": args.backend}
    (Path(args.output) / "dynamic_training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
