"""Train one malicious-code DPO LoRA from automatically verified preferences."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from training.train_dpo_direct import load_pairs
from dynamic_loop.experience import code_hash


def validate_dataset(path):
    data = Path(path)
    manifest_path = data.with_suffix(".manifest.json")
    if not manifest_path.is_file():
        raise ValueError("dynamic DPO manifest is missing; rebuild audited preferences")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 2:
        raise ValueError("legacy dynamic DPO data lacks exact model responses; regenerate candidates")
    if manifest.get("dataset_sha256") != sha256(data.read_bytes()).hexdigest():
        raise ValueError("dynamic DPO dataset hash does not match its manifest")
    rows = load_pairs(str(data))
    if manifest.get("pair_count") != len(rows):
        raise ValueError("dynamic DPO pair count does not match its manifest")
    for index, line in enumerate((line for line in data.read_text(encoding="utf-8").splitlines() if line.strip()), 1):
        item = json.loads(line)
        provenance = item.get("provenance", {})
        if (provenance.get("format_version") != 2
                or provenance.get("response_protocol") not in {"text_body_v1", "json_module_v1"}
                or provenance.get("chosen_completion_sha256") != code_hash(item["output"])
                or provenance.get("rejected_completion_sha256") != code_hash(item["rejected"])):
            raise ValueError(f"dynamic DPO pair {index} has missing or inconsistent response provenance")
    return rows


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
                     max_steps: int = None, max_length: int = 4096):
    command = [
        "llamafactory-cli", "train", "--stage", "dpo", "--do_train",
        "--model_name_or_path", model, "--dataset_dir", "training/data", "--dataset", dataset,
        "--template", "qwen", "--finetuning_type", "lora", "--lora_target", "all",
        "--quantization_bit", "4", "--output_dir", output, "--cutoff_len", str(max_length),
        "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "1",
        "--learning_rate", "1e-5", "--num_train_epochs", "1", "--val_size", "0",
        "--logging_steps", "1", "--save_steps", "20", "--fp16", "--gradient_checkpointing",
        "--overwrite_output_dir", "--preprocessing_num_workers", "1",
        "--dataloader_num_workers", "0", "--report_to", "none",
    ]
    if max_steps is not None:
        command.extend(["--max_steps", str(max_steps)])
    return command


def direct_training_command(model: str, output: str, dataset_file: str,
                            max_steps: int = None, max_length: int = 4096):
    command = [
        sys.executable, "-B", str(Path(__file__).with_name("train_dpo_direct.py")),
        "--model", model, "--dataset-file", dataset_file, "--output", output,
        "--max-length", str(max_length),
    ]
    if max_steps is not None:
        command.extend(["--max-steps", str(max_steps)])
    return command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="dynamic_malicious_dpo")
    parser.add_argument("--dataset-file", default="training/data/dynamic_malicious_dpo.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--backend", choices=["direct", "llamafactory"], default="direct")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_length < 32 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("max-length must be at least 32 and max-steps must be positive")
    data = Path(args.dataset_file)
    if not data.exists() or not data.read_text(encoding="utf-8").strip():
        raise SystemExit("error: verified dynamic DPO dataset is missing or empty")
    try:
        rows = validate_dataset(data)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    if args.backend == "direct":
        command = direct_training_command(
            args.model, args.output, str(data), args.max_steps, args.max_length
        )
    else:
        command = training_command(args.model, args.output, args.dataset, args.max_steps, args.max_length)
        if data.resolve() != (ROOT / "training/data" / f"{args.dataset}.jsonl").resolve():
            raise SystemExit("error: llamafactory dataset-file must match the registered dataset path")
    print(" ".join(command))
    if args.dry_run:
        print(f"DPO structural preflight passed: {len(rows)} pairs; tokenizer and model were not loaded")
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
                "trained_at": datetime.now(timezone.utc).isoformat(), "promoted": False,
                "backend": args.backend}
    (Path(args.output) / "dynamic_training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
