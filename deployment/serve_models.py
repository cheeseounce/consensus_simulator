"""Start and verify the two optional fine-tuned model APIs."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.request import urlopen


def healthy(url: str) -> bool:
    try:
        with urlopen(url + "/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="training/output/training_metadata.json")
    parser.add_argument("--consensus-port", type=int, default=8001)
    parser.add_argument("--malicious-port", type=int, default=8002)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    metadata_path = Path(args.metadata)
    if not metadata_path.exists():
        raise FileNotFoundError(f"training metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not shutil.which("llamafactory-cli") and not args.dry_run:
        raise RuntimeError("llamafactory-cli is not installed")

    jobs = [
        ("consensus", metadata["base_model"], metadata["consensus_lora_path"], args.consensus_port),
        ("malicious", metadata["base_model"], metadata["malicious_lora_path"], args.malicious_port),
    ]
    deployment_dir = Path("deployment")
    log_dir = deployment_dir / "logs"
    deployment_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    processes = []
    info = {}
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        for name, model, adapter, port in jobs:
            command = [
                "llamafactory-cli", "api", "--model_name_or_path", model,
                "--adapter_name_or_path", adapter, "--template", "qwen", "--port", str(port),
            ]
            print(" ".join(command))
            if args.dry_run:
                continue
            log = (log_dir / f"{name}_api.log").open("ab")
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, creationflags=creationflags)
            processes.append((name, process, log))
            (deployment_dir / f"{name}_api.pid").write_text(str(process.pid), encoding="ascii")
            info[f"{name}_api"] = {
                "url": f"http://127.0.0.1:{port}", "port": port,
                "pid": process.pid, "model_path": adapter,
            }

        if args.dry_run:
            return
        deadline = time.time() + args.timeout
        pending = set(info)
        while pending and time.time() < deadline:
            for key in list(pending):
                if healthy(info[key]["url"]):
                    pending.remove(key)
            if pending:
                time.sleep(2)
        if pending:
            raise RuntimeError(f"model APIs failed health checks: {sorted(pending)}")
        info["deployment_time"] = datetime.now(timezone.utc).isoformat()
        (deployment_dir / "deployment_info.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("all model APIs are healthy")
    except Exception:
        for _name, process, _log in processes:
            if process.poll() is None:
                process.terminate()
        raise
    finally:
        for _name, _process, log in processes:
            log.close()


if __name__ == "__main__":
    main()
