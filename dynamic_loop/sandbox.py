"""Bounded subprocess runner for untrusted generated Mod candidates."""
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List


RESULT_PREFIX = "DYNAMIC_RESULT="


def evaluate_candidate(candidate_path: str, goal: str, seeds: List[int],
                       profile: str = "adaptive", timeout_seconds: int = 30,
                       mod_type: str = "malicious", opponent_mod: str = None,
                       opponent_candidate: str = None) -> Dict[str, Any]:
    if mod_type not in {"malicious", "consensus"}:
        raise ValueError("mod_type must be malicious or consensus")
    path = Path(candidate_path).resolve()
    workspace = Path(__file__).resolve().parent.parent
    if workspace not in path.parents or path.suffix != ".py":
        raise ValueError("candidate must be a Python file inside the workspace")
    command = [
        sys.executable, "-B", str(Path(__file__).with_name("sandbox_worker.py")),
        "--candidate", str(path), "--goal", goal, "--seeds", json.dumps(seeds),
        "--profile", profile, "--mod-type", mod_type,
    ]
    if opponent_mod:
        command.extend(["--opponent-mod", str(opponent_mod)])
    if opponent_candidate:
        opposition = Path(opponent_candidate).resolve()
        if workspace not in opposition.parents or opposition.suffix != ".py":
            raise ValueError("opponent candidate must be a Python file inside the workspace")
        command.extend(["--opponent-candidate", str(opposition)])
    environment = {key: value for key, value in os.environ.items()
                   if key.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}}
    environment.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(
            command, cwd=str(workspace), env=environment, capture_output=True, text=True,
            timeout=timeout_seconds, creationflags=flags, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {"status": "timeout", "candidate": str(path), "timeout_seconds": timeout_seconds,
                "stdout": (exc.stdout or "")[-2000:], "stderr": (exc.stderr or "")[-2000:]}
    marker = next((line[len(RESULT_PREFIX):] for line in reversed(completed.stdout.splitlines())
                   if line.startswith(RESULT_PREFIX)), None)
    if completed.returncode or marker is None:
        return {"status": "worker_failed", "candidate": str(path), "returncode": completed.returncode,
                "stdout": completed.stdout[-4000:], "stderr": completed.stderr[-4000:]}
    result = json.loads(marker)
    result["worker_stderr"] = completed.stderr[-2000:]
    return result
