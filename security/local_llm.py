"""One local LLaMA-Factory model shared by red, blue, and reflection roles."""
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional


def parse_json_object(text: str) -> Dict[str, Any]:
    """Accept raw JSON or a single Markdown JSON fence, never Python/eval."""
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            raise ValueError("The model returned an incomplete JSON code fence")
        value = "\n".join(lines[1:-1]).strip()
    payload = json.loads(value)
    if not isinstance(payload, dict):
        raise ValueError("The model must return one JSON object")
    return payload


class LLaMAFactoryClient:
    """Uses the installed ChatModel API; no server or model download required.

    Model calls occur at policy decision boundaries. Their wall-clock cost is
    reported separately from network simulation time. No rule-based fallback
    is permitted if loading, generation, or JSON validation fails.
    """

    def __init__(self, config: Dict[str, Any], trace_path: Optional[str] = None):
        self.config = dict(config)
        self.records = []
        self.trace_path = Path(trace_path) if trace_path else None
        self.validation_path = (
            self.trace_path.with_name(self.trace_path.stem + "_validation.jsonl")
            if self.trace_path else None
        )
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.schema_retries = 1
        self._chat_model = None
        self.load_seconds = 0.0
        self._versions = {}
        self._device = "not_loaded"
        self._memory_bytes = 0
        self._validate_config()

    @classmethod
    def from_config(cls, path: str, trace_path: Optional[str] = None):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), trace_path)

    def _validate_config(self):
        if self.config.get("backend", "llamafactory") != "llamafactory":
            raise ValueError("Local LLM backend must be llamafactory")
        model = Path(self.config["model_name_or_path"])
        if not (model / "config.json").is_file():
            raise FileNotFoundError(f"Local model config not found: {model / 'config.json'}")
        if self.config.get("quantization_bit", 4) not in (None, 4, 8):
            raise ValueError("quantization_bit must be 4, 8, or null")
        for name, default, low, high in (
            ("max_new_tokens", 1024, 32, 4096),
            ("max_prompt_tokens", 6144, 256, 16384),
            ("json_retries", 1, 0, 2),
        ):
            value = self.config.get(name, default)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}]")
        adapter = self.config.get("adapter_name_or_path")
        if adapter and not (Path(adapter) / "adapter_config.json").is_file():
            raise FileNotFoundError(f"LoRA adapter not found: {adapter}")
        if type(self.config.get("do_sample", False)) is not bool:
            raise ValueError("do_sample must be a JSON boolean")
        for name, default in (("temperature", 0.7), ("top_p", 0.9)):
            value = self.config.get(name, default)
            if type(value) not in (int, float) or not 0.0 < float(value) <= 1.0:
                raise ValueError(f"{name} must be a number in (0, 1]")

    def load(self):
        if self._chat_model is not None:
            return
        # This workflow is explicitly local; dependency libraries must not
        # fetch remote weights, tokenizers, or execute remote model code.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("MAX_CONCURRENT", "1")
        try:
            import torch
            from transformers import set_seed
            from llamafactory.chat import ChatModel
        except ImportError as exc:
            raise RuntimeError(
                "Activate the installed environment with `conda activate llama_factory` "
                "before running the local LLM pipeline"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the active llama_factory environment")
        if self.config.get("quantization_bit", 4):
            try:
                import bitsandbytes  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("Install bitsandbytes in llama_factory for 4-bit local inference") from exc
        set_seed(int(self.config.get("seed", 42)))
        args = {
            "model_name_or_path": self.config["model_name_or_path"],
            "template": self.config.get("template", "qwen"),
            "infer_backend": "huggingface",
            "infer_dtype": self.config.get("infer_dtype", "float16"),
            "quantization_bit": self.config.get("quantization_bit", 4),
            "quantization_type": "nf4",
            "double_quantization": True,
            "finetuning_type": "lora",
            "trust_remote_code": False,
            "do_sample": self.config.get("do_sample", False),
            "max_new_tokens": self.config.get("max_new_tokens", 1024),
        }
        if self.config.get("adapter_name_or_path"):
            args["adapter_name_or_path"] = self.config["adapter_name_or_path"]
        print("[LLM] Loading local Qwen with LLaMA-Factory...", flush=True)
        start = perf_counter()
        self._chat_model = ChatModel(args)
        self.load_seconds = perf_counter() - start
        self._device = str(self._chat_model.engine.model.device)
        self._memory_bytes = int(self._chat_model.engine.model.get_memory_footprint())
        for package in ("llamafactory", "torch", "transformers", "bitsandbytes"):
            try:
                self._versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        print(f"[LLM] Loaded on {self._device} in {self.load_seconds:.1f}s; "
              f"model footprint={self._memory_bytes / 1024 ** 3:.2f} GiB", flush=True)

    def complete_json(self, system: str, user: str) -> Dict[str, Any]:
        self.load()
        prompt_system = system + "\nReturn only one valid JSON object, without explanation or Markdown fences."
        user_message = user
        retries = self.config.get("json_retries", 1)
        for attempt in range(retries + 1):
            # Check actual formatted prompt tokens instead of silently chopping
            # off the goal or historical feedback when memory grows.
            tokenizer = self._chat_model.engine.tokenizer
            prompt_tokens = tokenizer.apply_chat_template(
                [{"role": "system", "content": prompt_system}, {"role": "user", "content": user_message}],
                tokenize=True, add_generation_prompt=True,
            )
            if len(prompt_tokens) > self.config.get("max_prompt_tokens", 6144):
                raise ValueError("LLM prompt exceeds max_prompt_tokens; reduce history or increase the explicit budget")
            call_id = len(self.records) + 1
            print(f"[LLM] Call {call_id}, prompt={len(prompt_tokens)} tokens, attempt={attempt + 1}", flush=True)
            start = perf_counter()
            record = {
                "run_id": self.run_id, "call_id": call_id, "attempt": attempt + 1,
                "system": prompt_system, "user": user_message,
                "model_name_or_path": self.config["model_name_or_path"],
                "backend": "llamafactory", "success": False,
            }
            try:
                responses = self._chat_model.chat(
                    [{"role": "user", "content": user_message}], system=prompt_system,
                    do_sample=self.config.get("do_sample", False),
                    temperature=self.config.get("temperature", 0.7),
                    top_p=self.config.get("top_p", 0.9),
                    max_new_tokens=self.config.get("max_new_tokens", 1024),
                )
                response = responses[0]
                record.update({
                    "raw_response": response.response_text,
                    "prompt_tokens": int(response.prompt_length),
                    "completion_tokens": int(response.response_length),
                    "finish_reason": response.finish_reason,
                })
                payload = parse_json_object(response.response_text)
                record.update({"success": True, "output": payload})
            except (ValueError, json.JSONDecodeError) as exc:
                record["error"] = str(exc)
                if attempt >= retries:
                    raise RuntimeError(f"LLM JSON validation failed after {attempt + 1} attempt(s): {exc}") from exc
                user_message = user + "\nYour previous response was invalid JSON: " + str(exc) + (
                    "\nReturn a complete compact JSON object matching the requested schema."
                )
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                record["wall_time_ms"] = round((perf_counter() - start) * 1000, 3)
                self.records.append(record)
                if self.trace_path:
                    self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.trace_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"[LLM] Call {call_id}: success={record['success']}, "
                      f"wall={record['wall_time_ms'] / 1000:.1f}s", flush=True)
            if record["success"]:
                return payload
        raise RuntimeError("LLM produced no valid response")

    def complete_text(self, system: str, user: str) -> str:
        """Return raw model text for code-generation tasks.

        JSON is the right protocol for policy decisions, but code models often
        put Python source inside a nested JSON value or describe the class
        instead of emitting it.  Code generation therefore uses a fenced-block
        text protocol and is validated separately by the AST validator.
        """
        self.load()
        tokenizer = self._chat_model.engine.tokenizer
        prompt_tokens = tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=True, add_generation_prompt=True,
        )
        if len(prompt_tokens) > self.config.get("max_prompt_tokens", 6144):
            raise ValueError("LLM prompt exceeds max_prompt_tokens; reduce history or increase the explicit budget")
        call_id = len(self.records) + 1
        print(f"[LLM] Text call {call_id}, prompt={len(prompt_tokens)} tokens", flush=True)
        start = perf_counter()
        record = {
            "run_id": self.run_id, "call_id": call_id, "attempt": 1,
            "system": system, "user": user, "protocol": "text",
            "model_name_or_path": self.config["model_name_or_path"],
            "backend": "llamafactory", "success": False,
        }
        try:
            responses = self._chat_model.chat(
                [{"role": "user", "content": user}], system=system,
                do_sample=self.config.get("do_sample", False),
                temperature=self.config.get("temperature", 0.7),
                top_p=self.config.get("top_p", 0.9),
                max_new_tokens=self.config.get("max_new_tokens", 1024),
            )
            response = responses[0]
            text = response.response_text
            record.update({
                "raw_response": text,
                "prompt_tokens": int(response.prompt_length),
                "completion_tokens": int(response.response_length),
                "finish_reason": response.finish_reason,
                "success": True,
            })
            return text
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["wall_time_ms"] = round((perf_counter() - start) * 1000, 3)
            self.records.append(record)
            if self.trace_path:
                self.trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[LLM] Text call {call_id}: success={record['success']}, "
                  f"wall={record['wall_time_ms'] / 1000:.1f}s", flush=True)

    def record_validation(self, role: str, valid: bool, error: Optional[str] = None):
        """Audit schema acceptance separately from immutable raw generation logs."""
        if not self.records or not self.records[-1]["success"]:
            raise RuntimeError("Schema validation requires a successfully parsed model response")
        record = self.records[-1]
        event = {
            "run_id": self.run_id, "call_id": record["call_id"], "role": role,
            "schema_validated": valid, "schema_error": error,
        }
        record.update(event)
        if self.validation_path:
            self.validation_path.parent.mkdir(parents=True, exist_ok=True)
            with self.validation_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        return record["call_id"]

    def metadata(self) -> Dict[str, Any]:
        model_config = Path(self.config["model_name_or_path"]) / "config.json"
        return {
            "backend": "llamafactory", "model_name_or_path": self.config["model_name_or_path"],
            "quantization_bit": self.config.get("quantization_bit", 4),
            "model_config_sha256": sha256(model_config.read_bytes()).hexdigest(),
            "adapter_name_or_path": self.config.get("adapter_name_or_path"),
            "device": self._device, "model_memory_bytes": self._memory_bytes,
            "versions": dict(self._versions), "run_id": self.run_id,
            "learning_mode": "inference_with_persistent_feedback",
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "calls": len(self.records), "successful_calls": sum(r["success"] for r in self.records),
            "json_successful_calls": sum(r["success"] and r.get("protocol") != "text" for r in self.records),
            "text_successful_calls": sum(r["success"] and r.get("protocol") == "text" for r in self.records),
            "schema_validated_calls": sum(r.get("schema_validated") is True for r in self.records),
            "schema_rejected_calls": sum(r.get("schema_validated") is False for r in self.records),
            "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in self.records),
            "completion_tokens": sum(r.get("completion_tokens", 0) for r in self.records),
            "inference_wall_time_ms": round(sum(r["wall_time_ms"] for r in self.records), 3),
            "load_wall_time_ms": round(self.load_seconds * 1000, 3),
            "trace_path": str(self.trace_path) if self.trace_path else None,
            "validation_trace_path": str(self.validation_path) if self.validation_path else None,
        }

    def export_instruction_data(self, path: str):
        """Export schema-accepted examples for optional reviewed SFT; no weights changed.

        Structural acceptance does not establish factual quality or effectiveness.
        Rejected and unchecked responses must never become positive samples.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        examples = [{
            "instruction": record["system"], "input": record["user"],
            "output": json.dumps(record["output"], ensure_ascii=False),
            "source_run_id": self.run_id, "source_call_id": record["call_id"],
        } for record in self.records if record["success"] and record.get("schema_validated") is True
           and "output" in record]
        target.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples), encoding="utf-8")
        return len(examples)

    def close(self):
        """Release the model and the ChatModel background event loop."""
        model = self._chat_model
        self._chat_model = None
        if model is not None:
            if hasattr(model, "_loop") and model._loop.is_running():
                model._loop.call_soon_threadsafe(model._loop.stop)
                model._thread.join(timeout=5)
            del model
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
