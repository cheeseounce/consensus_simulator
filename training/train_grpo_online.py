"""Online E2H Curriculum GRPO trainer for consensus and attack code generation.

Preserves all existing offline DPO modules untouched and runs an independent
on-policy group-sampling RLVR loop on local 4-bit QLoRA Instruct models.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.grpo_math import completion_token_logps, compute_group_advantages, grpo_token_loss
from training.grpo_reward import RolloutEval, evaluate_rollout_batch
from training.grpo_tasks import CurriculumScheduler, GRPOTask, build_task_bank


@dataclass
class GeneratedSample:
    prompt_ids: List[int]
    completion_ids: List[int]
    text: str


@dataclass
class GRPOCompletionItem:
    prompt_ids: List[int]
    completion_ids: List[int]
    advantage: float
    reward: float
    task_id: str


def _ensure_triton_cache():
    if os.environ.get("TRITON_CACHE_DIR"):
        return
    default_dir = Path.home() / ".triton"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        probe = default_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError:
        fallback = Path("/tmp/triton_cache")
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = str(fallback)


class HFQLoRAPolicy:
    """Local 4-bit QLoRA policy supporting batched on-policy sampling and GRPO updates."""

    def __init__(
        self,
        model_path: str,
        initial_adapter: Optional[str] = None,
        learning_rate: float = 5e-6,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_targets: Sequence[str] = (
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
        ),
        max_length: int = 8192,
        gen_batch_size: int = 4,
        quantization_bit: Optional[int] = 4,
    ):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        _ensure_triton_cache()

        import torch
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._torch = torch
        self.model_path = str(model_path)
        self.initial_adapter = initial_adapter
        self.max_length = int(max_length)
        self.gen_batch_size = max(1, int(gen_batch_size))
        self.quantization_bit = quantization_bit

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for HFQLoRAPolicy online GRPO")

        self.compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True, trust_remote_code=False
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": self.compute_dtype,
            "device_map": {"": 0},
            "local_files_only": True,
            "trust_remote_code": False,
        }
        if quantization_bit == 4:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif quantization_bit == 8:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        base_model = AutoModelForCausalLM.from_pretrained(self.model_path, **load_kwargs)
        base_model.config.use_cache = False
        if quantization_bit in (4, 8):
            base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
        else:
            base_model.gradient_checkpointing_enable()

        if initial_adapter:
            self.model = PeftModel.from_pretrained(base_model, initial_adapter, is_trainable=True)
        else:
            lora = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(lora_targets),
            )
            self.model = get_peft_model(base_model, lora)

        self.model.print_trainable_parameters()
        self.trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.trainable_params, lr=float(learning_rate))

    def _encode_prompt(self, system_prompt: str, user_prompt: str) -> List[int]:
        if callable(getattr(self.tokenizer, "apply_chat_template", None)):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            encoded = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            ids = getattr(encoded, "input_ids", encoded)
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(x) for x in ids]
        raw = f"{system_prompt}\n\n{user_prompt}\n"
        return [int(x) for x in self.tokenizer(raw, add_special_tokens=True).input_ids]

    def _trim_completion_ids(self, raw_ids: List[int]) -> List[int]:
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        trimmed: List[int] = []
        for token_id in raw_ids:
            if pad_id is not None and token_id == pad_id and token_id != eos_id:
                break
            trimmed.append(int(token_id))
            if eos_id is not None and token_id == eos_id:
                break
        return trimmed

    def generate_group(
        self,
        system_prompt: str,
        user_prompt: str,
        num_samples: int,
        temperature: float = 0.85,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
        do_sample: bool = True,
    ) -> List[GeneratedSample]:
        torch = self._torch
        prompt_ids = self._encode_prompt(system_prompt, user_prompt)
        if len(prompt_ids) >= self.max_length - 16:
            raise ValueError(f"prompt length {len(prompt_ids)} leaves insufficient room under max_length={self.max_length}")
        capped_new = min(int(max_new_tokens), self.max_length - len(prompt_ids))

        self.model.eval()
        if hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()
        self.model.config.use_cache = True

        samples: List[GeneratedSample] = []
        remaining = int(num_samples)
        device = next(self.model.parameters()).device

        with torch.no_grad():
            while remaining > 0:
                chunk = min(remaining, self.gen_batch_size) if do_sample else 1
                input_ids = torch.tensor([prompt_ids] * chunk, dtype=torch.long, device=device)
                attention_mask = torch.ones_like(input_ids)
                gen_kwargs: Dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": capped_new,
                    "do_sample": bool(do_sample),
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                }
                if do_sample:
                    gen_kwargs["temperature"] = float(temperature)
                    gen_kwargs["top_p"] = float(top_p)
                outputs = self.model.generate(**gen_kwargs)
                for row in outputs:
                    raw_comp = row[len(prompt_ids):].tolist()
                    comp_ids = self._trim_completion_ids(raw_comp)
                    text = self.tokenizer.decode(comp_ids, skip_special_tokens=True)
                    samples.append(GeneratedSample(
                        prompt_ids=list(prompt_ids),
                        completion_ids=comp_ids,
                        text=text,
                    ))
                remaining -= chunk
                del input_ids, attention_mask, outputs
                torch.cuda.empty_cache()

        return samples

    def grpo_update(
        self,
        items: Sequence[GRPOCompletionItem],
        grpo_epochs: int = 2,
        clip_low: float = 0.2,
        clip_high: float = 0.28,
        kl_beta: float = 0.02,
        max_grad_norm: float = 1.0,
    ) -> Dict[str, float]:
        torch = self._torch
        valid = [
            item for item in items
            if item.completion_ids
            and (len(item.prompt_ids) + len(item.completion_ids)) <= self.max_length
        ]
        if not valid:
            return {"active_completions": 0, "loss": 0.0, "policy_loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "ratio_mean": 1.0}

        device = next(self.model.parameters()).device
        self.model.eval()
        self.model.config.use_cache = False

        # Precompute old_logps (current LoRA snapshot) and ref_logps (base model with adapter disabled)
        cached_tensors = []
        with torch.no_grad():
            for item in valid:
                seq = item.prompt_ids + item.completion_ids
                input_ids = torch.tensor([seq], dtype=torch.long, device=device)
                attention = torch.ones_like(input_ids)
                old_lp = completion_token_logps(self.model, input_ids, attention, len(item.prompt_ids)).detach().cpu()
                with self.model.disable_adapter():
                    ref_lp = completion_token_logps(self.model, input_ids, attention, len(item.prompt_ids)).detach().cpu()
                cached_tensors.append((seq, len(item.prompt_ids), item.advantage, old_lp, ref_lp))
                del input_ids, attention
            torch.cuda.empty_cache()

        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        self.model.train()
        self.model.config.use_cache = False

        epoch_stats: List[Dict[str, float]] = []
        denom = float(len(cached_tensors))
        for _ in range(max(1, int(grpo_epochs))):
            self.optimizer.zero_grad(set_to_none=True)
            accum = {"loss": 0.0, "policy_loss": 0.0, "kl": 0.0, "ratio_mean": 0.0, "clip_frac": 0.0}
            for seq, prompt_len, advantage, old_lp_cpu, ref_lp_cpu in cached_tensors:
                input_ids = torch.tensor([seq], dtype=torch.long, device=device)
                attention = torch.ones_like(input_ids)
                old_lp = old_lp_cpu.to(device)
                ref_lp = ref_lp_cpu.to(device)

                new_lp = completion_token_logps(self.model, input_ids, attention, prompt_len)
                loss, stats = grpo_token_loss(
                    new_lp, old_lp, ref_lp,
                    advantage=advantage,
                    clip_low=clip_low,
                    clip_high=clip_high,
                    kl_beta=kl_beta,
                )
                (loss / denom).backward()
                for key in accum:
                    accum[key] += stats[key] / denom

                del input_ids, attention, old_lp, ref_lp, new_lp, loss
                torch.cuda.empty_cache()

            torch.nn.utils.clip_grad_norm_(self.trainable_params, float(max_grad_norm))
            self.optimizer.step()
            epoch_stats.append(accum)

        averaged = {
            key: round(statistics.mean(s[key] for s in epoch_stats), 6)
            for key in ("loss", "policy_loss", "kl", "ratio_mean", "clip_frac")
        }
        averaged["active_completions"] = len(cached_tensors)
        return averaged

    def save_adapter(self, output_dir: Path):
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(output_dir))
        self.tokenizer.save_pretrained(str(output_dir))

    def metadata(self) -> Dict[str, Any]:
        return {
            "model_path": self.model_path,
            "initial_adapter": self.initial_adapter,
            "quantization_bit": self.quantization_bit,
            "compute_dtype": str(self.compute_dtype),
            "max_length": self.max_length,
            "gen_batch_size": self.gen_batch_size,
        }


class OnlineGRPOTrainer:
    """Orchestrates E2H curriculum scheduling, parallel rollout evaluation, GRPO updates, and held-out eval."""

    def __init__(
        self,
        policy,
        train_tasks: Sequence[GRPOTask],
        eval_tasks: Sequence[GRPOTask],
        scheduler: CurriculumScheduler,
        output_dir: str,
        group_size: int = 6,
        prompts_per_step: int = 2,
        grpo_epochs: int = 2,
        temperature: float = 0.85,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
        eval_temperature: float = 0.2,
        eval_samples: int = 2,
        clip_low: float = 0.2,
        clip_high: float = 0.28,
        kl_beta: float = 0.02,
        min_group_std: float = 0.02,
        max_resample_rounds: int = 2,
        eval_workers: int = 4,
        timeout_seconds: int = 25,
        seed: int = 42,
        opponent_candidate: Optional[str] = None,
        evaluator_fn=None,
    ):
        self.policy = policy
        self.train_tasks = list(train_tasks)
        self.eval_tasks = list(eval_tasks)
        self.scheduler = scheduler
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.group_size = max(2, int(group_size))
        self.prompts_per_step = max(1, int(prompts_per_step))
        self.grpo_epochs = max(1, int(grpo_epochs))
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_new_tokens = int(max_new_tokens)
        self.eval_temperature = float(eval_temperature)
        self.eval_samples = max(1, int(eval_samples))
        self.clip_low = float(clip_low)
        self.clip_high = float(clip_high)
        self.kl_beta = float(kl_beta)
        self.min_group_std = float(min_group_std)
        self.max_resample_rounds = max(0, int(max_resample_rounds))
        self.eval_workers = max(1, int(eval_workers))
        self.timeout_seconds = int(timeout_seconds)
        self.rng = random.Random(int(seed))
        self.opponent_candidate = opponent_candidate
        self.evaluator_fn = evaluator_fn or evaluate_rollout_batch
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.best_eval_reward = float("-inf")
        self.best_candidates: Dict[str, Dict[str, Any]] = {}

    def _append_jsonl(self, filename: str, payload: Dict[str, Any]):
        target = self.output / filename
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _maybe_save_best_candidate(self, ev: RolloutEval, step: int):
        if not ev.passed_exec or not ev.code:
            return
        key = f"{ev.mod_type}_L{ev.level}"
        prev = self.best_candidates.get(key)
        if prev is None or ev.reward > prev["reward"]:
            cand_dir = self.output / "candidates" / ev.mod_type
            cand_dir.mkdir(parents=True, exist_ok=True)
            path = cand_dir / f"best_{key}_step{step}.py"
            path.write_text(ev.code, encoding="utf-8")
            self.best_candidates[key] = {
                "step": step,
                "task_id": ev.task_id,
                "reward": ev.reward,
                "tier": ev.tier,
                "task_success": ev.task_success,
                "path": str(path),
                "metrics": ev.metrics,
            }

    def _candidate_id(self, task: GRPOTask, tag: str) -> str:
        prefix = "dyn_attack_" if task.mod_type == "malicious" else "dyn_consensus_"
        safe_tag = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in tag)
        return f"{prefix}grpo_{safe_tag}"

    def probe(self, tasks: Optional[Sequence[GRPOTask]] = None, samples_per_task: Optional[int] = None) -> Dict[str, Any]:
        """Phase 0 calibration probe: measure pass@1, pass@K, and reward std per level without updating weights."""
        probe_tasks = list(tasks) if tasks is not None else list(self.eval_tasks)
        k = int(samples_per_task or self.group_size)
        started = perf_counter()
        by_level: Dict[int, List[Dict[str, Any]]] = {}

        for task in probe_tasks:
            samples = self.policy.generate_group(
                task.system_prompt, task.user_prompt,
                num_samples=k, temperature=self.temperature, top_p=self.top_p,
                max_new_tokens=self.max_new_tokens, do_sample=True,
            )
            eval_inputs = [
                (sample.text, task, self._candidate_id(task, f"probe_{task.task_id}_{i}"))
                for i, sample in enumerate(samples)
            ]
            evals = self.evaluator_fn(
                eval_inputs,
                max_workers=self.eval_workers,
                timeout_seconds=self.timeout_seconds,
                opponent_candidate=self.opponent_candidate,
            )
            rewards = [e.reward for e in evals]
            _, gstats = compute_group_advantages(rewards, min_std=self.min_group_std)
            errors = [
                (e.error.strip().splitlines()[-1] if e.error.strip() else "")[:200]
                for e in evals if e.error
            ]
            task_summary = {
                "task_id": task.task_id,
                "mod_type": task.mod_type,
                "level": task.level,
                "k": k,
                "static_rate": round(sum(e.passed_static for e in evals) / k, 4),
                "exec_rate": round(sum(e.passed_exec for e in evals) / k, 4),
                "pass_at_1": round(sum(e.task_success for e in evals) / k, 4),
                "pass_at_k": 1.0 if any(e.task_success for e in evals) else 0.0,
                "mean_reward": gstats["mean_reward"],
                "std_reward": gstats["std_reward"],
                "max_reward": gstats["max_reward"],
                "degenerate": gstats["degenerate"],
                "tiers": [e.tier for e in evals],
                "errors": errors,
            }
            by_level.setdefault(task.level, []).append(task_summary)
            self._append_jsonl("probe_details.jsonl", task_summary)
            print(
                f"[PROBE] {task.task_id} (L{task.level}) static={task_summary['static_rate']:.2f} "
                f"exec={task_summary['exec_rate']:.2f} pass@1={task_summary['pass_at_1']:.2f} "
                f"pass@{k}={task_summary['pass_at_k']:.2f} mean_r={task_summary['mean_reward']:.3f} "
                f"std={task_summary['std_reward']:.3f} tiers={task_summary['tiers']}",
                flush=True,
            )

        level_summary = {}
        for lvl, items in sorted(by_level.items()):
            level_summary[f"L{lvl}"] = {
                "tasks": len(items),
                "static_rate": round(statistics.mean(x["static_rate"] for x in items), 4),
                "exec_rate": round(statistics.mean(x["exec_rate"] for x in items), 4),
                "pass_at_1": round(statistics.mean(x["pass_at_1"] for x in items), 4),
                "pass_at_k": round(statistics.mean(x["pass_at_k"] for x in items), 4),
                "mean_reward": round(statistics.mean(x["mean_reward"] for x in items), 4),
                "mean_group_std": round(statistics.mean(x["std_reward"] for x in items), 4),
                "zero_var_ratio": round(sum(x["degenerate"] for x in items) / len(items), 4),
            }

        report = {
            "run_id": self.run_id,
            "mode": "probe",
            "k": k,
            "wall_time_s": round(perf_counter() - started, 2),
            "levels": level_summary,
        }
        (self.output / "probe_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return report

    def evaluate(self, step: int) -> Dict[str, Any]:
        """Evaluate current policy on the strictly disjoint held-out eval task suite."""
        started = perf_counter()
        by_level: Dict[int, List[RolloutEval]] = {}
        for task in self.eval_tasks:
            samples = self.policy.generate_group(
                task.system_prompt, task.user_prompt,
                num_samples=self.eval_samples,
                temperature=self.eval_temperature,
                top_p=0.95,
                max_new_tokens=self.max_new_tokens,
                do_sample=(self.eval_samples > 1 and self.eval_temperature > 0),
            )
            eval_inputs = [
                (sample.text, task, self._candidate_id(task, f"eval_s{step}_{task.task_id}_{i}"))
                for i, sample in enumerate(samples)
            ]
            evals = self.evaluator_fn(
                eval_inputs,
                max_workers=self.eval_workers,
                timeout_seconds=self.timeout_seconds,
                opponent_candidate=self.opponent_candidate,
            )
            for ev in evals:
                self._maybe_save_best_candidate(ev, step)
            by_level.setdefault(task.level, []).extend(evals)

        level_metrics: Dict[str, Dict[str, float]] = {}
        level_pass_rates: Dict[int, float] = {}
        all_evals: List[RolloutEval] = []
        for lvl, items in sorted(by_level.items()):
            all_evals.extend(items)
            pass_rate = sum(e.task_success for e in items) / len(items)
            level_pass_rates[lvl] = pass_rate
            level_metrics[f"L{lvl}"] = {
                "samples": len(items),
                "static_rate": round(sum(e.passed_static for e in items) / len(items), 4),
                "exec_rate": round(sum(e.passed_exec for e in items) / len(items), 4),
                "pass_rate": round(pass_rate, 4),
                "mean_reward": round(statistics.mean(e.reward for e in items), 4),
            }

        overall_reward = round(statistics.mean(e.reward for e in all_evals), 4) if all_evals else 0.0
        overall_pass = round(sum(e.task_success for e in all_evals) / len(all_evals), 4) if all_evals else 0.0
        stage_after = self.scheduler.update_from_eval(level_pass_rates)

        promoted = False
        if overall_reward > self.best_eval_reward:
            self.best_eval_reward = overall_reward
            self.policy.save_adapter(self.output / "best_adapter")
            promoted = True

        record = {
            "step": step,
            "overall_reward": overall_reward,
            "overall_pass_rate": overall_pass,
            "levels": level_metrics,
            "curriculum_stage": stage_after,
            "promoted_best": promoted,
            "wall_time_s": round(perf_counter() - started, 2),
        }
        self._append_jsonl("eval_history.jsonl", record)
        return record

    def train(self, total_steps: int, eval_every: int = 10, eval_at_start: bool = True) -> Dict[str, Any]:
        started = perf_counter()
        eval_history: List[Dict[str, Any]] = []
        step_history: List[Dict[str, Any]] = []

        if eval_at_start and self.eval_tasks:
            init_eval = self.evaluate(step=0)
            eval_history.append(init_eval)
            print(f"[GRPO] step=0 eval overall_reward={init_eval['overall_reward']} "
                  f"pass={init_eval['overall_pass_rate']} levels={init_eval['levels']}", flush=True)

        for step in range(1, int(total_steps) + 1):
            step_start = perf_counter()
            progress = (step - 1) / max(1, int(total_steps) - 1)

            update_items: List[GRPOCompletionItem] = []
            step_evals: List[RolloutEval] = []
            degenerate_groups = 0
            total_groups = 0
            weights: Dict[int, float] = {}

            for resample_round in range(self.max_resample_rounds + 1):
                tasks, weights = self.scheduler.sample(self.rng, self.prompts_per_step, progress)
                for t_idx, task in enumerate(tasks):
                    total_groups += 1
                    samples = self.policy.generate_group(
                        task.system_prompt, task.user_prompt,
                        num_samples=self.group_size,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=True,
                    )
                    eval_inputs = [
                        (
                            sample.text,
                            task,
                            self._candidate_id(task, f"s{step}_r{resample_round}_t{t_idx}_g{g}"),
                        )
                        for g, sample in enumerate(samples)
                    ]
                    evals = self.evaluator_fn(
                        eval_inputs,
                        max_workers=self.eval_workers,
                        timeout_seconds=self.timeout_seconds,
                        opponent_candidate=self.opponent_candidate,
                    )
                    step_evals.extend(evals)
                    for ev in evals:
                        self._maybe_save_best_candidate(ev, step)
                        self._append_jsonl("rollouts.jsonl", {"step": step, **ev.to_dict()})

                    rewards = [ev.reward for ev in evals]
                    advantages, gstats = compute_group_advantages(rewards, min_std=self.min_group_std)
                    if gstats["degenerate"]:
                        degenerate_groups += 1
                        continue
                    for sample, adv, ev in zip(samples, advantages, evals):
                        update_items.append(GRPOCompletionItem(
                            prompt_ids=sample.prompt_ids,
                            completion_ids=sample.completion_ids,
                            advantage=adv,
                            reward=ev.reward,
                            task_id=task.task_id,
                        ))
                if update_items:
                    break

            skipped_step = len(update_items) == 0
            if not skipped_step:
                opt_stats = self.policy.grpo_update(
                    update_items,
                    grpo_epochs=self.grpo_epochs,
                    clip_low=self.clip_low,
                    clip_high=self.clip_high,
                    kl_beta=self.kl_beta,
                )
            else:
                opt_stats = {"active_completions": 0, "loss": 0.0, "policy_loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "ratio_mean": 1.0}

            step_record = {
                "step": step,
                "progress": round(progress, 4),
                "curriculum_weights": {f"L{k}": round(v, 4) for k, v in weights.items()},
                "curriculum_stage": self.scheduler.stage,
                "total_groups": total_groups,
                "degenerate_groups": degenerate_groups,
                "skipped_step": skipped_step,
                "mean_reward": round(statistics.mean(e.reward for e in step_evals), 4) if step_evals else 0.0,
                "max_reward": round(max(e.reward for e in step_evals), 4) if step_evals else 0.0,
                "static_rate": round(sum(e.passed_static for e in step_evals) / len(step_evals), 4) if step_evals else 0.0,
                "exec_rate": round(sum(e.passed_exec for e in step_evals) / len(step_evals), 4) if step_evals else 0.0,
                "success_rate": round(sum(e.task_success for e in step_evals) / len(step_evals), 4) if step_evals else 0.0,
                "opt": opt_stats,
                "wall_time_s": round(perf_counter() - step_start, 2),
            }
            step_history.append(step_record)
            self._append_jsonl("grpo_steps.jsonl", step_record)
            print(
                f"[GRPO] step={step}/{total_steps} reward={step_record['mean_reward']:.3f} "
                f"(max={step_record['max_reward']:.3f}) static={step_record['static_rate']:.2f} "
                f"exec={step_record['exec_rate']:.2f} succ={step_record['success_rate']:.2f} "
                f"kl={opt_stats['kl']:.4f} skipped={skipped_step} wall={step_record['wall_time_s']}s",
                flush=True,
            )

            if eval_every > 0 and self.eval_tasks and (step % eval_every == 0 or step == total_steps):
                ev_rec = self.evaluate(step=step)
                eval_history.append(ev_rec)
                print(
                    f"[GRPO] step={step} EVAL overall_reward={ev_rec['overall_reward']} "
                    f"pass={ev_rec['overall_pass_rate']} promoted={ev_rec['promoted_best']} "
                    f"levels={ev_rec['levels']}",
                    flush=True,
                )

        self.policy.save_adapter(self.output / "latest_adapter")
        summary = {
            "run_id": self.run_id,
            "status": "complete",
            "total_steps": int(total_steps),
            "completed_steps": len(step_history),
            "skipped_steps": sum(1 for r in step_history if r["skipped_step"]),
            "best_eval_reward": None if self.best_eval_reward == float("-inf") else self.best_eval_reward,
            "best_adapter": str(self.output / "best_adapter") if (self.output / "best_adapter").exists() else None,
            "latest_adapter": str(self.output / "latest_adapter"),
            "best_candidates": self.best_candidates,
            "policy": self.policy.metadata(),
            "curriculum": {
                "mode": self.scheduler.mode,
                "levels": self.scheduler.levels,
                "final_stage": self.scheduler.stage,
            },
            "eval_history": eval_history,
            "wall_time_s": round(perf_counter() - started, 2),
        }
        (self.output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary


def _load_defaults_from_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_file():
        raise SystemExit(f"error: config file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Online E2H Curriculum GRPO trainer")
    parser.add_argument("--config", help="Optional JSON config file (e.g. configs/grpo_online.json)")
    parser.add_argument("--model", help="Local model path (overrides config model_name_or_path)")
    parser.add_argument("--initial-adapter", help="Optional LoRA adapter path to resume from")
    parser.add_argument("--output", default=str(ROOT / "dynamic_artifacts/grpo_online"))
    parser.add_argument("--role", choices=["malicious", "consensus", "both"], default=None)
    parser.add_argument("--levels", default=None, help="Comma-separated curriculum levels, e.g. 1,2,3")
    parser.add_argument("--curriculum", choices=["cosine", "gaussian", "staged", "uniform"], default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--prompts-per-step", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--grpo-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--kl-beta", type=float, default=None)
    parser.add_argument("--clip-low", type=float, default=None)
    parser.add_argument("--clip-high", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--gen-batch-size", type=int, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--quantization-bit", type=int, choices=[0, 4, 8], default=None)
    parser.add_argument("--min-group-std", type=float, default=None)
    parser.add_argument("--max-resample-rounds", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--eval-workers", type=int, default=None)
    parser.add_argument("--seeds-per-task", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--opponent-candidate", default=None, help="Optional opposing .py candidate for Stage-4 coevolution")
    parser.add_argument("--probe-only", action="store_true", help="Run Phase 0 difficulty calibration probe without training")
    parser.add_argument("--no-init-eval", action="store_true", help="Skip step=0 held-out eval before training")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and task bank without loading GPU weights")
    return parser


def resolve_settings(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = _load_defaults_from_config(args.config)

    def pick(cli_val, cfg_key, default):
        if cli_val is not None:
            return cli_val
        if cfg_key in cfg and cfg[cfg_key] is not None:
            return cfg[cfg_key]
        return default

    levels_raw = pick(args.levels, "levels", "1,2,3")
    if isinstance(levels_raw, str):
        levels = [int(x.strip()) for x in levels_raw.split(",") if x.strip()]
    else:
        levels = [int(x) for x in levels_raw]

    qbit = pick(args.quantization_bit, "quantization_bit", 4)
    if qbit == 0:
        qbit = None

    return {
        "model": pick(args.model, "model_name_or_path", "models/Qwen2.5-Coder-7B-Instruct"),
        "initial_adapter": pick(args.initial_adapter, "adapter_name_or_path", None),
        "output": args.output,
        "role": pick(args.role, "role", "malicious"),
        "levels": levels,
        "curriculum": pick(args.curriculum, "curriculum", "cosine"),
        "steps": int(pick(args.steps, "steps", 40)),
        "prompts_per_step": int(pick(args.prompts_per_step, "prompts_per_step", 2)),
        "group_size": int(pick(args.group_size, "group_size", 6)),
        "grpo_epochs": int(pick(args.grpo_epochs, "grpo_epochs", 2)),
        "lr": float(pick(args.lr, "learning_rate", 5e-6)),
        "kl_beta": float(pick(args.kl_beta, "kl_beta", 0.02)),
        "clip_low": float(pick(args.clip_low, "clip_low", 0.2)),
        "clip_high": float(pick(args.clip_high, "clip_high", 0.28)),
        "temperature": float(pick(args.temperature, "temperature", 0.85)),
        "top_p": float(pick(args.top_p, "top_p", 0.95)),
        "max_new_tokens": int(pick(args.max_new_tokens, "max_new_tokens", 1024)),
        "max_length": int(pick(args.max_length, "max_length", 8192)),
        "gen_batch_size": int(pick(args.gen_batch_size, "gen_batch_size", 4)),
        "lora_r": int(pick(args.lora_r, "lora_r", 16)),
        "lora_alpha": int(pick(args.lora_alpha, "lora_alpha", 32)),
        "quantization_bit": qbit,
        "min_group_std": float(pick(args.min_group_std, "min_group_std", 0.02)),
        "max_resample_rounds": int(pick(args.max_resample_rounds, "max_resample_rounds", 2)),
        "eval_every": int(pick(args.eval_every, "eval_every", 10)),
        "eval_samples": int(pick(args.eval_samples, "eval_samples", 2)),
        "eval_workers": int(pick(args.eval_workers, "eval_workers", min(6, os.cpu_count() or 2))),
        "seeds_per_task": int(pick(args.seeds_per_task, "seeds_per_task", 3)),
        "timeout": int(pick(args.timeout, "timeout_seconds", 25)),
        "seed": int(pick(args.seed, "seed", 42)),
        "opponent_candidate": pick(args.opponent_candidate, "opponent_candidate", None),
        "probe_only": bool(args.probe_only),
        "eval_at_start": not bool(args.no_init_eval),
        "dry_run": bool(args.dry_run),
    }


def main(argv: Optional[Sequence[str]] = None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    settings = resolve_settings(args)

    train_tasks, eval_tasks = build_task_bank(
        role=settings["role"],
        levels=settings["levels"],
        seeds_per_task=settings["seeds_per_task"],
    )
    scheduler = CurriculumScheduler(train_tasks, mode=settings["curriculum"])

    plan = {
        "mode": "probe" if settings["probe_only"] else "online_grpo",
        "model": settings["model"],
        "initial_adapter": settings["initial_adapter"],
        "output": settings["output"],
        "role": settings["role"],
        "levels": settings["levels"],
        "curriculum": settings["curriculum"],
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "weights_start": {f"L{k}": round(v, 3) for k, v in scheduler.weights(0.0).items()},
        "weights_mid": {f"L{k}": round(v, 3) for k, v in scheduler.weights(0.5).items()},
        "weights_end": {f"L{k}": round(v, 3) for k, v in scheduler.weights(1.0).items()},
        "steps": settings["steps"],
        "prompts_per_step": settings["prompts_per_step"],
        "group_size": settings["group_size"],
        "grpo_epochs": settings["grpo_epochs"],
        "eval_workers": settings["eval_workers"],
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if settings["dry_run"]:
        return plan

    policy = HFQLoRAPolicy(
        model_path=settings["model"],
        initial_adapter=settings["initial_adapter"],
        learning_rate=settings["lr"],
        lora_r=settings["lora_r"],
        lora_alpha=settings["lora_alpha"],
        max_length=settings["max_length"],
        gen_batch_size=settings["gen_batch_size"],
        quantization_bit=settings["quantization_bit"],
    )
    trainer = OnlineGRPOTrainer(
        policy=policy,
        train_tasks=train_tasks,
        eval_tasks=eval_tasks,
        scheduler=scheduler,
        output_dir=settings["output"],
        group_size=settings["group_size"],
        prompts_per_step=settings["prompts_per_step"],
        grpo_epochs=settings["grpo_epochs"],
        temperature=settings["temperature"],
        top_p=settings["top_p"],
        max_new_tokens=settings["max_new_tokens"],
        eval_samples=settings["eval_samples"],
        clip_low=settings["clip_low"],
        clip_high=settings["clip_high"],
        kl_beta=settings["kl_beta"],
        min_group_std=settings["min_group_std"],
        max_resample_rounds=settings["max_resample_rounds"],
        eval_workers=settings["eval_workers"],
        timeout_seconds=settings["timeout"],
        seed=settings["seed"],
        opponent_candidate=settings["opponent_candidate"],
    )

    if settings["probe_only"]:
        report = trainer.probe(tasks=eval_tasks, samples_per_task=settings["group_size"])
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return report

    summary = trainer.train(
        total_steps=settings["steps"],
        eval_every=settings["eval_every"],
        eval_at_start=settings["eval_at_start"],
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
