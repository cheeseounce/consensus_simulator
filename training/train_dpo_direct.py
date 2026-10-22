"""Direct 4-bit LoRA DPO training with local Qwen.

This avoids Trainer/TRL version coupling and keeps the DPO objective explicit:
chosen and rejected completion log-probabilities are compared against the
same model with its LoRA adapter disabled.
"""
import argparse
import json
import math
import os
from pathlib import Path


def load_pairs(path: str):
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"DPO line {line_number}: expected a JSON object")
        for key in ("instruction", "output", "rejected"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"DPO line {line_number}: {key} must be nonempty text")
        if item["output"] == item["rejected"]:
            raise ValueError(f"DPO line {line_number}: chosen and rejected must differ")
        if not isinstance(item.get("system", ""), str) or not isinstance(item.get("input", ""), str):
            raise ValueError(f"DPO line {line_number}: system and input must be text")
        history = item.get("history", [])
        if not isinstance(history, list) or any(
            not isinstance(turn, list) or len(turn) != 2 or not all(isinstance(value, str) for value in turn)
            for turn in history
        ):
            raise ValueError(f"DPO line {line_number}: history must contain user/assistant text pairs")
        rows.append({
            "prompt": item["instruction"] + ("\n" + item["input"] if item.get("input") else ""),
            "system": item.get("system", ""), "history": history,
            "chosen": item["output"],
            "rejected": item["rejected"],
        })
    if not rows:
        raise SystemExit("error: DPO dataset is empty")
    return rows


def encode_pair(tokenizer, pair, max_length):
    """Use inference chat boundaries and reject any truncated preference signal."""
    messages = []
    if pair.get("system"):
        messages.append({"role": "system", "content": pair["system"]})
    for user, assistant in pair.get("history", []):
        messages.extend([{"role": "user", "content": user}, {"role": "assistant", "content": assistant}])
    messages.append({"role": "user", "content": pair["prompt"]})
    prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    encoded = []
    for label in ("chosen", "rejected"):
        ids = tokenizer.apply_chat_template(
            [*messages, {"role": "assistant", "content": pair[label]}],
            tokenize=True, add_generation_prompt=False,
        )
        if ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("chat template does not preserve the assistant prompt boundary")
        if len(ids) > max_length:
            raise ValueError(f"{label} requires {len(ids)} tokens, exceeding max_length={max_length}; "
                             "increase the explicit budget or regenerate a shorter response")
        if len(ids) <= len(prompt_ids):
            raise ValueError(f"{label} has no completion tokens")
        encoded.append({"input_ids": ids, "labels": [-100] * len(prompt_ids) + ids[len(prompt_ids):]})
    if encoded[0]["input_ids"] == encoded[1]["input_ids"]:
        raise ValueError("chosen and rejected tokenize to the same sequence")
    return tuple(encoded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()
    if args.max_steps < 1 or args.max_length < 32:
        parser.error("max-steps must be positive and max-length must be at least 32")
    if not all(math.isfinite(value) and value > 0 for value in (args.learning_rate, args.beta)):
        parser.error("learning-rate and beta must be finite and positive")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = load_pairs(args.dataset_file)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Tokenize all pairs before allocating GPU model weights. Neither side of a
    # preference may lose its distinguishing suffix to silent truncation.
    encoded_rows = []
    for index, pair in enumerate(rows, 1):
        try:
            encoded_rows.append(encode_pair(tokenizer, pair, args.max_length))
        except ValueError as exc:
            raise ValueError(f"DPO pair {index}: {exc}") from exc

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        torch_dtype=torch.float16,
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.print_trainable_parameters()

    def tensors(encoded):
        input_ids = torch.tensor([encoded["input_ids"]], device=model.device)
        labels = torch.tensor([encoded["labels"]], device=model.device)
        attention = torch.ones_like(input_ids)
        return input_ids, attention, labels

    def completion_logp(model, input_ids, attention, labels):
        outputs = model(input_ids=input_ids, attention_mask=attention)
        logits = outputs.logits[:, :-1, :]
        targets = labels[:, 1:]
        losses = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        )
        mask = (targets != -100).float().reshape(-1)
        return -(losses * mask).sum()

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    model.train()
    step = 0
    history = []
    while step < args.max_steps:
        pair = encoded_rows[step % len(encoded_rows)]
        chosen, rejected = (tensors(side) for side in pair)

        chosen_logp = completion_logp(model, *chosen)
        rejected_logp = completion_logp(model, *rejected)
        model.eval()
        try:
            with torch.no_grad(), model.disable_adapter():
                ref_chosen = completion_logp(model, *chosen)
                ref_rejected = completion_logp(model, *rejected)
        finally:
            model.train()

        margin = (chosen_logp - ref_chosen) - (rejected_logp - ref_rejected)
        loss = -F.logsigmoid(args.beta * margin)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            1.0,
        )
        optimizer.step()
        step += 1
        record = {
            "step": step,
            "loss": float(loss.detach().cpu()),
            "chosen_logp": float(chosen_logp.detach().cpu()),
            "rejected_logp": float(rejected_logp.detach().cpu()),
            "margin": float(margin.detach().cpu()),
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output))
    tokenizer.save_pretrained(str(output))
    if not (output / "adapter_config.json").is_file():
        raise RuntimeError("DPO training finished without adapter_config.json")
    metadata = {
        "base_model": args.model,
        "adapter": str(output),
        "dataset_file": str(Path(args.dataset_file).resolve()),
        "pairs": len(rows),
        "max_steps": args.max_steps,
        "beta": args.beta,
        "max_length": args.max_length,
        "tokenization": "model_chat_template_full_completions",
        "history": history,
        "backend": "transformers+peft+direct-dpo-loop",
    }
    (output / "direct_dpo_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
