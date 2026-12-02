"""Direct 4-bit LoRA DPO training with local Qwen.

This avoids Trainer/TRL version coupling and keeps the DPO objective explicit:
chosen and rejected completion log-probabilities are compared against the
same model with its LoRA adapter disabled.
"""
import argparse
import json
import os
from pathlib import Path


def load_pairs(path: str):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rows.append({
            "system": item.get("system", ""),
            "prompt": item["instruction"],
            "chosen": item["output"],
            "rejected": item["rejected"],
        })
    if not rows:
        raise SystemExit("error: DPO dataset is empty")
    return rows


def encode_pair(tokenizer, pair, max_length):
    if pair.get("system") and callable(getattr(tokenizer, "apply_chat_template", None)):
        messages = [
            {"role": "system", "content": pair["system"]},
            {"role": "user", "content": pair["prompt"]},
        ]
        prefix = list(tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        ))
    else:
        prompt = tokenizer(pair["prompt"], add_special_tokens=False).input_ids
        prefix = ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []) + prompt
    suffix = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    encoded = []
    for side in ("chosen", "rejected"):
        answer = tokenizer(pair[side], add_special_tokens=False).input_ids
        if not answer:
            raise ValueError(f"{side} has no answer tokens")
        ids = prefix + answer + suffix
        if len(ids) > max_length:
            raise ValueError(
                f"{side} requires {len(ids)} tokens, exceeding max_length={max_length}; "
                "increase --max-length or regenerate a shorter sample"
            )
        encoded.append({"input_ids": ids, "labels": [-100] * len(prefix) + answer + suffix})
    if encoded[0]["input_ids"] == encoded[1]["input_ids"]:
        raise ValueError("chosen and rejected tokenize to the same sequence")
    return tuple(encoded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--initial-adapter")
    args = parser.parse_args()
    if args.max_length < 32 or args.epochs < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("max-length must be at least 32; epochs and max-steps must be positive")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = load_pairs(args.dataset_file)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Validate every complete preference before allocating GPU model weights.
    encoded_rows = []
    lengths = []
    for index, pair in enumerate(rows, 1):
        try:
            encoded = encode_pair(tokenizer, pair, args.max_length)
        except ValueError as exc:
            raise ValueError(f"DPO pair {index}: {exc}") from exc
        encoded_rows.append(encoded)
        lengths.append({side: len(item["input_ids"])
                        for side, item in zip(("chosen", "rejected"), encoded)})
    max_steps = args.max_steps if args.max_steps is not None else len(rows) * args.epochs
    print(json.dumps({"pairs": len(rows), "max_steps": max_steps,
                      "max_length": args.max_length, "sequence_lengths": lengths,
                      "truncated": False}), flush=True)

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
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    if args.initial_adapter:
        model = PeftModel.from_pretrained(model, args.initial_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, lora)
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
    while step < max_steps:
        pair_index = step % len(rows)
        chosen, rejected = (tensors(side) for side in encoded_rows[pair_index])
        with torch.no_grad(), model.disable_adapter():
            ref_chosen = completion_logp(model, *chosen)
            ref_rejected = completion_logp(model, *rejected)

        chosen_logp = completion_logp(model, *chosen)
        with torch.no_grad():
            rejected_logp = completion_logp(model, *rejected)
        chosen_value = chosen_logp.detach()
        margin = (chosen_logp - ref_chosen) - (rejected_logp - ref_rejected)
        loss = -F.logsigmoid(args.beta * margin)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        loss_value = float(loss.detach().cpu())
        margin_value = float(margin.detach().cpu())
        del chosen_logp, margin, loss, chosen
        torch.cuda.empty_cache()

        rejected_logp = completion_logp(model, *rejected)
        margin = (chosen_value - ref_chosen) - (rejected_logp - ref_rejected)
        loss = -F.logsigmoid(args.beta * margin)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            1.0,
        )
        optimizer.step()
        step += 1
        record = {
            "step": step,
            "pair": pair_index + 1,
            "loss": loss_value,
            "chosen_logp": float(chosen_value.cpu()),
            "rejected_logp": float(rejected_logp.detach().cpu()),
            "margin": margin_value,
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
        "initial_adapter": args.initial_adapter,
        "pairs": len(rows),
        "max_steps": max_steps,
        "epochs": args.epochs,
        "max_length": args.max_length,
        "sequence_lengths": lengths,
        "truncated": False,
        "beta": args.beta,
        "history": history,
        "backend": "transformers+peft+direct-dpo-loop",
    }
    (output / "direct_dpo_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
