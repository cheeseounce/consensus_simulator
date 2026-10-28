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
            "prompt": item["instruction"],
            "chosen": item["output"],
            "rejected": item["rejected"],
        })
    if not rows:
        raise SystemExit("error: DPO dataset is empty")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()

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
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def encode(prompt: str, answer: str):
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
        prefix = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        suffix = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
        ids = (prefix + prompt_ids + answer_ids + suffix)[: args.max_length]
        labels = ([-100] * len(prefix + prompt_ids) + answer_ids + suffix)[: args.max_length]
        if not any(label != -100 for label in labels):
            raise RuntimeError("answer was truncated before any trainable token")
        input_ids = torch.tensor([ids], device=model.device)
        labels = torch.tensor([labels], device=model.device)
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
        pair = rows[step % len(rows)]
        chosen = encode(pair["prompt"], pair["chosen"])
        rejected = encode(pair["prompt"], pair["rejected"])

        chosen_logp = completion_logp(model, *chosen)
        rejected_logp = completion_logp(model, *rejected)
        with torch.no_grad(), model.disable_adapter():
            ref_chosen = completion_logp(model, *chosen)
            ref_rejected = completion_logp(model, *rejected)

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
        "history": history,
        "backend": "transformers+peft+direct-dpo-loop",
    }
    (output / "direct_dpo_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
