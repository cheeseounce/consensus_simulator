"""Core mathematical primitives for online GRPO with DAPO improvements."""
import math
from typing import Any, Dict, List, Sequence, Tuple


def compute_group_advantages(
    rewards: Sequence[float],
    min_std: float = 1e-4,
    eps: float = 1e-6,
) -> Tuple[List[float], Dict[str, Any]]:
    """Compute group-normalized advantages and flag zero-variance groups (DAPO).

    When all rollouts in a group receive virtually identical rewards (std < min_std),
    every advantage is 0 and DAPO dynamic sampling skips updating on that prompt.
    """
    values = [float(r) for r in rewards]
    if not values:
        raise ValueError("rewards must be non-empty")
    n = len(values)
    mean_r = sum(values) / n
    var_r = sum((r - mean_r) ** 2 for r in values) / n
    std_r = math.sqrt(max(0.0, var_r))
    degenerate = std_r < min_std or n < 2
    if degenerate:
        advantages = [0.0 for _ in values]
    else:
        advantages = [(r - mean_r) / (std_r + eps) for r in values]
    stats = {
        "mean_reward": round(mean_r, 6),
        "std_reward": round(std_r, 6),
        "min_reward": round(min(values), 6),
        "max_reward": round(max(values), 6),
        "degenerate": degenerate,
    }
    return advantages, stats


def grpo_token_loss(
    new_logps,
    old_logps,
    ref_logps,
    advantage: float,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_beta: float = 0.02,
):
    """Compute scalar token-level GRPO loss for one completion sequence.

    Uses:
    - Asymmetric PPO clipping (DAPO Clip-Higher: [1 - clip_low, 1 + clip_high])
    - Unbiased non-negative Schulman KL estimator: exp(ref - new) - (ref - new) - 1
    - Mean over completion tokens to remove sequence-length bias
    """
    import torch

    if new_logps.numel() == 0:
        raise ValueError("new_logps must be non-empty")
    if new_logps.shape != old_logps.shape or new_logps.shape != ref_logps.shape:
        raise ValueError("new_logps, old_logps, and ref_logps must have matching shapes")

    log_ratio = torch.clamp(new_logps - old_logps, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    adv = new_logps.new_tensor(float(advantage))

    unclipped = ratio * adv
    clipped = torch.clamp(ratio, min=1.0 - float(clip_low), max=1.0 + float(clip_high)) * adv
    surrogate = torch.minimum(unclipped, clipped)

    # Non-negative unbiased KL estimator KL(pi_theta || pi_ref)
    ref_diff = torch.clamp(ref_logps - new_logps, min=-20.0, max=20.0)
    kl_per_token = torch.exp(ref_diff) - ref_diff - 1.0

    policy_loss = -surrogate.mean()
    kl_mean = kl_per_token.mean()
    total_loss = policy_loss + float(kl_beta) * kl_mean

    with torch.no_grad():
        was_clipped = (
            ((adv > 0) & (ratio > 1.0 + float(clip_high)))
            | ((adv < 0) & (ratio < 1.0 - float(clip_low)))
        ).float().mean()
        stats = {
            "loss": float(total_loss.detach().cpu()),
            "policy_loss": float(policy_loss.detach().cpu()),
            "kl": float(kl_mean.detach().cpu()),
            "ratio_mean": float(ratio.detach().mean().cpu()),
            "clip_frac": float(was_clipped.detach().cpu()),
        }
    return total_loss, stats


def completion_token_logps(model, input_ids, attention_mask, prompt_len: int):
    """Return 1-D tensor of per-token log-probabilities for completion tokens only."""
    import torch
    import torch.nn.functional as F

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    # Shift logits/targets so logit[t] predicts token[t+1]
    logits = outputs.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    start = max(0, int(prompt_len) - 1)
    comp_logits = logits[:, start:, :]
    comp_targets = targets[:, start:]
    if comp_targets.numel() == 0:
        raise ValueError("sequence contains no completion tokens")
    log_probs = F.log_softmax(comp_logits, dim=-1)
    gathered = torch.gather(log_probs, dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)
    return gathered.reshape(-1)
