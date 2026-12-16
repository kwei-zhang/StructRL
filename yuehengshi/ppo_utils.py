"""PPO for a LoRA causal-LM policy (GPT-2 or Qwen) on Hard, with the same rollouts as GRPO.

The definitions follow Kaiwei's Gemma PPO (`utils/gemma_rl.py`), and `gae`, `make_value_head` and
`ppo_targets` are imported from there unchanged, so the two PPO runs use the same estimator:

- The critic is a small MLP value head on the policy's final hidden state at each completion position.
  It reads detached hidden states, so only the policy loss moves the LoRA weights. With `critic` (a
  separate copy of the model with its own trainable LoRA), the value head reads the critic's hidden states
  instead, and the value loss trains the critic's LoRA as well as the head.
- Every completion token gets the reward -kl_coef * (log pi_old - log pi_ref); the strict reward is
  added at the last token. GAE (gamma, lambda) gives advantages, which are whitened over all tokens of the
  rollout batch; returns = advantages + values.
- Each rollout batch gets `ppo_epochs` optimizer updates over all its completions, with a clipped policy
  loss and a clipped value loss (vf_coef x 0.5 x squared error). During the critic warm-up only the value
  head is trained.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from utils.gemma_rl import gae, make_value_head, ppo_targets  # noqa: F401  (gae is re-exported for tests)
from yuehengshi.grpo_utils import completion_hidden_and_logps, completion_token_logps

__all__ = ["completion_hidden", "make_value_head", "ppo_rollout_targets", "ppo_update"]


def _rows(tensor, lengths):
    """Split a [n, T] tensor into per-row 1-D CPU tensors of the given completion lengths."""
    return [tensor[i, :length].float().cpu() for i, length in enumerate(lengths)]


def _pack(rows, shape, device):
    """Stack per-row 1-D tensors into a zero-padded [n, T] tensor, aligned like the completions (left)."""
    out = torch.zeros(shape)
    for i, values in enumerate(rows):
        out[i, :len(values)] = values
    return out.to(device)


def completion_hidden(model, prompt_ids, prompt_mask, completion_ids, completion_mask):
    """Final hidden states at the positions that predict each completion token (no LM head)."""
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    attention = torch.cat([prompt_mask, completion_mask], dim=1)
    position_ids = (attention.cumsum(dim=1) - 1).clamp(min=0)  # left-padded prompts, as in generate()
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = lm.base_model(input_ids=input_ids, attention_mask=attention,
                           position_ids=position_ids, use_cache=False).last_hidden_state
    start = prompt_ids.shape[1]
    return hidden[:, start - 1: start - 1 + completion_ids.shape[1]]


def ppo_rollout_targets(policy, reference, value_head, batch, scores, *, kl_coef, gamma, lam, micro_batch,
                        critic_lam=None, critic=None):
    """Old log-probs, reference log-probs and old values of the sampled completions, then GAE targets.

    `critic_lam` (None: `lam`) is the GAE lambda of the value targets only; see `utils.gemma_rl.ppo_targets`.
    `critic` (None: the policy) is the model whose hidden states the value head reads.
    """
    n, length = batch["completion_ids"].shape
    lengths = batch["completion_mask"].sum(dim=1).tolist()
    old_logps, old_values, ref_logps = [], [], []
    with torch.no_grad():
        for start in range(0, n, micro_batch):
            sl = slice(start, start + micro_batch)
            args = (batch["prompt_ids"][sl], batch["prompt_mask"][sl],
                    batch["completion_ids"][sl], batch["completion_mask"][sl])
            hidden, logps, _ = completion_hidden_and_logps(policy, *args)
            if critic is not None:
                hidden = completion_hidden(critic, *args)
            old_logps.append(logps)
            old_values.append(value_head(hidden.float()).squeeze(-1))
            ref_logps.append(completion_token_logps(reference, *args))
    old_logps, old_values, ref_logps = (_rows(torch.cat(t), lengths) for t in (old_logps, old_values, ref_logps))
    config = SimpleNamespace(kl_coef=kl_coef, gamma=gamma, lam=lam, critic_lam=critic_lam)
    advantages, returns, stats = ppo_targets(config, scores, old_logps, ref_logps, old_values)
    device = batch["completion_ids"].device
    targets = {name: _pack(rows, (n, length), device) for name, rows in (
        ("old_logps", old_logps), ("old_values", old_values), ("advantages", advantages), ("returns", returns))}
    stats["kl_old_ref"] = sum((o - r).sum().item() for o, r in zip(old_logps, ref_logps)) / sum(lengths)
    return targets, stats


def ppo_update(policy, value_head, optimizer, batch, targets, *, train_policy, ppo_epochs, clip_eps, value_clip,
               vf_coef, micro_batch, policy_params, value_params, max_grad_norm=1.0, generator=None, critic=None):
    """`ppo_epochs` optimizer steps over the rollout batch (shuffled micro-batches, gradients accumulated).

    The loss is the mean over sequences of token-mean terms, as in grpo_step. With `critic`, the value head
    reads the critic's hidden states with gradients, so `value_params` should hold the critic's LoRA weights too.
    """
    n = batch["completion_ids"].shape[0]
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "clip_fraction": 0.0, "entropy": 0.0, "approx_kl_old": 0.0}
    grad_norm = value_grad_norm = 0.0
    for _ in range(ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(n, generator=generator).tolist()
        for start in range(0, n, micro_batch):
            idx = torch.tensor(order[start:start + micro_batch], device=batch["completion_ids"].device)
            args = (batch["prompt_ids"][idx], batch["prompt_mask"][idx],
                    batch["completion_ids"][idx], batch["completion_mask"][idx])
            with nullcontext() if train_policy else torch.no_grad():
                hidden, logps, logits = completion_hidden_and_logps(policy, *args)
            value_hidden = hidden.detach() if critic is None else completion_hidden(critic, *args)
            values = value_head(value_hidden.float()).squeeze(-1)
            mask = batch["completion_mask"][idx].float()
            lengths = mask.sum(dim=1).clamp(min=1)
            old, advantages = targets["old_logps"][idx], targets["advantages"][idx]
            old_values, returns = targets["old_values"][idx], targets["returns"][idx]
            ratio = torch.exp(logps - old)
            clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
            policy_loss = torch.max(-advantages * ratio, -advantages * clipped)
            values_clipped = old_values + torch.clamp(values - old_values, -value_clip, value_clip)
            value_loss = 0.5 * torch.max((values - returns) ** 2, (values_clipped - returns) ** 2)
            per_token = (policy_loss if train_policy else torch.zeros_like(policy_loss)) + vf_coef * value_loss
            loss = ((per_token * mask).sum(dim=1) / lengths).sum() / n
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PPO loss")
            loss.backward()
            per_row = lambda t: ((t.detach() * mask).sum(dim=1) / lengths).sum().item()
            with torch.no_grad():
                log_probs = torch.log_softmax(logits.detach(), dim=-1)
                entropy = -(log_probs.exp() * log_probs).sum(dim=-1)
            totals["policy_loss"] += per_row(policy_loss)
            totals["value_loss"] += per_row(value_loss)
            totals["clip_fraction"] += per_row(((ratio - 1).abs() > clip_eps).float())
            totals["entropy"] += per_row(entropy)
            totals["approx_kl_old"] += per_row(old - logps)
        if train_policy:
            grad_norm += float(torch.nn.utils.clip_grad_norm_(policy_params, max_grad_norm))
        value_grad_norm += float(torch.nn.utils.clip_grad_norm_(value_params, max_grad_norm))
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    stats = {key: value / (n * ppo_epochs) for key, value in totals.items()}
    stats["grad_norm"] = grad_norm / ppo_epochs
    stats["value_grad_norm"] = value_grad_norm / ppo_epochs
    return stats
