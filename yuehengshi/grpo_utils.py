"""Group Relative Policy Optimization (GRPO) for a LoRA causal-LM policy (GPT-2 or Qwen) with a rule-based reward.

One rollout batch = B prompts x G sampled completions. Each completion's advantage is its reward
minus the group mean, divided by the group std. We take a single gradient step per rollout batch,
so the PPO-style ratio is exactly 1 and the clipped surrogate reduces to the policy gradient.
A per-token k3 KL estimate against the frozen SFT reference is added with coefficient beta.
"""

import torch


def rollout(policy, tokenizer, prompts, *, group_size, temperature, max_new_tokens):
    """Sample `group_size` completions per prompt. Returns token tensors aligned for scoring."""
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(policy.device)
    prev_cache = policy.config.use_cache
    policy.config.use_cache = True
    with torch.inference_mode():
        out = policy.generate(
            **enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
            num_return_sequences=group_size, max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    policy.config.use_cache = prev_cache
    prompt_len = enc["input_ids"].shape[1]
    prompt_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
    prompt_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)
    completion = out[:, prompt_len:].clone()
    # Keep tokens up to and including the first EOS; everything after is padding.
    is_eos = completion.eq(tokenizer.eos_token_id)
    after_eos = (is_eos.cumsum(dim=1) - is_eos.long()) > 0
    completion_mask = (~after_eos).long()
    texts = []
    for row, mask in zip(completion.tolist(), completion_mask.tolist()):
        kept = [tok for tok, m in zip(row, mask) if m]
        texts.append(tokenizer.decode(kept, skip_special_tokens=True))
    return {
        "prompt_ids": prompt_ids, "prompt_mask": prompt_mask,
        "completion_ids": completion, "completion_mask": completion_mask, "texts": texts,
    }


def group_advantages(rewards, group_size, eps=1e-4):
    grouped = rewards.view(-1, group_size)
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, keepdim=True, unbiased=False)
    adv = (grouped - mean) / (std + eps)
    has_signal = std.squeeze(1) > 0
    return adv.view(-1), has_signal


def rft_advantages(correct):
    """Online rejection-sampling fine-tuning (RFT): learn only from the policy's own fully correct samples.

    Each of the k correct samples in the rollout batch gets weight n/k, every other sample 0, so with
    grpo_step's sum/n reduction the loss is the mean token-NLL over the kept samples (SFT on own correct
    outputs). No baseline and no negative samples; groups where all samples are correct still train.
    """
    k = correct.sum()
    if k == 0:
        return torch.zeros_like(correct)
    return correct * (correct.numel() / k)


def completion_hidden_and_logps(model, prompt_ids, prompt_mask, completion_ids, completion_mask):
    """Final hidden states at the positions that predict each completion token, and those tokens' log-probs.

    hidden[:, t] is the state before completion token t is generated (used by the PPO value head).
    """
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    attention = torch.cat([prompt_mask, completion_mask], dim=1)
    # Left-padded prompts: positions must start at 0 on the first real token, as in generate().
    position_ids = (attention.cumsum(dim=1) - 1).clamp(min=0)
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    # base_model is the decoder stack (GPT-2: .transformer, Qwen: .model); the head is applied separately.
    hidden = lm.base_model(input_ids=input_ids, attention_mask=attention,
                           position_ids=position_ids, use_cache=False).last_hidden_state
    start = prompt_ids.shape[1]
    length = completion_ids.shape[1]
    hidden = hidden[:, start - 1: start - 1 + length]
    logits = lm.get_output_embeddings()(hidden).float()
    logps = torch.log_softmax(logits, dim=-1).gather(-1, completion_ids.unsqueeze(-1)).squeeze(-1)
    return hidden, logps, logits


def completion_token_logps(model, prompt_ids, prompt_mask, completion_ids, completion_mask):
    """Per-token log-probs of the completion, applying lm_head only on completion positions."""
    return completion_hidden_and_logps(model, prompt_ids, prompt_mask, completion_ids, completion_mask)[1]


def grpo_step(policy, reference, optimizer, batch, advantages, *, beta, micro_batch, max_grad_norm=1.0):
    """One optimizer step over a rollout batch. Loss = mean over sequences of token-mean terms."""
    parameters = [p for p in policy.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    n = advantages.shape[0]
    stats = {"loss": 0.0, "kl": 0.0}
    for start in range(0, n, micro_batch):
        sl = slice(start, start + micro_batch)
        args = (batch["prompt_ids"][sl], batch["prompt_mask"][sl],
                batch["completion_ids"][sl], batch["completion_mask"][sl])
        mask = batch["completion_mask"][sl].float()
        pol = completion_token_logps(policy, *args)
        with torch.no_grad():
            ref = completion_token_logps(reference, *args)
        # ratio == 1 on-policy, but keep the exp(logp - logp.detach()) form so the gradient is A * grad logp.
        ratio = torch.exp(pol - pol.detach())
        pg = -ratio * advantages[sl].unsqueeze(1)
        log_ratio_ref = ref - pol
        kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1
        per_token = pg + beta * kl
        per_seq = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        loss = per_seq.sum() / n
        loss.backward()
        stats["loss"] += loss.item()
        stats["kl"] += ((kl.detach() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).sum().item() / n
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    optimizer.step()
    stats["grad_norm"] = float(grad_norm)
    return stats
