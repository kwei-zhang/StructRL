"""Candidate sampling, preference selection, and GPT-2 DPO training."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import torch.nn.functional as F

from utils.data_utils import CompletionOnlyCollator


@torch.inference_mode()
def sample_candidates(model, tokenizer, prompt, *, num_candidates=4, temperature=0.8):
    """Draw completions for one prompt from the frozen SFT model."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    sequences = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        num_return_sequences=num_candidates,
        max_new_tokens=64,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    # GPT-2 returns the prompt and completion together. Decode only the new tokens.
    prompt_length = inputs["input_ids"].shape[1]
    return tokenizer.batch_decode(sequences[:, prompt_length:], skip_special_tokens=True)


def select_preference_pair(prompt, rewards):
    if len(set(rewards.values())) < 2:
        return None

    chosen = max(rewards, key=rewards.get)
    rejected = min(rewards, key=rewards.get)
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def save_pairs_jsonl(path, pairs):
    """Replace a dataset only after all its rows have been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        with temporary.open("w", encoding="utf-8") as stream:
            for pair in pairs:
                stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
        temporary.replace(path)


def preference_batch(pairs, tokenizer, device):
    """Stack chosen completions first, then rejected ones in the same prompt order."""
    completions = {"chosen": [], "rejected": []}
    for pair in pairs:
        prompt_ids = tokenizer.encode(pair["prompt"], add_special_tokens=False)
        for field, records in completions.items():
            # Generation conditions on an already-tokenized prompt.
            answer_ids = tokenizer.encode(pair[field], add_special_tokens=False) + [tokenizer.eos_token_id]
            input_ids = prompt_ids + answer_ids
            if len(input_ids) > tokenizer.model_max_length:
                raise ValueError("Prompt and completion exceed the model context length.")
            records.append({
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": [-100] * len(prompt_ids) + answer_ids,
            })
    batch = CompletionOnlyCollator(tokenizer.pad_token_id)(completions["chosen"] + completions["rejected"])
    return {key: tensor.to(device) for key, tensor in batch.items()}


def completion_logps(model, batch):
    """Sum next-token log probabilities over each answer, including its terminal EOS."""
    logits = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
    ).logits
    labels = batch["labels"][:, 1:]
    mask = labels.ne(-100)
    logps = -F.cross_entropy(logits[:, :-1][mask], labels[mask], reduction="none")
    return logps.new_zeros(labels.shape).masked_scatter(mask, logps).sum(dim=1)


def dpo_loss(policy_logps, reference_logps, beta):
    """Return per-pair losses and the reference-adjusted chosen/rejected log margins."""
    policy_chosen, policy_rejected = policy_logps.chunk(2)
    ref_chosen, ref_rejected = reference_logps.chunk(2)
    margin = (policy_chosen - policy_rejected) - (ref_chosen - ref_rejected)
    return -F.logsigmoid(beta * margin), margin


def train_dpo(policy, reference, tokenizer, pairs, *, beta, learning_rate, epochs, batch_size, seed,
              grad_accum_steps=1, warmup_ratio=0.0, cosine=False, on_epoch_end=None):
    """Optimize only the policy adapter. Cache reference scores once for the fixed pairs.

    Each optimizer step averages `grad_accum_steps` micro-batches of `batch_size` pairs (1: one batch per step).
    The defaults keep a constant learning rate. `warmup_ratio=0.1, cosine=True` is the Gemma MASSIVE DPO schedule
    (`utils/gemma_dpo.py`): linear warm-up over 10% of the updates, then cosine decay to 0.
    `on_epoch_end(epoch, policy)`, if given, runs after each epoch (e.g. a dev-subset evaluation that keeps the
    best epoch); a dict it returns is stored in that epoch's history record.
    """
    if not pairs or min(beta, learning_rate, epochs, batch_size, grad_accum_steps) <= 0:
        raise ValueError("DPO needs preference pairs and positive training settings.")
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError("The reference model must be frozen.")
    parameters = [p for p in policy.parameters() if p.requires_grad]
    # Keep dropout off for consistent likelihoods. Autograd still tracks policy operations.
    policy.eval()
    reference.eval()
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    total_updates = epochs * -(-math.ceil(len(pairs) / batch_size) // grad_accum_steps)
    scheduler = None
    if warmup_ratio > 0 or cosine:
        from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup
        warmup = max(1, round(total_updates * warmup_ratio)) if warmup_ratio > 0 else 0
        scheduler = (get_cosine_schedule_with_warmup(optimizer, warmup, total_updates) if cosine
                     else get_constant_schedule_with_warmup(optimizer, warmup))
    generator = torch.Generator().manual_seed(seed)
    reference_scores = []
    start = perf_counter()
    with torch.no_grad():
        for offset in range(0, len(pairs), batch_size):
            batch = preference_batch(pairs[offset:offset + batch_size], tokenizer, reference.device)
            chosen, rejected = completion_logps(reference, batch).chunk(2)
            reference_scores.append(torch.stack((chosen, rejected), dim=1).cpu())
    reference_scores = torch.cat(reference_scores)

    history = []
    for epoch in range(epochs):
        order = torch.randperm(len(pairs), generator=generator)
        total_loss = 0.0
        micro_batches = order.split(batch_size)
        for first in range(0, len(micro_batches), grad_accum_steps):
            group = micro_batches[first:first + grad_accum_steps]
            rows = sum(len(indices) for indices in group)
            optimizer.zero_grad(set_to_none=True)
            for indices in group:
                batch = preference_batch([pairs[i] for i in indices.tolist()], tokenizer, policy.device)
                ref_logps = reference_scores[indices].T.reshape(-1).to(policy.device)
                losses, _ = dpo_loss(completion_logps(policy, batch), ref_logps, beta)
                # Weight each micro-batch by its share of pairs, so the step loss is the mean over all of them.
                loss = losses.sum() / rows
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite DPO loss")
                loss.backward()
                total_loss += losses.detach().sum().item()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        record = {"epoch": epoch + 1, "mean_step_loss": total_loss / len(pairs)}
        if on_epoch_end is not None:
            record.update(on_epoch_end(epoch + 1, policy) or {})
        history.append(record)

    with torch.no_grad():
        final_losses, final_margins = [], []
        for offset in range(0, len(pairs), batch_size):
            batch = preference_batch(pairs[offset:offset + batch_size], tokenizer, policy.device)
            ref_logps = reference_scores[offset:offset + batch_size].T.reshape(-1).to(policy.device)
            losses, margins = dpo_loss(completion_logps(policy, batch), ref_logps, beta)
            final_losses.append(losses.cpu())
            final_margins.append(margins.cpu())
    return {
        "history": history,
        "optimizer_steps": total_updates,
        "final_train_loss": torch.cat(final_losses).mean().item(),
        "positive_train_margin_rate": (torch.cat(final_margins) > 0).float().mean().item(),
        "training_seconds": perf_counter() - start,
    }
