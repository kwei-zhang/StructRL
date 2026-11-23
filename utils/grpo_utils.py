"""Group rollouts, group-relative advantages, and GPT-2 GRPO training."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from utils.baseline_utils import score_output
from utils.data_utils import CompletionOnlyCollator


def trim_completion(tokens, eos_token_id):
    """Keep tokens through the first EOS. Return the kept IDs and whether the budget ran out first."""
    if eos_token_id in tokens:
        return tokens[: tokens.index(eos_token_id) + 1], False
    return list(tokens), True


@torch.inference_mode()
def sample_group(model, tokenizer, prompt, *, num_generations=4, temperature=0.8, top_k=50, max_new_tokens=64):
    """Sample one group of completions for a prompt and keep the generated token IDs.

    Training reuses these exact IDs. Decoding and re-tokenizing the text can produce a
    different token sequence from the one the model actually sampled.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    sequences = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        num_return_sequences=num_generations,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    prompt_ids = inputs["input_ids"][0].tolist()
    completions = []
    for row in sequences[:, len(prompt_ids):].cpu().tolist():
        ids, truncated = trim_completion(row, tokenizer.eos_token_id)
        completions.append({
            "ids": ids,
            "text": tokenizer.decode(ids, skip_special_tokens=True),
            "truncated": truncated,
        })
    return prompt_ids, completions


def group_advantages(rewards, eps=1e-4):
    """Standardize rewards within one group. A group with no reward spread gets zero advantages."""
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    if rewards.numel() < 2:
        raise ValueError("GRPO needs at least two completions per prompt.")
    return (rewards - rewards.mean()) / (rewards.std() + eps)


def rollout_batch(prompt_ids, completions, pad_token_id, device):
    """Stack one group. Every row shares the prompt, so only the completions need right padding."""
    records = []
    for completion in completions:
        input_ids = prompt_ids + completion["ids"]
        records.append({
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + completion["ids"],
        })
    batch = CompletionOnlyCollator(pad_token_id)(records)
    return {key: tensor.to(device) for key, tensor in batch.items()}


def completion_token_logps(model, batch, prompt_length, temperature=1.0):
    """Per-token log probabilities of each completion under the temperature used for sampling.

    Only the positions that predict completion tokens are projected onto the vocabulary,
    which avoids materializing logits for the long shared prompt.
    """
    keep = batch["input_ids"].shape[1] - prompt_length + 1
    logits = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
        logits_to_keep=keep,
    ).logits[:, :-1].float() / temperature
    labels = batch["labels"][:, prompt_length:]
    mask = labels.ne(-100)
    logps = torch.log_softmax(logits, dim=-1).gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return logps * mask, mask


def grpo_loss(logps, ref_logps, mask, advantages, beta):
    """On-policy GRPO loss with the k3 KL estimator, averaged per sequence then over the group.

    Rollouts are used for a single update, so the probability ratio equals one in value and
    only carries the policy gradient. PPO-style clipping would be inactive and is omitted.
    """
    mask = mask.float()
    lengths = mask.sum(dim=1).clamp(min=1)
    delta = ref_logps - logps
    kl = torch.exp(delta) - delta - 1
    ratio = torch.exp(logps - logps.detach())
    per_token = -(ratio * advantages.unsqueeze(1) - beta * kl)
    loss = ((per_token * mask).sum(dim=1) / lengths).mean()
    mean_kl = ((kl * mask).sum(dim=1) / lengths).mean()
    return loss, mean_kl.detach()


def lora_b_is_trained(model):
    """LoRA initializes B to zero, so a nonzero B shows that a trained adapter is loaded."""
    tensors = [p for name, p in model.named_parameters() if "lora_B" in name]
    return bool(tensors) and any(t.detach().abs().sum().item() > 0 for t in tensors)


def save_jsonl(path, records):
    """Replace a JSON Lines file only after all its rows have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        with temporary.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(path)


def train_grpo(
    policy,
    reference,
    tokenizer,
    examples,
    taxonomy,
    *,
    num_generations,
    temperature,
    top_k,
    learning_rate,
    beta,
    prompts_per_step,
    epochs,
    seed,
    max_new_tokens=64,
    log_every=10,
):
    """Sample groups from the current policy, score them, and update only the policy adapter."""
    if not examples or num_generations < 2 or min(temperature, learning_rate, prompts_per_step, epochs) <= 0:
        raise ValueError("GRPO needs prompts, at least two generations, and positive training settings.")
    if beta < 0:
        raise ValueError("beta must be non-negative.")
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError("The reference model must be frozen.")
    parameters = [p for p in policy.parameters() if p.requires_grad]
    # Keep dropout off so sampling, scoring, and gradients see the same policy.
    policy.eval()
    reference.eval()
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed)
    history, rollouts = [], []
    start = perf_counter()
    step = 0
    for epoch in range(epochs):
        order = torch.randperm(len(examples), generator=generator)
        for indices in order.split(prompts_per_step):
            step += 1
            optimizer.zero_grad(set_to_none=True)
            stats = {"loss": 0.0, "kl": 0.0, "rewards": [], "group_stds": [], "lengths": [],
                     "truncated": 0, "all_correct": 0}
            for index in indices.tolist():
                example = examples[index]
                prompt_ids, completions = sample_group(
                    policy, tokenizer, example["prompt"], num_generations=num_generations,
                    temperature=temperature, top_k=top_k, max_new_tokens=max_new_tokens,
                )
                scores = [score_output(c["text"], example["target"], taxonomy) for c in completions]
                rewards = [s["reward"] for s in scores]
                advantages = group_advantages(rewards).to(policy.device)
                batch = rollout_batch(prompt_ids, completions, tokenizer.pad_token_id, policy.device)
                logps, mask = completion_token_logps(policy, batch, len(prompt_ids), temperature)
                with torch.no_grad():
                    ref_logps, _ = completion_token_logps(reference, batch, len(prompt_ids), temperature)
                loss, kl = grpo_loss(logps, ref_logps, mask, advantages, beta)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite GRPO loss")
                (loss / len(indices)).backward()

                stats["loss"] += loss.item() / len(indices)
                stats["kl"] += kl.item() / len(indices)
                stats["rewards"].extend(rewards)
                stats["group_stds"].append(torch.tensor(rewards).std().item())
                stats["lengths"].extend(len(c["ids"]) for c in completions)
                stats["truncated"] += sum(c["truncated"] for c in completions)
                stats["all_correct"] += sum(s["all_correct"] for s in scores)
                rollouts.append({
                    "epoch": epoch + 1, "step": step, "source_id": example["source_id"],
                    "outputs": [c["text"] for c in completions], "rewards": rewards,
                    "advantages": [round(a, 6) for a in advantages.tolist()],
                    "truncated": [c["truncated"] for c in completions],
                })
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

            samples = len(stats["rewards"])
            record = {
                "epoch": epoch + 1,
                "step": step,
                "prompts": len(indices),
                "loss": stats["loss"],
                "kl": stats["kl"],
                "mean_reward": sum(stats["rewards"]) / samples,
                "all_correct_rate": stats["all_correct"] / samples,
                "mean_group_reward_std": sum(stats["group_stds"]) / len(stats["group_stds"]),
                "zero_variance_group_rate": sum(s == 0 for s in stats["group_stds"]) / len(stats["group_stds"]),
                "mean_completion_tokens": sum(stats["lengths"]) / samples,
                "truncation_rate": stats["truncated"] / samples,
                "grad_norm": grad_norm.item(),
                "seconds": perf_counter() - start,
            }
            history.append(record)
            if log_every and step % log_every == 0:
                print(
                    f"Step {step}: reward={record['mean_reward']:.3f} "
                    f"all-correct={record['all_correct_rate']:.1%} "
                    f"zero-variance groups={record['zero_variance_group_rate']:.0%} "
                    f"KL={record['kl']:.5f}",
                    flush=True,
                )
    return {
        "history": history,
        "rollouts": rollouts,
        "optimizer_steps": step,
        "training_seconds": perf_counter() - start,
    }
