"""DPO on Hard v2, starting from a Hard SFT adapter, on the same RL rows and keys as GRPO.

1. Sample `--group-size` completions per RL prompt from the frozen SFT adapter (batched, same sampler
   and temperature as GRPO) and score them with the Hard reward.
2. Build one preference pair per prompt:
   - rewards differ: chosen = best sample, rejected = worst sample;
   - no sample is fully correct (`--gold-fallback`, default on): chosen = gold target JSON,
     rejected = worst sample (this also covers "all samples equally wrong");
   - all samples fully correct: no pair (nothing to prefer).
3. Train with the shared DPO loss and loop (`utils/dpo_utils.train_dpo`), policy and frozen reference
   both initialised from the SFT adapter; evaluate on all eval sets like the GRPO script.
   With `--nll-alpha A > 0`, the loss adds A x the per-token NLL of the chosen answer (RPO-style), using
   the same loss, reference caching and batching as `train_dpo` (`train_dpo_nll` below). Plain DPO on
   gold-as-chosen pairs collapses (README finding 24); the NLL term keeps the chosen answers likely.

Pairs are saved to OUT/training_pairs.jsonl; pass `--pairs-file` to reuse them and skip sampling.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import torch
import torch.nn.functional as F

import utils.dpo_utils as dpo
import utils.sft_utils as sft
from utils.dpo_utils import dpo_loss, preference_batch, save_pairs_jsonl, train_dpo
from yuehengshi.grpo_utils import rollout
from yuehengshi import models
from yuehengshi.hard_task import eval_sets, hard_examples_from_rows, protocol_version, score_hard_output
from utils.sft_utils import (
    generate_and_score, prepare_or_load_splits,
    resolve_device, select_stratified_subset, set_seed, write_json,
)

sft.score_output = score_hard_output  # shared greedy eval loop scores with the Hard rules


def completion_logps_lowmem(model, batch):
    """Same value as dpo_utils.completion_logps, but applies lm_head only at answer positions.

    Hard prompts are ~260 tokens and answers ~25, so full-sequence logits (B x T x 50k, fp32) do not fit
    in 8 GB of MPS memory at 8 pairs per step.
    """
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = lm.base_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                           use_cache=False).last_hidden_state
    labels = batch["labels"][:, 1:]
    mask = labels.ne(-100)
    logits = lm.get_output_embeddings()(hidden[:, :-1][mask]).float()
    logps = -F.cross_entropy(logits, labels[mask], reduction="none")
    return logps.new_zeros(labels.shape).masked_scatter(mask, logps).sum(dim=1)


dpo.completion_logps = completion_logps_lowmem  # train_dpo looks the function up at call time


def train_dpo_nll(policy, reference, tokenizer, pairs, *, beta, nll_alpha, learning_rate, epochs, batch_size,
                  seed):
    """train_dpo plus nll_alpha x mean per-token NLL of the chosen completions."""
    parameters = [p for p in policy.parameters() if p.requires_grad]
    policy.eval()
    reference.eval()
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed)
    device = policy.device
    start = time.perf_counter()
    with torch.no_grad():
        ref = []
        for offset in range(0, len(pairs), batch_size):
            batch = preference_batch(pairs[offset:offset + batch_size], tokenizer, device)
            chosen, rejected = completion_logps_lowmem(reference, batch).chunk(2)
            ref.append(torch.stack((chosen, rejected), dim=1).cpu())
        ref = torch.cat(ref)
    history = []
    for epoch in range(epochs):
        order = torch.randperm(len(pairs), generator=generator)
        totals = {"dpo": 0.0, "nll": 0.0}
        for indices in order.split(batch_size):
            batch = preference_batch([pairs[i] for i in indices.tolist()], tokenizer, device)
            logps = completion_logps_lowmem(policy, batch)
            losses, _ = dpo_loss(logps, ref[indices].T.reshape(-1).to(device), beta)
            n = len(indices)
            chosen_tokens = batch["labels"][:n, 1:].ne(-100).sum(dim=1).clamp(min=1)
            nll = (-logps[:n] / chosen_tokens).mean()
            loss = losses.mean() + nll_alpha * nll
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite DPO+NLL loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            totals["dpo"] += losses.detach().sum().item()
            totals["nll"] += nll.item() * n
            if device.type == "mps":
                torch.mps.empty_cache()
        history.append({"epoch": epoch + 1, "mean_dpo_loss": totals["dpo"] / len(pairs),
                        "mean_chosen_nll_per_token": totals["nll"] / len(pairs)})
        print("epoch", history[-1], flush=True)
    return {"history": history, "optimizer_steps": epochs * ((len(pairs) + batch_size - 1) // batch_size),
            "nll_alpha": nll_alpha, "training_seconds": time.perf_counter() - start}

DEFAULT_SFT = ROOT / "yuehengshi" / "outputs" / "gpt2_sft_hardv2_full" / "best_adapter"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(models.MODELS), default="gpt2")
    p.add_argument("--version", choices=("v1", "v2"), default="v2")
    p.add_argument("--rl-keys", choices=("seen", "random"), default="random")
    p.add_argument("--rl-templates", choices=("seen", "mixed"), default="seen",
                   help="v2 only: mixed = seen wordings plus training-only V2_RL_TEMPLATES (never evaluated)")
    p.add_argument("--run-name", default="gpt2_dpo_hardv2_randomkeys")
    p.add_argument("--sft-adapter", type=Path, default=DEFAULT_SFT)
    p.add_argument("--num-prompts", type=int, default=3871)
    p.add_argument("--group-size", type=int, default=8, help="samples per prompt (GRPO uses 8)")
    p.add_argument("--sample-batch", type=int, default=8, help="prompts per sampling call")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--no-gold-fallback", dest="gold_fallback", action="store_false")
    p.add_argument("--pairs-file", type=Path, default=None, help="reuse saved pairs; skip sampling")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--nll-alpha", type=float, default=0.0, help=">0 adds alpha x chosen per-token NLL (RPO-style)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4, help="pairs per optimizer step (8 runs out of MPS memory on 3.8k pairs)")
    p.add_argument("--skip-full-eval", action="store_true")
    p.add_argument("--eval-limit", type=int, default=0, help="rows per eval set for smoke tests (0 = all)")
    p.add_argument("--seed", type=int, default=42, help="data seed: RL prompts, structure specs, eval sets")
    p.add_argument("--train-seed", type=int, default=None, help="sampling/optimizer seed (default: --seed)")
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def build_pairs(model, tokenizer, examples, taxonomy, args, device):
    pairs, kinds = [], Counter()
    sample_correct = 0
    tick = time.perf_counter()
    for start in range(0, len(examples), args.sample_batch):
        chunk = examples[start: start + args.sample_batch]
        batch = rollout(model, tokenizer, [ex["prompt"] for ex in chunk], group_size=args.group_size,
                        temperature=args.temperature, max_new_tokens=args.max_new_tokens)
        for i, ex in enumerate(chunk):
            texts = batch["texts"][i * args.group_size: (i + 1) * args.group_size]
            scores = [score_hard_output(t, ex["target"], taxonomy) for t in texts]
            rewards = [s["reward"] for s in scores]
            n_correct = sum(s["all_correct"] for s in scores)
            sample_correct += n_correct
            best = max(range(len(texts)), key=rewards.__getitem__)
            worst = min(range(len(texts)), key=rewards.__getitem__)
            if n_correct == 0 and args.gold_fallback:
                chosen, chosen_reward, kind = ex["target_json"], 1.0, "gold_vs_worst"
            elif rewards[best] > rewards[worst]:
                chosen, chosen_reward, kind = texts[best], rewards[best], "best_vs_worst"
            else:
                kinds["skipped_all_correct" if n_correct == len(texts) else "skipped_no_variance"] += 1
                continue
            kinds[kind] += 1
            pairs.append({"source_id": ex["source_id"], "prompt": ex["prompt"], "chosen": chosen,
                          "rejected": texts[worst], "chosen_reward": chosen_reward,
                          "rejected_reward": rewards[worst], "kind": kind,
                          "group_correct": n_correct})
        if device.type == "mps":
            torch.mps.empty_cache()
        done = min(start + args.sample_batch, len(examples))
        if done % (args.sample_batch * 50) == 0 or done == len(examples):
            print(f"  sampled {done}/{len(examples)} | pairs={len(pairs)} | "
                  f"{time.perf_counter() - tick:.0f}s", flush=True)
    stats = {
        "prompts": len(examples), "pairs": len(pairs), "kinds": dict(kinds),
        "sample_all_correct": sample_correct / (len(examples) * args.group_size),
        "mean_reward_gap": (sum(p["chosen_reward"] - p["rejected_reward"] for p in pairs) / len(pairs))
        if pairs else 0.0,
        "seconds": round(time.perf_counter() - tick, 1),
    }
    return pairs, stats


def main():
    args = parse_args()
    set_seed(args.seed if args.train_seed is None else args.train_seed)
    device = resolve_device("auto")
    out = args.output_dir or ROOT / "yuehengshi" / "outputs" / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    bundle = prepare_or_load_splits(seed=args.seed)
    taxonomy = bundle["taxonomy"]
    rl_rows = select_stratified_subset(bundle["partitions"]["rl"], args.num_prompts, seed=args.seed)
    rl_examples = hard_examples_from_rows(rl_rows, taxonomy, seed=args.seed, version=args.version,
                                          keys=args.rl_keys, templates=args.rl_templates)
    sets = eval_sets(bundle["val_samples"], taxonomy, seed=args.seed, version=args.version)
    tokenizer = models.load_tokenizer(args.model)
    models.apply_prompt_format(args.model, tokenizer, rl_examples)  # chat template for Qwen; no-op for GPT-2
    for samples in sets.values():
        models.apply_prompt_format(args.model, tokenizer, samples)

    if args.pairs_file:
        pairs = [json.loads(line) for line in args.pairs_file.read_text(encoding="utf-8").splitlines() if line]
        sampling = {"pairs_file": str(args.pairs_file), "pairs": len(pairs)}
    else:
        sampler = models.load_lora(args.model, args.sft_adapter, device)
        sampler.eval()
        print(f"Sampling | prompts={len(rl_examples)} G={args.group_size} T={args.temperature}", flush=True)
        pairs, sampling = build_pairs(sampler, tokenizer, rl_examples, taxonomy, args, device)
        save_pairs_jsonl(out / "training_pairs.jsonl", pairs)
        del sampler
        if device.type == "mps":
            torch.mps.empty_cache()
    print("pairs", json.dumps(sampling), flush=True)

    tokenizer.padding_side = "right"
    policy = models.load_lora(args.model, args.sft_adapter, device, is_trainable=True)
    reference = models.load_lora(args.model, args.sft_adapter, device)
    for param in reference.parameters():
        param.requires_grad_(False)
    print(f"DPO | pairs={len(pairs)} | lr={args.lr} beta={args.beta} nll_alpha={args.nll_alpha} "
          f"epochs={args.epochs} batch={args.batch_size}", flush=True)
    train_seed = args.seed if args.train_seed is None else args.train_seed
    if args.nll_alpha > 0:
        training = train_dpo_nll(policy, reference, tokenizer, pairs, beta=args.beta, nll_alpha=args.nll_alpha,
                                 learning_rate=args.lr, epochs=args.epochs, batch_size=args.batch_size,
                                 seed=train_seed)
    else:
        training = train_dpo(policy, reference, tokenizer, pairs, beta=args.beta, learning_rate=args.lr,
                             epochs=args.epochs, batch_size=args.batch_size, seed=train_seed)
    print("training", json.dumps(training), flush=True)

    adapter_dir = out / "adapter"
    policy.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    del policy, reference
    if device.type == "mps":
        torch.mps.empty_cache()

    results = {}
    if not args.skip_full_eval:
        final = models.load_lora(args.model, adapter_dir, device)
        for name, samples in sets.items():
            samples = samples[: args.eval_limit or None]
            print(f"\nEvaluating DPO adapter on {name} ({len(samples)})...", flush=True)
            metrics, _ = generate_and_score(final, tokenizer, samples, taxonomy, device, batch_size=32,
                                            output_dir=out / name, csv_filename="predictions.csv")
            results[name] = metrics
            print(name, json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4), flush=True)

    write_json(out / "summary.json", {
        "protocol": protocol_version(args.version), "method": "dpo", "device": str(device),
        "sft_adapter": str(args.sft_adapter), "config": {k: str(v) for k, v in vars(args).items()},
        "sampling": sampling, "training": training, "eval_limit": args.eval_limit, **results,
    })
    print("\nSaved", out)


if __name__ == "__main__":
    main()
