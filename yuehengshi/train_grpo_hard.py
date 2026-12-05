"""GRPO pilot on the Hard difficulty, starting from the Hard SFT pilot adapter.

Rollout prompts come from the RL split with seen wording templates only; evaluation uses the
same 2,687 validation messages with seen and unseen templates (greedy decoding, as for SFT).

Ablations (same sampling, KL term and step count as GRPO):
  --reward binary    reward 1 for a fully correct answer, 0 otherwise (default: shaped 0.1/0.2/0.7)
  --advantage rft    online rejection-sampling fine-tuning: train only on fully correct samples
                     (no baseline, no negative samples); see grpo_utils.rft_advantages
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import torch

import utils.sft_utils as sft
from yuehengshi.grpo_utils import group_advantages, grpo_step, rft_advantages, rollout
from yuehengshi import models
from yuehengshi.hard_task import eval_sets, hard_examples_from_rows, protocol_version, score_hard_output
from utils.sft_utils import (
    generate_and_score, prepare_or_load_splits,
    resolve_device, select_stratified_subset, set_seed, write_json,
)

sft.score_output = score_hard_output  # shared greedy eval loop scores with the Hard rules

DEFAULT_SFT = ROOT / "yuehengshi" / "outputs" / "gpt2_sft_hard_pilot" / "best_adapter"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=tuple(models.MODELS), default="gpt2")
    p.add_argument("--version", choices=("v1", "v2"), default="v1")
    p.add_argument("--rl-keys", choices=("seen", "random"), default="seen",
                   help="v2 only: key names used in RL prompts (random = fresh names from RANDOM_KEY_POOL)")
    p.add_argument("--rl-templates", choices=("seen", "mixed"), default="seen",
                   help="v2 only: mixed = seen wordings plus training-only V2_RL_TEMPLATES (never evaluated)")
    p.add_argument("--run-name", default=None, help="output folder name under yuehengshi/outputs")
    p.add_argument("--sft-adapter", type=Path, default=DEFAULT_SFT)
    p.add_argument("--num-prompts", type=int, default=512)
    p.add_argument("--prompts-per-step", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.01)
    p.add_argument("--reward", choices=("shaped", "binary"), default="shaped",
                   help="shaped = 0.1 valid JSON + 0.2 schema + 0.7 label accuracy; binary = 1 if fully correct")
    p.add_argument("--advantage", choices=("group", "rft"), default="group",
                   help="group = GRPO (reward - group mean) / group std; rft = only fully correct samples")
    p.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=16)
    p.add_argument("--val-subset-size", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--skip-full-eval", action="store_true")
    p.add_argument("--seed", type=int, default=42, help="data seed: RL prompts, structure specs, eval sets")
    p.add_argument("--train-seed", type=int, default=None, help="sampling/optimizer seed (default: --seed)")
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def subset_eval(model, tokenizer, samples, taxonomy, device):
    metrics, _ = generate_and_score(model, tokenizer, samples, taxonomy, device, batch_size=32)
    if device.type == "mps":
        torch.mps.empty_cache()
    return {"all_correct": metrics["rates"]["all_correct"], "schema": metrics["rates"]["schema_compliant"],
            "reward": metrics["mean_reward"]}


def main():
    args = parse_args()
    set_seed(args.seed if args.train_seed is None else args.train_seed)
    device = resolve_device(args.device)
    out = args.output_dir or ROOT / "yuehengshi" / "outputs" / (args.run_name or "gpt2_grpo_hard_pilot")
    out.mkdir(parents=True, exist_ok=True)

    bundle = prepare_or_load_splits(seed=args.seed)
    taxonomy = bundle["taxonomy"]
    rl_rows = select_stratified_subset(bundle["partitions"]["rl"], args.num_prompts, seed=args.seed)
    rl_examples = hard_examples_from_rows(rl_rows, taxonomy, seed=args.seed, version=args.version,
                                          keys=args.rl_keys, templates=args.rl_templates)
    sets = eval_sets(bundle["val_samples"], taxonomy, seed=args.seed, version=args.version)
    val_subset = next(iter(sets.values()))[: args.val_subset_size]

    tokenizer = models.load_tokenizer(args.model)
    models.apply_prompt_format(args.model, tokenizer, rl_examples)  # chat template for Qwen; no-op for GPT-2
    for samples in sets.values():
        models.apply_prompt_format(args.model, tokenizer, samples)
    policy = models.load_lora(args.model, args.sft_adapter, device, is_trainable=True)
    reference = models.load_lora(args.model, args.sft_adapter, device)
    for param in reference.parameters():
        param.requires_grad_(False)
    policy.eval()  # dropout off; LoRA weights still receive gradients
    trainable = [p for p in policy.parameters() if p.requires_grad]
    assert trainable, "policy has no trainable LoRA parameters"
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    steps = len(rl_examples) // args.prompts_per_step
    if args.max_steps:
        steps = min(steps, args.max_steps)
    print(f"{'RFT' if args.advantage == 'rft' else 'GRPO'} | device={device} | prompts={len(rl_examples)} | "
          f"steps={steps} | B={args.prompts_per_step} G={args.group_size} lr={args.lr} beta={args.beta} | "
          f"reward={args.reward}", flush=True)

    history = [{"step": 0, **subset_eval(policy, tokenizer, val_subset, taxonomy, device)}]
    print("step 0 val_subset", history[-1], flush=True)
    log = []
    tick = time.perf_counter()
    for step in range(1, steps + 1):
        chunk = rl_examples[(step - 1) * args.prompts_per_step: step * args.prompts_per_step]
        batch = rollout(policy, tokenizer, [ex["prompt"] for ex in chunk], group_size=args.group_size,
                        temperature=args.temperature, max_new_tokens=args.max_new_tokens)
        targets = [ex["target"] for ex in chunk for _ in range(args.group_size)]
        scores = [score_hard_output(text, target, taxonomy) for text, target in zip(batch["texts"], targets)]
        correct = torch.tensor([float(s["all_correct"]) for s in scores], dtype=torch.float32, device=device)
        if args.reward == "binary":
            rewards = correct
        else:
            rewards = torch.tensor([s["reward"] for s in scores], dtype=torch.float32, device=device)
        advantages, has_signal = group_advantages(rewards, args.group_size)
        if args.advantage == "rft":
            advantages = rft_advantages(correct)
        stats = grpo_step(policy, reference, optimizer, batch, advantages, beta=args.beta,
                          micro_batch=args.micro_batch)
        record = {
            "step": step,
            "mean_reward": rewards.mean().item(),
            "sample_all_correct": sum(s["all_correct"] for s in scores) / len(scores),
            "groups_with_signal": has_signal.float().mean().item(),
            "groups_with_correct": correct.view(-1, args.group_size).amax(dim=1).mean().item(),
            "mean_completion_tokens": batch["completion_mask"].sum(dim=1).float().mean().item(),
            **stats,
            "seconds": round(time.perf_counter() - tick, 1),
        }
        log.append(record)
        if step % 4 == 0 or step == 1:
            print(f"step {step}/{steps} | reward={record['mean_reward']:.3f} | "
                  f"sample_correct={record['sample_all_correct']:.1%} | signal={record['groups_with_signal']:.0%} | "
                  f"kl={record['kl']:.4f} | {record['seconds']}s", flush=True)
        if step % args.eval_every == 0 or step == steps:
            history.append({"step": step, **subset_eval(policy, tokenizer, val_subset, taxonomy, device)})
            print(f"step {step} val_subset", history[-1], flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()

    adapter_dir = out / "adapter"
    policy.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    write_json(out / "train_log.json", {"steps": log, "val_subset_history": history})

    results = {}
    if not args.skip_full_eval:
        del reference
        final = models.load_lora(args.model, adapter_dir, device)
        for name, samples in sets.items():
            print(f"\nEvaluating GRPO adapter on {name} ({len(samples)})...", flush=True)
            metrics, _ = generate_and_score(final, tokenizer, samples, taxonomy, device, batch_size=32,
                                            output_dir=out / name, csv_filename="predictions.csv")
            results[name] = metrics
            print(name, json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4), flush=True)

    write_json(out / "summary.json", {
        "protocol": protocol_version(args.version), "method": "rft" if args.advantage == "rft" else "grpo",
        "device": str(device),
        "sft_adapter": str(args.sft_adapter), "config": {k: str(v) for k, v in vars(args).items()},
        "rl_source_ids": [ex["source_id"] for ex in rl_examples], "steps": steps,
        "val_subset_history": history, **results,
    })
    print("\nSaved", out)


if __name__ == "__main__":
    main()
