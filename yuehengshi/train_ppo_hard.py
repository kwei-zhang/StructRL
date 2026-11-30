"""PPO on Hard, with the same rollouts, prompts, reward, lr and step count as train_grpo_hard.py.

Each step samples `group-size` completions for `prompts-per-step` RL prompts from the current policy (as GRPO),
scores them with the shaped Hard reward, and makes `ppo-epochs` updates with a learned value head instead of
group-normalized advantages. The PPO-specific settings default to Kaiwei's Gemma PPO (utils/gemma_rl.py):
GAE gamma 1 / lambda 0.95, clip 0.2, value clip 0.2, vf_coef 0.5, value-head lr 1e-4 (MLP width 256), 2 updates
per step, 20 critic warm-up steps. The per-token KL coefficient defaults to 0.01, the KL weight of our GRPO runs.
See yuehengshi/ppo_utils.py.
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
from yuehengshi.grpo_utils import group_advantages, rollout
from yuehengshi.ppo_utils import make_value_head, ppo_rollout_targets, ppo_update
from yuehengshi import models
from yuehengshi.hard_task import eval_sets, hard_examples_from_rows, protocol_version, score_hard_output
from yuehengshi.train_grpo_hard import DEFAULT_SFT, subset_eval
from utils.sft_utils import (
    generate_and_score, prepare_or_load_splits,
    resolve_device, select_stratified_subset, set_seed, write_json,
)

sft.score_output = score_hard_output  # shared greedy eval loop scores with the Hard rules


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(models.MODELS), default="gpt2")
    p.add_argument("--version", choices=("v1", "v2"), default="v2")
    p.add_argument("--rl-keys", choices=("seen", "random"), default="random")
    p.add_argument("--rl-templates", choices=("seen", "mixed"), default="seen")
    p.add_argument("--run-name", default=None, help="output folder name under yuehengshi/outputs")
    p.add_argument("--sft-adapter", type=Path, default=DEFAULT_SFT)
    p.add_argument("--num-prompts", type=int, default=3871)
    p.add_argument("--prompts-per-step", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8, help="samples per prompt (same budget as GRPO)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--lr", type=float, default=5e-5, help="policy (LoRA) learning rate")
    p.add_argument("--kl-coef", type=float, default=0.01, help="per-token KL penalty in the reward")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--ppo-epochs", type=int, default=2, help="optimizer updates per rollout batch")
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--value-clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--value-lr", type=float, default=1e-4)
    p.add_argument("--value-hidden", type=int, default=256)
    p.add_argument("--critic-warmup-steps", type=int, default=20, help="first steps train only the value head")
    p.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=48)
    p.add_argument("--val-subset-size", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--skip-full-eval", action="store_true")
    p.add_argument("--seed", type=int, default=42, help="data seed: RL prompts, structure specs, eval sets")
    p.add_argument("--train-seed", type=int, default=None, help="sampling/optimizer seed (default: --seed)")
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    train_seed = args.seed if args.train_seed is None else args.train_seed
    set_seed(train_seed)
    device = resolve_device(args.device)
    out = args.output_dir or ROOT / "yuehengshi" / "outputs" / (args.run_name or "gpt2_ppo_hardv2_randomkeys")
    out.mkdir(parents=True, exist_ok=True)

    bundle = prepare_or_load_splits(seed=args.seed)
    taxonomy = bundle["taxonomy"]
    rl_rows = select_stratified_subset(bundle["partitions"]["rl"], args.num_prompts, seed=args.seed)
    rl_examples = hard_examples_from_rows(rl_rows, taxonomy, seed=args.seed, version=args.version,
                                          keys=args.rl_keys, templates=args.rl_templates)
    sets = eval_sets(bundle["val_samples"], taxonomy, seed=args.seed, version=args.version)
    val_subset = next(iter(sets.values()))[: args.val_subset_size]

    tokenizer = models.load_tokenizer(args.model)
    models.apply_prompt_format(args.model, tokenizer, rl_examples)
    for samples in sets.values():
        models.apply_prompt_format(args.model, tokenizer, samples)
    policy = models.load_lora(args.model, args.sft_adapter, device, is_trainable=True)
    reference = models.load_lora(args.model, args.sft_adapter, device)
    for param in reference.parameters():
        param.requires_grad_(False)
    policy.eval()  # dropout off; LoRA weights still receive gradients
    policy_params = [p for p in policy.parameters() if p.requires_grad]
    assert policy_params, "policy has no trainable LoRA parameters"
    hidden_size = policy.get_base_model().get_output_embeddings().in_features
    value_head = make_value_head(hidden_size, args.value_hidden).to(device)
    value_params = list(value_head.parameters())
    optimizer = torch.optim.AdamW([{"params": policy_params, "lr": args.lr},
                                   {"params": value_params, "lr": args.value_lr}], weight_decay=0.0)
    generator = torch.Generator().manual_seed(train_seed * 7919)

    steps = len(rl_examples) // args.prompts_per_step
    if args.max_steps:
        steps = min(steps, args.max_steps)
    print(f"PPO | device={device} | prompts={len(rl_examples)} | steps={steps} | B={args.prompts_per_step} "
          f"G={args.group_size} lr={args.lr} kl_coef={args.kl_coef} | ppo_epochs={args.ppo_epochs} "
          f"critic_warmup={args.critic_warmup_steps} | value head {sum(p.numel() for p in value_params):,} params",
          flush=True)

    history = [{"step": 0, **subset_eval(policy, tokenizer, val_subset, taxonomy, device)}]
    print("step 0 val_subset", history[-1], flush=True)
    log = []
    tick = time.perf_counter()
    for step in range(1, steps + 1):
        chunk = rl_examples[(step - 1) * args.prompts_per_step: step * args.prompts_per_step]
        batch = rollout(policy, tokenizer, [ex["prompt"] for ex in chunk], group_size=args.group_size,
                        temperature=args.temperature, max_new_tokens=args.max_new_tokens)
        targets_json = [ex["target"] for ex in chunk for _ in range(args.group_size)]
        scores = [score_hard_output(text, target, taxonomy) for text, target in zip(batch["texts"], targets_json)]
        rewards = torch.tensor([s["reward"] for s in scores], dtype=torch.float32)
        _, has_signal = group_advantages(rewards, args.group_size)  # logged for comparison with GRPO only
        targets, target_stats = ppo_rollout_targets(policy, reference, value_head, batch, scores,
                                                    kl_coef=args.kl_coef, gamma=args.gamma, lam=args.lam,
                                                    micro_batch=args.micro_batch)
        train_policy = step > args.critic_warmup_steps
        stats = ppo_update(policy, value_head, optimizer, batch, targets, train_policy=train_policy,
                           ppo_epochs=args.ppo_epochs, clip_eps=args.clip_eps, value_clip=args.value_clip,
                           vf_coef=args.vf_coef, micro_batch=args.micro_batch, policy_params=policy_params,
                           value_params=value_params, generator=generator)
        record = {
            "step": step,
            "policy_updated": train_policy,
            "mean_reward": rewards.mean().item(),
            "sample_all_correct": sum(s["all_correct"] for s in scores) / len(scores),
            "groups_with_signal": has_signal.float().mean().item(),
            "mean_completion_tokens": batch["completion_mask"].sum(dim=1).float().mean().item(),
            "kl": target_stats["kl_old_ref"],
            "explained_variance": target_stats["explained_variance"],
            "mean_value": target_stats["mean_value"],
            "mean_return": target_stats["mean_return"],
            **stats,
            "seconds": round(time.perf_counter() - tick, 1),
        }
        log.append(record)
        if step % 4 == 0 or step == 1:
            print(f"step {step}/{steps} | reward={record['mean_reward']:.3f} | "
                  f"sample_correct={record['sample_all_correct']:.1%} | kl={record['kl']:.4f} | "
                  f"clip={record['clip_fraction']:.3f} | value_loss={record['value_loss']:.4f} | "
                  f"expl_var={record['explained_variance']:.2f}" + ("" if train_policy else " | critic warm-up")
                  + f" | {record['seconds']}s", flush=True)
        if step % args.eval_every == 0 or step == steps:
            history.append({"step": step, **subset_eval(policy, tokenizer, val_subset, taxonomy, device)})
            print(f"step {step} val_subset", history[-1], flush=True)
        if device.type == "mps":
            torch.mps.empty_cache()

    adapter_dir = out / "adapter"
    policy.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    torch.save(value_head.state_dict(), out / "value_head.pt")
    write_json(out / "train_log.json", {"steps": log, "val_subset_history": history})

    results = {}
    if not args.skip_full_eval:
        del reference
        final = models.load_lora(args.model, adapter_dir, device)
        for name, samples in sets.items():
            print(f"\nEvaluating PPO adapter on {name} ({len(samples)})...", flush=True)
            metrics, _ = generate_and_score(final, tokenizer, samples, taxonomy, device, batch_size=32,
                                            output_dir=out / name, csv_filename="predictions.csv")
            results[name] = metrics
            print(name, json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4), flush=True)

    write_json(out / "summary.json", {
        "protocol": protocol_version(args.version), "method": "ppo", "device": str(device),
        "sft_adapter": str(args.sft_adapter), "config": {k: str(v) for k, v in vars(args).items()},
        "rl_source_ids": [ex["source_id"] for ex in rl_examples], "steps": steps,
        "val_subset_history": history, **results,
    })
    print("\nSaved", out)


if __name__ == "__main__":
    main()
