"""PPO on MASSIVE (en-US) for GPT-2 (or Qwen), aligned with `train_grpo_massive.py` and `utils/gemma_rl.py`.

Uses the same warm-up SFT split, prompt permutation (`step_prompts`), rollout sampler, strict scorer,
and dev[:256] selection as `train_grpo_massive.py`, with `yuehengshi/ppo_utils.py` for GAE and clipped
policy/value updates. Defaults match `RLConfig(method="ppo")`; PPO-2A overrides (`--lam 1.0`,
`--kl-coef 0.01`, `--critic-warmup-steps 60`, `--value-hidden 512`, `--value-clip 0.5`,
`--value-bias-init auto`) are exposed as CLI flags.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import torch
from transformers import get_constant_schedule_with_warmup

import utils.sft_utils as sft
from utils.baseline_utils import score_output
from utils.gemma_rl import RLConfig, step_prompts
from utils.massive_utils import PROTOCOL_VERSION, load_pool, prepare_split
from utils.sft_utils import generate_and_score, resolve_device, set_seed, write_json
from yuehengshi import models
from yuehengshi.grpo_utils import group_advantages, rollout
from yuehengshi.massive_task import load_rl_pool
from yuehengshi.ppo_utils import make_value_head, ppo_rollout_targets, ppo_update
from yuehengshi.train_grpo_massive import DEFAULT_SFT, DEV_DIR, subset_eval

sft.score_output = score_output
OVERRIDABLE = (
    ("seed", int), ("prompts-per-step", int), ("samples-per-prompt", int), ("temperature", float),
    ("learning-rate", float), ("warmup-steps", int), ("kl-coef", float), ("gamma", float), ("lam", float),
    ("ppo-epochs", int), ("clip-eps", float), ("value-clip", float), ("vf-coef", float),
    ("value-lr", float), ("value-hidden", int), ("critic-warmup-steps", int),
    ("micro-batch-size", int), ("log-every", int), ("eval-every", int),
    ("eval-batch-size", int), ("val-subset-size", int),
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(models.MODELS), default="gpt2")
    p.add_argument("--run-name", default=None, help="output folder name under yuehengshi/outputs")
    p.add_argument("--sft-adapter", type=Path, default=DEFAULT_SFT)
    p.add_argument("--rl-split", type=Path, default=None,
                   help="split.json of a warm-up SFT (train_sft_massive.py): train only on the RL pool it left")
    p.add_argument("--max-prompts", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--value-bias-init", default="0.0",
                   help="initial bias for the value head output layer: float or 'auto' (step-0 dev_subset reward)")
    p.add_argument("--device", default="auto")
    p.add_argument("--skip-full-eval", action="store_true")
    p.add_argument("--output-dir", type=Path, default=None)
    for name, kind in OVERRIDABLE:
        p.add_argument(f"--{name}", type=kind, default=None)
    return p.parse_args()


def make_config(args):
    overrides = {key: value for key, value in vars(args).items()
                 if value is not None and key in RLConfig.__dataclass_fields__}
    return RLConfig(method="ppo", **overrides)


def main():
    args = parse_args()
    config = make_config(args)
    set_seed(config.seed)
    device = resolve_device(args.device)
    out = args.output_dir or ROOT / "yuehengshi" / "outputs" / (args.run_name or "gpt2_ppo_massive")
    out.mkdir(parents=True, exist_ok=True)

    pool, taxonomy = load_pool("train")
    if args.rl_split:
        pool = load_rl_pool(pool, args.rl_split)
    if config.max_prompts:
        pool = pool[: config.max_prompts]
    dev, _ = prepare_split(DEV_DIR, partition="dev")
    dev_subset = dev[: config.val_subset_size]

    tokenizer = models.load_tokenizer(args.model)
    models.apply_prompt_format(args.model, tokenizer, pool)
    models.apply_prompt_format(args.model, tokenizer, dev)
    policy = models.load_lora(args.model, args.sft_adapter, device, is_trainable=True)
    reference = models.load_lora(args.model, args.sft_adapter, device)
    for param in reference.parameters():
        param.requires_grad_(False)
    policy.eval()  # dropout off; LoRA weights still receive gradients
    policy_params = [p for p in policy.parameters() if p.requires_grad]
    hidden_size = policy.get_base_model().get_output_embeddings().in_features
    value_head = make_value_head(hidden_size, config.value_hidden).to(device)
    value_params = list(value_head.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": policy_params, "lr": config.learning_rate},
         {"params": value_params, "lr": config.value_lr}],
        weight_decay=config.weight_decay,
    )
    scheduler = get_constant_schedule_with_warmup(optimizer, config.warmup_steps)
    generator = torch.Generator().manual_seed(config.seed * 7919)

    steps = config.total_steps(len(pool))
    G = config.samples_per_prompt
    print(f"PPO MASSIVE | device={device} | pool={len(pool)} | steps={steps} | B={config.prompts_per_step} "
          f"G={G} lr={config.learning_rate} kl_coef={config.kl_coef} lam={config.lam} | "
          f"ppo_epochs={config.ppo_epochs} value_hidden={config.value_hidden} value_clip={config.value_clip} "
          f"critic_warmup={config.critic_warmup_steps} | adapter={args.sft_adapter}", flush=True)

    best = {"step": None, "score": None}
    best_dir = out / "best_adapter"
    history, log = [], []

    def run_eval(step):
        record = {"step": step, **subset_eval(policy, tokenizer, dev_subset, taxonomy, device,
                                              config.eval_batch_size)}
        history.append(record)
        print(f"step {step} dev_subset", record, flush=True)
        score = record["all_correct"] + 1e-4 * record["reward"]
        if step > 0 and (best["score"] is None or score >= best["score"]):
            best.update(step=step, score=score)
            if best_dir.exists():
                shutil.rmtree(best_dir)
            policy.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            torch.save(value_head.state_dict(), out / "best_value_head.pt")
        return record

    step0 = run_eval(0)
    bias_init = step0["reward"] if args.value_bias_init == "auto" else float(args.value_bias_init)
    with torch.no_grad():
        value_head[2].bias.fill_(bias_init)
    print(f"Value head output bias initialized to {bias_init:.4f}", flush=True)

    tick = time.perf_counter()
    for step in range(1, steps + 1):
        epoch, indices = step_prompts(config, len(pool), step)
        chunk = [pool[i] for i in indices]
        batch = rollout(policy, tokenizer, [ex["prompt"] for ex in chunk], group_size=G,
                        temperature=config.temperature, max_new_tokens=args.max_new_tokens)
        targets_json = [ex["target"] for ex in chunk for _ in range(G)]
        scores = [score_output(text, target, taxonomy) for text, target in zip(batch["texts"], targets_json)]
        rewards = torch.tensor([s["reward"] for s in scores], dtype=torch.float32)
        _, stds = group_advantages(rewards, G)
        targets, target_stats = ppo_rollout_targets(
            policy, reference, value_head, batch, scores,
            kl_coef=config.kl_coef, gamma=config.gamma, lam=config.lam, micro_batch=config.micro_batch_size,
        )
        train_policy = step > config.critic_warmup_steps
        stats = ppo_update(
            policy, value_head, optimizer, batch, targets, train_policy=train_policy,
            ppo_epochs=config.ppo_epochs, clip_eps=config.clip_eps, value_clip=config.value_clip,
            vf_coef=config.vf_coef, micro_batch=config.micro_batch_size,
            policy_params=policy_params, value_params=value_params,
            max_grad_norm=config.max_grad_norm, generator=generator,
        )
        scheduler.step()
        n = len(scores)
        record = {
            "step": step, "epoch": epoch, "policy_updated": train_policy,
            "mean_reward": rewards.mean().item(),
            "json_valid": sum(s["json_valid"] for s in scores) / n,
            "schema_compliant": sum(s["schema_compliant"] for s in scores) / n,
            "intent_correct": sum(s["intent_correct"] for s in scores) / n,
            "sample_all_correct": sum(s["all_correct"] for s in scores) / n,
            "zero_variance_group_rate": (stds < 1e-6).float().mean().item(),
            "mean_completion_tokens": batch["completion_mask"].sum(dim=1).float().mean().item(),
            "lr": scheduler.get_last_lr()[0],
            "kl": target_stats["kl_old_ref"],
            "explained_variance": target_stats["explained_variance"],
            "mean_value": target_stats["mean_value"],
            "mean_return": target_stats["mean_return"],
            **stats,
            "seconds": round(time.perf_counter() - tick, 1),
        }
        log.append(record)
        if step % config.log_every == 0 or step == 1:
            print(f"step {step}/{steps} | reward={record['mean_reward']:.3f} | schema={record['schema_compliant']:.1%} | "
                  f"correct={record['sample_all_correct']:.1%} | kl={record['kl']:.4f} | "
                  f"vloss={record['value_loss']:.4f} | expl_var={record['explained_variance']:.2f}"
                  + ("" if train_policy else " | critic warm-up") + f" | {record['seconds']}s", flush=True)
        if step % config.eval_every == 0 or step == steps:
            run_eval(step)
            write_json(out / "train_log.json", {"steps": log, "dev_subset_history": history, "best_step": best["step"]})
        if device.type == "mps":
            torch.mps.empty_cache()

    write_json(out / "train_log.json", {"steps": log, "dev_subset_history": history, "best_step": best["step"]})
    print(f"Best step {best['step']}; adapter saved to {best_dir}", flush=True)

    results = {}
    if not args.skip_full_eval:
        del policy, reference
        final = models.load_lora(args.model, best_dir, device)
        metrics, _ = generate_and_score(final, tokenizer, dev, taxonomy, device, batch_size=config.eval_batch_size,
                                        max_new_tokens=args.max_new_tokens, output_dir=out / "dev",
                                        csv_filename="predictions.csv")
        results["dev"] = metrics
        print("dev (best step)", json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4), flush=True)

    write_json(out / "summary.json", {
        "protocol": PROTOCOL_VERSION, "method": "ppo", "device": str(device),
        "aligned_with": "utils/gemma_rl.py", "sft_adapter": str(args.sft_adapter),
        "rl_split": str(args.rl_split), "pool_size": len(pool), "rl_config": vars(config),
        "value_bias_init": bias_init, "steps": steps, "best_step": best["step"],
        "dev_subset_history": history, **results,
    })
    print("\nSaved", out)


if __name__ == "__main__":
    main()
