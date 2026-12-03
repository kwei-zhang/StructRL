"""GRPO on MASSIVE (en-US) for GPT-2 (or Qwen), aligned with Kaiwei's Gemma GRPO (`utils/gemma_rl.py`).

Taken from Kaiwei's code unchanged (imported, not copied):
- data: the shared MASSIVE `train` pool and dev split (`utils/massive_utils.py`, checked against the manifest);
- prompt and strict scorer / shaped reward (`utils/baseline_utils.py`);
- prompt order (`step_prompts`: one fixed permutation of the pool per epoch, seed 42), step count
  (ceil(pool / 8) per epoch) and group advantages (`group_advantages`: unbiased group std, eps 1e-4);
- defaults (`RLConfig(method="grpo")`): 8 prompts x 8 samples, temperature 1, lr 1e-5 with a 10-step constant
  warm-up, k3 KL beta 0.04, grad clip 1.0, one update per rollout batch. Eval every 100 steps on the first
  256 dev messages; the best step (all-correct + 1e-4 x mean reward, ties to the later step) is saved, then
  all of dev is scored with it.
The update is yuehengshi/grpo_utils.grpo_step (same loss as gemma_rl.optimize for GRPO: per-sequence token mean
of -A * ratio + beta * k3 KL, summed over sequences / rows), because gemma_rl's runner is built for Gemma on
CUDA (chat template, bf16, two adapters on one base). Each step also logs the share of schema-compliant samples.

`--rl-split` trains only on the RL pool left by a warm-up SFT (train_sft_massive.py), which GPT-2 needs:
from the Bitext SFT adapter alone it writes no schema-compliant answer on MASSIVE.

    .venv/bin/python yuehengshi/train_grpo_massive.py \
        --sft-adapter yuehengshi/outputs/gpt2_sft_massive_warmup10/best_adapter \
        --rl-split yuehengshi/outputs/gpt2_sft_massive_warmup10/split.json --run-name gpt2_grpo_massive_warmup10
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
from utils.gemma_rl import RLConfig, group_advantages, step_prompts
from utils.massive_utils import PROTOCOL_VERSION, load_pool, prepare_split
from utils.sft_utils import generate_and_score, resolve_device, set_seed, write_json
from yuehengshi import models
from yuehengshi.grpo_utils import grpo_step, rollout
from yuehengshi.massive_task import load_rl_pool

sft.score_output = score_output  # Medium scorer (the default; set explicitly)
DEFAULT_SFT = ROOT / "train/sft/GPT2/outputs/gpt2_sft_medium_full/best_adapter"
DEV_DIR = ROOT / "yuehengshi/outputs/massive_dev_split"
OVERRIDABLE = (("seed", int), ("prompts-per-step", int), ("samples-per-prompt", int), ("temperature", float),
               ("learning-rate", float), ("warmup-steps", int), ("beta", float), ("micro-batch-size", int),
               ("log-every", int), ("eval-every", int), ("eval-batch-size", int), ("val-subset-size", int))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(models.MODELS), default="gpt2")
    p.add_argument("--run-name", default=None, help="output folder name under yuehengshi/outputs")
    p.add_argument("--sft-adapter", type=Path, default=DEFAULT_SFT)
    p.add_argument("--rl-split", type=Path, default=None,
                   help="split.json of a warm-up SFT (train_sft_massive.py): train only on the RL pool it left")
    p.add_argument("--max-prompts", type=int, default=None, help="use a prefix of the train pool (as gemma_rl)")
    p.add_argument("--max-steps", type=int, default=None, help="stop early (as gemma_rl)")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--skip-full-eval", action="store_true")
    p.add_argument("--output-dir", type=Path, default=None)
    for name, kind in OVERRIDABLE:  # None = Kaiwei's RLConfig default
        p.add_argument(f"--{name}", type=kind, default=None)
    return p.parse_args()


def make_config(args):
    overrides = {key: value for key, value in vars(args).items()
                 if value is not None and key in RLConfig.__dataclass_fields__}
    return RLConfig(method="grpo", **overrides)  # also carries max_prompts and max_steps


def subset_eval(model, tokenizer, samples, taxonomy, device, batch_size):
    metrics, _ = generate_and_score(model, tokenizer, samples, taxonomy, device, batch_size=batch_size)
    if device.type == "mps":
        torch.mps.empty_cache()
    return {"all_correct": metrics["rates"]["all_correct"], "schema": metrics["rates"]["schema_compliant"],
            "intent": metrics["rates"]["intent_correct"], "reward": metrics["mean_reward"]}


def main():
    args = parse_args()
    config = make_config(args)
    set_seed(config.seed)
    device = resolve_device(args.device)
    out = args.output_dir or ROOT / "yuehengshi" / "outputs" / (args.run_name or "gpt2_grpo_massive")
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
    trainable = [p for p in policy.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = get_constant_schedule_with_warmup(optimizer, config.warmup_steps)

    steps = config.total_steps(len(pool))
    G = config.samples_per_prompt
    print(f"GRPO MASSIVE | device={device} | pool={len(pool)} | steps={steps} | B={config.prompts_per_step} "
          f"G={G} lr={config.learning_rate} (warm-up {config.warmup_steps}) beta={config.beta} | "
          f"adapter={args.sft_adapter}", flush=True)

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

    run_eval(0)
    tick = time.perf_counter()
    for step in range(1, steps + 1):
        epoch, indices = step_prompts(config, len(pool), step)
        chunk = [pool[i] for i in indices]
        batch = rollout(policy, tokenizer, [ex["prompt"] for ex in chunk], group_size=G,
                        temperature=config.temperature, max_new_tokens=args.max_new_tokens)
        targets = [ex["target"] for ex in chunk for _ in range(G)]
        scores = [score_output(text, target, taxonomy) for text, target in zip(batch["texts"], targets)]
        rewards = [s["reward"] for s in scores]
        advantages, stds = group_advantages(rewards, G)
        stats = grpo_step(policy, reference, optimizer, batch, advantages.to(device), beta=config.beta,
                          micro_batch=config.micro_batch_size, max_grad_norm=config.max_grad_norm)
        scheduler.step()
        n = len(scores)
        record = {
            "step": step, "epoch": epoch,
            "mean_reward": sum(rewards) / n,
            "json_valid": sum(s["json_valid"] for s in scores) / n,
            "schema_compliant": sum(s["schema_compliant"] for s in scores) / n,
            "intent_correct": sum(s["intent_correct"] for s in scores) / n,
            "sample_all_correct": sum(s["all_correct"] for s in scores) / n,
            # float32 std of 8 equal rewards is ~1e-8, not 0
            "zero_variance_group_rate": (stds < 1e-6).float().mean().item(),
            "mean_completion_tokens": batch["completion_mask"].sum(dim=1).float().mean().item(),
            "lr": scheduler.get_last_lr()[0],
            **stats,
            "seconds": round(time.perf_counter() - tick, 1),
        }
        log.append(record)
        if step % config.log_every == 0 or step == 1:
            print(f"step {step}/{steps} | reward={record['mean_reward']:.3f} | schema={record['schema_compliant']:.1%} | "
                  f"correct={record['sample_all_correct']:.1%} | signal={1 - record['zero_variance_group_rate']:.0%} | "
                  f"kl={record['kl']:.4f} | {record['seconds']}s", flush=True)
        if step % config.eval_every == 0 or step == steps:
            run_eval(step)
            # keep the log on disk so a cut-off run (e.g. Colab) still has it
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
        print("dev (best step)", json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4),
              flush=True)

    write_json(out / "summary.json", {
        "protocol": PROTOCOL_VERSION, "method": "grpo", "device": str(device),
        "aligned_with": "utils/gemma_rl.py", "sft_adapter": str(args.sft_adapter),
        "rl_split": str(args.rl_split), "pool_size": len(pool), "rl_config": vars(config),
        "steps": steps, "best_step": best["step"], "dev_subset_history": history, **results,
    })
    print("\nSaved", out)


if __name__ == "__main__":
    main()
