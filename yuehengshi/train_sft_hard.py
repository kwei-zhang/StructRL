"""GPT-2 LoRA SFT on the Hard difficulty (per-example nested structure).

Uses the same SFT source messages as the Medium runs (1,080 for pilot, all 12,869 for full) and the same
2,687 validation messages rewritten as Hard prompts.
  v1: evaluates val_seen / val_unseen (wording templates).
  v2: evaluates A-D = {seen, held-out} key names x {seen, unseen} wording templates.
"""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import utils.sft_utils as sft
from yuehengshi import models
from yuehengshi.hard_task import eval_sets, hard_examples_from_rows, protocol_version, score_hard_output
from utils.sft_utils import (
    SFTConfig,
    build_lora_model,
    generate_and_score,
    load_saved_lora_model,
    load_tokenizer,
    prepare_or_load_splits,
    resolve_device,
    select_stratified_subset,
    set_seed,
    train_lora_sft,
    write_json,
)

# The shared eval loop calls the module-level scorer; point it at the Hard scorer.
sft.score_output = score_hard_output
DATA_SEED = 42  # fixed: data selection, structure specs, eval sets


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("gpt2", "qwen0.5b"), default="gpt2")
    parser.add_argument("--train-seed", type=int, default=42,
                        help="seed for shuffling/dropout only; data, prompts and eval sets always use seed 42")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--mode", choices=("sanity", "pilot", "full"), default="pilot")
    parser.add_argument("--pilot-size", type=int, default=1080)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-subset-size", type=int, default=256)
    parser.add_argument("--train-split", choices=("sft", "rl"), default="sft",
                        help="rl = continued-SFT control on the same RL-split rows GRPO uses")
    parser.add_argument("--train-keys", choices=("seen", "random"), default="seen", help="v2 only")
    parser.add_argument("--train-templates", choices=("seen", "mixed"), default="seen",
                   help="v2 only: mixed = seen wordings plus training-only V2_RL_TEMPLATES (never evaluated)")
    parser.add_argument("--init-adapter", type=Path, default=None,
                        help="continue training this LoRA adapter instead of a fresh one")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--zero-shot-size", type=int, default=256,
                        help="Seen-template validation rows to score with the original GPT-2 (0 to skip)")
    return parser.parse_args()


def main():
    args = parse_args()
    config = SFTConfig(
        mode=args.mode, pilot_size=args.pilot_size, epochs=args.epochs, batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps, learning_rate=args.lr, val_subset_size=args.val_subset_size,
        seed=args.train_seed,
    )
    set_seed(config.seed)
    device = resolve_device(config.device)
    tag = "hard" if args.version == "v1" else "hardv2"
    out = args.output_dir or ROOT / "yuehengshi" / "outputs" / f"{args.model}_sft_{tag}_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)

    bundle = prepare_or_load_splits(seed=DATA_SEED)
    taxonomy = bundle["taxonomy"]
    pool = bundle["partitions"][args.train_split]
    if args.mode == "full":
        # same ordering as the GRPO prompt selection, so --train-split rl matches GRPO's rows
        train_rows = pool if args.train_split == "sft" else select_stratified_subset(pool, len(pool), seed=DATA_SEED)
    else:
        size = config.sanity_size if args.mode == "sanity" else config.pilot_size
        train_rows = select_stratified_subset(pool, size, seed=DATA_SEED)
    train_examples = hard_examples_from_rows(train_rows, taxonomy, seed=DATA_SEED, version=args.version,
                                             keys=args.train_keys, templates=args.train_templates)
    sets = eval_sets(bundle["val_samples"], taxonomy, seed=DATA_SEED, version=args.version)
    first_set = next(iter(sets.values()))  # in-distribution set: used for checkpoint selection
    val_subset = first_set[: config.val_subset_size]

    tokenizer = models.load_tokenizer(args.model)
    models.apply_prompt_format(args.model, tokenizer, train_examples)
    for samples in sets.values():
        models.apply_prompt_format(args.model, tokenizer, samples)
    lengths = [len(tokenizer.encode(ex["prompt"])) for s in sets.values() for ex in s] + \
              [len(tokenizer.encode(ex["prompt"])) for ex in train_examples]
    print(f"Hard {args.version}: {len(train_examples)} train | prompt tokens {min(lengths)}-{max(lengths)}", flush=True)

    zero_shot = None
    if args.zero_shot_size:
        base = models.load_base(args.model, device)
        zero_shot, _ = generate_and_score(base, tokenizer, first_set[: args.zero_shot_size], taxonomy, device,
                                          batch_size=config.eval_batch_size)
        print(f"Zero-shot {args.model} (in-distribution subset):", json.dumps(zero_shot["rates"]), flush=True)
        del base
        if device.type == "mps":
            sft.torch.mps.empty_cache()

    if args.init_adapter:
        model = models.load_lora(args.model, args.init_adapter, device, is_trainable=True)
    else:
        model = models.build_lora(args.model, device, r=config.lora_r, alpha=config.lora_alpha,
                                  dropout=config.lora_dropout)
    adapter_dir = out / "best_adapter"
    train_info = train_lora_sft(model, tokenizer, train_examples, val_subset, taxonomy, config, device, adapter_dir)
    write_json(out / "training_history.json", train_info)
    del model
    if device.type == "mps":
        sft.torch.mps.empty_cache()

    best = models.load_lora(args.model, adapter_dir, device)
    results = {}
    for name, samples in sets.items():
        print(f"\nEvaluating best adapter on {name} ({len(samples)})...", flush=True)
        metrics, _ = generate_and_score(best, tokenizer, samples, taxonomy, device,
                                        batch_size=config.eval_batch_size, output_dir=out / name,
                                        csv_filename="predictions.csv")
        results[name] = metrics
        print(name, json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4), flush=True)

    summary = {
        "protocol": protocol_version(args.version),
        "mode": args.mode,
        "model": models.MODELS[args.model],
        "device": str(device),
        "train_examples": len(train_examples),
        "train_source_ids": [ex["source_id"] for ex in train_examples],
        "config": vars(args) | {"seed": config.seed, "lora_r": config.lora_r, "lora_alpha": config.lora_alpha},
        "best_epoch": train_info["best_epoch"],
        "training_seconds": train_info["training_seconds"],
        "zero_shot_subset": zero_shot,
        **results,
    }
    write_json(out / "summary.json", json.loads(json.dumps(summary, default=str)))
    print("\nSaved", out / "summary.json")


if __name__ == "__main__":
    main()
