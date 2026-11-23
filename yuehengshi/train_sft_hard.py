"""GPT-2 LoRA SFT pilot on the Hard difficulty (per-example nested structure).

Uses the same 1,080 SFT source messages as the Medium pilot and the same 2,687 validation
messages, rewritten as Hard prompts. Evaluates on seen and unseen wording templates.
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
from yuehengshi.hard_task import (
    HARD_PROTOCOL_VERSION,
    hard_examples_from_rows,
    hard_examples_from_val,
    score_hard_output,
)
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sanity", "pilot", "full"), default="pilot")
    parser.add_argument("--pilot-size", type=int, default=1080)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-subset-size", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--zero-shot-size", type=int, default=256,
                        help="Seen-template validation rows to score with the original GPT-2 (0 to skip)")
    return parser.parse_args()


def main():
    args = parse_args()
    config = SFTConfig(
        mode=args.mode, pilot_size=args.pilot_size, epochs=args.epochs, batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps, learning_rate=args.lr, val_subset_size=args.val_subset_size,
    )
    set_seed(config.seed)
    device = resolve_device(config.device)
    out = args.output_dir or ROOT / "yuehengshi" / "outputs" / f"gpt2_sft_hard_{args.mode}"
    out.mkdir(parents=True, exist_ok=True)

    bundle = prepare_or_load_splits(seed=config.seed)
    taxonomy = bundle["taxonomy"]
    if args.mode == "full":
        train_rows = bundle["partitions"]["sft"]
    else:
        size = config.sanity_size if args.mode == "sanity" else config.pilot_size
        train_rows = select_stratified_subset(bundle["partitions"]["sft"], size, seed=config.seed)
    train_examples = hard_examples_from_rows(train_rows, taxonomy, seed=config.seed)
    val_seen = hard_examples_from_val(bundle["val_samples"], taxonomy, seed=config.seed)
    val_unseen = hard_examples_from_val(bundle["val_samples"], taxonomy, seed=config.seed, unseen=True)
    val_subset = val_seen[: config.val_subset_size]

    tokenizer = load_tokenizer()
    lengths = [len(tokenizer.encode(ex["prompt"])) for ex in val_seen + val_unseen + train_examples]
    print(f"Hard prompts: {len(train_examples)} train | prompt tokens {min(lengths)}-{max(lengths)}", flush=True)

    zero_shot = None
    if args.zero_shot_size:
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(
            sft.MODEL_ID, revision=sft.MODEL_REVISION, local_files_only=True).to(device)
        zero_shot, _ = generate_and_score(base, tokenizer, val_seen[: args.zero_shot_size], taxonomy, device,
                                          batch_size=config.eval_batch_size)
        print("Zero-shot GPT-2 (seen, subset):", json.dumps(zero_shot["rates"]), flush=True)
        del base
        if device.type == "mps":
            sft.torch.mps.empty_cache()

    model = build_lora_model(device=device)
    adapter_dir = out / "best_adapter"
    train_info = train_lora_sft(model, tokenizer, train_examples, val_subset, taxonomy, config, device, adapter_dir)
    write_json(out / "training_history.json", train_info)
    del model

    best = load_saved_lora_model(adapter_dir, device=device)
    results = {}
    for name, samples in (("val_seen", val_seen), ("val_unseen", val_unseen)):
        print(f"\nEvaluating best adapter on {name} ({len(samples)})...", flush=True)
        metrics, _ = generate_and_score(best, tokenizer, samples, taxonomy, device,
                                        batch_size=config.eval_batch_size, output_dir=out / name,
                                        csv_filename="predictions.csv")
        results[name] = metrics
        print(name, json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4), flush=True)

    summary = {
        "protocol": HARD_PROTOCOL_VERSION,
        "mode": args.mode,
        "device": str(device),
        "train_examples": len(train_examples),
        "train_source_ids": [ex["source_id"] for ex in train_examples],
        "config": vars(args) | {"seed": config.seed, "lora_r": config.lora_r, "lora_alpha": config.lora_alpha},
        "best_epoch": train_info["best_epoch"],
        "training_seconds": train_info["training_seconds"],
        "zero_shot_seen_subset": zero_shot,
        "val_seen": results["val_seen"],
        "val_unseen": results["val_unseen"],
    }
    write_json(out / "summary.json", json.loads(json.dumps(summary, default=str)))
    print("\nSaved", out / "summary.json")


if __name__ == "__main__":
    main()
