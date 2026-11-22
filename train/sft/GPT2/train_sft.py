"""CLI entry point for GPT-2 Medium LoRA SFT sanity check, pilot, and full runs."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.sft_utils import (
    DEFAULT_CSV_PATH,
    DEFAULT_SPLITS_DIR,
    DEFAULT_VAL_SAMPLE_DIR,
    SFTConfig,
    run_sft_experiment,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sanity", "pilot", "full"), default="pilot")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--csv-path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--val-sample-dir", type=Path, default=DEFAULT_VAL_SAMPLE_DIR)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--pilot-size", type=int, default=1080)
    parser.add_argument("--sanity-size", type=int, default=32)
    parser.add_argument("--sanity-steps", type=int, default=80)
    parser.add_argument("--val-subset-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--skip-full-val", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    default_name = f"gpt2_sft_medium_{args.mode}"
    output_dir = args.output_dir or (ROOT / "train" / "sft" / "GPT2" / "outputs" / default_name)

    config = SFTConfig(
        seed=args.seed,
        mode=args.mode,
        pilot_size=args.pilot_size,
        sanity_size=args.sanity_size,
        sanity_steps=args.sanity_steps,
        val_subset_size=args.val_subset_size,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        device=args.device,
        local_files_only=not args.allow_download,
    )
    result = run_sft_experiment(
        config=config,
        output_dir=output_dir,
        csv_path=args.csv_path,
        val_sample_dir=args.val_sample_dir,
        splits_dir=args.splits_dir,
        evaluate_full_validation=not args.skip_full_val and args.mode != "sanity",
    )
    print("\n=== Summary ===")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
