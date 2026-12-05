"""LoRA SFT on MASSIVE for GPT-2, continuing from a Bitext Medium SFT adapter.

Two uses:
- warm-up (default): `--per-intent` labelled pool rows per intent (10 -> 600 rows). Writes split.json with the
  warm-up ids and the RL pool that remains (rows with the same text are removed too), for
  train_grpo_massive.py --rl-split.
- SFT control: `--train-on rl --split <split.json>` trains on the RL pool with gold labels, starting from the
  warm-up adapter, so it sees the same rows as GRPO.
Same trainer and settings as Kaiwei's GPT-2 SFT (utils/sft_utils.train_lora_sft: LoRA r=8, lr 2e-4, cosine,
5% warm-up, effective batch 16, best epoch on the first 256 MASSIVE dev messages). Targets use Bitext's JSON
spacing, which GPT-2 was trained on. Ends with a full MASSIVE dev evaluation of the best adapter.

    .venv/bin/python yuehengshi/train_sft_massive.py --per-intent 10 --run-name gpt2_sft_massive_warmup10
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
from utils.baseline_utils import score_output
from utils.massive_utils import PROTOCOL_VERSION, load_pool, prepare_split
from utils.sft_utils import SFTConfig, generate_and_score, resolve_device, set_seed, train_lora_sft, write_json
from yuehengshi import models
from yuehengshi.massive_task import bitext_style, load_rl_pool, warmup_split

sft.score_output = score_output  # Medium scorer (the default; set explicitly)
DEFAULT_INIT = ROOT / "train/sft/GPT2/outputs/gpt2_sft_medium_full/best_adapter"
DEV_DIR = ROOT / "yuehengshi/outputs/massive_dev_split"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(models.MODELS), default="gpt2")
    p.add_argument("--init-adapter", type=Path, default=DEFAULT_INIT)
    p.add_argument("--train-on", choices=("warmup", "rl"), default="warmup")
    p.add_argument("--per-intent", type=int, default=10, help="warm-up rows per intent")
    p.add_argument("--split", type=Path, default=None, help="split.json of a warm-up run (for --train-on rl)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--dev-subset-size", type=int, default=256)
    p.add_argument("--dev-limit", type=int, default=None, help="score only the first N dev messages (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--run-name", default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    out = args.output_dir or ROOT / "yuehengshi/outputs" / (args.run_name or f"gpt2_sft_massive_{args.train_on}")
    out.mkdir(parents=True, exist_ok=True)

    pool, taxonomy = load_pool("train")
    if args.train_on == "warmup":
        train_rows, rl_pool = warmup_split(pool, args.per_intent, seed=args.seed)
        write_json(out / "split.json", {
            "per_intent": args.per_intent, "seed": args.seed, "pool_size": len(pool),
            "warmup_source_ids": [ex["source_id"] for ex in train_rows],
            "rl_source_ids": [ex["source_id"] for ex in rl_pool],
        })
        print(f"warm-up rows {len(train_rows)} | RL pool left {len(rl_pool)} of {len(pool)}", flush=True)
    else:
        if args.split is None:
            raise SystemExit("--train-on rl needs --split")
        train_rows = load_rl_pool(pool, args.split)
        print(f"SFT control on the RL pool: {len(train_rows)} rows", flush=True)
    train_rows = [bitext_style(ex) for ex in train_rows]
    dev, _ = prepare_split(DEV_DIR, partition="dev")
    if args.dev_limit:
        dev = dev[: args.dev_limit]
    dev_subset = dev[: args.dev_subset_size]

    tokenizer = models.load_tokenizer(args.model)
    for rows in (train_rows, dev):
        models.apply_prompt_format(args.model, tokenizer, rows)
    model = models.load_lora(args.model, args.init_adapter, device, is_trainable=True)
    config = SFTConfig(seed=args.seed, mode="full", epochs=args.epochs, learning_rate=args.lr,
                       batch_size=args.batch_size, grad_accum_steps=args.grad_accum_steps,
                       val_subset_size=args.dev_subset_size, device=args.device)
    adapter_dir = out / "best_adapter"
    info = train_lora_sft(model, tokenizer, train_rows, dev_subset, taxonomy, config, device, adapter_dir)
    write_json(out / "training_history.json", info)

    del model
    best = models.load_lora(args.model, adapter_dir, device)
    metrics, _ = generate_and_score(best, tokenizer, dev, taxonomy, device, batch_size=32,
                                    output_dir=out / "dev", csv_filename="predictions.csv")
    print("dev", json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4), flush=True)
    write_json(out / "summary.json", {
        "protocol": PROTOCOL_VERSION, "method": f"sft_{args.train_on}", "init_adapter": str(args.init_adapter),
        "train_rows": len(train_rows), "config": {k: str(v) for k, v in vars(args).items()},
        "best_epoch": info["best_epoch"], "training_seconds": info["training_seconds"], "dev": metrics,
    })
    print("Saved", out)


if __name__ == "__main__":
    main()
