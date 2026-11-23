"""Evaluate saved Hard adapters on the held-out test split (2,580 messages), all eval sets of a version.

Test messages get structure specs and templates exactly like validation (seed 42, per source_id).
Usage: eval_test_hard.py [--model gpt2] [--version v2] RUN_DIR [RUN_DIR ...]
Each RUN_DIR must contain best_adapter/ (SFT) or adapter/ (GRPO); results go to RUN_DIR/test/<set>/.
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

import torch

import utils.sft_utils as sft
from yuehengshi import models
from yuehengshi.hard_task import eval_sets, protocol_version, score_hard_output
from utils.sft_utils import generate_and_score, prepare_or_load_splits, resolve_device, write_json

sft.score_output = score_hard_output


def test_samples(bundle):
    return [{"source_id": r["source_id"], "group_id": r["group_id"], "instruction": r["instruction"],
             "target": {"category": r["category"], "intent": r["intent"]}} for r in bundle["partitions"]["test"]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(models.MODELS), default="gpt2")
    p.add_argument("--version", choices=("v1", "v2"), default="v2")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="rows per set for smoke tests (0 = all)")
    p.add_argument("run_dirs", nargs="+", type=Path)
    args = p.parse_args()

    device = resolve_device("auto")
    bundle = prepare_or_load_splits(seed=42)
    taxonomy = bundle["taxonomy"]
    tokenizer = models.load_tokenizer(args.model)
    sets = eval_sets(test_samples(bundle), taxonomy, seed=42, version=args.version)
    for samples in sets.values():
        models.apply_prompt_format(args.model, tokenizer, samples)

    for run in args.run_dirs:
        adapter = next((run / d for d in ("best_adapter", "adapter") if (run / d).is_dir()), None)
        if adapter is None:
            print(f"SKIP {run}: no adapter", flush=True)
            continue
        model = models.load_lora(args.model, adapter, device)
        results = {}
        for name, samples in sets.items():
            samples = samples[: args.limit or None]
            metrics, _ = generate_and_score(model, tokenizer, samples, taxonomy, device, batch_size=args.batch_size,
                                            output_dir=run / "test" / name, csv_filename="predictions.csv")
            results[name] = metrics
            print(f"{run.name} test {name}", json.dumps(metrics["rates"]), flush=True)
        write_json(run / "test" / "summary.json", {"protocol": protocol_version(args.version), "split": "test",
                                                   "adapter": str(adapter), "limit": args.limit, **results})
        del model
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
