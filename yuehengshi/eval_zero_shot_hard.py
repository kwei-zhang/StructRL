"""Zero-shot (no adapter) evaluation of a base model on every Hard eval set of a version."""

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
from yuehengshi.hard_task import eval_sets, protocol_version, score_hard_output
from utils.sft_utils import generate_and_score, prepare_or_load_splits, resolve_device, write_json

sft.score_output = score_hard_output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=tuple(models.MODELS), default="qwen0.5b")
    p.add_argument("--version", choices=("v1", "v2"), default="v2")
    p.add_argument("--size", type=int, default=0, help="rows per set (0 = all 2,687)")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    device = resolve_device("auto")
    bundle = prepare_or_load_splits(seed=42)
    tokenizer = models.load_tokenizer(args.model)
    sets = eval_sets(bundle["val_samples"], bundle["taxonomy"], seed=42, version=args.version)
    model = models.load_base(args.model, device)
    out = ROOT / "yuehengshi" / "outputs" / f"{args.model}_zeroshot_hard{args.version}"
    results = {}
    for name, samples in sets.items():
        samples = models.apply_prompt_format(args.model, tokenizer, samples[: args.size or None])
        metrics, _ = generate_and_score(model, tokenizer, samples, bundle["taxonomy"], device,
                                        batch_size=args.batch_size, output_dir=out / name,
                                        csv_filename="predictions.csv")
        results[name] = metrics
        print(name, json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4), flush=True)
    write_json(out / "summary.json", {"protocol": protocol_version(args.version), "model": models.MODELS[args.model],
                                      "size": args.size, **results})


if __name__ == "__main__":
    main()
