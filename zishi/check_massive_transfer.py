"""Score a GPT-2 Bitext SFT adapter on MASSIVE dev and show where its labels come from.

This is the check behind "GPT-2 does not transfer to the MASSIVE labels" in zishi/README.md. Every valid
output's category and intent are classed as a MASSIVE label, a Bitext label, or neither (invented).

    python -m zishi.check_massive_transfer --sft-dir <GPT-2 SFT run folder> --limit 64

The SFT run folder is the one `zishi.gpt2_rl.ensure_sft` (or train/sft/GPT2) writes; it holds best_adapter/.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from utils import massive_baseline as rme
from utils import massive_utils as mu
from utils import sft_utils as su
from utils.data_utils import load_validation_bundle
from zishi.gpt2_rl import MAX_NEW_TOKENS, load_adapter


def label_sources(predictions, massive, bitext):
    sources = {"category": Counter(), "intent": Counter()}
    for row in predictions:
        if not row["json_valid"]:
            continue
        parsed = json.loads(row["output"])
        if not isinstance(parsed, dict):
            continue
        for field, (massive_labels, bitext_labels) in {
            "category": (set(massive), set(bitext)),
            "intent": ({i for v in massive.values() for i in v}, {i for v in bitext.values() for i in v}),
        }.items():
            value = parsed.get(field)
            sources[field]["massive" if value in massive_labels else "bitext" if value in bitext_labels else "other"] += 1
    return sources


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="first N dev messages (default: all 2,033)")
    parser.add_argument("--sample-root", type=Path, default=rme.SAMPLE_ROOT)
    parser.add_argument("--bitext-sample", type=Path, default=su.DEFAULT_VAL_SAMPLE_DIR,
                        help="Bitext validation sample folder (for the Bitext label list)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    dev, manifest = mu.prepare_split(rme.sample_dir_for("dev", args.sample_root), "dev")
    dev = dev[:args.limit] if args.limit else dev
    bitext_taxonomy = load_validation_bundle(args.bitext_sample)[1]["taxonomy"]
    device = su.resolve_device()
    tokenizer = su.load_tokenizer(local_files_only=False)
    model = load_adapter(args.sft_dir / "best_adapter", device)
    out = args.output_dir or args.sft_dir / f"massive_dev_check_{len(dev)}"
    metrics, predictions = su.generate_and_score(model, tokenizer, dev, manifest["taxonomy"], device,
                                                 batch_size=args.batch_size, max_new_tokens=MAX_NEW_TOKENS,
                                                 output_dir=out, csv_filename="baseline.csv")
    print(f"MASSIVE dev[:{len(dev)}]:", {key: f"{100 * value:.1f}%" for key, value in metrics["rates"].items()},
          f"| mean reward {metrics['mean_reward']:.3f} | failures {metrics['failure_counts']}")
    for field, counts in label_sources(predictions, manifest["taxonomy"], bitext_taxonomy).items():
        print(f"{field} of valid outputs: {dict(counts)}")
    for row in predictions[:5]:
        print(f"  {row['instruction'][:45]!r} -> {row['output'][:70]} | target {row['target']}")
    print("Predictions:", out)


if __name__ == "__main__":
    main()
