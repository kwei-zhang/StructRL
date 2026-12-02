"""How much RL signal does a Bitext SFT adapter have on MASSIVE? Run before GRPO/PPO on MASSIVE.

1. Greedy evaluation on all MASSIVE dev messages (Medium prompt and strict scorer, as Kaiwei's Gemma runs).
2. `group-size` samples (temperature 1) for `train-prompts` prompts of the MASSIVE `train` pool:
   share of fully correct samples, and share of prompts whose samples get different rewards
   (only those give GRPO a gradient).
Also counts how often the model answers with a Bitext label instead of a MASSIVE one.

    .venv/bin/python yuehengshi/probe_massive_start.py
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import torch

import utils.sft_utils as sft
from utils.baseline_utils import score_output
from utils.massive_utils import load_pool, prepare_split
from utils.sft_utils import generate_and_score, resolve_device, set_seed, write_json
from yuehengshi import models
from yuehengshi.grpo_utils import rollout
from yuehengshi.massive_task import load_rl_pool

sft.score_output = score_output  # Medium scorer (the default; set explicitly)
DEFAULT_ADAPTER = ROOT / "train/sft/GPT2/outputs/gpt2_sft_medium_full/best_adapter"
BITEXT_SPLIT = ROOT / "baseline/GPT2/outputs/gpt2_bitext_10pct/split.json"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=tuple(models.MODELS), default="gpt2")
    p.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    p.add_argument("--rl-split", type=Path, default=None,
                   help="split.json of a warm-up SFT: sample only from the RL pool it left")
    p.add_argument("--train-prompts", type=int, default=200)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--prompts-per-batch", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--dev-limit", type=int, default=None, help="evaluate only the first N dev messages")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", type=Path, default=ROOT / "yuehengshi/outputs/massive_probe_gpt2_medium_sft")
    return p.parse_args()


def label_kind(text, massive_intents, bitext_intents):
    """Which label set the predicted intent comes from (massive / bitext / other / invalid)."""
    try:
        intent = json.loads(text).get("intent")
    except (ValueError, AttributeError):
        return "invalid"
    if intent in massive_intents:
        return "massive"
    return "bitext" if intent in bitext_intents else "other"


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    dev, _ = prepare_split(out / "dev_split", partition="dev")
    if args.dev_limit:
        dev = dev[: args.dev_limit]
    pool, taxonomy = load_pool("train")
    if args.rl_split:
        pool = load_rl_pool(pool, args.rl_split)
    massive_intents = {i for values in taxonomy.values() for i in values}
    bitext_taxonomy = json.loads(BITEXT_SPLIT.read_text())["taxonomy"] if BITEXT_SPLIT.exists() else {}
    bitext_intents = {i for values in bitext_taxonomy.values() for i in values}

    tokenizer = models.load_tokenizer(args.model)
    models.apply_prompt_format(args.model, tokenizer, dev)
    models.apply_prompt_format(args.model, tokenizer, pool)
    policy = models.load_lora(args.model, args.adapter, device)
    print(f"adapter={args.adapter} | device={device} | dev={len(dev)} | pool={len(pool)}", flush=True)

    tick = time.perf_counter()
    metrics, predictions = generate_and_score(policy, tokenizer, dev, taxonomy, device, batch_size=32,
                                              max_new_tokens=args.max_new_tokens, output_dir=out / "dev",
                                              csv_filename="predictions.csv")
    dev_seconds = time.perf_counter() - tick
    dev_texts = [row.get("raw_output", row.get("output", "")) for row in predictions]
    dev_kinds = Counter(label_kind(t, massive_intents, bitext_intents) for t in dev_texts)
    print("dev", json.dumps(metrics["rates"]), "reward", round(metrics["mean_reward"], 4),
          "| intent label set", dict(dev_kinds), f"| {dev_seconds:.0f}s", flush=True)

    chosen = random.Random(args.seed).sample(pool, args.train_prompts)
    groups, samples = [], []
    tick = time.perf_counter()
    for start in range(0, len(chosen), args.prompts_per_batch):
        chunk = chosen[start:start + args.prompts_per_batch]
        batch = rollout(policy, tokenizer, [ex["prompt"] for ex in chunk], group_size=args.group_size,
                        temperature=1.0, max_new_tokens=args.max_new_tokens)
        for i, ex in enumerate(chunk):
            texts = batch["texts"][i * args.group_size:(i + 1) * args.group_size]
            scores = [score_output(t, ex["target"], taxonomy) for t in texts]
            rewards = [s["reward"] for s in scores]
            groups.append({"rewards": rewards, "correct": sum(s["all_correct"] for s in scores),
                           "distinct": len(set(texts))})
            samples.extend({"source_id": ex["source_id"], "target": ex["target"], "text": t,
                            "kind": label_kind(t, massive_intents, bitext_intents), **s}
                           for t, s in zip(texts, scores))
        if device.type == "mps":
            torch.mps.empty_cache()
    sample_seconds = time.perf_counter() - tick

    n = len(samples)
    train = {
        "prompts": len(groups), "samples": n,
        "sample_all_correct": sum(s["all_correct"] for s in samples) / n,
        "sample_schema_compliant": sum(s["schema_compliant"] for s in samples) / n,
        "sample_json_valid": sum(s["json_valid"] for s in samples) / n,
        "sample_intent_correct": sum(s["intent_correct"] for s in samples) / n,
        "sample_category_correct": sum(s["category_correct"] for s in samples) / n,
        "mean_reward": sum(s["reward"] for s in samples) / n,
        "groups_with_reward_variance": sum(len(set(g["rewards"])) > 1 for g in groups) / len(groups),
        "groups_with_a_correct_sample": sum(g["correct"] > 0 for g in groups) / len(groups),
        "mean_distinct_completions": sum(g["distinct"] for g in groups) / len(groups),
        "intent_label_set": dict(Counter(s["kind"] for s in samples)),
        "reward_values": dict(sorted(Counter(round(s["reward"], 2) for s in samples).items())),
        "seconds": round(sample_seconds, 1),
    }
    print("train sampling", json.dumps(train), flush=True)
    with (out / "train_samples.jsonl").open("w", encoding="utf-8") as stream:
        for row in samples:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(out / "summary.json", {
        "adapter": str(args.adapter), "model": args.model, "device": str(device),
        "config": {k: str(v) for k, v in vars(args).items()},
        "dev": {**metrics, "intent_label_set": dict(dev_kinds), "seconds": round(dev_seconds, 1)},
        "train_sampling": train,
    })
    print("Saved", out)


if __name__ == "__main__":
    main()
