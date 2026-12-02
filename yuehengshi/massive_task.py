"""MASSIVE helpers for GPT-2/Qwen: the small warm-up SFT split and the RL pool that remains.

The pool, prompts and scorer are Kaiwei's (utils/massive_utils.py, utils/baseline_utils.py). GPT-2 cannot
start RL on MASSIVE from its Bitext SFT adapter (0% schema-compliant answers: it always writes Bitext's
upper-case categories), so a few labelled MASSIVE messages per intent are used for a warm-up SFT first.
Those messages, and any pool row with the same normalized text (group_id), are removed from the RL pool.
"""

from collections import defaultdict
import json
from pathlib import Path
import random


def bitext_style(example):
    """Target JSON in the Bitext SFT format (`json.dumps` default separators), which GPT-2 was trained on."""
    return {**example, "target_json": json.dumps(example["target"], ensure_ascii=False)}


def warmup_split(pool, per_intent, seed=42):
    """`per_intent` pool rows per intent (all rows of rarer intents), and the remaining RL pool."""
    by_intent = defaultdict(list)
    for ex in sorted(pool, key=lambda ex: ex["source_id"]):
        by_intent[ex["target"]["intent"]].append(ex)
    rng = random.Random(seed)
    warmup = []
    for intent in sorted(by_intent):
        rows = by_intent[intent][:]
        rng.shuffle(rows)
        warmup.extend(rows[:per_intent])
    return warmup, remaining_pool(pool, warmup)


def remaining_pool(pool, used):
    ids = {ex["source_id"] for ex in used}
    groups = {ex["group_id"] for ex in used}
    return [ex for ex in pool if ex["source_id"] not in ids and ex["group_id"] not in groups]


def load_rl_pool(pool, split_path):
    """The RL pool left by a saved warm-up split (split.json from train_sft_massive.py), in pool order."""
    split = json.loads(Path(split_path).read_text())
    keep = set(split["rl_source_ids"])
    return [ex for ex in pool if ex["source_id"] in keep]
