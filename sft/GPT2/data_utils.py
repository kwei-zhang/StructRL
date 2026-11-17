"""Leak-free group splitting and completion-only tokenization for GPT-2 SFT."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from baseline.GPT2.baseline_utils import (
    CSV_NAME,
    DATASET_ID,
    DATASET_REVISION,
    PROTOCOL_VERSION,
    build_prompt,
    load_rows,
    score_output,
    write_json,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH = ROOT / "data" / "raw" / CSV_NAME
DEFAULT_VAL_SAMPLE_DIR = ROOT / "baseline" / "GPT2" / "outputs" / "gpt2_bitext_10pct"
DEFAULT_SPLITS_DIR = ROOT / "data" / "splits" / "bitext_medium_v1"

# Remaining ~90% of Bitext after holding out the fixed 10% validation split (+ duplicate rows):
# 5/9 (~50% overall) SFT, 1.5/9 (~15%) preference, 1.5/9 (~15%) RL, 1/9 (~10%) test.
REMAINING_SPLIT_WEIGHTS = (
    ("sft", 5.0),
    ("preference", 1.5),
    ("rl", 1.5),
    ("test", 1.0),
)


def load_validation_bundle(val_sample_dir=DEFAULT_VAL_SAMPLE_DIR):
    val_dir = Path(val_sample_dir)
    samples = [json.loads(line) for line in (val_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    manifest = json.loads((val_dir / "split.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(samples, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != manifest["sample_sha256"] or manifest["protocol"] != PROTOCOL_VERSION:
        raise ValueError("Validation samples do not match split.json checksum or protocol")
    if len(samples) != manifest["sample_size"]:
        raise ValueError("Validation sample count mismatch")
    return samples, manifest


def build_remaining_splits(rows, val_manifest, seed=42):
    """Partition non-validation rows into SFT/preference/RL/test by normalized group_id."""
    excluded_ids = set(val_manifest["train_excluded_source_ids"])
    val_groups = set(val_manifest["selected_group_ids"])

    groups_by_id = defaultdict(list)
    for row in rows:
        if row["source_id"] in excluded_ids:
            continue
        if row["group_id"] in val_groups:
            raise ValueError(f"Row {row['source_id']} shares group_id with validation but was not excluded")
        groups_by_id[row["group_id"]].append(row)

    strata = defaultdict(list)
    for group_id in sorted(groups_by_id):
        members = sorted(groups_by_id[group_id], key=lambda item: item["source_id"])
        intents = {item["intent"] for item in members}
        if len(intents) != 1:
            raise ValueError(f"Normalized group {group_id} spans multiple intents: {sorted(intents)}")
        strata[next(iter(intents))].append((group_id, members))

    total_weight = sum(weight for _, weight in REMAINING_SPLIT_WEIGHTS)
    split_names = [name for name, _ in REMAINING_SPLIT_WEIGHTS]
    partitions = {name: [] for name in split_names}
    rng = random.Random(seed)

    for intent in sorted(strata):
        intent_groups = list(strata[intent])
        rng.shuffle(intent_groups)
        count = len(intent_groups)
        raw = {name: count * weight / total_weight for name, weight in REMAINING_SPLIT_WEIGHTS}
        quotas = {name: math.floor(raw[name]) for name in split_names}
        remainder = count - sum(quotas.values())
        ranked = sorted(split_names, key=lambda name: (-(raw[name] - quotas[name]), split_names.index(name)))
        for name in ranked[:remainder]:
            quotas[name] += 1

        cursor = 0
        for name in split_names:
            for _, members in intent_groups[cursor : cursor + quotas[name]]:
                partitions[name].extend(members)
            cursor += quotas[name]

    for name in split_names:
        rng.shuffle(partitions[name])

    seen_ids = set(excluded_ids)
    seen_groups = set(val_groups)
    for name in split_names:
        part_ids = {row["source_id"] for row in partitions[name]}
        part_groups = {row["group_id"] for row in partitions[name]}
        if seen_ids & part_ids or seen_groups & part_groups:
            raise AssertionError(f"Data leakage detected when constructing split '{name}'")
        seen_ids |= part_ids
        seen_groups |= part_groups

    return partitions


def select_stratified_subset(rows, target_size, seed=42):
    """Select an intent-stratified subset preferring unique normalized groups first."""
    if target_size >= len(rows):
        return list(rows)
    if target_size <= 0:
        raise ValueError("target_size must be positive")

    rng = random.Random(seed)
    unique_by_group = {}
    overflow = []
    for row in rows:
        if row["group_id"] not in unique_by_group:
            unique_by_group[row["group_id"]] = row
        else:
            overflow.append(row)

    pool = list(unique_by_group.values())
    if len(pool) < target_size:
        rng.shuffle(overflow)
        pool.extend(overflow[: target_size - len(pool)])
        rng.shuffle(pool)
        return pool

    strata = defaultdict(list)
    for row in pool:
        strata[row["intent"]].append(row)
    quotas = {key: math.floor(len(vals) * target_size / len(pool)) for key, vals in strata.items()}
    ranked = sorted(strata, key=lambda key: (-(len(strata[key]) * target_size / len(pool) - quotas[key]), key))
    for key in ranked[: target_size - sum(quotas.values())]:
        quotas[key] += 1

    selected = []
    for intent in sorted(strata):
        candidates = list(strata[intent])
        rng.shuffle(candidates)
        selected.extend(candidates[: quotas[intent]])
    rng.shuffle(selected)
    return selected


def format_sft_example(row, taxonomy):
    target = {"category": row["category"], "intent": row["intent"]}
    target_json = json.dumps(target, ensure_ascii=False)
    check = score_output(target_json, target, taxonomy)
    if not check["all_correct"] or check["reward"] != 1.0:
        raise ValueError(f"Constructed invalid target JSON for source_id={row['source_id']}: {target_json}")
    return {
        "source_id": row["source_id"],
        "group_id": row["group_id"],
        "instruction": row["instruction"],
        "prompt": build_prompt(row["instruction"], taxonomy),
        "target": target,
        "target_json": target_json,
    }


def prepare_or_load_splits(
    csv_path=DEFAULT_CSV_PATH,
    val_sample_dir=DEFAULT_VAL_SAMPLE_DIR,
    splits_dir=DEFAULT_SPLITS_DIR,
    seed=42,
):
    csv_path = Path(csv_path)
    splits_dir = Path(splits_dir)
    rows, taxonomy = load_rows(csv_path)
    val_samples, val_manifest = load_validation_bundle(val_sample_dir)
    if taxonomy != val_manifest["taxonomy"]:
        raise ValueError("CSV taxonomy differs from fixed validation split.json")

    partitions = build_remaining_splits(rows, val_manifest, seed=seed)
    splits_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset_id": DATASET_ID,
        "dataset_reference_revision": DATASET_REVISION,
        "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "protocol": PROTOCOL_VERSION,
        "seed": seed,
        "source_rows": len(rows),
        "validation_sample_size": len(val_samples),
        "validation_excluded_rows": len(val_manifest["train_excluded_source_ids"]),
        "splits": {
            name: {
                "rows": len(part),
                "unique_groups": len({r["group_id"] for r in part}),
                "intent_counts": dict(sorted(Counter(r["intent"] for r in part).items())),
                "source_ids": [r["source_id"] for r in part],
            }
            for name, part in partitions.items()
        },
    }
    manifest_path = splits_dir / "splits_manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(f"Existing split manifest at {manifest_path} differs from current configuration")
    else:
        write_json(manifest_path, manifest)

    sft_examples = [format_sft_example(row, taxonomy) for row in partitions["sft"]]
    return {
        "taxonomy": taxonomy,
        "sft_examples": sft_examples,
        "partitions": partitions,
        "val_samples": val_samples,
        "val_manifest": val_manifest,
        "splits_manifest": manifest,
    }

def tokenize_completion_only(example, tokenizer, max_length=1024):
    """Mask prompt tokens with -100 while keeping target JSON + terminal EOS supervised."""
    prompt_ids = tokenizer.encode(example["prompt"], add_special_tokens=False)
    target_ids = tokenizer.encode(example["target_json"], add_special_tokens=False) + [tokenizer.eos_token_id]
    full_no_eos = tokenizer.encode(example["prompt"] + example["target_json"], add_special_tokens=False)
    if prompt_ids + target_ids[:-1] != full_no_eos:
        raise ValueError(f"BPE boundary merge detected at source_id={example.get('source_id')}")
    input_ids = prompt_ids + target_ids
    if len(input_ids) > max_length:
        raise ValueError(f"Sequence length {len(input_ids)} exceeds GPT-2 limit {max_length}")
    labels = [-100] * len(prompt_ids) + target_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "prompt_length": len(prompt_ids),
        "target_length": len(target_ids),
    }


class CompletionOnlyDataset(Dataset):
    def __init__(self, examples, tokenizer, max_length=1024):
        self.records = [tokenize_completion_only(ex, tokenizer, max_length=max_length) for ex in examples]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


class CompletionOnlyCollator:
    """Right-pad training batches while keeping only the single terminal EOS in labels."""

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(len(item["input_ids"]) for item in features)
        input_ids, attention_mask, labels = [], [], []
        for item in features:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

