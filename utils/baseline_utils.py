"""Data preparation, scoring, and CSV helpers for the baseline notebook."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import unicodedata


DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
DATASET_REVISION = "430d1a89bd93bd1fa23c16f29dd53e73f0087443"
CSV_NAME = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
MODEL_ID = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
PROTOCOL_VERSION = "bitext-medium-zero-shot-v1"
METRICS = ("json_valid", "schema_compliant", "category_correct", "intent_correct", "all_correct")
CSV_FIELDS = (
    "source_id", "instruction", "prompt", "expected_category", "expected_intent",
    "target_json", "model_output", *METRICS, "reward", "failure_reason",
    "generated_tokens", "hit_length_limit",
)


def csv_record(prediction, sample):
    """Flatten a prediction without changing its original generated text."""
    return {
        "source_id": prediction["source_id"],
        "instruction": prediction["instruction"],
        "prompt": sample["prompt"],
        "expected_category": prediction["target"]["category"],
        "expected_intent": prediction["target"]["intent"],
        "target_json": json.dumps(prediction["target"], ensure_ascii=False),
        "model_output": prediction["output"],
        **{key: prediction[key] for key in CSV_FIELDS[7:]},
    }


def export_csv(path, predictions, sample):
    """Rebuild CSV from the JSONL checkpoint, including on resumed runs."""
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_record(row, item) for row, item in zip(predictions, sample))
    temporary.replace(path)


def write_json(path, value):
    """Replace a small checkpoint atomically, so interruption cannot half-write it."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def load_rows(path):
    rows = []
    taxonomy = defaultdict(set)
    intent_categories = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"instruction", "category", "intent"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV must contain instruction, category, and intent columns")
        for source_id, record in enumerate(reader):
            row = {key: record[key] for key in ("instruction", "category", "intent")}
            if any(not isinstance(value, str) or not value.strip() for value in row.values()):
                raise ValueError(f"Missing message or label at source row {source_id}")
            previous = intent_categories.setdefault(row["intent"], row["category"])
            if previous != row["category"]:
                raise ValueError(f"Conflicting category mapping for {row['intent']}")
            normalized = " ".join(unicodedata.normalize("NFKC", row["instruction"]).casefold().split())
            row["source_id"] = source_id
            row["group_id"] = hashlib.sha256(normalized.encode()).hexdigest()
            rows.append(row)
            taxonomy[row["category"]].add(row["intent"])
    if not rows:
        raise ValueError("CSV contains no examples")
    return rows, {key: sorted(values) for key, values in sorted(taxonomy.items())}


def select_sample(rows, seed):
    """Allocate round(N * 0.1) rows proportionally by intent, then shuffle."""
    strata = defaultdict(list)
    for row in rows:
        strata[row["intent"]].append(row)
    size = round(len(rows) * 0.1)
    if size < len(strata):
        raise ValueError("10% is too small to represent every intent")
    quotas = {key: math.floor(len(values) * size / len(rows)) for key, values in strata.items()}
    ranked = sorted(strata, key=lambda key: (-(len(strata[key]) * size / len(rows) - quotas[key]), key))
    for key in ranked[:size - sum(quotas.values())]:
        quotas[key] += 1
    if any(value == 0 for value in quotas.values()):
        raise ValueError("An intent has zero examples under proportional 10% sampling")
    rng = random.Random(seed)
    selected = []
    for intent in sorted(strata):
        candidates = list(strata[intent])
        rng.shuffle(candidates)
        selected.extend(candidates[:quotas[intent]])
    rng.shuffle(selected)
    selected_groups = {row["group_id"] for row in selected}
    # Unselected copies of held-out messages must also stay out of future training.
    excluded = [row["source_id"] for row in rows if row["group_id"] in selected_groups]
    return selected, excluded


def build_prompt(message, taxonomy):
    labels = "\n".join(f"{category}: {', '.join(intents)}" for category, intents in taxonomy.items())
    return (
        'Classify the customer message. Return only one JSON object with exactly the keys '
        '"category" and "intent", both containing string values. '
        'Use the labels below and the category corresponding to the chosen intent. '
        'Do not include explanations, Markdown, or extra keys.\n\n'
        f'Allowed labels (category: intents):\n{labels}\n\n'
        f'Customer message: {json.dumps(message, ensure_ascii=False)}\nAnswer:\n'
    )


def reject_constant(value):
    raise ValueError(f"Non-standard JSON constant: {value}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def score_output(text, target, taxonomy):
    scores = dict.fromkeys(METRICS, False)
    try:
        parsed = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return {**scores, "reward": 0.0, "failure_reason": "invalid_json"}
    scores["json_valid"] = True
    if isinstance(parsed, dict):
        categories = set(taxonomy)
        intents = {intent for values in taxonomy.values() for intent in values}
        scores["schema_compliant"] = (
            set(parsed) == {"category", "intent"}
            and isinstance(parsed["category"], str)
            and isinstance(parsed["intent"], str)
            and parsed["category"] in categories
            and parsed["intent"] in intents
        )
        scores["category_correct"] = parsed.get("category") == target["category"]
        scores["intent_correct"] = parsed.get("intent") == target["intent"]
    scores["all_correct"] = all(scores[key] for key in ("schema_compliant", "category_correct", "intent_correct"))
    accuracy = (scores["category_correct"] + scores["intent_correct"]) / 2
    reward = 0.1 + (0.2 + 0.7 * accuracy if scores["schema_compliant"] else 0.0)
    reason = None if scores["all_correct"] else ("wrong_label" if scores["schema_compliant"] else "schema_violation")
    return {**scores, "reward": round(reward, 8), "failure_reason": reason}


def summarize(predictions, expected, generation_seconds):
    count = len(predictions)
    return {
        "status": "complete" if count == expected else "partial",
        "evaluated": count,
        "expected": expected,
        "counts": {key: sum(row[key] for row in predictions) for key in METRICS},
        "rates": {key: sum(row[key] for row in predictions) / count if count else None for key in METRICS},
        "mean_reward": sum(row["reward"] for row in predictions) / count if count else None,
        "failure_counts": dict(Counter(row["failure_reason"] for row in predictions if row["failure_reason"])),
        "length_limit_count": sum(row["hit_length_limit"] for row in predictions),
        "generation_seconds": generation_seconds,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def load_sample(sample_dir, protocol=PROTOCOL_VERSION):
    """Load a saved sample; `protocol` defaults to Bitext Medium (MASSIVE passes its own)."""
    sample_dir = Path(sample_dir)
    sample = [json.loads(line) for line in (sample_dir / "samples.jsonl").read_text().splitlines()]
    manifest = json.loads((sample_dir / "split.json").read_text())
    digest = hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != manifest["sample_sha256"] or manifest["protocol"] != protocol:
        raise ValueError("Saved samples do not match the fixed baseline protocol")
    if len(sample) != manifest["sample_size"] or [row["source_id"] for row in sample] != manifest["selected_source_ids"]:
        raise ValueError("Saved sample order or count differs from the split manifest")
    return sample, manifest


def load_predictions(path, sample, taxonomy, scorer=None):
    """Resume a checkpoint, re-scoring every saved row with `scorer` (score_output by default)."""
    scorer = scorer or score_output
    if not path.exists():
        return []
    predictions = []
    valid_end = 0
    with path.open("rb") as stream:
        lines = stream.readlines()
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError("Corrupted prediction checkpoint")
            # Only an incomplete final line can result from an interrupted write.
            with path.open("r+b") as stream:
                stream.truncate(valid_end)
            print("Removed an incomplete final checkpoint record.", flush=True)
            break
        if index >= len(sample):
            raise ValueError("Checkpoint contains too many predictions")
        item = sample[index]
        if any(row[key] != item[key] for key in ("source_id", "group_id", "instruction", "target")):
            raise ValueError("Checkpoint does not match the selected sample")
        scores = scorer(row["output"], item["target"], taxonomy)
        if any(row[key] != value for key, value in scores.items()):
            raise ValueError("Checkpoint scores do not match the current scorer")
        predictions.append(row)
        valid_end += len(line)
    if predictions and len(predictions) == len(lines) and not lines[-1].endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return predictions
