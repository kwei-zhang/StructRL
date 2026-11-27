"""MASSIVE (en-US) as a second Medium-protocol dataset.

The task is the Bitext Medium task with a different label set: the prompt builder and
strict scorer from utils.baseline_utils are reused unchanged, MASSIVE `scenario` takes
the place of Bitext `category`, and `utt` is the message. Every MASSIVE intent belongs to
exactly one scenario, so the category-intent mapping has the same shape as Bitext's.

The Hugging Face repo only ships a loading script, which current `datasets` releases no
longer run, so the official 1.1 tarball is downloaded directly and pinned by hash.
"""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import tarfile
import unicodedata
import urllib.request

from utils.baseline_utils import build_prompt, load_sample, write_json

DATASET_ID = "AmazonScience/massive"
DATASET_VERSION = "1.1"
# The HF repo revision whose loading script points at this tarball (checked on 2026-11-24).
HF_REFERENCE_REVISION = "ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740"
TARBALL_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
TARBALL_SHA256 = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
LOCALE = "en-US"
MEMBER = f"{DATASET_VERSION}/data/{LOCALE}.jsonl"
PROTOCOL_VERSION = "massive-en-medium-zero-shot-v1"
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data/raw/massive"
MANIFEST_PATH = ROOT / "data/splits/massive_en_v1/manifest.json"
# MASSIVE's own partitions; "dev" is the validation split.
SPLITS = ("dev", "test")
# MASSIVE train is split by normalized message group, stratified by intent, into these pools.
# There is no MASSIVE SFT: DPO, GRPO, and PPO all start from the Bitext SFT adapter and share the
# one "train" pool, so the arms see the same prompts. Take a prefix for a smaller run.
POOL_WEIGHTS = (("train", 1.0),)
POOLS = tuple(name for name, _ in POOL_WEIGHTS)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def download_tarball(cache_dir=CACHE_DIR):
    """Download the pinned 1.1 tarball once and verify its hash."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "amazon-massive-dataset-1.1.tar.gz"
    if not path.exists():
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(TARBALL_URL, partial)
        partial.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TARBALL_SHA256:
        raise ValueError(f"MASSIVE tarball hash {digest} differs from the pinned {TARBALL_SHA256}")
    return path


def read_locale(tarball_path):
    """Read only the en-US member; nothing is extracted to disk."""
    with tarfile.open(tarball_path, "r:gz") as archive:
        stream = archive.extractfile(MEMBER)
        if stream is None:
            raise ValueError(f"{MEMBER} is missing from the tarball")
        return [json.loads(line) for line in stream.read().decode("utf-8").splitlines() if line.strip()]


def load_rows(tarball_path):
    """Return rows with Bitext-style fields and the scenario -> intents taxonomy."""
    rows, taxonomy, intent_scenario = [], defaultdict(set), {}
    for record in read_locale(tarball_path):
        message, scenario, intent = record["utt"], record["scenario"], record["intent"]
        if not all(isinstance(value, str) and value.strip() for value in (message, scenario, intent)):
            raise ValueError(f"Missing message or label in MASSIVE id {record['id']}")
        if intent_scenario.setdefault(intent, scenario) != scenario:
            raise ValueError(f"Conflicting scenario mapping for {intent}")
        rows.append({
            "source_id": int(record["id"]), "partition": record["partition"],
            "instruction": message, "category": scenario, "intent": intent,
            "group_id": hashlib.sha256(normalize(message).encode()).hexdigest(),
        })
        taxonomy[scenario].add(intent)
    return rows, {key: sorted(values) for key, values in sorted(taxonomy.items())}


def build_split(rows, taxonomy, partition):
    """All rows of one partition, shuffled with the fixed seed so any prefix is representative."""
    selected = sorted((row for row in rows if row["partition"] == partition), key=lambda row: row["source_id"])
    random.Random(SEED).shuffle(selected)
    return [
        {"source_id": row["source_id"], "group_id": row["group_id"], "instruction": row["instruction"],
         "prompt": build_prompt(row["instruction"], taxonomy),
         "target": {"category": row["category"], "intent": row["intent"]}}
        for row in selected
    ]


def build_pools(rows, seed=SEED):
    """Split MASSIVE train into POOL_WEIGHTS pools by message group, stratified by intent.

    Train rows sharing a normalized message with dev or test are dropped, and so are groups
    whose copies carry different intents, since they would get contradictory rewards.
    """
    held_out = {row["group_id"] for row in rows if row["partition"] in SPLITS}
    groups = defaultdict(list)
    for row in rows:
        if row["partition"] == "train" and row["group_id"] not in held_out:
            groups[row["group_id"]].append(row)
    conflicting = sorted(gid for gid, members in groups.items() if len({m["intent"] for m in members}) > 1)
    strata = defaultdict(list)
    for gid in sorted(groups):
        if gid not in conflicting:
            members = sorted(groups[gid], key=lambda row: row["source_id"])
            strata[members[0]["intent"]].append(members)
    total = sum(weight for _, weight in POOL_WEIGHTS)
    pools = {name: [] for name in POOLS}
    rng = random.Random(seed)
    for intent in sorted(strata):
        intent_groups = strata[intent]
        rng.shuffle(intent_groups)
        raw = {name: len(intent_groups) * weight / total for name, weight in POOL_WEIGHTS}
        quotas = {name: math.floor(raw[name]) for name in POOLS}
        ranked = sorted(POOLS, key=lambda name: (-(raw[name] - quotas[name]), POOLS.index(name)))
        for name in ranked[:len(intent_groups) - sum(quotas.values())]:
            quotas[name] += 1
        cursor = 0
        for name in POOLS:
            for members in intent_groups[cursor:cursor + quotas[name]]:
                pools[name].extend(members)
            cursor += quotas[name]
    for name in POOLS:
        pools[name].sort(key=lambda row: row["source_id"])
        rng.shuffle(pools[name])
    seen = set()
    for name in POOLS:
        current = {row["group_id"] for row in pools[name]}
        if current & (seen | held_out):
            raise AssertionError(f"Pool {name} shares a message group with another split")
        seen |= current
    excluded = sorted(row["source_id"] for row in rows if row["partition"] == "train" and row["group_id"] in held_out)
    dropped = sorted(row["source_id"] for gid in conflicting for row in groups[gid])
    return pools, excluded, dropped


def format_example(row, taxonomy):
    """A training example in the same shape as the evaluation samples, plus the target JSON string."""
    target = {"category": row["category"], "intent": row["intent"]}
    return {"source_id": row["source_id"], "group_id": row["group_id"], "instruction": row["instruction"],
            "prompt": build_prompt(row["instruction"], taxonomy), "target": target,
            "target_json": json.dumps(target, ensure_ascii=False, separators=(",", ":"))}


def load_pool(name, cache_dir=CACHE_DIR):
    """Rebuild one training pool from the tarball and check it against the tracked manifest."""
    if name not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}")
    expected = tracked_manifest()
    if expected is None or "pools" not in expected:
        raise FileNotFoundError(f"{MANIFEST_PATH} has no training pools")
    rows, taxonomy = load_rows(download_tarball(cache_dir))
    pools, _, _ = build_pools(rows)
    ids = [row["source_id"] for row in pools[name]]
    if ids != expected["pools"][name]["source_ids"]:
        raise ValueError(f"Rebuilt MASSIVE pool {name} differs from the tracked manifest")
    return [format_example(row, taxonomy) for row in pools[name]], taxonomy


def sample_digest(sample):
    return hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def tracked_manifest():
    return json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else None


def prepare_split(sample_dir, partition="dev", cache_dir=CACHE_DIR):
    """Write samples.jsonl and split.json for a MASSIVE partition and check them against the tracked manifest."""
    if partition not in SPLITS:
        raise ValueError(f"partition must be one of {SPLITS}")
    sample_dir = Path(sample_dir)
    expected = tracked_manifest()
    expected_sha = expected["splits"][partition]["sample_sha256"] if expected else None
    if (sample_dir / "samples.jsonl").exists() and (sample_dir / "split.json").exists():
        sample, manifest = load_sample(sample_dir, protocol=PROTOCOL_VERSION)
        if expected_sha and manifest["sample_sha256"] != expected_sha:
            raise ValueError("Existing MASSIVE sample differs from the tracked manifest")
        return sample, manifest
    tarball = download_tarball(cache_dir)
    rows, taxonomy = load_rows(tarball)
    sample = build_split(rows, taxonomy, partition)
    digest = sample_digest(sample)
    if expected_sha and digest != expected_sha:
        raise ValueError("Rebuilt MASSIVE sample differs from the tracked manifest")
    manifest = {
        "dataset_id": DATASET_ID, "dataset_version": DATASET_VERSION,
        "hf_reference_revision": HF_REFERENCE_REVISION, "tarball_sha256": TARBALL_SHA256,
        "locale": LOCALE, "partition": partition, "seed": SEED, "protocol": PROTOCOL_VERSION,
        "field_mapping": {"instruction": "utt", "category": "scenario", "intent": "intent"},
        "sample_size": len(sample), "taxonomy": taxonomy,
        "sample_intent_counts": dict(sorted(Counter(row["target"]["intent"] for row in sample).items())),
        "selected_source_ids": [row["source_id"] for row in sample],
        "sample_sha256": digest,
    }
    sample_dir.mkdir(parents=True, exist_ok=True)
    with (sample_dir / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for row in sample:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(sample_dir / "split.json", manifest)
    return load_sample(sample_dir, protocol=PROTOCOL_VERSION)


def build_manifest(cache_dir=CACHE_DIR):
    """Summary tracked in git: split hashes, taxonomy, and the training pools."""
    rows, taxonomy = load_rows(download_tarball(cache_dir))
    pools, excluded, dropped = build_pools(rows)
    return {
        "dataset_id": DATASET_ID, "dataset_version": DATASET_VERSION,
        "hf_reference_revision": HF_REFERENCE_REVISION, "tarball_url": TARBALL_URL,
        "tarball_sha256": TARBALL_SHA256, "locale": LOCALE, "protocol": PROTOCOL_VERSION, "seed": SEED,
        "field_mapping": {"instruction": "utt", "category": "scenario", "intent": "intent"},
        "taxonomy": taxonomy,
        "partition_rows": dict(sorted(Counter(row["partition"] for row in rows).items())),
        "splits": {
            partition: {"size": len(sample), "sample_sha256": sample_digest(sample)}
            for partition in SPLITS for sample in [build_split(rows, taxonomy, partition)]
        },
        "train_rows_sharing_dev_or_test_message": excluded,
        "train_rows_with_conflicting_intents": dropped,
        "pool_weights": dict(POOL_WEIGHTS),
        "pools": {
            name: {"size": len(members), "groups": len({row["group_id"] for row in members}),
                   "intent_counts": dict(sorted(Counter(row["intent"] for row in members).items())),
                   "source_ids": [row["source_id"] for row in members]}
            for name, members in pools.items()
        },
        "grouping": "NFKC + casefold + whitespace normalization; semantic near-duplicates not detected",
    }


if __name__ == "__main__":
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json(MANIFEST_PATH, build_manifest())
    print(f"Wrote {MANIFEST_PATH}")
