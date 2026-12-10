"""Hard v2 for Gemma 4 E2B, Gemma 2 2B (or another hb.MODELS entry): zero-shot, SFT, DPO, GRPO, PPO, and an SFT control.

Hard v2 is defined in yuehengshi/hard_task.py and is imported unchanged, so the prompts, key
names, wording templates, scorer, and the four evaluation sets are exactly those of the
GPT-2 and Qwen2.5-0.5B runs (yuehengshi/README.md):

    A = seen key names, seen wordings        B = seen key names, unseen wordings
    C = held-out key names, seen wordings    D = held-out key names, unseen wordings

Each set rewrites the same 2,687 Bitext validation messages (or the 2,580 test-split messages)
as Hard prompts. The model gets a single user turn through its chat template, as in the Medium
runs, and the strict Hard scorer has the same metrics and reward as the Medium one.

Stages, each resumable and each in its own folder under the output root:

- zero-shot    The base model on A-D.
- sft          LoRA SFT from the base model on the `sft` split (seen key names and seen wordings
               only; held-out names and unseen wordings never appear in training). The best epoch
               is chosen on A[:256].
- grpo / ppo   From the Hard SFT adapter, on the 3,871-row `rl` split with random key names
               (RANDOM_KEY_POOL), with utils/gemma_rl.py unchanged apart from the task.
- dpo          On-policy pairs sampled from the Hard SFT adapter on the same `rl` prompts
               (utils/gemma_dpo.py: no gold targets and no corrupted negatives).
- sft-control  Continued SFT of the Hard SFT adapter on the same `rl` rows and random keys with
               gold targets, so a gain from RL can be separated from training on those rows.
- eval         Any adapter (or the base model) on A-D, validation or test.

DPO, GRPO, and PPO keep their final checkpoint (`select="last"`), as in the GPT-2 and Qwen Hard
runs: A[:256] is the only selection set that uses no held-out names or wordings, and choosing on
it cannot see the transfer to C and D that these runs are about.

From the project root on a CUDA machine with bfloat16 support:

    python -m utils.gemma_hard zero-shot --model e2b
    python -m utils.gemma_hard sft --model e2b --mode full --epochs 1
    python -m utils.gemma_hard grpo --model e2b --sft-dir train/hard/Gemma4_E2B/outputs/gemma4_e2b_hardv2_sft_full_1ep
    python -m utils.gemma_hard eval --model e2b --run-dir <run> --split test --compare-to <sft run>
"""

import argparse
import hashlib
import json
from pathlib import Path

from utils import gemma_baseline as hb
from utils import gemma_dpo as gd
from utils import gemma_rl as rl
from utils import gemma_sft as gs
from utils import massive_baseline as rme
from utils.baseline_utils import METRICS, load_sample, write_json
from utils.data_utils import prepare_or_load_splits, select_stratified_subset
from yuehengshi.hard_task import (
    HARD_V2_PROTOCOL_VERSION, V2_EVAL_SETS, eval_sets, hard_examples_from_rows, score_hard_output,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = HARD_V2_PROTOCOL_VERSION
VERSION = "v2"
DATA_SEED = 42                       # data selection, structure specs, and eval sets (as in yuehengshi/)
SETS = tuple(V2_EVAL_SETS)           # A_seenkeys_seentpl, B_..., C_..., D_...
SELECTION_SET = SETS[0]              # A: the in-distribution set
SPLITS = ("val", "test")
TASK_NAME = "bitext_hardv2"


def output_root(model):
    return ROOT / "train" / "hard" / hb.MODELS[model]["dir"] / "outputs"


def sft_run_name(model, mode, epochs):
    return f"{hb.MODELS[model]['slug']}_hardv2_sft_{mode}_{epochs}ep"


# --------------------------------------------------------------------------- data


def load_bundle(sample_dir=hb.SAMPLE_DIR, csv_path=None):
    """The fixed Bitext validation sample and the leak-free splits (both checked against their hashes)."""
    hb.prepare_sample(sample_dir)
    return prepare_or_load_splits(csv_path=csv_path or hb.download_bitext_csv(), val_sample_dir=sample_dir,
                                  seed=DATA_SEED)


def split_messages(bundle, split):
    """Validation messages, or the test split in the same shape (as yuehengshi/eval_test_hard.py builds it)."""
    if split == "val":
        return bundle["val_samples"]
    if split == "test":
        return [{"source_id": row["source_id"], "group_id": row["group_id"], "instruction": row["instruction"],
                 "target": {"category": row["category"], "intent": row["intent"]}}
                for row in bundle["partitions"]["test"]]
    raise ValueError(f"split must be one of {SPLITS}")


def sample_digest(sample):
    return hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def prepare_eval_sets(bundle, split, sample_root):
    """Write samples.jsonl and split.json for A-D of one split; an existing folder must match exactly."""
    sets = eval_sets(split_messages(bundle, split), bundle["taxonomy"], seed=DATA_SEED, version=VERSION)
    dirs = {}
    for name, samples in sets.items():
        sample_dir = Path(sample_root) / f"hardv2_{split}_{name}"
        digest = sample_digest(samples)
        if (sample_dir / "samples.jsonl").exists() and (sample_dir / "split.json").exists():
            _, manifest = load_sample(sample_dir, protocol=PROTOCOL)
            if manifest["sample_sha256"] != digest:
                raise ValueError(f"{sample_dir} differs from the Hard v2 {name} set rebuilt from the data")
        else:
            keys, unseen = V2_EVAL_SETS[name]
            sample_dir.mkdir(parents=True, exist_ok=True)
            with (sample_dir / "samples.jsonl").open("w", encoding="utf-8") as stream:
                for row in samples:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            write_json(sample_dir / "split.json", {
                "protocol": PROTOCOL, "split": split, "eval_set": name, "key_names": keys,
                "wording_templates": "unseen" if unseen else "seen", "seed": DATA_SEED,
                "source": "yuehengshi/hard_task.py eval_sets(version='v2')",
                "sample_size": len(samples), "taxonomy": bundle["taxonomy"],
                "selected_source_ids": [row["source_id"] for row in samples], "sample_sha256": digest,
            })
        dirs[name] = (sample_dir, digest)
    return dirs


def selection_subset(bundle, size):
    """The first `size` rows of set A on validation: the checkpoint-selection pool."""
    return eval_sets(bundle["val_samples"], bundle["taxonomy"], seed=DATA_SEED, version=VERSION)[SELECTION_SET][:size]


def sft_data(train_split="sft", keys="seen", templates="seen"):
    """A gemma_sft.train build_data hook for Hard v2.

    Rows are chosen as in yuehengshi/train_sft_hard.py: the whole `sft` split in its saved order
    for full runs, the `rl` split in the same order as the RL prompts, and an intent-stratified
    subset for pilot and sanity runs.
    """
    def build(config, bundle):
        taxonomy = bundle["taxonomy"]
        pool = bundle["partitions"][train_split]
        if config.mode == "full":
            rows = pool if train_split == "sft" else select_stratified_subset(pool, len(pool), seed=DATA_SEED)
        else:
            size = config.pilot_size if config.mode == "pilot" else config.sanity_size
            rows = select_stratified_subset(pool, size, seed=DATA_SEED)
        examples = hard_examples_from_rows(rows, taxonomy, seed=DATA_SEED, version=VERSION, keys=keys,
                                           templates=templates)
        sanity = config.mode == "sanity"
        return {
            "train_examples": examples,
            "eval_pool": examples if sanity else selection_subset(bundle, config.val_subset_size),
            "eval_name": "train_sanity" if sanity else "hardv2_A_val_subset",
            "scorer": score_hard_output,
            "run_config": {"task": TASK_NAME, "protocol": PROTOCOL, "train_split": train_split,
                           "train_keys": keys, "train_templates": templates},
        }
    return build


def rl_task(bundle, keys="random", templates="seen", max_prompts=None, val_subset_size=256, select="last"):
    """The `rl` split as Hard v2 prompts, for utils/gemma_rl.py and utils/gemma_dpo.py.

    The prompt order matches yuehengshi/train_grpo_hard.py (`select_stratified_subset` on the `rl`
    split); `max_prompts` takes the same stratified subset as there.
    """
    rl_rows = bundle["partitions"]["rl"]
    rows = select_stratified_subset(rl_rows, max_prompts or len(rl_rows), seed=DATA_SEED)
    pool = hard_examples_from_rows(rows, bundle["taxonomy"], seed=DATA_SEED, version=VERSION, keys=keys,
                                   templates=templates)
    validation = selection_subset(bundle, val_subset_size)
    return gd.Task(
        pool=pool, taxonomy=bundle["taxonomy"], load_validation=lambda: (validation, bundle["taxonomy"]),
        pool_name="bitext_rl", eval_split="hardv2_A_val_subset", scorer=score_hard_output, select=select,
        config={"task": TASK_NAME, "protocol": PROTOCOL, "rl_keys": keys, "rl_templates": templates,
                "select": select},
    )


# --------------------------------------------------------------------------- evaluation


def evaluate_sets(model, out_dir, bundle, adapter_dir=None, split="val", sets=SETS, sample_root=None,
                  batch_size=16, max_examples=None, compare_to=None):
    """Greedy evaluation on A-D with the shared baseline runner and the Hard scorer.

    Writes `<out_dir>/<split>/<set>/` per set and `<out_dir>/<split>/summary.json`. With
    `compare_to` (another run folder evaluated on the same split), the summary adds paired
    fixed/regressed counts and a sign test per set.
    """
    out = Path(out_dir)
    sample_root = Path(sample_root) if sample_root else output_root(model) / "samples"
    dirs = prepare_eval_sets(bundle, split, sample_root)
    model_id, revision = rme.resolve_base(model, adapter_dir)
    summary = {"protocol": PROTOCOL, "split": split, "model_id": model_id, "model_revision": revision,
               "adapter": str(adapter_dir) if adapter_dir else None, "sets": {}}
    for name in sets:
        sample_dir, digest = dirs[name]
        print(f"\n{split} {name}: {out / split / name}", flush=True)
        metrics, predictions = hb.run_baseline(
            out / split / name, sample_dir, model_id=model_id, revision=revision, batch_size=batch_size,
            max_examples=max_examples, adapter_dir=adapter_dir, protocol=PROTOCOL,
            expected_sample_sha256=digest, scorer=score_hard_output,
        )
        record = {"status": metrics["status"], "evaluated": metrics["evaluated"], "rates": metrics["rates"],
                  "mean_reward": metrics["mean_reward"], "failure_counts": metrics["failure_counts"],
                  "length_limit_count": metrics["length_limit_count"]}
        reference = Path(compare_to) / split / name if compare_to else None
        if reference is not None and (reference / "predictions.jsonl").exists() and metrics["status"] == "complete":
            reference_metrics = json.loads((reference / "metrics.json").read_text())
            if reference_metrics["status"] == "complete":
                record["vs_reference"] = {
                    "reference": str(reference),
                    "delta_pp": {key: round(100 * (metrics["rates"][key] - reference_metrics["rates"][key]), 2)
                                 for key in METRICS},
                    "paired": gd.paired_comparison(gd.read_jsonl(reference / "predictions.jsonl"), predictions),
                }
        summary["sets"][name] = record
    write_json(out / split / "summary.json", summary)
    return summary


def print_table(runs, split="val"):
    """All correct per set (schema in parentheses) for {label: run folder}."""
    print(f"{'run':40s} " + " ".join(f"{name[0]:>15s}" for name in SETS))
    for label, folder in runs.items():
        path = Path(folder) / split / "summary.json"
        if not path.exists():
            print(f"{label:40s} n/a")
            continue
        sets = json.loads(path.read_text())["sets"]
        cells = []
        for name in SETS:
            record = sets.get(name)
            if record is None:
                cells.append(f"{'n/a':>15s}")
                continue
            text = f"{100 * record['rates']['all_correct']:.1f} ({100 * record['rates']['schema_compliant']:.1f})"
            cells.append(f"{text:>15s}" if record["status"] == "complete" else f"{text + '*':>15s}")
        print(f"{label:40s} " + " ".join(cells))
    print("* = partial evaluation")


def write_report(runs, path, split="val", title=None):
    """Write the results of {label: run folder} as Markdown (and the raw summaries as JSON) to `path`.

    One table per set, in the layout of the other results files: the metrics, the change in all
    correct against the run's reference (the Hard SFT adapter for post-SFT runs), paired fixed /
    regressed rows with the sign test, and mean reward. Run outputs stay on Drive; this file is the
    summary to copy into the project docs.
    """
    from datetime import date
    path = Path(path)
    summaries = {label: json.loads((Path(folder) / split / "summary.json").read_text())
                 for label, folder in runs.items() if (Path(folder) / split / "summary.json").exists()}
    first = next(iter(summaries.values()), {})
    lines = [f"# {title or 'Hard v2 results'} ({split})", "",
             f"Written {date.today().isoformat()} by `utils.gemma_hard.write_report`. Model "
             f"`{first.get('model_id')}` at `{first.get('model_revision')}`, protocol `{PROTOCOL}`, greedy decoding, "
             "at most 64 new tokens, strict Hard scorer. One training seed (42), so the numbers are preliminary. "
             "Each run's folder holds its `run_config.json`, training history, adapter, per-set `predictions.jsonl`, "
             f"`baseline.csv`, and `{split}/summary.json`.", ""]
    for name in SETS:
        lines += [f"## {name}", "",
                  "| Run | JSON valid | Schema | All correct | Δ all correct | Fixed / regressed | Sign test p | Mean reward |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for label, summary in summaries.items():
            record = summary["sets"].get(name)
            if record is None:
                continue
            rates = record["rates"]
            versus = record.get("vs_reference", {})
            paired = versus.get("paired") or {}
            delta = versus.get("delta_pp", {}).get("all_correct")
            star = "" if record["status"] == "complete" else " (partial)"
            delta = "—" if delta is None else f"{delta:+.2f}"
            fixed = f"{paired['fixed']} / {paired['regressed']}" if paired else "—"
            p_value = f"{paired['sign_test_p']:.2g}" if paired else "—"
            lines.append(
                f"| {label}{star} | {100 * rates['json_valid']:.2f}% | {100 * rates['schema_compliant']:.2f}% | "
                f"{100 * rates['all_correct']:.2f}% | {delta} | {fixed} | {p_value} | {record['mean_reward']:.3f} |")
        lines.append("")
    lines += ["## Runs", "", "| Run | Folder | Training |", "| --- | --- | --- |"]
    for label, folder in runs.items():
        history_path = Path(folder) / "training_history.json"
        training = "—"
        if history_path.exists():
            history = json.loads(history_path.read_text())
            training = history.get("status", "?")
            steps = history.get("steps")
            if isinstance(steps, list) and steps:
                rates = [s["zero_variance_group_rate"] for s in steps if s.get("zero_variance_group_rate") is not None]
                training += f", {steps[-1]['step']} steps"
                if rates:
                    training += f", zero-variance groups {100 * sum(rates) / len(rates):.0f}% on average"
        lines.append(f"| {label} | `{Path(folder).name}` | {training} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    write_json(path.with_suffix(".json"), summaries)
    print(f"Report: {path}")
    return path


# --------------------------------------------------------------------------- stages


def run_zero_shot(model, bundle, root=None, split="val", **eval_kwargs):
    root = Path(root) if root else output_root(model)
    return evaluate_sets(model, root / f"{hb.MODELS[model]['slug']}_hardv2_base", bundle, split=split,
                         sample_root=root / "samples", **eval_kwargs)


def run_sft(model, bundle, sample_dir=hb.SAMPLE_DIR, root=None, mode="full", epochs=1, csv_path=None,
            evaluate=True, eval_batch_size=16, **config_overrides):
    """Hard SFT from the base model; returns the run folder."""
    root = Path(root) if root else output_root(model)
    out = root / sft_run_name(model, mode, epochs)
    config = gs.SFTConfig.for_model(model, mode=mode, epochs=epochs, **config_overrides)
    gs.train(config, out, sample_dir, csv_path=csv_path or hb.download_bitext_csv(), build_data=sft_data())
    if evaluate and mode != "sanity":
        evaluate_sets(model, out, bundle, adapter_dir=out / "best_adapter", sample_root=root / "samples",
                      batch_size=eval_batch_size)
    return out


def run_sft_control(model, bundle, sft_dir, sample_dir=hb.SAMPLE_DIR, root=None, epochs=1, learning_rate=1e-5,
                    keys="random", templates="seen", csv_path=None, evaluate=True, eval_batch_size=16,
                    **config_overrides):
    """Continued SFT of the Hard SFT adapter on the `rl` rows with the RL key names and gold targets."""
    root = Path(root) if root else output_root(model)
    sft_dir = Path(sft_dir)
    out = root / "sft_control" / sft_dir.name / (
        f"{hb.MODELS[model]['slug']}_sftctrl_{keys}keys_lr{learning_rate:g}_{epochs}ep")
    config = gs.SFTConfig.for_model(model, mode="full", epochs=epochs, learning_rate=learning_rate,
                                    **config_overrides)
    gs.train(config, out, sample_dir, csv_path=csv_path or hb.download_bitext_csv(),
             build_data=sft_data(train_split="rl", keys=keys, templates=templates),
             init_adapter=sft_dir / "best_adapter")
    if evaluate:
        evaluate_sets(model, out, bundle, adapter_dir=out / "best_adapter", sample_root=root / "samples",
                      batch_size=eval_batch_size, compare_to=sft_dir)
    return out


def run_rl(config, bundle, sft_dir, root=None, keys="random", templates="seen", select="last", evaluate=True):
    """GRPO or PPO from the Hard SFT adapter (config: a gemma_rl.RLConfig)."""
    root = Path(root) if root else output_root(config.model)
    sft_dir = Path(sft_dir)
    task = rl_task(bundle, keys, templates, config.max_prompts, config.val_subset_size, select)
    suffix = "" if keys == "random" else f"_{keys}keys"
    out = root / config.method / sft_dir.name / (config.run_name() + suffix)
    rl.train(config, sft_dir / "best_adapter", out, task=task)
    if evaluate and not (config.max_prompts or config.max_steps):
        evaluate_sets(config.model, out, bundle, adapter_dir=out / "best_adapter", sample_root=root / "samples",
                      batch_size=config.eval_batch_size, compare_to=sft_dir)
    return out


def run_dpo(config, bundle, sft_dir, root=None, keys="random", templates="seen", select="last", evaluate=True):
    """On-policy DPO from the Hard SFT adapter on the `rl` prompts (config: a gemma_dpo.DPOConfig)."""
    root = Path(root) if root else output_root(config.model)
    sft_dir = Path(sft_dir)
    task = rl_task(bundle, keys, templates, config.max_prompts, config.val_subset_size, select)
    suffix = "" if keys == "random" else f"_{keys}keys"
    method_root = root / "dpo" / sft_dir.name
    candidates_dir = method_root / (config.candidates_name() + suffix)
    out = method_root / (config.run_name() + suffix)
    gd.sample_candidates(config, sft_dir / "best_adapter", candidates_dir, task=task)
    gd.build_pairs(candidates_dir)
    gd.train(config, sft_dir / "best_adapter", candidates_dir, out, task=task)
    if evaluate and not config.max_prompts:
        evaluate_sets(config.model, out, bundle, adapter_dir=out / "best_adapter", sample_root=root / "samples",
                      batch_size=config.eval_batch_size, compare_to=sft_dir)
    return out


# --------------------------------------------------------------------------- CLI


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("zero-shot", "sft", "sft-control", "grpo", "ppo", "dpo", "eval"))
    parser.add_argument("--model", choices=sorted(hb.MODELS), default="e2b")
    parser.add_argument("--root", type=Path, help="Output root (default train/hard/<model dir>/outputs)")
    parser.add_argument("--sample-dir", type=Path, default=hb.SAMPLE_DIR, help="Bitext validation sample")
    parser.add_argument("--sft-dir", type=Path, help="Hard SFT run folder (for sft-control, grpo, ppo, dpo)")
    parser.add_argument("--run-dir", type=Path, help="eval: run folder with best_adapter/ (omit for the base model)")
    parser.add_argument("--compare-to", type=Path, help="eval: run folder to compare with row by row")
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--mode", choices=("sanity", "pilot", "full"), default="full")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--keys", choices=("random", "seen"), default="random", help="key names in RL prompts")
    parser.add_argument("--max-prompts", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--max-examples", type=int, help="eval: rows per set, for a smoke test")
    args = parser.parse_args()

    bundle = load_bundle(args.sample_dir)
    root = args.root or output_root(args.model)
    if args.stage == "zero-shot":
        run_zero_shot(args.model, bundle, root, args.split, batch_size=args.eval_batch_size,
                      max_examples=args.max_examples)
    elif args.stage == "sft":
        run_sft(args.model, bundle, args.sample_dir, root, args.mode, args.epochs or 1,
                eval_batch_size=args.eval_batch_size, learning_rate=args.lr or 1e-4, batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps, gradient_checkpointing=args.gradient_checkpointing)
    elif args.stage == "sft-control":
        run_sft_control(args.model, bundle, args.sft_dir, args.sample_dir, root, args.epochs or 1,
                        args.lr or 1e-5, args.keys, eval_batch_size=args.eval_batch_size, batch_size=args.batch_size,
                        grad_accum_steps=args.grad_accum_steps, gradient_checkpointing=args.gradient_checkpointing)
    elif args.stage in ("grpo", "ppo"):
        config = rl.RLConfig(method=args.stage, model=args.model, max_prompts=args.max_prompts,
                             max_steps=args.max_steps, learning_rate=args.lr or 1e-5, epochs=args.epochs or 1,
                             micro_batch_size=args.micro_batch_size, eval_every=50,
                             gradient_checkpointing=args.gradient_checkpointing,
                             eval_batch_size=args.eval_batch_size)
        run_rl(config, bundle, args.sft_dir, root, args.keys)
    elif args.stage == "dpo":
        config = gd.DPOConfig(model=args.model, max_prompts=args.max_prompts, learning_rate=args.lr or 1e-5,
                              epochs=args.epochs or 2, gradient_checkpointing=args.gradient_checkpointing,
                              eval_batch_size=args.eval_batch_size)
        run_dpo(config, bundle, args.sft_dir, root, args.keys)
    else:
        run_dir = args.run_dir or root / f"{hb.MODELS[args.model]['slug']}_hardv2_base"
        adapter = args.run_dir / "best_adapter" if args.run_dir else None
        evaluate_sets(args.model, run_dir, bundle, adapter_dir=adapter, split=args.split,
                      sample_root=root / "samples", batch_size=args.eval_batch_size,
                      max_examples=args.max_examples, compare_to=args.compare_to)


if __name__ == "__main__":
    main()
