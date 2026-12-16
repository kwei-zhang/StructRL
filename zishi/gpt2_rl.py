"""GPT-2 DPO, PPO and an SFT control from a GPT-2 LoRA SFT adapter, on Bitext or on MASSIVE, resumable on Colab.

All methods start from the same SFT adapter (the Bitext SFT with the `train/sft/GPT2` settings; on MASSIVE,
continued by a small MASSIVE warm-up SFT) and are scored like every run of their task: greedy decoding, at
most 64 new tokens, the strict scorer.

MASSIVE warm-up SFT (`ensure_massive_sft`), one of:

- `size`        N train messages stratified by intent (1,080 by default, the size of the Bitext pilot);
- `per_intent`  N train messages per intent, chosen exactly as Yueheng's `yuehengshi/massive_task.warmup_split`
                (10 per intent -> 594 rows; with seed 42 the same rows as his runs); messages with the same
                text (`group_id`) as a warm-up message also leave the DPO / PPO pool, as in his runs.

Tasks (`bitext_task`, `massive_task`):

- Bitext   DPO prompts: every distinct `preference` message; PPO prompts: the 3,871 `rl` rows. Scored on the
           2,687 validation messages. The reference is the SFT run's own validation predictions.
- MASSIVE  As the Gemma MASSIVE runs: DPO and PPO share the 11,473-message `train` pool, the SFT adapter is
           scored on the 2,033 dev messages first (the reference), and every run is scored on dev. PPO keeps
           the checkpoint with the best dev[:256] score, as the Gemma GRPO and PPO runs did.

Methods:

- DPO   On-policy pairs: 8 samples per prompt from the frozen SFT adapter (temperature 1, the PPO sampler),
        best vs worst by the strict reward, prompts without a reward difference dropped; then DPO
        (utils/dpo_utils.train_dpo) against the frozen SFT adapter. No gold answers are used. As the Gemma
        MASSIVE DPO (utils/gemma_dpo.py): linear lr warm-up over 10% of the updates then cosine decay, and on
        MASSIVE the epoch with the best dev[:256] score (all correct + 1e-4 x mean reward) is kept.
- SFT control  (`run_sft_control`) LoRA SFT on the gold answers of the same pool DPO and PPO train on, from
        the same adapter: what the pool gives without RL. Its adapter can start DPO or PPO in turn
        ("SFT then PPO"), on the same pool.
- PPO   Yueheng's GPT-2 PPO (yuehengshi/ppo_utils.py, which takes GAE, the value head and the targets from
        utils/gemma_rl.py unchanged): 8 prompts x 8 samples per step, a learned value head, 2 clipped updates
        per step, 20 critic warm-up steps, per-token KL penalty against the frozen SFT adapter. Checkpoints
        every `save_every` steps.

Every run writes its config, training log, adapter, predictions on the evaluation set (`eval/`), and a
`summary.json` with the change against the SFT adapter (fixed / regressed rows and a sign test).
`write_report` collects the finished runs of one task into a Markdown file.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import torch

from utils import massive_baseline as rme
from utils import massive_utils as mu
from utils import sft_utils as su
from utils.baseline_utils import METRICS, score_output, write_json
from utils.data_utils import format_sft_example, prepare_or_load_splits, select_stratified_subset
from utils.dpo_utils import select_preference_pair, train_dpo
from utils.gemma_baseline import download_bitext_csv, prepare_sample
from utils.gemma_dpo import paired_comparison, read_jsonl
from utils.gemma_rl import make_value_head
from yuehengshi.grpo_utils import group_advantages, rollout
from yuehengshi.ppo_utils import ppo_rollout_targets, ppo_update

MAX_NEW_TOKENS = 64
# train/sft/GPT2/run_sft.ipynb, so a Colab SFT run matches the local pilot and full runs.
SFT_SETTINGS = dict(seed=42, pilot_size=1080, epochs=3, batch_size=8, grad_accum_steps=2, eval_batch_size=32,
                    learning_rate=2e-4, lora_r=8, lora_alpha=16, lora_dropout=0.05)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_config(path, config):
    """Write the run config, or require that an existing run used the same one."""
    path = Path(path)
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError(f"{path.parent} was started with different settings; use a new run folder")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, config)


def adapter_sha(sft_dir):
    return sha256_file(Path(sft_dir) / "best_adapter" / "adapter_model.safetensors")


# --------------------------------------------------------------------------- data and SFT


def load_data(sample_dir, csv_path=None, seed=42):
    """The fixed Bitext validation sample (rebuilt or verified) and the leak-free Bitext splits."""
    csv_path = Path(csv_path) if csv_path else download_bitext_csv()
    prepare_sample(sample_dir, csv_path)
    return prepare_or_load_splits(csv_path=csv_path, val_sample_dir=sample_dir, seed=seed), csv_path


def ensure_sft(out_dir, mode, sample_dir, csv_path):
    """Reuse a finished GPT-2 Bitext SFT run in `out_dir`, or train one with the train/sft/GPT2 settings."""
    out = Path(out_dir)
    needed = (out / "summary.json", out / "metrics.json", out / "predictions.jsonl",
              out / "best_adapter" / "adapter_model.safetensors")
    if all(path.exists() for path in needed):
        print(f"SFT run found: {out}", flush=True)
        return json.loads((out / "summary.json").read_text())
    config = su.SFTConfig(mode=mode, device="auto", local_files_only=False, **SFT_SETTINGS)
    return su.run_sft_experiment(config, out, csv_path=csv_path, val_sample_dir=sample_dir)["summary"]


def load_adapter(adapter_dir, device, trainable=False):
    return su.load_saved_lora_model(adapter_dir, local_files_only=False, device=device, is_trainable=trainable)


# --------------------------------------------------------------------------- tasks


@dataclass
class Task:
    name: str                       # "bitext" or "massive"; part of every run folder
    taxonomy: dict
    eval_samples: list              # the evaluation set (Bitext validation or MASSIVE dev)
    eval_split: str
    dpo_examples: Callable          # max_prompts -> formatted examples
    ppo_examples: Callable          # max_prompts -> formatted examples, in training order
    reference_dir: Path             # the SFT adapter's predictions.jsonl and metrics.json on eval_samples
    select: str = "last"            # PPO checkpoint / DPO epoch: "last", or "best" on eval_samples[:val_subset_size]
    pool_note: str = ""


def bitext_task(bundle, sft_dir):
    taxonomy = bundle["taxonomy"]

    def dpo_examples(max_prompts=None, seed=42):
        unique = {}
        for row in bundle["partitions"]["preference"]:
            unique.setdefault(row["group_id"], row)
        rows = list(unique.values())
        rows = select_stratified_subset(rows, max_prompts, seed=seed) if max_prompts else rows
        return [format_sft_example(row, taxonomy) for row in rows]

    def ppo_examples(max_prompts=None, seed=42):
        rows = bundle["partitions"]["rl"]
        rows = select_stratified_subset(rows, max_prompts or len(rows), seed=seed)
        return [format_sft_example(row, taxonomy) for row in rows]

    return Task("bitext", taxonomy, bundle["val_samples"], "bitext_validation", dpo_examples, ppo_examples,
                Path(sft_dir), "last", "DPO: distinct `preference` messages; PPO: `rl` rows")


def massive_task(sft_dir, root, sample_root):
    """MASSIVE en-US: the shared `train` pool for DPO and PPO and the dev split for evaluation.

    When `sft_dir` is a MASSIVE SFT run (`ensure_massive_sft`, or an SFT control from one), the warm-up SFT
    messages leave the pool, and so do messages with the same text when the run lists their `group_id`s.
    """
    dev, manifest = mu.prepare_split(rme.sample_dir_for("dev", sample_root), "dev")
    pool, taxonomy = mu.load_pool("train")
    total = len(pool)
    if taxonomy != manifest["taxonomy"]:
        raise ValueError("MASSIVE train pool and dev split disagree on the labels")
    config_path = Path(sft_dir) / "run_config.json"
    run_config = json.loads(config_path.read_text()) if config_path.exists() else {}
    used = set(run_config.get("massive_train_source_ids", []))
    groups = set(run_config.get("massive_excluded_group_ids", []))
    pool = [ex for ex in pool if ex["source_id"] not in used and ex["group_id"] not in groups]
    # DPO's sampling_config.json records this note, so the wording for the existing runs must not change.
    if groups:
        note = (f"DPO, PPO and the SFT control: the MASSIVE `train` pool without the {len(used):,} warm-up SFT "
                f"messages and messages with the same text ({len(pool):,} of {total:,} left)")
    elif used:
        note = f"DPO and PPO: the MASSIVE `train` pool without the {len(used):,} MASSIVE SFT messages ({len(pool):,} left)"
    else:
        note = "DPO and PPO: the MASSIVE `train` pool"

    def dpo_examples(max_prompts=None, seed=42):
        return pool[:max_prompts] if max_prompts else list(pool)   # as gemma_dpo.load_prompts

    def ppo_examples(max_prompts=None, seed=42):
        prompts = pool[:max_prompts] if max_prompts else list(pool)
        # The first-epoch order of utils/gemma_rl.py, so GPT-2 sees the prompts in the Gemma runs' order.
        order = torch.randperm(len(prompts), generator=torch.Generator().manual_seed(seed)).tolist()
        return [prompts[i] for i in order]

    reference = Path(root) / "sft_eval" / Path(sft_dir).name / "massive_dev"
    return Task("massive", taxonomy, dev, "massive_dev", dpo_examples, ppo_examples, reference, "best", note)


def massive_sft_examples(pool, size, seed=42):
    """`size` MASSIVE training messages, stratified by intent, with targets written like the Bitext SFT targets."""
    rows = select_stratified_subset([{**ex, "intent": ex["target"]["intent"]} for ex in pool], size, seed=seed)
    return [bitext_style({key: value for key, value in row.items() if key != "intent"}) for row in rows]


def warmup_per_intent(pool, per_intent, seed=42):
    """`per_intent` pool rows per intent (all rows of rarer intents).

    The same rule, order and random stream as Yueheng's `yuehengshi/massive_task.warmup_split`, so the same seed
    gives the same rows as his warm-up runs.
    """
    by_intent = defaultdict(list)
    for ex in sorted(pool, key=lambda ex: ex["source_id"]):
        by_intent[ex["target"]["intent"]].append(ex)
    rng = random.Random(seed)
    warmup = []
    for intent in sorted(by_intent):
        rows = by_intent[intent][:]
        rng.shuffle(rows)
        warmup.extend(rows[:per_intent])
    return warmup


def bitext_style(example):
    """Target JSON with `json.dumps` default spacing, the format of the Bitext SFT targets GPT-2 learned."""
    return {**example, "target_json": json.dumps(example["target"], ensure_ascii=False)}


def ensure_massive_sft(bitext_sft_dir, root, sample_root, size=1080, seed=42, per_intent=None):
    """Continue the GPT-2 Bitext SFT adapter on a few MASSIVE messages (the Bitext pilot settings); reused if done.

    `per_intent=N` takes N messages per intent (Yueheng's warm-up; folder `..._massive_pi<N>`) instead of `size`
    messages stratified by intent (folder `..._massive_n<size>`). The epoch with the best MASSIVE dev[:256] all
    correct is kept. `massive_task` removes the run's `massive_train_source_ids` (and, for `per_intent`, every
    message whose text matches one of them: `massive_excluded_group_ids`) from the DPO, PPO and control pool.
    """
    tag = f"pi{per_intent}" if per_intent else f"n{size}"
    out = Path(root) / "sft" / f"{Path(bitext_sft_dir).name}_massive_{tag}"
    if (out / "training_history.json").exists() and (out / "best_adapter" / "adapter_model.safetensors").exists():
        print(f"MASSIVE SFT run found: {out}", flush=True)
        return out
    dev, manifest = mu.prepare_split(rme.sample_dir_for("dev", sample_root), "dev")
    pool, taxonomy = mu.load_pool("train")
    examples = ([bitext_style(ex) for ex in warmup_per_intent(pool, per_intent, seed)] if per_intent
                else massive_sft_examples(pool, size, seed))
    # MASSIVE prompts are ~470 GPT-2 tokens, so 4 x 4 instead of the Bitext 8 x 2 (the same 16 rows per update).
    config = su.SFTConfig(mode="pilot", device="auto", local_files_only=False,
                          **{**SFT_SETTINGS, "seed": seed, "batch_size": 4, "grad_accum_steps": 4})
    run_config = {
        "start": "GPT-2 Bitext SFT adapter", "bitext_sft_dir": Path(bitext_sft_dir).name,
        "bitext_sft_adapter_sha256": adapter_sha(bitext_sft_dir), "size": len(examples), "config": asdict(config),
        "selection": "dev[:256] all correct after each epoch", "target_format": "json.dumps defaults, as Bitext SFT",
        "massive_train_source_ids": [ex["source_id"] for ex in examples]}
    if per_intent:
        run_config |= {"per_intent": per_intent, "rule": "yuehengshi/massive_task.warmup_split",
                       "massive_excluded_group_ids": sorted({ex["group_id"] for ex in examples})}
    check_config(out / "run_config.json", run_config)
    device = su.resolve_device()
    su.set_seed(seed)
    tokenizer = su.load_tokenizer(local_files_only=False)
    model = load_adapter(Path(bitext_sft_dir) / "best_adapter", device, trainable=True)
    print(f"MASSIVE warm-up SFT: {len(examples)} messages, {config.epochs} epochs, lr {config.learning_rate}, from "
          f"{Path(bitext_sft_dir).name} | device {device}", flush=True)
    info = su.train_lora_sft(model, tokenizer, examples, dev[:256], taxonomy, config, device, out / "best_adapter")
    write_json(out / "training_history.json", info)
    print(f"Best epoch {info['best_epoch']}: dev[:256] all correct "
          f"{info['history'][info['best_epoch'] - 1]['rates']['all_correct']:.1%}", flush=True)
    del model
    return out


def ensure_reference(task, sft_dir, batch_size=32):
    """Score the SFT adapter on the task's evaluation set once (Bitext: the SFT run already did)."""
    out = Path(task.reference_dir)
    metrics_path = out / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        if metrics["status"] == "complete" and metrics["evaluated"] == len(task.eval_samples):
            return metrics
    if task.name == "bitext":
        raise FileNotFoundError(f"{out} has no complete validation predictions; rerun ensure_sft")
    device = su.resolve_device()
    tokenizer = su.load_tokenizer(local_files_only=False)
    model = load_adapter(Path(sft_dir) / "best_adapter", device)
    print(f"Scoring the SFT adapter on {task.eval_split} ({len(task.eval_samples)} messages)...", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run_config.json", {"sft_adapter_sha256": adapter_sha(sft_dir), "split": task.eval_split})
    metrics, _ = su.generate_and_score(model, tokenizer, task.eval_samples, task.taxonomy, device,
                                       batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS, output_dir=out,
                                       csv_filename="baseline.csv")
    del model
    return metrics


# --------------------------------------------------------------------------- evaluation


def evaluate(model, tokenizer, task, out_dir, batch_size=32):
    """Full evaluation set (greedy, strict scorer) and the change against the SFT adapter's predictions."""
    metrics, predictions = su.generate_and_score(
        model, tokenizer, task.eval_samples, task.taxonomy, model.device, batch_size=batch_size,
        max_new_tokens=MAX_NEW_TOKENS, output_dir=out_dir, csv_filename="baseline.csv")
    reference = Path(task.reference_dir)
    sft_metrics = json.loads((reference / "metrics.json").read_text())
    versus = {"delta_pp": {key: round(100 * (metrics["rates"][key] - sft_metrics["rates"][key]), 2)
                           for key in METRICS},
              "paired": paired_comparison(read_jsonl(reference / "predictions.jsonl"), predictions)}
    return metrics, versus


def subset_eval(model, tokenizer, task, size, batch_size):
    metrics, _ = su.generate_and_score(model, tokenizer, task.eval_samples[:size], task.taxonomy, model.device,
                                       batch_size=batch_size, max_new_tokens=MAX_NEW_TOKENS)
    return {"all_correct": metrics["rates"]["all_correct"], "schema_compliant": metrics["rates"]["schema_compliant"],
            "mean_reward": metrics["mean_reward"]}


def finish(run_dir, method, task, config, sft_dir, metrics, versus, extra):
    summary = {"status": "complete", "method": method, "task": task.name, "eval_split": task.eval_split,
               "config": config, "sft_dir": str(sft_dir),
               "evaluation": {"rates": metrics["rates"], "mean_reward": metrics["mean_reward"],
                              "failure_counts": metrics["failure_counts"],
                              "length_limit_count": metrics["length_limit_count"]},
               "vs_sft": versus, **extra}
    write_json(Path(run_dir) / "summary.json", summary)
    rates, paired = metrics["rates"], versus["paired"]
    print(f"{method.upper()} on {task.eval_split}: all correct {rates['all_correct']:.2%} "
          f"({versus['delta_pp']['all_correct']:+.2f} pp vs SFT) | fixed {paired['fixed']} / regressed "
          f"{paired['regressed']} (p={paired['sign_test_p']:.2g})", flush=True)
    return summary


def completed(run_dir):
    path = Path(run_dir) / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    return summary if summary.get("status") == "complete" else None


def run_root(root, task, method, sft_dir):
    return Path(root) / task.name / method / Path(sft_dir).name


# --------------------------------------------------------------------------- SFT control


@dataclass
class SFTControlConfig:
    seed: int = 42
    max_prompts: int | None = None   # None: the whole DPO / PPO pool of the task; an int: its prefix, as DPO
    learning_rate: float = 2e-4      # the SFT rate; Yueheng's controls used 2e-4 and 1e-5 (the RL rate)
    epochs: int = 1                  # one pass over the pool, as DPO's sampling and PPO
    batch_size: int = 4              # rows per micro-batch (MASSIVE prompts are long; 4 fits a T4)
    grad_accum_steps: int = 4        # 16 rows per update, as the MASSIVE SFT
    eval_batch_size: int = 32

    def run_name(self, sft_dir):
        # The start's name is part of the folder name, so the control can itself start DPO or PPO without two
        # starts sharing a folder name.
        suffix = f"_n{self.max_prompts}" if self.max_prompts else ""
        return f"{Path(sft_dir).name}_ctrl_lr{self.learning_rate:g}_{self.epochs}ep{suffix}"


def run_sft_control(config, sft_dir, root, task):
    """LoRA SFT on the gold answers of the DPO / PPO pool, from the same adapter; then the full evaluation set.

    The control answers: what do the same messages give with plain SFT instead of RL? A finished run is skipped;
    an interrupted one trains again from the start adapter (SFT keeps no mid-epoch checkpoint). The adapter is
    saved as `best_adapter/` (the epoch with the best dev[:256] all correct), so the run folder can be passed as
    `sft_dir` to start DPO or PPO from it; it carries the start's pool exclusions, so they train on the same pool.
    """
    run_dir = run_root(root, task, "sft_control", sft_dir) / config.run_name(sft_dir)
    if completed(run_dir):
        print(f"SFT control already complete: {run_dir}", flush=True)
        return run_dir
    ensure_reference(task, sft_dir, config.eval_batch_size)
    examples = [bitext_style(ex) for ex in task.dpo_examples(config.max_prompts, config.seed)]
    sft_config = su.SFTConfig(mode="full", device="auto", local_files_only=False,
                              **{**SFT_SETTINGS, "seed": config.seed, "epochs": config.epochs,
                                 "learning_rate": config.learning_rate, "batch_size": config.batch_size,
                                 "grad_accum_steps": config.grad_accum_steps, "eval_batch_size": config.eval_batch_size})
    start_config_path = Path(sft_dir) / "run_config.json"
    start_config = json.loads(start_config_path.read_text()) if start_config_path.exists() else {}
    run_config = {**asdict(config), "task": task.name, "sft_adapter_sha256": adapter_sha(sft_dir),
                  "pool": task.pool_note, "rows": len(examples),
                  "source_ids_sha256": sha256_json([ex["source_id"] for ex in examples]),
                  "sft_config": asdict(sft_config), "selection": "dev[:256] all correct after each epoch",
                  "target_format": "json.dumps defaults, as Bitext SFT",
                  # Inherited, so DPO or PPO started from this control train on the same pool.
                  "massive_train_source_ids": start_config.get("massive_train_source_ids", []),
                  "massive_excluded_group_ids": start_config.get("massive_excluded_group_ids", [])}
    check_config(run_dir / "run_config.json", run_config)

    device = su.resolve_device()
    su.set_seed(config.seed)
    tokenizer = su.load_tokenizer(local_files_only=False)
    model = load_adapter(Path(sft_dir) / "best_adapter", device, trainable=True)
    updates = config.epochs * -(-len(examples) // (config.batch_size * config.grad_accum_steps))
    print(f"SFT control on {task.name}: {len(examples)} rows with gold answers | lr {config.learning_rate} | "
          f"{config.epochs} epoch(s), {updates} updates | from {Path(sft_dir).name} | device {device}", flush=True)
    info = su.train_lora_sft(model, tokenizer, examples, task.eval_samples[:256], task.taxonomy, sft_config, device,
                             run_dir / "best_adapter")
    write_json(run_dir / "training_history.json", info)
    print(f"Best epoch {info['best_epoch']}: {task.eval_split}[:256] all correct "
          f"{info['history'][info['best_epoch'] - 1]['rates']['all_correct']:.1%} | "
          f"{info['training_seconds'] / 60:.0f} min", flush=True)
    del model
    restored = load_adapter(run_dir / "best_adapter", device)
    print(f"Evaluating the SFT control on {task.eval_split}...", flush=True)
    metrics, versus = evaluate(restored, tokenizer, task, run_dir / "eval", config.eval_batch_size)
    finish(run_dir, "sft_control", task, run_config, sft_dir, metrics, versus,
           {"training": {key: value for key, value in info.items() if key != "history"},
            "updates": updates})
    return run_dir


# --------------------------------------------------------------------------- DPO


@dataclass
class DPOConfig:
    seed: int = 42
    max_prompts: int | None = None   # None: the whole DPO pool of the task
    num_candidates: int = 8
    temperature: float = 1.0
    gen_batch_size: int = 16         # prompts per generate() call
    beta: float = 0.1
    learning_rate: float = 1e-5      # the Gemma MASSIVE DPO settings (utils/gemma_dpo.DPOConfig)
    epochs: int = 2
    batch_size: int = 4              # pairs per micro-batch
    grad_accum_steps: int = 4        # micro-batches per optimizer step (16 pairs, as Gemma)
    warmup_ratio: float = 0.1        # linear lr warm-up over this share of the updates, as Gemma
    cosine: bool = True              # then cosine decay to 0, as Gemma (False: constant lr after warm-up)
    val_subset_size: int = 256       # dev[:256] after each epoch picks the kept epoch (MASSIVE)
    eval_batch_size: int = 32

    def candidates_name(self):
        suffix = f"_n{self.max_prompts}" if self.max_prompts else ""
        return f"candidates_k{self.num_candidates}_t{self.temperature:g}{suffix}"

    def run_name(self):
        suffix = f"_n{self.max_prompts}" if self.max_prompts else ""
        return f"gpt2_dpo_b{self.beta:g}_lr{self.learning_rate:g}_{self.epochs}ep{suffix}"


def sample_candidates(config, sft_dir, out_dir, task):
    """Sample and score candidates from the frozen SFT adapter; resumes batch by batch."""
    out = Path(out_dir)
    examples = task.dpo_examples(config.max_prompts, config.seed)
    check_config(out / "sampling_config.json", {
        "task": task.name, "sft_adapter_sha256": adapter_sha(sft_dir), "seed": config.seed,
        "num_candidates": config.num_candidates, "temperature": config.temperature, "top_k": 0, "top_p": 1.0,
        "max_new_tokens": MAX_NEW_TOKENS, "gen_batch_size": config.gen_batch_size, "pool": task.pool_note,
        "source_ids_sha256": sha256_json([ex["source_id"] for ex in examples]), "prompts": len(examples)})
    path = out / "candidates.jsonl"
    done = read_jsonl(path)
    if len(done) % config.gen_batch_size and len(done) != len(examples):
        # Batches are written whole, so only a torn write leaves a partial batch; resample it.
        done = done[:len(done) - len(done) % config.gen_batch_size]
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in done))
    if [row["source_id"] for row in done] != [ex["source_id"] for ex in examples[:len(done)]]:
        raise ValueError(f"{path} does not match the prompt order; use a new folder")
    if len(done) == len(examples):
        return done
    device = su.resolve_device()
    tokenizer = su.load_tokenizer(local_files_only=False)
    model = load_adapter(Path(sft_dir) / "best_adapter", device)
    tick, initial = time.perf_counter(), len(done)
    print(f"Sampling {config.num_candidates} candidates for {len(examples) - len(done)} of {len(examples)} prompts",
          flush=True)
    for start in range(len(done), len(examples), config.gen_batch_size):
        chunk = examples[start:start + config.gen_batch_size]
        torch.manual_seed(config.seed * 1_000_003 + start)
        batch = rollout(model, tokenizer, [ex["prompt"] for ex in chunk], group_size=config.num_candidates,
                        temperature=config.temperature, max_new_tokens=MAX_NEW_TOKENS)
        lengths = batch["completion_mask"].sum(dim=1).tolist()
        rows = []
        for index, example in enumerate(chunk):
            candidates = []
            for j in range(index * config.num_candidates, (index + 1) * config.num_candidates):
                score = score_output(batch["texts"][j], example["target"], task.taxonomy)
                candidates.append({"text": batch["texts"][j], "tokens": lengths[j], "reward": score["reward"],
                                   "all_correct": score["all_correct"], "failure_reason": score["failure_reason"]})
            rows.append({"source_id": example["source_id"], "candidates": candidates})
        with path.open("a", encoding="utf-8") as stream:
            stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        done.extend(rows)
        if (start // config.gen_batch_size) % 25 == 0 or len(done) == len(examples):
            rate = (time.perf_counter() - tick) / (len(done) - initial)
            print(f"  {len(done)}/{len(examples)} prompts | {rate:.2f}s/prompt | "
                  f"ETA {rate * (len(examples) - len(done)) / 60:.0f} min", flush=True)
    del model
    return done


def build_pairs(config, candidates, task, out_dir):
    """Best vs worst distinct answer per prompt; prompts without a reward difference are dropped."""
    examples = {ex["source_id"]: ex for ex in task.dpo_examples(config.max_prompts, config.seed)}
    pairs, identical, tied = [], 0, 0
    for row in candidates:
        rewards = {}
        for candidate in row["candidates"]:
            rewards.setdefault(candidate["text"], candidate["reward"])
        pair = select_preference_pair(examples[row["source_id"]]["prompt"], rewards)
        if pair is None:
            identical += len(rewards) == 1
            tied += len(rewards) > 1
            continue
        pairs.append({**pair, "source_id": row["source_id"], "chosen_reward": rewards[pair["chosen"]],
                      "rejected_reward": rewards[pair["rejected"]]})
    flat = [c for row in candidates for c in row["candidates"]]
    count = max(1, len(candidates))
    stats = {"prompts": len(candidates), "pairs": len(pairs), "retention_rate": len(pairs) / count,
             "dropped_identical": identical, "dropped_tied_reward": tied,
             "mean_distinct_per_prompt": sum(len({c["text"] for c in row["candidates"]}) for row in candidates) / count,
             "candidate_mean_reward": sum(c["reward"] for c in flat) / max(1, len(flat)),
             "candidate_all_correct_rate": sum(c["all_correct"] for c in flat) / max(1, len(flat))}
    out = Path(out_dir)
    (out / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    write_json(out / "pair_stats.json", stats)
    print(f"Pairs {len(pairs)}/{len(candidates)} ({stats['retention_rate']:.1%}) | dropped: {identical} identical, "
          f"{tied} tied | candidates: mean reward {stats['candidate_mean_reward']:.3f}, all correct "
          f"{stats['candidate_all_correct_rate']:.1%}", flush=True)
    return pairs, stats


def run_dpo(config, sft_dir, root, task):
    """Sample candidates, build pairs, train DPO, and evaluate; a finished run is skipped."""
    method_root = run_root(root, task, "dpo", sft_dir)
    run_dir = method_root / config.run_name()
    if completed(run_dir):
        print(f"DPO already complete: {run_dir}", flush=True)
        return run_dir
    ensure_reference(task, sft_dir, config.eval_batch_size)
    candidates_dir = method_root / config.candidates_name()
    candidates = sample_candidates(config, sft_dir, candidates_dir, task)
    pairs, stats = build_pairs(config, candidates, task, candidates_dir)
    if not pairs:
        raise ValueError("No preference pairs: every prompt's candidates had the same reward")
    adapter = Path(sft_dir) / "best_adapter"
    run_config = {**asdict(config), "task": task.name, "sft_adapter_sha256": adapter_sha(sft_dir),
                  "pairs_sha256": sha256_file(candidates_dir / "pairs.jsonl"), "pairs": len(pairs)}
    check_config(run_dir / "run_config.json", run_config)

    device = su.resolve_device()
    su.set_seed(config.seed)
    tokenizer = su.load_tokenizer(local_files_only=False)
    reference = load_adapter(adapter, device)
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    policy = load_adapter(adapter, device, trainable=True)
    print(f"DPO on {task.name}: {len(pairs)} pairs | beta {config.beta} | lr {config.learning_rate} "
          f"(warm-up {config.warmup_ratio:g}{', cosine' if config.cosine else ''}) | {config.epochs} epoch(s) | "
          f"{config.batch_size} x {config.grad_accum_steps} pairs per step | keeps the {task.select} epoch", flush=True)
    size = config.val_subset_size
    initial = subset_eval(policy, tokenizer, task, size, config.eval_batch_size)
    print(f"Epoch 0 (SFT adapter): {task.eval_split}[:{size}] all correct {initial['all_correct']:.2%}", flush=True)
    best = {"score": None, "epoch": None}

    def on_epoch_end(epoch, model):
        # As utils/gemma_dpo.py: score every epoch on dev[:256]; the latest epoch wins ties; epoch 0 is not a choice.
        result = subset_eval(model, tokenizer, task, size, config.eval_batch_size)
        score = result["all_correct"] + 1e-4 * result["mean_reward"]
        note = ""
        if task.select == "best" and (best["score"] is None or score >= best["score"]):
            best.update(score=score, epoch=epoch)
            if (run_dir / "best_adapter").exists():
                shutil.rmtree(run_dir / "best_adapter")
            model.save_pretrained(run_dir / "best_adapter")
            note = " (best so far, saved)"
        print(f"Epoch {epoch}: {task.eval_split}[:{size}] all correct {result['all_correct']:.2%} | "
              f"schema {result['schema_compliant']:.2%} | reward {result['mean_reward']:.3f}{note}", flush=True)
        return {"subset_eval": result}

    training = train_dpo(policy, reference, tokenizer, pairs, beta=config.beta, learning_rate=config.learning_rate,
                         epochs=config.epochs, batch_size=config.batch_size, seed=config.seed,
                         grad_accum_steps=config.grad_accum_steps, warmup_ratio=config.warmup_ratio,
                         cosine=config.cosine, on_epoch_end=on_epoch_end)
    training.update(subset_eval_epoch_0=initial, best_epoch=best["epoch"])
    print(f"Last epoch: train loss {training['final_train_loss']:.4f} | positive margins "
          f"{training['positive_train_margin_rate']:.1%} | {training['training_seconds']:.0f}s", flush=True)
    policy.save_pretrained(run_dir / "adapter")      # the last epoch
    tokenizer.save_pretrained(run_dir / "adapter")
    write_json(run_dir / "training.json", {**training, "pair_stats": stats})
    del policy, reference
    selected = run_dir / ("best_adapter" if best["epoch"] is not None else "adapter")
    selected_epoch = best["epoch"] or config.epochs
    restored = load_adapter(selected, device)
    print(f"Evaluating {selected.name} (epoch {selected_epoch} of {config.epochs}) on {task.eval_split}...", flush=True)
    metrics, versus = evaluate(restored, tokenizer, task, run_dir / "eval", config.eval_batch_size)
    finish(run_dir, "dpo", task, run_config, sft_dir, metrics, versus,
           {"pair_stats": stats, "training": training, "selected_epoch": selected_epoch})
    return run_dir


# --------------------------------------------------------------------------- PPO


@dataclass
class PPOConfig:
    seed: int = 42
    max_prompts: int | None = None   # None: the whole PPO pool of the task
    prompts_per_step: int = 8
    group_size: int = 8
    temperature: float = 1.0
    learning_rate: float = 1e-5      # policy (LoRA)
    kl_coef: float = 0.01            # per-token KL penalty in the reward
    gamma: float = 1.0
    lam: float = 0.95                # GAE lambda of the policy advantages
    critic_lam: float | None = None  # GAE lambda of the value targets; None: `lam` (1.0: Monte Carlo returns)
    ppo_epochs: int = 2
    clip_eps: float = 0.2
    value_clip: float = 0.2
    vf_coef: float = 0.5
    value_lr: float = 1e-4
    value_hidden: int = 256
    critic_warmup_steps: int = 20
    critic_lora: bool = False        # the critic gets its own GPT-2 + LoRA (from the SFT adapter, lr value_lr)
    micro_batch: int = 8
    max_steps: int | None = None
    # Monitoring, selection and checkpoints only; they do not change the training.
    eval_every: int = 50
    save_every: int = 25
    val_subset_size: int = 256
    eval_batch_size: int = 32

    def run_name(self):
        # `_e<k>` only when ppo_epochs is not the default 2, so the folders of the earlier runs keep their names.
        suffix = ((f"_e{self.ppo_epochs}" if self.ppo_epochs != 2 else "")
                  + (f"_cl{self.critic_lam:g}" if self.critic_lam is not None and self.critic_lam != self.lam else "")
                  + ("_clora" if self.critic_lora else "")
                  + (f"_n{self.max_prompts}" if self.max_prompts else "") + (f"_s{self.max_steps}" if self.max_steps else ""))
        return (f"gpt2_ppo_p{self.prompts_per_step}_g{self.group_size}_kl{self.kl_coef:g}_lr{self.learning_rate:g}"
                f"{suffix}")


CADENCE = ("eval_every", "save_every", "eval_batch_size", "micro_batch")


def save_checkpoint(run_dir, policy, value_head, optimizer, generator, state, critic=None):
    """Write the checkpoint to a temporary folder, then swap it in, so a disconnect cannot corrupt it."""
    temporary, final = Path(run_dir) / "checkpoint.tmp", Path(run_dir) / "checkpoint"
    shutil.rmtree(temporary, ignore_errors=True)
    policy.save_pretrained(temporary / "adapter")
    if critic is not None:
        critic.save_pretrained(temporary / "critic_adapter")
    torch.save({"value_head": value_head.state_dict(), "optimizer": optimizer.state_dict(),
                "generator": generator.get_state(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "random_state": random.getstate(), "state": state}, temporary / "trainer.pt")
    shutil.rmtree(final, ignore_errors=True)
    temporary.rename(final)


def save_best(run_dir, policy):
    temporary, final = Path(run_dir) / "best_adapter.tmp", Path(run_dir) / "best_adapter"
    shutil.rmtree(temporary, ignore_errors=True)
    policy.save_pretrained(temporary)
    shutil.rmtree(final, ignore_errors=True)
    temporary.rename(final)


def run_ppo(config, sft_dir, root, task, full_eval=True, method="ppo"):
    """PPO from the SFT adapter, resumable; then the full evaluation set. A finished run is skipped.

    `full_eval=False` (a smoke test; use method="ppo_smoke") skips the full evaluation; such runs are not
    listed as results.
    """
    run_dir = run_root(root, task, method, sft_dir) / config.run_name()
    if completed(run_dir):
        print(f"PPO already complete: {run_dir}", flush=True)
        return run_dir
    if full_eval:
        ensure_reference(task, sft_dir, config.eval_batch_size)
    examples = task.ppo_examples(config.max_prompts, config.seed)
    steps = len(examples) // config.prompts_per_step
    steps = min(steps, config.max_steps) if config.max_steps else steps
    adapter = Path(sft_dir) / "best_adapter"
    # `critic_lam` and `critic_lora` are left out when unset, so the folders of the runs before them still resume.
    run_config = {**{k: v for k, v in asdict(config).items()
                     if k not in CADENCE and not (k == "critic_lam" and v is None)
                     and not (k == "critic_lora" and not v)}, "task": task.name,
                  "select": task.select, "sft_adapter_sha256": adapter_sha(sft_dir),
                  "source_ids_sha256": sha256_json([ex["source_id"] for ex in examples]), "steps": steps,
                  "max_new_tokens": MAX_NEW_TOKENS, "sampler": "temperature, top_k 0, top_p 1"}
    check_config(run_dir / "run_config.json", run_config)

    device = su.resolve_device()
    su.set_seed(config.seed)
    tokenizer = su.load_tokenizer(local_files_only=False)
    checkpoint = run_dir / "checkpoint"
    resume = (checkpoint / "trainer.pt").exists()
    policy = load_adapter(checkpoint / "adapter" if resume else adapter, device, trainable=True)
    reference = load_adapter(adapter, device)
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    policy.eval()  # dropout off; the LoRA weights still get gradients
    policy_params = [p for p in policy.parameters() if p.requires_grad]
    value_head = make_value_head(policy.get_base_model().get_output_embeddings().in_features,
                                 config.value_hidden).to(device)
    critic = None
    if config.critic_lora:
        # A second GPT-2 with its own LoRA, started from the SFT adapter; only the value loss trains it.
        critic = load_adapter(checkpoint / "critic_adapter" if resume else adapter, device, trainable=True)
        critic.eval()
    value_params = list(value_head.parameters()) + ([p for p in critic.parameters() if p.requires_grad]
                                                    if critic is not None else [])
    optimizer = torch.optim.AdamW([{"params": policy_params, "lr": config.learning_rate},
                                   {"params": value_params, "lr": config.value_lr}], weight_decay=0.0)
    generator = torch.Generator().manual_seed(config.seed * 7919)
    if resume:
        saved = torch.load(checkpoint / "trainer.pt", map_location="cpu", weights_only=False)
        value_head.load_state_dict(saved["value_head"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["generator"])
        torch.set_rng_state(saved["torch_rng"])
        if saved["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["random_state"])
        state = saved["state"]
        print(f"Resuming PPO from step {state['step']}/{steps}", flush=True)
    else:
        state = {"step": 0, "log": [], "best_score": None, "best_step": None,
                 "evals": [{"step": 0, **subset_eval(policy, tokenizer, task, config.val_subset_size,
                                                     config.eval_batch_size)}]}
        print(f"PPO on {task.name}: {len(examples)} prompts | {config.prompts_per_step} x {config.group_size} "
              f"samples per step | {steps} steps | lr {config.learning_rate} | KL coef {config.kl_coef} | "
              f"keeps the {task.select} checkpoint | device {device}", flush=True)
        print(f"Step 0 (SFT adapter): {task.eval_split}[:{config.val_subset_size}] all correct "
              f"{state['evals'][0]['all_correct']:.1%}", flush=True)

    tick, first = time.perf_counter(), state["step"] + 1
    for step in range(first, steps + 1):
        chunk = examples[(step - 1) * config.prompts_per_step: step * config.prompts_per_step]
        batch = rollout(policy, tokenizer, [ex["prompt"] for ex in chunk], group_size=config.group_size,
                        temperature=config.temperature, max_new_tokens=MAX_NEW_TOKENS)
        targets = [ex["target"] for ex in chunk for _ in range(config.group_size)]
        scores = [score_output(text, target, task.taxonomy) for text, target in zip(batch["texts"], targets)]
        rewards = torch.tensor([s["reward"] for s in scores], dtype=torch.float32)
        _, has_signal = group_advantages(rewards, config.group_size)
        ppo_targets, target_stats = ppo_rollout_targets(policy, reference, value_head, batch, scores,
                                                        kl_coef=config.kl_coef, gamma=config.gamma, lam=config.lam,
                                                        micro_batch=config.micro_batch, critic_lam=config.critic_lam,
                                                        critic=critic)
        train_policy = step > config.critic_warmup_steps
        stats = ppo_update(policy, value_head, optimizer, batch, ppo_targets, train_policy=train_policy,
                           ppo_epochs=config.ppo_epochs, clip_eps=config.clip_eps, value_clip=config.value_clip,
                           vf_coef=config.vf_coef, micro_batch=config.micro_batch, policy_params=policy_params,
                           value_params=value_params, generator=generator, critic=critic)
        lengths = batch["completion_mask"].sum(dim=1).float()
        record = {"step": step, "policy_updated": train_policy, "mean_reward": rewards.mean().item(),
                  "sample_all_correct": sum(s["all_correct"] for s in scores) / len(scores),
                  "sample_schema_compliant": sum(s["schema_compliant"] for s in scores) / len(scores),
                  "groups_with_signal": has_signal.float().mean().item(),
                  "mean_completion_tokens": lengths.mean().item(),
                  "truncation_rate": (lengths >= MAX_NEW_TOKENS).float().mean().item(),
                  "kl": target_stats["kl_old_ref"], "explained_variance": target_stats["explained_variance"],
                  **stats}
        state["log"].append(record)
        state["step"] = step
        if step % 5 == 0 or step == first or step == steps:
            elapsed = (time.perf_counter() - tick) / (step - first + 1)
            print(f"  step {step}/{steps} | reward {record['mean_reward']:.3f} | sample all correct "
                  f"{record['sample_all_correct']:.1%} | schema {record['sample_schema_compliant']:.0%} | "
                  f"groups with signal {record['groups_with_signal']:.0%} | kl {record['kl']:.4f} | "
                  f"clip {record['clip_fraction']:.3f} | expl var {record['explained_variance']:.2f}"
                  + ("" if train_policy else " | critic warm-up")
                  + f" | {elapsed:.1f}s/step | ETA {elapsed * (steps - step) / 60:.0f} min", flush=True)
        if step % config.eval_every == 0 or step == steps:
            result = subset_eval(policy, tokenizer, task, config.val_subset_size, config.eval_batch_size)
            state["evals"].append({"step": step, **result})
            note = ""
            if task.select == "best" and (state["best_score"] is None or result["all_correct"] >= state["best_score"]):
                state["best_score"], state["best_step"] = result["all_correct"], step
                save_best(run_dir, policy)
                note = " (best so far, saved)"
            print(f"Step {step}: {task.eval_split}[:{config.val_subset_size}] all correct "
                  f"{result['all_correct']:.1%}{note}", flush=True)
        if step % config.save_every == 0 or step == steps:
            save_checkpoint(run_dir, policy, value_head, optimizer, generator, state, critic)

    policy.save_pretrained(run_dir / "adapter")
    tokenizer.save_pretrained(run_dir / "adapter")
    torch.save(value_head.state_dict(), run_dir / "value_head.pt")
    if critic is not None:
        critic.save_pretrained(run_dir / "critic_adapter")
    write_json(run_dir / "train_log.json", {"steps": state["log"], "subset_evals": state["evals"],
                                            "best_step": state["best_step"], "best_score": state["best_score"]})
    del policy, reference, critic
    shutil.rmtree(checkpoint, ignore_errors=True)  # the final adapter and log replace it
    if not full_eval:
        write_json(run_dir / "summary.json", {"status": "complete", "method": method, "task": task.name,
                                              "config": run_config, "evaluation": None,
                                              "note": "smoke test: no full evaluation"})
        print(f"Smoke test finished: {run_dir}", flush=True)
        return run_dir
    selected = run_dir / ("best_adapter" if task.select == "best" and (run_dir / "best_adapter").exists() else "adapter")
    restored = load_adapter(selected, device)
    print(f"Evaluating {selected.name} (step {state['best_step'] if selected.name == 'best_adapter' else steps}) "
          f"on {task.eval_split}...", flush=True)
    metrics, versus = evaluate(restored, tokenizer, task, run_dir / "eval", config.eval_batch_size)
    log = state["log"]
    extra = {"steps": steps, "selected_adapter": selected.name,
             "selected_step": state["best_step"] if selected.name == "best_adapter" else steps,
             "mean_groups_with_signal": sum(r["groups_with_signal"] for r in log) / max(1, len(log)),
             "final_kl": log[-1]["kl"] if log else None, "subset_evals": state["evals"]}
    finish(run_dir, "ppo", task, run_config, sft_dir, metrics, versus, extra)
    return run_dir


# --------------------------------------------------------------------------- results


def finished_runs(root, task, sft_dir):
    """{label: folder} for the SFT reference and every finished SFT control, DPO and PPO run of the task from it."""
    runs = {"SFT adapter": Path(task.reference_dir)}
    for method, label in (("sft_control", "SFT control"), ("dpo", "DPO"), ("ppo", "PPO")):
        for path in sorted(run_root(root, task, method, sft_dir).glob("*/summary.json")):
            summary = json.loads(path.read_text())
            if summary.get("status") == "complete" and summary.get("evaluation"):
                runs[f"{label}: {path.parent.name}"] = path.parent
    return runs


def _rates(folder):
    folder = Path(folder)
    summary_path = folder / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if summary.get("evaluation"):
        return summary["evaluation"]["rates"], summary["evaluation"]["mean_reward"], summary.get("vs_sft")
    metrics = json.loads((folder / "metrics.json").read_text())  # the SFT reference
    return metrics["rates"], metrics["mean_reward"], None


def print_table(runs):
    width = max(52, *(len(label) for label in runs))
    print(f"{'run':{width}s} {'JSON':>7s} {'schema':>7s} {'categ.':>7s} {'intent':>7s} {'all':>7s} {'Δ all':>7s} "
          f"{'fixed/regr.':>12s}")
    for label, folder in runs.items():
        rates, _, versus = _rates(folder)
        delta = f"{versus['delta_pp']['all_correct']:+.2f}" if versus else "—"
        paired = f"{versus['paired']['fixed']}/{versus['paired']['regressed']}" if versus else "—"
        print(f"{label:{width}s} " + " ".join(f"{100 * rates[k]:6.2f}%" for k in METRICS) + f" {delta:>7s} {paired:>12s}")


def write_report(runs, path, task, sft_dir):
    """Markdown results file (and a JSON copy) for the project docs; run folders stay on Drive."""
    lines = [f"# GPT-2 SFT control, DPO and PPO on {task.eval_split}", "",
             f"Written {date.today().isoformat()} by `zishi.gpt2_rl.write_report`. All runs start from the GPT-2 "
             f"LoRA SFT adapter `{Path(sft_dir).name}` and are scored on {len(task.eval_samples):,} "
             f"`{task.eval_split}` messages with greedy decoding, at most 64 new tokens, and the strict scorer. "
             f"{task.pool_note}. The SFT control trains on the gold answers of that pool; DPO and PPO use only "
             f"the strict reward. One training seed (42), so the numbers are preliminary.", "",
             "| Run | JSON valid | Schema | Category | Intent | All correct | Δ all correct vs SFT | Fixed / regressed "
             "| Sign test p | Mean reward |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    raw = {}
    for label, folder in runs.items():
        rates, reward, versus = _rates(folder)
        raw[label] = {"folder": str(folder), "rates": rates, "mean_reward": reward, "vs_sft": versus}
        delta = f"{versus['delta_pp']['all_correct']:+.2f}" if versus else "—"
        paired = f"{versus['paired']['fixed']} / {versus['paired']['regressed']}" if versus else "—"
        p_value = f"{versus['paired']['sign_test_p']:.2g}" if versus else "—"
        lines.append(f"| {label} | " + " | ".join(f"{100 * rates[k]:.2f}%" for k in METRICS)
                     + f" | {delta} | {paired} | {p_value} | {reward:.3f} |")
    lines += ["", "Fixed and regressed count messages whose `all_correct` changed against the SFT adapter; the sign "
              "test is two-sided on those rows. Each run folder holds `run_config.json`, the training log, the "
              "adapter, `eval/predictions.jsonl`, `eval/baseline.csv`, and `summary.json`."]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    write_json(path.with_suffix(".json"), raw)
    print(f"Report: {path}", flush=True)
    return path
