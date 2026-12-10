"""DPO for Gemma 4 E4B or E2B, or Gemma 3 1B, on MASSIVE en-US, starting from the Bitext SFT adapter.

The run has four steps. Each one writes to disk and can be resumed or skipped on a rerun.

1. Candidates. Sample `num_candidates` completions per prompt in the MASSIVE `train`
   pool from the frozen SFT adapter (pure sampling: temperature only, no top-k or top-p),
   and score them with the strict scorer. Written to `<candidates_dir>/candidates.jsonl`.
2. Pairs. For each prompt, the highest-reward distinct completion is chosen and the
   lowest-reward one rejected; prompts whose candidates all get the same reward are
   dropped. No corrupted negatives and no gold targets are used. `pairs.jsonl` and
   `pair_stats.json` record the retention rate and the reward gaps.
3. Training. LoRA DPO continues the SFT adapter with the same LoRA configuration. The
   reference policy is that SFT adapter: its log-probabilities are cached before the
   first update and checked against the base model, so the reference cannot silently
   fall back to the base model. The best epoch is chosen on the first 256 MASSIVE dev
   examples.
4. Evaluation. The best adapter is evaluated on the full MASSIVE dev split with
   utils.massive_baseline, the same runner as the zero-shot and SFT baselines.

From the project root on a CUDA machine with bfloat16 support:

    python -m utils.gemma_dpo --model e2b \
        --sft-adapter train/sft/Gemma4_E2B/outputs/gemma4_e2b_sft_full/best_adapter
"""

import argparse
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field as dataclass_field
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import time

from utils import gemma_baseline as hb
from utils import gemma_sft as gs
from utils import massive_baseline as rme
from utils import massive_utils as mu
from utils.baseline_utils import METRICS, score_output, write_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOTS = {key: ROOT / "train/dpo" / settings["dir"] / "outputs" for key, settings in hb.MODELS.items()}
POOL = "train"
CANDIDATE_FIELDS = ("source_id", "group_id", "instruction", "target")


@dataclass
class DPOConfig:
    model: str = "e2b"
    seed: int = 42
    # Candidate sampling from the frozen SFT adapter.
    num_candidates: int = 8
    temperature: float = 1.0
    gen_batch_size: int = 8          # prompts per generate() call; each returns num_candidates rows
    max_prompts: int | None = None   # limit the pool for a smoke test
    # DPO.
    beta: float = 0.1
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    batch_size: int = 4              # pairs per micro-batch (2 x batch_size sequences)
    grad_accum_steps: int = 4
    epochs: int = 2
    gradient_checkpointing: bool = False
    val_subset_size: int = 256
    eval_batch_size: int = 16

    def candidates_name(self):
        suffix = f"_n{self.max_prompts}" if self.max_prompts else ""
        return f"candidates_k{self.num_candidates}_t{self.temperature:g}{suffix}"

    def run_name(self):
        suffix = f"_n{self.max_prompts}" if self.max_prompts else ""
        return f"{hb.MODELS[self.model]['slug']}_dpo_b{self.beta:g}_lr{self.learning_rate:g}_{self.epochs}ep{suffix}"


# --------------------------------------------------------------------------- data


@dataclass
class Task:
    """Training prompts, the checkpoint-selection set, and the scorer of a DPO, GRPO, or PPO run.

    The default (`massive_task`) is the MASSIVE `train` pool with the strict Medium scorer
    and dev[:256] for selection. Its `config` is empty, so MASSIVE run configs are unchanged.
    Another task (the Hard variant in utils/gemma_hard.py) records itself in `config`.
    """
    pool: list                                   # dicts with source_id, group_id, instruction, prompt, target
    taxonomy: dict
    load_validation: Callable                    # () -> (selection samples, their taxonomy)
    pool_name: str = POOL
    eval_split: str = "massive_dev_subset"
    scorer: Callable = score_output
    select: str = "best"                         # "best" subset score, or "last" evaluation
    config: dict = dataclass_field(default_factory=dict)  # extra keys for sampling_config.json and rl_config.json


def massive_task(config, sample_root=rme.SAMPLE_ROOT):
    pool, taxonomy = load_prompts(config)
    return Task(pool, taxonomy, lambda: dev_subset(config, sample_root))


def load_prompts(config):
    """The MASSIVE train pool, checked against the tracked manifest."""
    pool, taxonomy = mu.load_pool(POOL)
    if config.max_prompts:
        pool = pool[:config.max_prompts]
    return pool, taxonomy


def dev_subset(config, sample_root):
    sample, manifest = mu.prepare_split(rme.sample_dir_for("dev", sample_root), "dev")
    return sample[:config.val_subset_size], manifest["taxonomy"]


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows, lines = [], path.read_bytes().splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except ValueError:
            # Only an interrupted final write can leave a partial line; drop it.
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise ValueError(f"Corrupted JSONL file {path}") from None
            with path.open("r+b") as stream:
                stream.truncate(sum(len(previous) for previous in lines[:index]))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_or_write_config(path, config):
    """A run folder keeps one configuration; changing it needs a new folder."""
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != config:
            changed = sorted(key for key in set(saved) | set(config) if saved.get(key) != config.get(key))
            raise ValueError(f"{path.parent} was created with different settings ({', '.join(changed)}); "
                             "choose a new folder")
        return
    write_json(path, config)


# --------------------------------------------------------------------------- 1. candidates


def split_completion(row, stop_ids):
    """Sampled token ids up to and including the first stop token (all ids if none)."""
    stop = next((index for index, token in enumerate(row) if token in stop_ids), None)
    return row if stop is None else row[:stop + 1]


def finite_guard(prompt_width, stop_ids):
    """A logits processor that ends a row whose next-token scores contain NaN or +inf.

    Without it, torch.multinomial hits a CUDA device-side assert and the whole run stops.
    The row gets the stop token instead, and `flags` records which unfinished rows this
    happened to, so their completions can be left out of training.
    """
    import torch
    from transformers import LogitsProcessor

    class FiniteGuard(LogitsProcessor):
        def __init__(self):
            self.flags = None
            self.stop_id = sorted(stop_ids)[-1]
            self.stop_ids = sorted(stop_ids)

        def __call__(self, input_ids, scores):
            if self.flags is None:
                self.flags = torch.zeros(scores.shape[0], dtype=torch.bool, device=scores.device)
            bad = torch.isnan(scores).any(-1) | torch.isposinf(scores).any(-1) | torch.isneginf(scores).all(-1)
            generated = input_ids[:, prompt_width:]
            finished = torch.isin(generated, torch.tensor(self.stop_ids, device=generated.device)).any(-1)
            self.flags |= bad & ~finished
            forced = torch.full_like(scores, float("-inf"))
            forced[:, self.stop_id] = 0.0
            return torch.where(bad.unsqueeze(-1), forced, scores)

    return FiniteGuard()


def sample_batch(model, tokenizer, texts, stop_ids, num_candidates, temperature, seed):
    """Sample num_candidates completions per rendered prompt; rows come back grouped by prompt."""
    import torch
    from transformers import LogitsProcessorList
    torch.manual_seed(seed)
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    width = inputs["input_ids"].shape[1]
    guard = finite_guard(width, stop_ids)
    with torch.inference_mode():
        sequences = model.generate(
            **inputs, max_new_tokens=hb.MAX_NEW_TOKENS, do_sample=True, temperature=temperature,
            top_k=0, top_p=1.0, min_p=None, num_beams=1, repetition_penalty=1.0,
            num_return_sequences=num_candidates, pad_token_id=tokenizer.pad_token_id, use_cache=True,
            logits_processor=LogitsProcessorList([guard]),
        ).cpu()
    flags = guard.flags.cpu().tolist() if guard.flags is not None else [False] * sequences.shape[0]
    rows = []
    for row, numerical_error in zip(sequences[:, width:].tolist(), flags):
        ids = split_completion(row, stop_ids)
        stopped = bool(ids) and ids[-1] in stop_ids
        kept = ids[:-1] if stopped else ids
        # Unlike greedy evaluation, sampling may emit a thinking marker now and then; such a
        # candidate is scored like any other output instead of aborting the run.
        thinking = any(marker in tokenizer.decode(kept, skip_special_tokens=False) for marker in hb.THINKING_MARKERS)
        rows.append({"text": tokenizer.decode(kept, skip_special_tokens=True), "completion_ids": ids,
                     "generated_tokens": len(ids), "hit_length_limit": not stopped, "thinking_marker": thinking,
                     "numerical_error": bool(numerical_error)})
    return [rows[i * num_candidates:(i + 1) * num_candidates] for i in range(len(texts))]


def sample_candidates(config, sft_adapter, candidates_dir, task=None):
    """Resumable: appends one line per prompt to candidates.jsonl."""
    out = Path(candidates_dir)
    out.mkdir(parents=True, exist_ok=True)
    task = task or massive_task(config)
    pool, taxonomy = task.pool, task.taxonomy
    model_id, revision = rme.resolve_base(config.model, sft_adapter)
    sampling = {
        **task.config,
        "pool": task.pool_name, "pool_size": len(pool), "pool_source_ids_sha256": hashlib.sha256(
            json.dumps([row["source_id"] for row in pool]).encode()).hexdigest(),
        "model_id": model_id, "model_revision": revision,
        "sft_adapter_sha256": hb.adapter_fingerprint(sft_adapter),
        "num_candidates": config.num_candidates, "temperature": config.temperature,
        "top_k": None, "top_p": None, "max_new_tokens": hb.MAX_NEW_TOKENS, "seed": config.seed,
        "gen_batch_size": config.gen_batch_size,
        "prompt_wrapping": "Same chat template rendering as the baseline runner (enable_thinking=False).",
    }
    check_or_write_config(out / "sampling_config.json", sampling)
    path = out / "candidates.jsonl"
    done = read_jsonl(path)
    for row, item in zip(done, pool):
        if any(row[key] != item[key] for key in CANDIDATE_FIELDS):
            raise ValueError("candidates.jsonl does not match the train pool order")
    if len(done) >= len(pool):
        print(f"Candidates complete: {len(done)}/{len(pool)} prompts in {path}", flush=True)
        return done
    # Sampling seeds are tied to batch starts, so resume from the last complete batch.
    boundary = len(done) - len(done) % config.gen_batch_size
    if boundary != len(done):
        done = done[:boundary]
        write_jsonl(path, done)

    import torch
    hb.require_bf16_cuda()
    tokenizer = hb.load_tokenizer(model_id, revision)
    texts = hb.render_prompts(tokenizer, pool)
    model = hb.load_model(model_id, revision, adapter_dir=sft_adapter)
    stop_ids = hb.stop_token_ids(model.generation_config)
    stats_path = out / "sampling_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {"generation_seconds": 0.0, "sessions": 0}
    stats["sessions"] += 1
    stats["gpu"] = torch.cuda.get_device_name(0)
    print(f"Sampling {config.num_candidates} candidates for {len(pool) - len(done)} of {len(pool)} prompts "
          f"(temperature {config.temperature:g})", flush=True)
    torch.cuda.reset_peak_memory_stats()
    with path.open("a", encoding="utf-8") as stream:
        for start in range(len(done), len(pool), config.gen_batch_size):
            end = min(start + config.gen_batch_size, len(pool))
            tick = time.perf_counter()
            # The seed depends only on the batch start, so a resumed run samples the same batches.
            sampled = sample_batch(model, tokenizer, texts[start:end], stop_ids, config.num_candidates,
                                   config.temperature, config.seed * 1_000_003 + start)
            stats["generation_seconds"] += time.perf_counter() - tick
            for item, outputs in zip(pool[start:end], sampled):
                candidates = [{**output, **task.scorer(output["text"], item["target"], taxonomy)}
                              for output in outputs]
                row = {**{key: item[key] for key in CANDIDATE_FIELDS}, "candidates": candidates}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                done.append(row)
            stream.flush()
            stats["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            write_json(stats_path, stats)
            if (start // config.gen_batch_size) % 25 == 0 or end == len(pool):
                rate = stats["generation_seconds"] / max(1, len(done))
                print(f"  {len(done)}/{len(pool)} prompts | {stats['generation_seconds']:.0f}s | "
                      f"ETA {rate * (len(pool) - len(done)) / 60:.1f} min", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return done


# --------------------------------------------------------------------------- 2. pairs


def select_pair(candidates):
    """Highest- vs lowest-reward distinct completion, first sampled on ties; None if no reward gap.

    Completions cut short by a non-finite score (`numerical_error`) are left out.
    """
    distinct = {}
    for candidate in candidates:
        if not candidate.get("numerical_error"):
            distinct.setdefault(candidate["text"], candidate)
    options = list(distinct.values())
    if not options:
        return None, "numerical_error"
    best = max(candidate["reward"] for candidate in options)
    worst = min(candidate["reward"] for candidate in options)
    if best == worst:
        return None, ("identical_text" if len(options) == 1 else "equal_reward")
    chosen = next(candidate for candidate in options if candidate["reward"] == best)
    rejected = next(candidate for candidate in options if candidate["reward"] == worst)
    return (chosen, rejected), None


def pair_record(row, chosen, rejected):
    return {
        "source_id": row["source_id"], "group_id": row["group_id"], "target": row["target"],
        "chosen": chosen["text"], "chosen_ids": chosen["completion_ids"], "chosen_reward": chosen["reward"],
        "chosen_all_correct": chosen["all_correct"],
        "rejected": rejected["text"], "rejected_ids": rejected["completion_ids"],
        "rejected_reward": rejected["reward"], "rejected_failure": rejected["failure_reason"],
    }


def summarize_candidates(rows, pairs, drops):
    """Diversity and retention statistics for the report."""
    flat = [candidate for row in rows for candidate in row["candidates"]]
    gaps = [pair["chosen_reward"] - pair["rejected_reward"] for pair in pairs]
    k = len(rows[0]["candidates"]) if rows else 0
    return {
        "prompts": len(rows), "candidates_per_prompt": k, "pairs": len(pairs),
        "retention_rate": len(pairs) / len(rows) if rows else None,
        "dropped": dict(Counter(drops)),
        "candidate_rates": {key: sum(c[key] for c in flat) / len(flat) for key in METRICS} if flat else {},
        "candidate_mean_reward": sum(c["reward"] for c in flat) / len(flat) if flat else None,
        "candidate_length_limit_rate": sum(c["hit_length_limit"] for c in flat) / len(flat) if flat else None,
        "candidates_with_thinking_marker": sum(c["thinking_marker"] for c in flat),
        "candidates_with_numerical_error": sum(bool(c.get("numerical_error")) for c in flat),
        "generated_tokens": sum(c["generated_tokens"] for c in flat),
        "prompts_with_a_correct_candidate": sum(any(c["all_correct"] for c in row["candidates"]) for row in rows),
        "prompts_all_candidates_correct": sum(all(c["all_correct"] for c in row["candidates"]) for row in rows),
        "mean_distinct_texts_per_prompt": sum(len({c["text"] for c in row["candidates"]}) for row in rows) / len(rows)
        if rows else None,
        "reward_gap": {"mean": sum(gaps) / len(gaps), "min": min(gaps), "max": max(gaps),
                       "counts": dict(sorted(Counter(round(gap, 4) for gap in gaps).items()))} if gaps else None,
        "chosen_all_correct_rate": sum(pair["chosen_all_correct"] for pair in pairs) / len(pairs) if pairs else None,
        "rejected_failures": dict(Counter(pair["rejected_failure"] for pair in pairs)),
    }


def build_pairs(candidates_dir):
    out = Path(candidates_dir)
    rows = read_jsonl(out / "candidates.jsonl")
    sampling = json.loads((out / "sampling_config.json").read_text())
    if len(rows) != sampling["pool_size"]:
        raise RuntimeError(f"Candidates are incomplete: {len(rows)}/{sampling['pool_size']} prompts")
    pairs, drops = [], []
    for row in rows:
        selected, reason = select_pair(row["candidates"])
        if selected is None:
            drops.append(reason)
        else:
            pairs.append(pair_record(row, *selected))
    write_jsonl(out / "pairs.jsonl", pairs)
    stats = summarize_candidates(rows, pairs, drops)
    stats["candidates_sha256"] = file_sha256(out / "candidates.jsonl")
    sampling_stats = out / "sampling_stats.json"
    if sampling_stats.exists():
        stats["sampling"] = json.loads(sampling_stats.read_text())
    write_json(out / "pair_stats.json", stats)
    print(f"Pairs: {len(pairs)}/{len(rows)} prompts kept ({stats['retention_rate']:.1%}); dropped {stats['dropped']}; "
          f"candidate all correct {stats['candidate_rates'].get('all_correct', 0):.1%}", flush=True)
    return pairs, stats


# --------------------------------------------------------------------------- 3. training


def pair_records(pairs, prompt_ids):
    """Chosen and rejected rows that share the exact prompt ids used when sampling."""
    chosen, rejected = [], []
    for pair, ids in zip(pairs, prompt_ids):
        for field, bucket in (("chosen_ids", chosen), ("rejected_ids", rejected)):
            completion = pair[field]
            if not completion:
                raise ValueError(f"Empty completion in pair source_id={pair['source_id']}")
            bucket.append({"input_ids": ids + completion, "labels": [-100] * len(ids) + completion})
    return chosen, rejected


def pair_batch(chosen, rejected, indices, pad_id, device):
    """Chosen rows first, then rejected rows in the same order; left-padded as in SFT."""
    batch = gs.collate([chosen[i] for i in indices] + [rejected[i] for i in indices], pad_id)
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


def sequence_logps(model, batch):
    """Sum of completion-token log-probabilities per row, computing logits for the tail only."""
    import torch
    tail = batch["tail"]
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"], logits_to_keep=tail + 1, use_cache=False)
    logits = outputs.logits[:, :-1].float()
    labels = batch["labels"].to(logits.device)
    mask = labels.ne(-100)
    token_logps = torch.gather(logits.log_softmax(-1), 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(-1)


def dpo_terms(policy_logps, reference_logps, beta):
    """Per-pair loss and implicit rewards; inputs are [chosen..., rejected...]."""
    import torch.nn.functional as F
    policy_chosen, policy_rejected = policy_logps.chunk(2)
    ref_chosen, ref_rejected = reference_logps.chunk(2)
    chosen_reward = beta * (policy_chosen - ref_chosen)
    rejected_reward = beta * (policy_rejected - ref_rejected)
    margin = chosen_reward - rejected_reward
    return -F.logsigmoid(margin), chosen_reward, rejected_reward, margin


def disable_dropout(model):
    """Keep likelihoods deterministic so the policy equals the reference before the first update."""
    import torch
    count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and module.p > 0:
            module.p = 0.0
            count += 1
    return count


def reference_logps(model, chosen, rejected, batch_size, pad_id):
    """Log-probabilities of the frozen SFT adapter, as [n_pairs, 2] (chosen, rejected)."""
    import torch
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(chosen), batch_size):
            indices = list(range(start, min(start + batch_size, len(chosen))))
            logps = sequence_logps(model, pair_batch(chosen, rejected, indices, pad_id, model.device))
            scores.append(torch.stack(logps.float().chunk(2), dim=1).cpu())
    return torch.cat(scores)


def check_reference_is_adapter(model, chosen, rejected, reference, pad_id, count=8):
    """The cached reference must differ from the base model, i.e. the SFT adapter was active."""
    import torch
    indices = list(range(min(count, len(chosen))))
    batch = pair_batch(chosen, rejected, indices, pad_id, model.device)
    with torch.no_grad(), model.disable_adapter():
        base = torch.stack(sequence_logps(model, batch).float().chunk(2), dim=1).cpu()
    difference = (reference[indices] - base).abs().mean().item()
    if difference < 1e-3:
        raise RuntimeError("Reference log-probabilities equal the base model's; the SFT adapter is not active")
    return {"pairs_checked": len(indices), "mean_abs_logp_difference_vs_base": difference,
            "reference_mean_chosen_logp": reference[indices, 0].mean().item(),
            "base_mean_chosen_logp": base[:, 0].mean().item()}


def train(config, sft_adapter, candidates_dir, run_dir, sample_root=rme.SAMPLE_ROOT, task=None):
    """Train once; a completed run is skipped on a rerun."""
    out = Path(run_dir)
    history_path = out / "training_history.json"
    if history_path.exists() and json.loads(history_path.read_text()).get("status") == "complete":
        print(f"Training already complete; best adapter at {out / 'best_adapter'}", flush=True)
        return json.loads(history_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    candidates_dir = Path(candidates_dir)
    pairs = read_jsonl(candidates_dir / "pairs.jsonl")
    if not pairs:
        raise RuntimeError(f"No pairs in {candidates_dir}; build them first")

    import torch
    from peft import PeftModel
    from transformers import get_cosine_schedule_with_warmup, set_seed
    hb.require_bf16_cuda()
    set_seed(config.seed)
    model_id, revision = rme.resolve_base(config.model, sft_adapter)
    tokenizer = hb.load_tokenizer(model_id, revision)
    task = task or massive_task(config, sample_root)
    # Pairs come from the same pool (or its max_prompts prefix) the candidates were sampled from.
    pool = {row["source_id"]: row for row in task.pool}
    prompts = hb.render_prompts(tokenizer, [pool[pair["source_id"]] for pair in pairs])
    prompt_ids = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in prompts]
    chosen, rejected = pair_records(pairs, prompt_ids)
    val_samples, taxonomy = task.load_validation()

    base = hb.load_model(model_id, revision)
    stop_ids = hb.stop_token_ids(base.generation_config)
    model = PeftModel.from_pretrained(base, str(sft_adapter), is_trainable=True)
    dropout_layers = disable_dropout(model)
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    trainable, total = sum(p.numel() for p in params), sum(p.numel() for p in model.parameters())
    pad_id = tokenizer.pad_token_id

    tick = time.perf_counter()
    reference = reference_logps(model, chosen, rejected, config.batch_size * 2, pad_id)
    reference_check = check_reference_is_adapter(model, chosen, rejected, reference, pad_id)
    reference_seconds = time.perf_counter() - tick
    print(f"Reference log-probs cached for {len(pairs)} pairs in {reference_seconds:.0f}s; "
          f"vs base mean |diff| {reference_check['mean_abs_logp_difference_vs_base']:.3f}", flush=True)

    micro_per_epoch = math.ceil(len(pairs) / config.batch_size)
    updates_per_epoch = math.ceil(micro_per_epoch / config.grad_accum_steps)
    total_updates = updates_per_epoch * config.epochs
    write_json(out / "run_config.json", {
        **task.config,
        "model_id": model_id, "model_revision": revision, "dtype": "bfloat16",
        "attn_implementation": hb.attn_implementation(model_id), "method": "DPO (sigmoid loss)",
        "sft_adapter": str(sft_adapter), "sft_adapter_sha256": hb.adapter_fingerprint(sft_adapter),
        "reference": "Frozen Bitext SFT adapter; log-probabilities cached before the first update.",
        "reference_check": reference_check,
        "candidates_dir": str(candidates_dir), "pairs_sha256": file_sha256(candidates_dir / "pairs.jsonl"),
        "pair_count": len(pairs), "dropout_layers_disabled": dropout_layers,
        "parameter_counts": {"trainable": trainable, "total": total},
        "total_updates": total_updates, "config": asdict(config),
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "peft", "accelerate", "huggingface_hub", "tokenizers", "safetensors")},
        "gpu": torch.cuda.get_device_name(0),
    })
    print(f"DPO: {len(pairs)} pairs | trainable {trainable:,}/{total:,} | batch {config.batch_size}x"
          f"{config.grad_accum_steps} pairs | {total_updates} updates | beta {config.beta:g} | "
          f"lr {config.learning_rate:g}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, round(total_updates * config.warmup_ratio)),
                                                total_updates)
    generator = torch.Generator().manual_seed(config.seed)
    adapter_dir = out / "best_adapter"
    model.eval()
    initial = gs.evaluate(model, tokenizer, val_samples, taxonomy, stop_ids, config.eval_batch_size, task.scorer)
    history = {"status": "running", "epoch_0": {"rates": initial["rates"], "mean_reward": initial["mean_reward"]},
               "epochs": [], "steps": [], "best_epoch": None, "total_updates": total_updates,
               "reference_seconds": round(reference_seconds, 2)}
    print(f"Epoch 0 (SFT adapter): dev[:{len(val_samples)}] all correct {initial['rates']['all_correct']:.2%}",
          flush=True)
    best_score, step, start = -1.0, 0, time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, config.epochs + 1):
        model.train()  # dropout is disabled; train mode only enables gradient checkpointing
        order = torch.randperm(len(pairs), generator=generator).tolist()
        window = {"loss": 0.0, "accuracy": 0.0, "chosen": 0.0, "rejected": 0.0, "margin": 0.0, "pairs": 0}
        epoch_totals = dict(window)
        tick = time.perf_counter()
        for micro, index in enumerate(range(0, len(order), config.batch_size), start=1):
            indices = order[index:index + config.batch_size]
            batch = pair_batch(chosen, rejected, indices, pad_id, model.device)
            ref = reference[indices].T.reshape(-1).to(model.device)
            losses, chosen_reward, rejected_reward, margin = dpo_terms(sequence_logps(model, batch), ref, config.beta)
            loss = losses.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite DPO loss at epoch {epoch}, step {step}")
            (loss / config.grad_accum_steps).backward()
            for bucket in (window, epoch_totals):
                bucket["loss"] += losses.detach().sum().item()
                bucket["accuracy"] += (margin.detach() > 0).sum().item()
                bucket["chosen"] += chosen_reward.detach().sum().item()
                bucket["rejected"] += rejected_reward.detach().sum().item()
                bucket["margin"] += margin.detach().sum().item()
                bucket["pairs"] += len(indices)
            if micro % config.grad_accum_steps == 0 or index + config.batch_size >= len(order):
                grad_norm = torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm).item()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == total_updates:
                    n = window["pairs"]
                    record = {"step": step, "epoch": epoch, "loss": window["loss"] / n,
                              "reward_accuracy": window["accuracy"] / n, "chosen_reward": window["chosen"] / n,
                              "rejected_reward": window["rejected"] / n, "margin": window["margin"] / n,
                              "grad_norm": grad_norm, "lr": scheduler.get_last_lr()[0]}
                    history["steps"].append(record)
                    print(f"  epoch {epoch} | step {step}/{total_updates} | loss {record['loss']:.4f} | "
                          f"acc {record['reward_accuracy']:.2f} | margin {record['margin']:+.3f} | "
                          f"chosen {record['chosen_reward']:+.3f} rejected {record['rejected_reward']:+.3f} | "
                          f"lr {record['lr']:.2e}", flush=True)
                    window = {key: 0.0 if key != "pairs" else 0 for key in window}
        train_seconds = time.perf_counter() - tick
        model.eval()
        metrics = gs.evaluate(model, tokenizer, val_samples, taxonomy, stop_ids, config.eval_batch_size, task.scorer)
        n = epoch_totals["pairs"]
        record = {
            "epoch": epoch, "global_step": step, "train_loss": round(epoch_totals["loss"] / n, 6),
            "reward_accuracy": round(epoch_totals["accuracy"] / n, 4), "margin": round(epoch_totals["margin"] / n, 4),
            "train_seconds": round(train_seconds, 2), "eval_split": task.eval_split,
            "eval_size": len(val_samples), "rates": metrics["rates"], "mean_reward": metrics["mean_reward"],
            "length_limit_count": metrics["length_limit_count"],
            "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        history["epochs"].append(record)
        print(f"Epoch {epoch}: loss {record['train_loss']:.4f} | acc {record['reward_accuracy']:.2f} | "
              f"dev[:{len(val_samples)}] all correct {metrics['rates']['all_correct']:.2%} | "
              f"peak {record['peak_gpu_memory_gib']} GiB", flush=True)
        score = metrics["rates"]["all_correct"] + 1e-4 * metrics["mean_reward"]
        if task.select == "last" or score >= best_score:
            best_score, history["best_epoch"] = score, epoch
            if adapter_dir.exists():
                shutil.rmtree(adapter_dir)
            model.save_pretrained(adapter_dir)
        write_json(history_path, history)
    history.update(status="complete", training_seconds=round(time.perf_counter() - start, 2))
    write_json(history_path, history)
    print(f"Best epoch {history['best_epoch']}; adapter saved to {adapter_dir}", flush=True)
    del model, base, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return history


# --------------------------------------------------------------------------- 4. evaluation


def sign_test(fixed, regressed):
    """Two-sided exact binomial test on the rows that changed, with p = 0.5."""
    n, k = fixed + regressed, min(fixed, regressed)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def paired_comparison(reference_predictions, predictions, key="all_correct"):
    """Rows fixed and regressed relative to a reference run on the same examples."""
    if [row["source_id"] for row in reference_predictions] != [row["source_id"] for row in predictions]:
        raise ValueError("The two runs do not cover the same rows in the same order")
    fixed = sum(not a[key] and b[key] for a, b in zip(reference_predictions, predictions))
    regressed = sum(a[key] and not b[key] for a, b in zip(reference_predictions, predictions))
    return {"metric": key, "rows": len(predictions), "fixed": fixed, "regressed": regressed,
            "net": fixed - regressed, "sign_test_p": sign_test(fixed, regressed)}


def evaluate_full(config, run_dir, sample_root=rme.SAMPLE_ROOT, batch_size=16, sft_dev_dir=None):
    """Full MASSIVE dev evaluation of the best adapter with the baseline runner."""
    out = Path(run_dir)
    history = json.loads((out / "training_history.json").read_text())
    if history.get("status") != "complete":
        raise RuntimeError("Training has not completed")
    metrics, predictions = rme.evaluate(config.model, "dev", adapter_dir=out / "best_adapter", output_dir=out / "dev",
                                        sample_root=sample_root, batch_size=batch_size)
    summary = {
        "best_epoch": history["best_epoch"], "training_seconds": history["training_seconds"],
        "reference_seconds": history["reference_seconds"],
        "selection_record": history["epochs"][history["best_epoch"] - 1],
        "dev_metrics": metrics,
    }
    if sft_dev_dir is not None and (Path(sft_dev_dir) / "predictions.jsonl").exists():
        sft_predictions = read_jsonl(Path(sft_dev_dir) / "predictions.jsonl")
        sft_metrics = json.loads((Path(sft_dev_dir) / "metrics.json").read_text())
        if metrics["status"] == "complete" and sft_metrics["status"] == "complete":
            summary["vs_sft_adapter"] = {
                "sft_dev_dir": str(sft_dev_dir),
                "delta_pp": {key: round(100 * (metrics["rates"][key] - sft_metrics["rates"][key]), 2)
                             for key in METRICS},
                "paired": paired_comparison(sft_predictions, predictions),
            }
    write_json(out / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- CLI


def run(config, sft_adapter, output_root=None, candidates_dir=None, run_dir=None, sample_root=rme.SAMPLE_ROOT,
        sft_dev_dir=None, stages=("candidates", "pairs", "train", "eval")):
    root = Path(output_root) if output_root else OUTPUT_ROOTS[config.model]
    candidates_dir = Path(candidates_dir) if candidates_dir else root / config.candidates_name()
    run_dir = Path(run_dir) if run_dir else root / config.run_name()
    if "candidates" in stages:
        sample_candidates(config, sft_adapter, candidates_dir)
    if "pairs" in stages:
        build_pairs(candidates_dir)
    if "train" in stages:
        train(config, sft_adapter, candidates_dir, run_dir, sample_root)
    if "eval" in stages and not config.max_prompts:
        return evaluate_full(config, run_dir, sample_root, config.eval_batch_size, sft_dev_dir)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(hb.MODELS), default="e2b")
    parser.add_argument("--sft-adapter", type=Path, required=True, help="Bitext SFT best_adapter folder")
    parser.add_argument("--output-root", type=Path, help="Defaults to train/dpo/<model dir>/outputs, e.g. Gemma4_E2B or Gemma3_1B")
    parser.add_argument("--sample-root", type=Path, default=rme.SAMPLE_ROOT)
    parser.add_argument("--sft-dev-dir", type=Path, help="MASSIVE dev run of the SFT adapter, for the paired comparison")
    parser.add_argument("--stages", default="candidates,pairs,train,eval")
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-prompts", type=int)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    run(DPOConfig(model=args.model, num_candidates=args.num_candidates, temperature=args.temperature,
                  max_prompts=args.max_prompts, beta=args.beta, learning_rate=args.lr, epochs=args.epochs,
                  batch_size=args.batch_size, grad_accum_steps=args.grad_accum_steps,
                  gradient_checkpointing=args.gradient_checkpointing),
        args.sft_adapter, output_root=args.output_root, sample_root=args.sample_root, sft_dev_dir=args.sft_dev_dir,
        stages=tuple(args.stages.split(",")))
