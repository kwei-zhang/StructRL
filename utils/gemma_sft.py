"""LoRA SFT for Gemma 4 E4B or E2B, or Gemma 3 1B (bfloat16, CUDA), evaluated with the shared baseline runner.

Training uses the same chat-template prompt as the baseline and supervises only the
target JSON plus the model's end-of-turn token (<turn|> for Gemma 4, <end_of_turn> for
Gemma 3). The best epoch is chosen on the first
256 validation examples; the saved adapter is then evaluated on the full 2,687-example
validation set by utils/gemma_baseline.py with identical decoding.
Choose the model with --model (e4b by default) or SFTConfig.for_model(name, ...).
"""

import argparse
from dataclasses import asdict, dataclass
import gc
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import time

from utils import gemma_baseline as hb
from utils.baseline_utils import score_output, summarize, write_json
from utils.data_utils import DEFAULT_SPLITS_DIR, format_sft_example, prepare_or_load_splits, select_stratified_subset

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOTS = {key: ROOT / "train/sft" / settings["dir"] / "outputs" for key, settings in hb.MODELS.items()}
OUTPUT_ROOT = OUTPUT_ROOTS[hb.DEFAULT_MODEL]
# Gemma 4 defaults; SFTConfig.for_model and train() use the chosen model's own settings.
END_OF_TURN = hb.GEMMA4_FAMILY["end_of_turn"]
LORA_TARGET_MODULES = hb.GEMMA4_FAMILY["lora_target_modules"]


@dataclass
class SFTConfig:
    mode: str = "pilot"
    seed: int = 42
    pilot_size: int = 1080
    sanity_size: int = 32
    sanity_steps: int = 30
    val_subset_size: int = 256
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    batch_size: int = 8
    grad_accum_steps: int = 2
    gradient_checkpointing: bool = False
    eval_batch_size: int = 16
    epochs: int = 3
    model_id: str = hb.MODEL_ID
    revision: str = hb.MODEL_REVISION
    target_modules: str = LORA_TARGET_MODULES

    @classmethod
    def for_model(cls, model, **overrides):
        """Config for a model key in hb.MODELS ("e4b", "e2b", "1b", or "2b"), with its pinned revision and LoRA targets."""
        settings = hb.MODELS[model]
        return cls(model_id=settings["model_id"], revision=settings["revision"],
                   target_modules=settings["lora_target_modules"], **overrides)


def tokenize_example(example, tokenizer, prompt_text, end_id):
    """Mask the rendered prompt with -100; supervise target JSON tokens and the end-of-turn token."""
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(example["target_json"], add_special_tokens=False)["input_ids"]
    joined = tokenizer(prompt_text + example["target_json"], add_special_tokens=False)["input_ids"]
    if joined != prompt_ids + target_ids:
        raise ValueError(f"Token boundary merge at source_id={example['source_id']}")
    target_ids = target_ids + [end_id]
    return {"input_ids": prompt_ids + target_ids, "labels": [-100] * len(prompt_ids) + target_ids,
            "source_id": example["source_id"]}


def check_template(tokenizer, example, prompt_text, end_of_turn=END_OF_TURN):
    """The training text must equal the chat template's own rendering of the assistant turn."""
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": example["prompt"]}, {"role": "assistant", "content": example["target_json"]}],
        tokenize=False, enable_thinking=False,
    )
    if not full.startswith(prompt_text + example["target_json"] + end_of_turn):
        raise ValueError("Chat template renders the assistant turn differently from the training format")


def collate(records, pad_id):
    """Left-pad, so every target ends at the last position and only the tail needs logits."""
    import torch
    width = max(len(row["input_ids"]) for row in records)
    tail = max(sum(label != -100 for label in row["labels"]) for row in records)
    input_ids, attention, labels = [], [], []
    for row in records:
        pad = width - len(row["input_ids"])
        input_ids.append([pad_id] * pad + row["input_ids"])
        attention.append([0] * pad + [1] * len(row["input_ids"]))
        labels.append([-100] * pad + row["labels"])
    attention = torch.tensor(attention)
    return {
        "input_ids": torch.tensor(input_ids), "attention_mask": attention,
        "position_ids": (attention.cumsum(-1) - 1).clamp(min=0),
        "labels": torch.tensor(labels)[:, -tail:], "tail": tail,
    }


def completion_loss(model, batch):
    """Token-mean cross-entropy over supervised positions, computing logits for the tail only."""
    import torch.nn.functional as F
    tail = batch["tail"]
    outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                    position_ids=batch["position_ids"], logits_to_keep=tail + 1, use_cache=False)
    # Logits at position t predict token t + 1, so drop the last kept position.
    logits = outputs.logits[:, :-1].float()
    labels = batch["labels"].to(logits.device)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)


def evaluate(model, tokenizer, samples, taxonomy, stop_ids, batch_size, scorer=score_output):
    texts = hb.render_prompts(tokenizer, samples)
    rows = []
    tick = time.perf_counter()
    for start in range(0, len(samples), batch_size):
        decoded = hb.generate_outputs(model, tokenizer, texts[start:start + batch_size], stop_ids)
        for item, (text, generated, hit) in zip(samples[start:start + batch_size], decoded):
            rows.append({"output": text, "generated_tokens": generated, "hit_length_limit": hit,
                         **scorer(text, item["target"], taxonomy)})
    return summarize(rows, len(samples), time.perf_counter() - tick)


def select_training_examples(config, bundle):
    taxonomy = bundle["taxonomy"]
    if config.mode == "full":
        return bundle["sft_examples"]
    size = config.pilot_size if config.mode == "pilot" else config.sanity_size
    rows = select_stratified_subset(bundle["partitions"]["sft"], size, seed=config.seed)
    return [format_sft_example(row, taxonomy) for row in rows]


def medium_data(config, bundle):
    """Bitext Medium training examples and the checkpoint-selection pool (the default for train())."""
    train_examples = select_training_examples(config, bundle)
    val_subset = bundle["val_samples"][:config.val_subset_size]
    eval_pool, eval_name = (train_examples, "train_sanity") if config.mode == "sanity" else (val_subset, "val_subset")
    return {"train_examples": train_examples, "eval_pool": eval_pool, "eval_name": eval_name,
            "scorer": score_output, "run_config": {}}


def train(config, output_dir, sample_dir, splits_dir=DEFAULT_SPLITS_DIR, csv_path=None, build_data=None,
          init_adapter=None):
    """Train once; rerunning after a completed run skips straight to its saved results.

    `build_data(config, bundle)` returns the training examples, the checkpoint-selection pool,
    its name, the scorer, and extra run-config keys; it defaults to `medium_data`. With
    `init_adapter`, training continues that LoRA adapter (and its LoRA configuration)
    instead of starting a fresh one.
    """
    out = Path(output_dir)
    history_path = out / "training_history.json"
    if history_path.exists() and json.loads(history_path.read_text()).get("status") == "complete":
        print(f"Training already complete; best adapter at {out / 'best_adapter'}", flush=True)
        return json.loads(history_path.read_text())
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import get_cosine_schedule_with_warmup, set_seed
    hb.require_bf16_cuda()
    set_seed(config.seed)

    sample, manifest = hb.prepare_sample(sample_dir)
    bundle = prepare_or_load_splits(
        csv_path=csv_path or hb.download_bitext_csv(), val_sample_dir=sample_dir, splits_dir=splits_dir,
        seed=config.seed,
    )
    taxonomy = bundle["taxonomy"]
    data = (build_data or medium_data)(config, bundle)
    train_examples, eval_pool, eval_name = data["train_examples"], data["eval_pool"], data["eval_name"]
    scorer = data["scorer"]

    end_of_turn = hb.settings_for(config.model_id)["end_of_turn"]
    tokenizer = hb.load_tokenizer(config.model_id, config.revision)
    end_id = tokenizer.convert_tokens_to_ids(end_of_turn)
    prompts = hb.render_prompts(tokenizer, train_examples)
    check_template(tokenizer, train_examples[0], prompts[0], end_of_turn)
    records = [tokenize_example(ex, tokenizer, text, end_id) for ex, text in zip(train_examples, prompts)]

    model = hb.load_model(config.model_id, config.revision)
    stop_ids = hb.stop_token_ids(model.generation_config)
    if end_id not in stop_ids:
        raise ValueError(f"{end_of_turn} is not a generation stop token; training and decoding would disagree")
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if init_adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=config.lora_r, lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout, bias="none", target_modules=config.target_modules,
        ))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Mode={config.mode} | train={len(records)} | trainable={trainable:,}/{total:,} "
          f"({100 * trainable / total:.3f}%) | batch {config.batch_size}x{config.grad_accum_steps}", flush=True)

    init = ({"init_adapter": str(init_adapter), "init_adapter_sha256": hb.adapter_fingerprint(init_adapter)}
            if init_adapter is not None else {})
    write_json(out / "run_config.json", {
        **data["run_config"], **init,
        "model_id": config.model_id, "model_revision": config.revision, "dtype": "bfloat16",
        "attn_implementation": hb.attn_implementation(config.model_id), "val_sample_sha256": manifest["sample_sha256"],
        "train_format": (f"Chat template user turn (enable_thinking=False) + target JSON + {end_of_turn}; "
                         f"loss on target and {end_of_turn} only."),
        "parameter_counts": {"trainable": trainable, "total": total},
        "train_example_count": len(train_examples),
        "train_source_ids": [ex["source_id"] for ex in train_examples],
        "config": asdict(config),
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "peft", "accelerate", "huggingface_hub", "tokenizers", "safetensors")},
        "gpu": torch.cuda.get_device_name(0),
    })

    generator = torch.Generator().manual_seed(config.seed)
    micro_per_epoch = math.ceil(len(records) / config.batch_size)
    if config.mode == "sanity":
        total_updates = config.sanity_steps
        epochs = math.ceil(total_updates * config.grad_accum_steps / micro_per_epoch)
    else:
        total_updates = math.ceil(micro_per_epoch / config.grad_accum_steps) * config.epochs
        epochs = config.epochs
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, round(total_updates * config.warmup_ratio)), total_updates)

    adapter_dir = out / "best_adapter"
    history = {"status": "running", "epochs": [], "best_epoch": None, "total_updates": total_updates}
    best_score, step, start = -1.0, 0, time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(records), generator=generator).tolist()
        loss_sum, micro, tick = 0.0, 0, time.perf_counter()
        for index in range(0, len(order), config.batch_size):
            batch = collate([records[i] for i in order[index:index + config.batch_size]], tokenizer.pad_token_id)
            batch = {key: value.to(model.device) if hasattr(value, "to") else value for key, value in batch.items()}
            loss = completion_loss(model, batch)
            (loss / config.grad_accum_steps).backward()
            loss_sum += loss.item()
            micro += 1
            if micro % config.grad_accum_steps == 0 or index + config.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == total_updates:
                    print(f"  epoch {epoch}/{epochs} | step {step}/{total_updates} | loss {loss_sum / micro:.4f} | "
                          f"lr {scheduler.get_last_lr()[0]:.2e}", flush=True)
                if step >= total_updates:
                    break
        train_seconds = time.perf_counter() - tick
        model.eval()
        metrics = evaluate(model, tokenizer, eval_pool, taxonomy, stop_ids, config.eval_batch_size, scorer)
        record = {
            "epoch": epoch, "global_step": step, "train_loss": round(loss_sum / max(1, micro), 6),
            "train_seconds": round(train_seconds, 2), "eval_split": eval_name, "eval_size": len(eval_pool),
            "rates": metrics["rates"], "mean_reward": metrics["mean_reward"],
            "length_limit_count": metrics["length_limit_count"],
            "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        history["epochs"].append(record)
        print(f"Epoch {epoch}: loss {record['train_loss']:.4f} | {eval_name} JSON {metrics['rates']['json_valid']:.2%} | "
              f"all correct {metrics['rates']['all_correct']:.2%} | peak {record['peak_gpu_memory_gib']} GiB", flush=True)
        score = metrics["rates"]["all_correct"] + 1e-4 * metrics["mean_reward"]
        if score >= best_score:
            best_score, history["best_epoch"] = score, epoch
            if adapter_dir.exists():
                shutil.rmtree(adapter_dir)
            model.save_pretrained(adapter_dir)
        write_json(history_path, history)
        if step >= total_updates:
            break
    history.update(status="complete", training_seconds=round(time.perf_counter() - start, 2))
    write_json(history_path, history)
    print(f"Best epoch {history['best_epoch']}; adapter saved to {adapter_dir}", flush=True)
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return history


def evaluate_full(output_dir, sample_dir, batch_size=16):
    """Evaluate the best adapter on all 2,687 validation examples with the baseline runner."""
    out = Path(output_dir)
    history = json.loads((out / "training_history.json").read_text())
    if history.get("status") != "complete":
        raise RuntimeError("Training has not completed")
    # Evaluate on the base model the adapter was trained on, not the runner's default model.
    trained = json.loads((out / "run_config.json").read_text())
    metrics, predictions = hb.run_baseline(out / "validation", sample_dir, model_id=trained["model_id"],
                                           revision=trained["model_revision"], batch_size=batch_size,
                                           adapter_dir=out / "best_adapter")
    write_json(out / "summary.json", {
        "best_epoch": history["best_epoch"], "training_seconds": history["training_seconds"],
        "selection_record": history["epochs"][history["best_epoch"] - 1],
        "full_validation_metrics": metrics,
    })
    return metrics, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(hb.MODELS), default=hb.DEFAULT_MODEL)
    parser.add_argument("--mode", choices=("sanity", "pilot", "full"), default="pilot")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-dir", type=Path, default=hb.SAMPLE_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--skip-full-val", action="store_true")
    args = parser.parse_args()
    config = SFTConfig.for_model(args.model, mode=args.mode, epochs=args.epochs, batch_size=args.batch_size,
                                 grad_accum_steps=args.grad_accum_steps, learning_rate=args.lr,
                                 gradient_checkpointing=args.gradient_checkpointing)
    output_dir = args.output_dir or OUTPUT_ROOTS[args.model] / f"{hb.MODELS[args.model]['slug']}_sft_{args.mode}"
    train(config, output_dir, args.sample_dir)
    if not args.skip_full_val and args.mode != "sanity":
        evaluate_full(output_dir, args.sample_dir)
