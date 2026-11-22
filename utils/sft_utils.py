"""LoRA model setup, training loop, reload check, and baseline-aligned evaluation for GPT-2 SFT."""

import csv
from dataclasses import asdict, dataclass
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

from peft import LoraConfig, PeftModel, TaskType, get_peft_model
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from utils.baseline_utils import (
    CSV_FIELDS,
    MODEL_ID,
    MODEL_REVISION,
    PROTOCOL_VERSION,
    csv_record,
    export_csv,
    score_output,
    summarize,
    write_json,
)
from utils.data_utils import (
    DEFAULT_CSV_PATH,
    DEFAULT_SPLITS_DIR,
    DEFAULT_VAL_SAMPLE_DIR,
    CompletionOnlyCollator,
    CompletionOnlyDataset,
    build_remaining_splits,
    format_sft_example,
    load_validation_bundle,
    prepare_or_load_splits,
    select_stratified_subset,
    tokenize_completion_only,
)

LORA_TARGET_MODULES = ("c_attn", "c_proj", "c_fc")


@dataclass
class SFTConfig:
    seed: int = 42
    mode: str = "pilot"
    pilot_size: int = 1080
    sanity_size: int = 32
    sanity_steps: int = 80
    val_subset_size: int = 256
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    batch_size: int = 8
    grad_accum_steps: int = 2
    eval_batch_size: int = 32
    epochs: int = 3
    max_new_tokens: int = 64
    device: str = "auto"
    local_files_only: bool = True


def resolve_device(requested="auto"):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    if requested not in {"cpu", "mps", "cuda"}:
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(requested)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _hf_cache_dir():
    hf_home = Path(os.environ.get("HF_HOME", str(ROOT / ".cache" / "huggingface")))
    return str(hf_home / "hub")


def load_tokenizer(model_id=MODEL_ID, revision=MODEL_REVISION, local_files_only=True):
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
        cache_dir=_hf_cache_dir(),
    )
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_lora_model(
    model_id=MODEL_ID,
    revision=MODEL_REVISION,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=LORA_TARGET_MODULES,
    local_files_only=True,
    device="cpu",
):
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
        use_safetensors=True,
        cache_dir=_hf_cache_dir(),
    ).float()
    base_model.config.pad_token_id = base_model.config.eos_token_id
    base_model.config.use_cache = False
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=list(target_modules),
        fan_in_fan_out=True,
    )
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.to(device)
    return peft_model


def load_saved_lora_model(
    adapter_dir,
    model_id=MODEL_ID,
    revision=MODEL_REVISION,
    local_files_only=True,
    device="cpu",
    is_trainable=False,
):
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
        use_safetensors=True,
        cache_dir=_hf_cache_dir(),
    ).float()
    base_model.config.pad_token_id = base_model.config.eos_token_id
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=is_trainable)
    model.to(device)
    model.eval()
    return model


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100.0 * trainable / total, 4),
    }


def generate_and_score(
    model,
    tokenizer,
    samples,
    taxonomy,
    device,
    batch_size=32,
    max_new_tokens=64,
    output_dir=None,
    csv_filename="sft_baseline_eval.csv",
    log_progress=False,
):
    """Evaluate with exact greedy decoding and checkpoint rules matching baseline/GPT2."""
    was_training = model.training
    prev_use_cache = getattr(model.config, "use_cache", False)
    prev_padding_side = tokenizer.padding_side
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"

    predictions = []
    elapsed = 0.0
    out_dir = Path(output_dir) if output_dir is not None else None
    predictions_path = out_dir / "predictions.jsonl" if out_dir else None
    csv_path = out_dir / csv_filename if out_dir else None
    metrics_path = out_dir / "metrics.json" if out_dir else None

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        if predictions_path.exists():
            predictions_path.unlink()
        export_csv(csv_path, [], samples)

    try:
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            inputs = tokenizer([row["prompt"] for row in batch], return_tensors="pt", padding=True).to(device)
            tick = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            token_rows = generated[:, inputs["input_ids"].shape[1] :].cpu().tolist()
            seconds = time.perf_counter() - tick
            batch_rows = []
            for item, tokens in zip(batch, token_rows):
                has_eos = tokenizer.eos_token_id in tokens
                token_count = tokens.index(tokenizer.eos_token_id) + 1 if has_eos else len(tokens)
                output = tokenizer.decode(tokens[:token_count], skip_special_tokens=True)
                result = {
                    "source_id": item["source_id"],
                    "group_id": item["group_id"],
                    "instruction": item["instruction"],
                    "target": item["target"],
                    "output": output,
                    "generated_tokens": token_count,
                    "hit_length_limit": not has_eos and token_count == max_new_tokens,
                    "batch_seconds_share": seconds / len(batch),
                    **score_output(output, item["target"], taxonomy),
                }
                batch_rows.append(result)
                predictions.append(result)

            elapsed += seconds
            metrics = summarize(predictions, len(samples), elapsed)
            if out_dir is not None:
                with predictions_path.open("a", encoding="utf-8") as stream, csv_path.open(
                    "a", newline="", encoding="utf-8"
                ) as csv_stream:
                    writer = csv.DictWriter(csv_stream, fieldnames=CSV_FIELDS)
                    for row, item in zip(batch_rows, batch):
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        writer.writerow(csv_record(row, item))
                write_json(metrics_path, metrics)
            if log_progress:
                print(
                    f"  Eval {len(predictions)}/{len(samples)} | "
                    f"JSON {metrics['rates']['json_valid']:.1%} | "
                    f"schema {metrics['rates']['schema_compliant']:.1%} | "
                    f"all_correct {metrics['rates']['all_correct']:.1%}",
                    flush=True,
                )
    finally:
        tokenizer.padding_side = prev_padding_side
        model.config.use_cache = prev_use_cache
        if was_training:
            model.train()

    return summarize(predictions, len(samples), elapsed), predictions


def verify_adapter_reload(
    live_model,
    adapter_dir,
    tokenizer,
    probe_samples,
    taxonomy,
    device,
    model_id=MODEL_ID,
    revision=MODEL_REVISION,
    local_files_only=True,
):
    """Cold-reload base model + saved LoRA adapter and verify identical greedy outputs."""
    reloaded = load_saved_lora_model(
        adapter_dir,
        model_id=model_id,
        revision=revision,
        local_files_only=local_files_only,
        device=device,
    )
    _, live_preds = generate_and_score(
        live_model, tokenizer, probe_samples, taxonomy, device, batch_size=len(probe_samples)
    )
    _, reloaded_preds = generate_and_score(
        reloaded, tokenizer, probe_samples, taxonomy, device, batch_size=len(probe_samples)
    )
    live_outputs = [row["output"] for row in live_preds]
    reloaded_outputs = [row["output"] for row in reloaded_preds]
    if live_outputs != reloaded_outputs:
        raise RuntimeError("Reloaded LoRA adapter produced different outputs from in-memory model")
    return reloaded

def train_lora_sft(
    model,
    tokenizer,
    train_examples,
    val_subset,
    taxonomy,
    config: SFTConfig,
    device,
    adapter_dir,
):
    dataset = CompletionOnlyDataset(train_examples, tokenizer)
    collator = CompletionOnlyCollator(tokenizer.pad_token_id)
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=config.learning_rate, weight_decay=config.weight_decay)

    if config.mode == "sanity":
        total_updates = config.sanity_steps
        epochs = math.ceil(total_updates * config.grad_accum_steps / max(1, len(loader)))
    else:
        updates_per_epoch = math.ceil(len(loader) / config.grad_accum_steps)
        total_updates = updates_per_epoch * config.epochs
        epochs = config.epochs

    warmup_steps = max(1, round(total_updates * config.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max(1, total_updates))

    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_score = -1.0
    best_epoch = 0
    global_step = 0
    micro_step = 0
    start_time = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, epochs + 1):
        epoch_loss_sum = 0.0
        epoch_batches = 0
        epoch_tick = time.perf_counter()
        for batch in loader:
            micro_step += 1
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            raw_loss = outputs.loss
            (raw_loss / config.grad_accum_steps).backward()
            epoch_loss_sum += float(raw_loss.detach().cpu())
            epoch_batches += 1

            is_last_batch = epoch_batches == len(loader)
            if micro_step % config.grad_accum_steps == 0 or is_last_batch:
                torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if config.mode == "sanity" and (global_step % 10 == 0 or global_step == total_updates):
                    avg_loss = epoch_loss_sum / max(1, epoch_batches)
                    print(f"  [Sanity] step {global_step}/{total_updates} | loss={avg_loss:.4f}", flush=True)
                elif config.mode != "sanity" and global_step % 20 == 0:
                    avg_loss = epoch_loss_sum / max(1, epoch_batches)
                    lr_now = scheduler.get_last_lr()[0]
                    print(
                        f"  Epoch {epoch}/{epochs} | step {global_step}/{total_updates} | "
                        f"loss={avg_loss:.4f} | lr={lr_now:.2e}",
                        flush=True,
                    )

                if config.mode == "sanity" and global_step >= total_updates:
                    break

        epoch_seconds = time.perf_counter() - epoch_tick
        mean_train_loss = epoch_loss_sum / max(1, epoch_batches)
        should_eval = (
            config.mode != "sanity"
            or global_step >= total_updates
            or epoch == 1
            or epoch % 10 == 0
        )
        if not should_eval:
            if config.mode == "sanity" and global_step >= total_updates:
                break
            continue

        if device.type == "mps":
            torch.mps.empty_cache()

        eval_pool = train_examples if config.mode == "sanity" else val_subset
        eval_metrics, _ = generate_and_score(
            model,
            tokenizer,
            eval_pool,
            taxonomy,
            device,
            batch_size=config.eval_batch_size,
            max_new_tokens=config.max_new_tokens,
        )
        if device.type == "mps":
            torch.mps.empty_cache()
        all_correct_rate = eval_metrics["rates"]["all_correct"]
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(mean_train_loss, 6),
            "epoch_seconds": round(epoch_seconds, 2),
            "eval_split": "train_sanity" if config.mode == "sanity" else "val_subset",
            "eval_size": len(eval_pool),
            "rates": eval_metrics["rates"],
            "mean_reward": eval_metrics["mean_reward"],
            "length_limit_count": eval_metrics["length_limit_count"],
        }
        history.append(record)
        print(
            f"Epoch {epoch}/{epochs} done in {epoch_seconds:.1f}s | loss={mean_train_loss:.4f} | "
            f"{record['eval_split']} JSON={eval_metrics['rates']['json_valid']:.1%} | "
            f"all_correct={all_correct_rate:.1%} | len_limit={eval_metrics['length_limit_count']}",
            flush=True,
        )

        score_key = all_correct_rate + 1e-4 * (eval_metrics["mean_reward"] or 0.0)
        if score_key >= best_score:
            best_score = score_key
            best_epoch = epoch
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)

        if config.mode == "sanity" and global_step >= total_updates:
            break

    return {
        "history": history,
        "best_epoch": best_epoch,
        "global_steps": global_step,
        "training_seconds": round(time.perf_counter() - start_time, 3),
    }


def run_sft_experiment(
    config: SFTConfig,
    output_dir,
    csv_path=DEFAULT_CSV_PATH,
    val_sample_dir=DEFAULT_VAL_SAMPLE_DIR,
    splits_dir=DEFAULT_SPLITS_DIR,
    evaluate_full_validation=True,
):
    set_seed(config.seed)
    device = resolve_device(config.device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = prepare_or_load_splits(
        csv_path=csv_path, val_sample_dir=val_sample_dir, splits_dir=splits_dir, seed=config.seed
    )
    taxonomy = bundle["taxonomy"]
    sft_pool = bundle["sft_examples"]
    val_samples = bundle["val_samples"]

    if config.mode == "sanity":
        train_rows = select_stratified_subset(bundle["partitions"]["sft"], config.sanity_size, seed=config.seed)
        train_examples = [format_sft_example(row, taxonomy) for row in train_rows]
    elif config.mode == "pilot":
        train_rows = select_stratified_subset(bundle["partitions"]["sft"], config.pilot_size, seed=config.seed)
        train_examples = [format_sft_example(row, taxonomy) for row in train_rows]
    elif config.mode == "full":
        train_examples = sft_pool
    else:
        raise ValueError(f"Unknown mode: {config.mode}")

    val_subset = val_samples[: min(config.val_subset_size, len(val_samples))]

    tokenizer = load_tokenizer(local_files_only=config.local_files_only)
    model = build_lora_model(
        lora_r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        local_files_only=config.local_files_only,
        device=device,
    )
    param_stats = count_parameters(model)
    print(
        f"Mode={config.mode} | device={device} | train={len(train_examples)} | "
        f"trainable={param_stats['trainable_params']:,}/{param_stats['total_params']:,} "
        f"({param_stats['trainable_pct']}%)",
        flush=True,
    )

    adapter_dir = output_dir / "best_adapter"
    train_info = train_lora_sft(
        model=model,
        tokenizer=tokenizer,
        train_examples=train_examples,
        val_subset=val_subset,
        taxonomy=taxonomy,
        config=config,
        device=device,
        adapter_dir=adapter_dir,
    )

    reloaded = load_saved_lora_model(
        adapter_dir, local_files_only=config.local_files_only, device=device
    )
    if train_info["best_epoch"] == train_info["history"][-1]["epoch"]:
        verify_adapter_reload(
            model,
            adapter_dir,
            tokenizer,
            val_subset[:8],
            taxonomy,
            device,
            local_files_only=config.local_files_only,
        )

    pkg_versions = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ("torch", "transformers", "peft", "accelerate", "huggingface_hub", "tokenizers", "safetensors")
    }
    run_meta = {
        "protocol": PROTOCOL_VERSION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "val_sample_sha256": bundle["val_manifest"]["sample_sha256"],
        "device_used": str(device),
        "dtype": "float32",
        "lora_target_modules": list(LORA_TARGET_MODULES),
        "fan_in_fan_out": True,
        "parameter_counts": param_stats,
        "train_example_count": len(train_examples),
        "train_source_ids": [ex["source_id"] for ex in train_examples],
        "config": asdict(config),
        "versions": pkg_versions,
    }
    write_json(output_dir / "run_config.json", run_meta)
    write_json(output_dir / "training_history.json", train_info)

    full_val_metrics = None
    predictions = None
    if evaluate_full_validation:
        print(f"\nEvaluating best SFT adapter on full {len(val_samples)} validation examples...", flush=True)
        full_val_metrics, predictions = generate_and_score(
            reloaded,
            tokenizer,
            val_samples,
            taxonomy,
            device,
            batch_size=config.eval_batch_size,
            max_new_tokens=config.max_new_tokens,
            output_dir=output_dir,
            csv_filename="baseline.csv",
            log_progress=True,
        )

    baseline_metrics_path = Path(val_sample_dir) / "metrics.json"
    baseline_rates = (
        json.loads(baseline_metrics_path.read_text(encoding="utf-8"))["rates"]
        if baseline_metrics_path.exists()
        else None
    )
    summary = {
        "mode": config.mode,
        "device": str(device),
        "train_examples": len(train_examples),
        "best_epoch": train_info["best_epoch"],
        "training_seconds": train_info["training_seconds"],
        "adapter_dir": str(adapter_dir),
        "last_eval_record": train_info["history"][-1],
        "full_validation_metrics": full_val_metrics,
        "original_gpt2_baseline_rates": baseline_rates,
    }
    write_json(output_dir / "summary.json", summary)
    return {
        "summary": summary,
        "train_info": train_info,
        "full_val_metrics": full_val_metrics,
        "predictions": predictions,
    }

