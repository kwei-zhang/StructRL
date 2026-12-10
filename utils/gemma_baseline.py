"""Run the fixed Bitext validation baseline for Gemma 4 E4B or E2B, Gemma 3 1B, or Gemma 2 2B, with Hugging Face transformers.

Built for a CUDA GPU with bfloat16 support (Colab L4 or A100). Reuses the GPT-2
validation sample, prompts, and strict scorer, and resumes from predictions.jsonl.
Choose the model with --model (e4b by default) or MODELS[name] from Python.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import time

from utils.baseline_utils import (
    CSV_FIELDS, CSV_NAME, DATASET_ID, DATASET_REVISION, PROTOCOL_VERSION,
    build_prompt, csv_record, export_csv, load_predictions, load_rows,
    load_sample, score_output, select_sample, summarize, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "baseline/GPT2/outputs/gpt2_bitext_10pct"
# Gemma 4 (multimodal): the audio encoder has no SDPA support; it is unused for text-only prompts.
ATTN_IMPLEMENTATION = {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
GEMMA4_FAMILY = {
    "attn_implementation": ATTN_IMPLEMENTATION,
    "end_of_turn": "<turn|>",
    # Attention and MLP projections of the text decoder only; vision and audio towers stay frozen.
    "lora_target_modules": (r"model\.language_model\.layers\.\d+\."
                            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"),
}
# Gemma 3 1B is a text-only decoder (Gemma3ForCausalLM) with its own turn markers.
GEMMA3_TEXT_FAMILY = {
    "attn_implementation": "sdpa",
    "end_of_turn": "<end_of_turn>",
    "lora_target_modules": (r"model\.layers\.\d+\."
                            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"),
}
# Gemma 2 2B (Gemma2ForCausalLM): the same module names and turn markers as Gemma 3 text. Its attention
# logits are soft-capped, which only the eager implementation applies (SDPA would silently skip it).
GEMMA2_FAMILY = {**GEMMA3_TEXT_FAMILY, "attn_implementation": "eager"}
# Each entry names its Drive and run-folder prefix (`slug`) and its local folder (`dir`).
# Models in one family share the chat template, stop tokens, and attention settings.
# Revisions are pinned; pass --revision to evaluate a different snapshot.
MODELS = {
    # Revision checked on 2026-11-22.
    "e4b": {"model_id": "google/gemma-4-E4B-it", "revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
            "slug": "gemma4_e4b", "dir": "Gemma4_E4B", **GEMMA4_FAMILY},
    # Revision checked on 2026-11-23.
    "e2b": {"model_id": "google/gemma-4-E2B-it", "revision": "4adf15748de9e1a0097b6274cee9c15836c41c37",
            "slug": "gemma4_e2b", "dir": "Gemma4_E2B", **GEMMA4_FAMILY},
    # Revision checked on 2026-11-27. Gated: accept the Gemma license on Hugging Face and set HF_TOKEN.
    "1b": {"model_id": "google/gemma-3-1b-it", "revision": "dcc83ea841ab6100d6b47a070329e1ba4cf78752",
           "slug": "gemma3_1b", "dir": "Gemma3_1B", **GEMMA3_TEXT_FAMILY},
    # Revision checked on 2026-12-02. Gated like Gemma 3 1B.
    "2b": {"model_id": "google/gemma-2-2b-it", "revision": "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8",
           "slug": "gemma2_2b", "dir": "Gemma2_2B", **GEMMA2_FAMILY},
}
for _settings in MODELS.values():
    _settings["output_dir"] = ROOT / "baseline" / _settings["dir"] / "outputs" / f"{_settings['slug']}_bitext_10pct"
# E4B stays the default, so existing E4B runs and their run_config.json files are unchanged.
DEFAULT_MODEL = "e4b"
OUTPUT_DIR = MODELS[DEFAULT_MODEL]["output_dir"]
MODEL_ID = MODELS[DEFAULT_MODEL]["model_id"]
MODEL_REVISION = MODELS[DEFAULT_MODEL]["revision"]
SEED = 42
# Fingerprints of the fixed validation sample, so a rebuilt sample must match exactly.
SOURCE_CSV_SHA256 = "6f81102b0100b97b8468eb04368033a23206bf1fde9d53500d5806ec1001a434"
SAMPLE_SHA256 = "854a5c34a38a975e66d667ff1b4459f1ba92bda5944f0c366a613e9c639a9754"
MAX_NEW_TOKENS = 64
# Gemma 4 thinking markers. Gemma 3 has no thinking mode, so they never appear there.
THINKING_MARKERS = ("<|think|>", "<|channel>", "<channel|>")


def settings_for(model_id):
    """The MODELS entry for a Hugging Face model id (several keys never share one id)."""
    for settings in MODELS.values():
        if settings["model_id"] == model_id:
            return settings
    raise ValueError(f"{model_id} is not in MODELS; add an entry with its attention, turn, and LoRA settings")


def attn_implementation(model_id):
    return settings_for(model_id)["attn_implementation"]


def download_bitext_csv():
    """Download the pinned Bitext CSV (cached by huggingface_hub) and verify its hash."""
    from huggingface_hub import hf_hub_download
    csv_path = Path(hf_hub_download(DATASET_ID, CSV_NAME, repo_type="dataset", revision=DATASET_REVISION))
    if hashlib.sha256(csv_path.read_bytes()).hexdigest() != SOURCE_CSV_SHA256:
        raise ValueError("Downloaded Bitext CSV differs from the pinned source file")
    return csv_path


def prepare_sample(sample_dir, csv_path=None):
    """Rebuild samples.jsonl and split.json from the pinned Bitext CSV.

    The GPT-2 outputs are not tracked in git, so a fresh Colab clone recreates the
    sample here and verifies it against the recorded hashes.
    """
    sample_dir = Path(sample_dir)
    if (sample_dir / "samples.jsonl").exists() and (sample_dir / "split.json").exists():
        sample, manifest = load_sample(sample_dir)
        if manifest["sample_sha256"] != SAMPLE_SHA256:
            raise ValueError("Existing sample differs from the fixed validation sample")
        return sample, manifest
    csv_path = download_bitext_csv() if csv_path is None else Path(csv_path)
    csv_digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if csv_digest != SOURCE_CSV_SHA256:
        raise ValueError("Downloaded Bitext CSV differs from the pinned source file")
    rows, taxonomy = load_rows(csv_path)
    selected, excluded = select_sample(rows, SEED)
    sample = [
        {"source_id": row["source_id"], "group_id": row["group_id"], "instruction": row["instruction"],
         "prompt": build_prompt(row["instruction"], taxonomy),
         "target": {"category": row["category"], "intent": row["intent"]}}
        for row in selected
    ]
    digest = hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != SAMPLE_SHA256:
        raise ValueError("Rebuilt sample differs from the fixed validation sample")
    # Same fields and order as the GPT-2 notebook, so split.json is byte-identical.
    manifest = {
        "dataset_id": DATASET_ID, "dataset_reference_revision": DATASET_REVISION,
        "source_csv_sha256": csv_digest, "source_rows": len(rows), "sample_size": len(sample),
        "sample_fraction": len(sample) / len(rows), "seed": SEED, "split_role": "validation",
        "protocol": PROTOCOL_VERSION, "taxonomy": taxonomy,
        "source_intent_counts": dict(sorted(Counter(row["intent"] for row in rows).items())),
        "sample_intent_counts": dict(sorted(Counter(row["intent"] for row in selected).items())),
        "selected_source_ids": [row["source_id"] for row in selected],
        "selected_group_ids": sorted({row["group_id"] for row in selected}),
        "train_excluded_source_ids": excluded,
        "extra_excluded_duplicate_rows": len(excluded) - len(sample),
        "grouping": "NFKC + casefold + whitespace normalization; semantic near-duplicates not detected",
        "sample_sha256": digest,
    }
    sample_dir.mkdir(parents=True, exist_ok=True)
    write_json(sample_dir / "split.json", manifest)
    with (sample_dir / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for row in sample:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return load_sample(sample_dir)


def render_prompts(tokenizer, sample):
    """Apply the model's chat template with thinking disabled; fail if thinking leaks in.

    Gemma 3 templates ignore enable_thinking, which is harmless.
    """
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for item in sample
    ]
    if any(marker in text for text in texts for marker in THINKING_MARKERS):
        raise ValueError("Chat template enabled thinking; expected enable_thinking=False to disable it")
    return texts


def stop_token_ids(generation_config):
    ids = generation_config.eos_token_id
    return {ids} if isinstance(ids, int) else set(ids)


def decode_batch(tokenizer, sequences, prompt_width, stop_ids):
    """Return (text, generated_tokens, hit_length_limit) for each left-padded row."""
    results = []
    for row in sequences[:, prompt_width:].tolist():
        stop = next((index for index, token in enumerate(row) if token in stop_ids), None)
        kept = row if stop is None else row[:stop]
        raw = tokenizer.decode(kept, skip_special_tokens=False)
        if any(marker in raw for marker in THINKING_MARKERS):
            raise ValueError("Model produced thinking output with thinking disabled")
        text = tokenizer.decode(kept, skip_special_tokens=True)
        generated = len(row) if stop is None else stop + 1
        results.append((text, generated, stop is None))
    return results


def require_bf16_cuda():
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Needs a CUDA GPU that runs bfloat16 (A100, H100, G4, L4; a T4 emulates it, "
                           "slowly, with a recent PyTorch)")


def load_tokenizer(model_id=MODEL_ID, revision=MODEL_REVISION):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")


def load_model(model_id=MODEL_ID, revision=MODEL_REVISION, adapter_dir=None, device_map="cuda"):
    """Load the bfloat16 base model, optionally with a saved LoRA adapter, in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, device_map=device_map,
        attn_implementation=attn_implementation(model_id),
    )
    if adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    return model.eval()


def generate_outputs(model, tokenizer, texts, stop_ids):
    """Greedy-decode rendered prompts; return (text, generated_tokens, hit_length_limit) per row."""
    import torch
    # The rendered text already starts with <bos>, so do not add it again.
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        sequences = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
            temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id, use_cache=True,
        )
    return decode_batch(tokenizer, sequences.cpu(), inputs["input_ids"].shape[1], stop_ids)


def adapter_fingerprint(adapter_dir):
    """Hash the adapter files, so an evaluation cannot silently switch adapters."""
    adapter_dir = Path(adapter_dir)
    return {name: hashlib.sha256((adapter_dir / name).read_bytes()).hexdigest()
            for name in ("adapter_config.json", "adapter_model.safetensors")}


def environment_record(torch):
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "accelerate", "huggingface_hub", "tokenizers", "safetensors")},
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "colab": "COLAB_RELEASE_TAG" in os.environ,
    }


def append_environment(out, record):
    """Keep one record per session, since Colab may upgrade packages between sessions."""
    path = out / "environment.json"
    sessions = json.loads(path.read_text())["sessions"] if path.exists() else []
    sessions.append(record)
    write_json(path, {"sessions": sessions})


def run_baseline(output_dir=OUTPUT_DIR, sample_dir=SAMPLE_DIR, model_id=MODEL_ID,
                 revision=MODEL_REVISION, batch_size=16, max_examples=None, adapter_dir=None,
                 protocol=PROTOCOL_VERSION, expected_sample_sha256=SAMPLE_SHA256, scorer=None):
    """Prevent two processes from writing the same run concurrently.

    `protocol` and `expected_sample_sha256` default to the fixed Bitext validation sample;
    another dataset (MASSIVE) passes its own, and the run config records that protocol.
    `scorer` defaults to the strict Medium scorer; the Hard task passes its own, and only
    then does the run config record the scorer's name.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This baseline is already running; inspect metrics.json for progress") from None
        except OSError:
            # Some network filesystems (such as Google Drive in Colab) do not support flock.
            print("File locking is unavailable here; do not run this output directory twice at once.", flush=True)
        return _run_baseline(out, Path(sample_dir), model_id, revision, batch_size, max_examples, adapter_dir,
                             protocol, expected_sample_sha256, scorer)


def _run_baseline(out, sample_dir, model_id, revision, batch_size, max_examples, adapter_dir,
                  protocol=PROTOCOL_VERSION, expected_sample_sha256=SAMPLE_SHA256, scorer=None):
    """Resume the full fixed sample; max_examples only limits a smoke-test run."""
    if batch_size < 1 or (max_examples is not None and max_examples < 1):
        raise ValueError("batch_size and max_examples must be positive")
    sample, manifest = load_sample(sample_dir, protocol=protocol)
    if manifest["sample_sha256"] != expected_sample_sha256:
        raise ValueError("Sample differs from the fixed validation sample")
    taxonomy = manifest["taxonomy"]
    for name in ("samples.jsonl", "split.json"):
        source, destination = sample_dir / name, out / name
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise ValueError("Existing output uses a different sample")
        if not destination.exists():
            shutil.copyfile(source, destination)
    checkpoint = out / "predictions.jsonl"
    predictions = load_predictions(checkpoint, sample, taxonomy, scorer)
    export_csv(out / "baseline.csv", predictions, sample)
    elapsed = sum(row["batch_seconds_share"] for row in predictions)
    metrics = summarize(predictions, len(sample), elapsed)
    write_json(out / "metrics.json", metrics)
    stop = len(sample) if max_examples is None else min(max_examples, len(sample))
    if len(predictions) >= stop:
        print(f"Loaded {len(predictions)}/{len(sample)} saved predictions. Status: {metrics['status']}")
        return metrics, predictions

    import torch
    from transformers import set_seed
    require_bf16_cuda()
    set_seed(SEED)
    tokenizer = load_tokenizer(model_id, revision)
    texts = render_prompts(tokenizer, sample)
    template_sha256 = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    config = {
        "protocol": protocol, "sample_sha256": manifest["sample_sha256"],
        "model_id": model_id, "model_revision": revision,
        "backend": "Hugging Face transformers generate()", "device": "cuda", "dtype": "bfloat16",
        "attn_implementation": attn_implementation(model_id), "seed": SEED, "batch_size": batch_size,
        "padding_side": "left",
        "generation": {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "num_beams": 1,
                       "repetition_penalty": 1.0},
        "prompt_wrapping": "Single user turn through the tokenizer chat template, add_generation_prompt=True, enable_thinking=False.",
        "chat_template_sha256": template_sha256,
        "first_rendered_prompt_sha256": hashlib.sha256(texts[0].encode()).hexdigest(),
        "postprocessing": "Decode tokens before the first stop token with skip_special_tokens=True; no JSON repair or extraction.",
        "length_limit_detection": "No stop token within max_new_tokens.",
        "sampling_seed": manifest["seed"],
    }
    if adapter_dir is not None:
        # Only adapter runs carry these keys, so existing base-model configs still match.
        config["adapter_sha256"] = adapter_fingerprint(adapter_dir)
        config["adapter_config"] = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    if scorer is not None:
        # Likewise, only runs with a non-default scorer record it.
        config["scorer"] = f"{scorer.__module__}.{scorer.__qualname__}"
    config_path = out / "run_config.json"
    # A configuration can only be replaced before any prediction has been saved.
    if predictions and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing output has a different configuration; choose a new output directory")
    write_json(config_path, config)
    append_environment(out, environment_record(torch))

    suffix = f" with adapter {adapter_dir}" if adapter_dir is not None else ""
    print(f"Loading {model_id}@{revision[:12]} in bfloat16{suffix}...", flush=True)
    model = load_model(model_id, revision, adapter_dir)
    stop_ids = stop_token_ids(model.generation_config)
    lengths = [len(tokenizer(text, add_special_tokens=False)["input_ids"]) for text in texts]
    write_json(out / "token_lengths.json", {"min": min(lengths), "max": max(lengths)})
    print(f"Running {len(predictions)}/{len(sample)} saved, batch_size={batch_size}, "
          f"prompt tokens {min(lengths)}-{max(lengths)}", flush=True)
    torch.cuda.reset_peak_memory_stats()

    with checkpoint.open("a", encoding="utf-8") as stream, (out / "baseline.csv").open("a", newline="", encoding="utf-8") as csv_stream:
        writer = csv.DictWriter(csv_stream, fieldnames=CSV_FIELDS)
        for start in range(len(predictions), stop, batch_size):
            pause_path = out / "PAUSE"
            if pause_path.exists():
                pause_path.unlink()
                metrics["run_state"] = "paused"
                write_json(out / "metrics.json", metrics)
                print(f"Paused at {len(predictions)}/{len(sample)} saved predictions.", flush=True)
                break
            end = min(start + batch_size, stop)
            batch = sample[start:end]
            tick = time.perf_counter()
            decoded = generate_outputs(model, tokenizer, texts[start:end], stop_ids)
            seconds = time.perf_counter() - tick
            results = []
            for item, (text, generated, hit_limit) in zip(batch, decoded):
                row = {
                    **{key: item[key] for key in ("source_id", "group_id", "instruction", "target")},
                    "output": text, "generated_tokens": generated, "hit_length_limit": hit_limit,
                    "batch_seconds_share": seconds / len(batch),
                    **(scorer or score_output)(text, item["target"], taxonomy),
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                writer.writerow(csv_record(row, item))
                results.append(row)
            stream.flush()
            csv_stream.flush()
            predictions.extend(results)
            elapsed += seconds
            metrics = summarize(predictions, len(sample), elapsed)
            metrics["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
            write_json(out / "metrics.json", metrics)
            count = len(predictions)
            eta = elapsed / count * (len(sample) - count)
            print(f"{count}/{len(sample)} | JSON {metrics['rates']['json_valid']:.2%} | "
                  f"all correct {metrics['rates']['all_correct']:.2%} | elapsed {elapsed:.1f}s | "
                  f"ETA {eta / 60:.1f} min", flush=True)
    print(f"Status: {metrics['status']}. CSV: {out / 'baseline.csv'}", flush=True)
    return metrics, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, help="Defaults to the chosen model's output folder")
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--revision", help="Defaults to the chosen model's pinned revision")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--adapter-dir", type=Path, help="Evaluate a saved LoRA adapter on top of the base model")
    parser.add_argument("--prepare-sample", action="store_true",
                        help="Rebuild the validation sample from the pinned Bitext CSV if it is missing")
    args = parser.parse_args()
    if args.prepare_sample:
        prepare_sample(args.sample_dir)
    settings = MODELS[args.model]
    run_baseline(output_dir=args.output_dir or settings["output_dir"], sample_dir=args.sample_dir,
                 model_id=settings["model_id"], revision=args.revision or settings["revision"],
                 batch_size=args.batch_size, max_examples=args.max_examples, adapter_dir=args.adapter_dir)
