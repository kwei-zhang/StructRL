"""Run the fixed Bitext validation baseline through a local LM Studio server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request

from baseline.GPT2.baseline_utils import (
    CSV_FIELDS, PROTOCOL_VERSION, csv_record, export_csv, score_output,
    summarize, write_json,
)

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "baseline/GPT2/outputs/gpt2_bitext_10pct"
OUTPUT_DIR = ROOT / "baseline/Gemma4_12B/outputs/gemma4_12b_bitext_10pct"
MODEL_ID = "google/gemma-4-12b"
BASE_URL = "http://127.0.0.1:1234"
GENERATION = {
    "temperature": 0, "top_p": 1, "top_k": 1, "min_p": 0,
    "repeat_penalty": 1, "max_output_tokens": 64, "reasoning": "off",
    "context_length": 2048, "store": False, "integrations": [],
}


def request_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"},
        method="GET" if data is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def parse_response(response, model_id):
    """Keep the complete message verbatim; reject unexpected API behavior."""
    if response.get("model_instance_id") != model_id:
        raise ValueError("LM Studio returned a different model instance")
    messages = []
    for item in response["output"]:
        if item["type"] == "message":
            messages.append(item["content"])
        elif item["type"] != "reasoning" or item.get("content", "").strip():
            raise ValueError("Unexpected reasoning or tool output with reasoning disabled")
    stats = response["stats"]
    if stats.get("reasoning_output_tokens", 0):
        raise ValueError("Reasoning tokens were generated with reasoning disabled")
    if len(messages) > 1:
        raise ValueError("Expected a single assistant message")
    # A valid API response with no text still counts as an invalid model answer.
    output = messages[0] if messages else ""
    if not isinstance(output, str):
        raise ValueError("Assistant content must be text")
    generated = stats["total_output_tokens"]
    if not isinstance(generated, int) or generated < 0:
        raise ValueError("Invalid output-token count")
    return output, generated


def load_sample(sample_dir):
    sample_dir = Path(sample_dir)
    sample = [json.loads(line) for line in (sample_dir / "samples.jsonl").read_text().splitlines()]
    manifest = json.loads((sample_dir / "split.json").read_text())
    digest = hashlib.sha256(json.dumps(sample, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != manifest["sample_sha256"] or manifest["protocol"] != PROTOCOL_VERSION:
        raise ValueError("Saved samples do not match the fixed baseline protocol")
    if len(sample) != manifest["sample_size"] or [row["source_id"] for row in sample] != manifest["selected_source_ids"]:
        raise ValueError("Saved sample order or count differs from the split manifest")
    return sample, manifest


def resolve_instance(response, models, model_id, context_length):
    """Verify a renamed instance after LM Studio reloads the same model."""
    instance_id = response.get("model_instance_id")
    for model in models:
        if model["key"] == model_id:
            for instance in model.get("loaded_instances", []):
                if instance["id"] == instance_id and instance["config"]["context_length"] == context_length:
                    return instance_id
    raise ValueError("Response instance does not belong to the requested model and context")


def load_predictions(path, sample, taxonomy):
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
        scores = score_output(row["output"], item["target"], taxonomy)
        if any(row[key] != value for key, value in scores.items()):
            raise ValueError("Checkpoint scores do not match the current scorer")
        predictions.append(row)
        valid_end += len(line)
    if predictions and len(predictions) == len(lines) and not lines[-1].endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return predictions


def generate_one(item, taxonomy, base_url, model_id, generation):
    payload = {"model": model_id, "input": item["prompt"], **generation}
    tick = time.perf_counter()
    for attempt in range(3):
        try:
            response = request_json(base_url + "/api/v1/chat", payload)
            break
        except urllib.error.HTTPError as error:
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
            time.sleep(attempt + 1)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    instance_id = model_id
    if response.get("model_instance_id") != model_id:
        models = request_json(base_url + "/api/v1/models")["models"]
        instance_id = resolve_instance(response, models, model_id, generation["context_length"])
    output, generated = parse_response(response, instance_id)
    return {
        **{key: item[key] for key in ("source_id", "group_id", "instruction", "target")},
        "output": output, "generated_tokens": generated,
        "hit_length_limit": generated >= generation["max_output_tokens"],
        "request_seconds": time.perf_counter() - tick,
        "request_attempts": attempt + 1,
        "api_response": response,
        **score_output(output, item["target"], taxonomy),
    }


def run_baseline(output_dir=OUTPUT_DIR, sample_dir=SAMPLE_DIR, base_url=BASE_URL,
                 model_id=MODEL_ID, concurrency=4, max_examples=None):
    """Prevent a notebook and CLI process from writing the same run concurrently."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This baseline is already running; inspect metrics.json for progress") from None
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()) + "\n")
        lock.flush()
        return _run_baseline(out, sample_dir, base_url, model_id, concurrency, max_examples)


def _run_baseline(output_dir, sample_dir, base_url, model_id, concurrency, max_examples):
    """Resume the full fixed sample; max_examples only limits a smoke-test run."""
    if concurrency < 1 or (max_examples is not None and max_examples < 1):
        raise ValueError("Concurrency and max_examples must be positive")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample, manifest = load_sample(sample_dir)
    taxonomy = manifest["taxonomy"]
    config = {
        "protocol": PROTOCOL_VERSION, "sample_sha256": manifest["sample_sha256"],
        "model_id": model_id, "model_revision": None,
        "revision_note": "Exact weight revision is not exposed by the LM Studio API.",
        "backend": "LM Studio native REST API", "endpoint": base_url + "/api/v1/chat",
        "generation": GENERATION, "concurrency": concurrency,
        "prompt_wrapping": "LM Studio applies the model's chat template to a single user input.",
        "postprocessing": "Score the complete assistant message verbatim; no JSON repair or extraction.",
        "length_limit_detection": "total_output_tokens >= max_output_tokens; API has no explicit finish reason.",
        "sampling_seed": manifest["seed"],
    }
    config_path = out / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing output has a different configuration; choose a new output directory")
    for name in ("samples.jsonl", "split.json"):
        source, destination = Path(sample_dir) / name, out / name
        if destination.exists() and destination.read_bytes() != source.read_bytes():
            raise ValueError("Existing output uses a different sample")
        if not destination.exists():
            shutil.copyfile(source, destination)
    write_json(config_path, config)
    checkpoint = out / "predictions.jsonl"
    predictions = load_predictions(checkpoint, sample, taxonomy)
    export_csv(out / "baseline.csv", predictions, sample)
    elapsed = sum(row["batch_seconds_share"] for row in predictions)
    metrics = summarize(predictions, len(sample), elapsed)
    write_json(out / "metrics.json", metrics)
    stop = len(sample) if max_examples is None else min(max_examples, len(sample))
    if len(predictions) >= stop:
        print(f"Loaded {len(predictions)}/{len(sample)} saved predictions. Status: {metrics['status']}")
        return metrics, predictions

    models = request_json(base_url + "/api/v1/models")["models"]
    model = next((item for item in models if item["key"] == model_id), None)
    if model is None or "off" not in model.get("capabilities", {}).get("reasoning", {}).get("allowed_options", []):
        raise ValueError("Expected Gemma model with support for disabling reasoning")
    metadata_path = out / "model_metadata.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        stable_keys = ("key", "architecture", "quantization", "size_bytes", "format", "selected_variant")
        if any(previous.get(key) != model.get(key) for key in stable_keys):
            raise ValueError("Loaded model metadata changed; choose a new output directory")
    else:
        write_json(metadata_path, model)
    print(f"Running {model_id}: {len(predictions)}/{len(sample)} saved, concurrency={concurrency}", flush=True)
    with ThreadPoolExecutor(max_workers=concurrency) as pool, checkpoint.open("a", encoding="utf-8") as stream, (out / "baseline.csv").open("a", newline="", encoding="utf-8") as csv_stream:
        writer = csv.DictWriter(csv_stream, fieldnames=CSV_FIELDS)
        for start in range(len(predictions), stop, concurrency):
            pause_path = out / "PAUSE"
            if pause_path.exists():
                pause_path.unlink()
                metrics["run_state"] = "paused"
                write_json(out / "metrics.json", metrics)
                print(f"Paused at {len(predictions)}/{len(sample)} saved predictions.", flush=True)
                break
            batch = sample[start:min(start + concurrency, stop)]
            tick = time.perf_counter()
            futures = [pool.submit(generate_one, item, taxonomy, base_url, model_id, GENERATION) for item in batch]
            results = [future.result() for future in futures]
            seconds = time.perf_counter() - tick
            for row, item in zip(results, batch):
                row["batch_seconds_share"] = seconds / len(batch)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                writer.writerow(csv_record(row, item))
            stream.flush()
            csv_stream.flush()
            predictions.extend(results)
            elapsed += seconds
            metrics = summarize(predictions, len(sample), elapsed)
            write_json(out / "metrics.json", metrics)
            count = len(predictions)
            eta = elapsed / count * (len(sample) - count)
            print(f"{count}/{len(sample)} | JSON {metrics['rates']['json_valid']:.2%} | all correct {metrics['rates']['all_correct']:.2%} | elapsed {elapsed:.1f}s | ETA {eta / 60:.1f} min", flush=True)
    print(f"Status: {metrics['status']}. CSV: {out / 'baseline.csv'}", flush=True)
    return metrics, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-examples", type=int)
    args = parser.parse_args()
    run_baseline(output_dir=args.output_dir, base_url=args.base_url,
                 concurrency=args.concurrency, max_examples=args.max_examples)
