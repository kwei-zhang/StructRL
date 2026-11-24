"""Evaluate a saved Medium LoRA adapter (or the base model) on the held-out test split.

Usage (from the StructRL root):
  .venv/bin/python yuehengshi/eval_test_medium.py <adapter_dir|base> <output_dir>
"""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

from utils.data_utils import format_sft_example
from utils.sft_utils import (
    MODEL_ID, MODEL_REVISION, generate_and_score, load_saved_lora_model, load_tokenizer,
    prepare_or_load_splits, resolve_device, write_json,
)

adapter, out_dir = sys.argv[1], Path(sys.argv[2])
device = resolve_device("auto")
bundle = prepare_or_load_splits()
taxonomy = bundle["taxonomy"]
test = [format_sft_example(r, taxonomy) for r in bundle["partitions"]["test"]]
tokenizer = load_tokenizer()
if adapter == "base":
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True).to(device)
else:
    model = load_saved_lora_model(adapter, device=device)
print(f"test rows={len(test)} device={device} adapter={adapter}", flush=True)
metrics, _ = generate_and_score(model, tokenizer, test, taxonomy, device, batch_size=32,
                                output_dir=out_dir, csv_filename="test_predictions.csv")
write_json(out_dir / "metrics.json", metrics)
print(metrics["rates"], metrics["mean_reward"], flush=True)
