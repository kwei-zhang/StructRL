"""Evaluate Gemma 4 (base or with a LoRA adapter) on MASSIVE en-US with the Bitext Medium protocol.

Same chat template, greedy decoding, 64 new tokens, and strict scorer as the Bitext
baseline (baseline/Gemma4_E4B/hf_baseline.py), which this reuses unchanged; only the
messages and the label list differ. Resumes from predictions.jsonl in the output folder.

From the project root on a CUDA machine with bfloat16 support:

    python -m evaluation.massive.run_massive_eval --model e4b --split dev
    python -m evaluation.massive.run_massive_eval --model e4b --split dev \
        --adapter-dir outputs/gemma4_e4b_sft_full_1ep/best_adapter --name sft_full_1ep
"""

import argparse
import json
from pathlib import Path

from baseline.Gemma4_E4B import hf_baseline as hb
from utils import massive_utils as mu

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "evaluation/massive/outputs"
SAMPLE_ROOT = OUTPUT_ROOT / "samples"


def sample_dir_for(split, sample_root=SAMPLE_ROOT):
    return Path(sample_root) / f"massive_en_{split}"


def resolve_base(model, adapter_dir):
    """Use the base model an adapter was trained on when its run_config.json is next to it."""
    settings = hb.MODELS[model]
    model_id, revision = settings["model_id"], settings["revision"]
    if adapter_dir is not None:
        trained_path = Path(adapter_dir).parent / "run_config.json"
        if trained_path.exists():
            trained = json.loads(trained_path.read_text())
            model_id, revision = trained["model_id"], trained["model_revision"]
        if model_id != settings["model_id"]:
            raise ValueError(f"Adapter was trained on {model_id}, not {settings['model_id']}")
    return model_id, revision


def evaluate(model="e4b", split="dev", adapter_dir=None, output_dir=None, name=None,
             sample_root=SAMPLE_ROOT, batch_size=16, max_examples=None):
    """Prepare (or verify) the MASSIVE split, then run the shared Gemma runner on it."""
    sample_dir = sample_dir_for(split, sample_root)
    sample, manifest = mu.prepare_split(sample_dir, split)
    expected = mu.tracked_manifest()
    if expected is None:
        raise FileNotFoundError(f"Tracked manifest {mu.MANIFEST_PATH} is missing")
    model_id, revision = resolve_base(model, adapter_dir)
    run_name = name or ("base" if adapter_dir is None else Path(adapter_dir).parent.name)
    out = Path(output_dir) if output_dir else OUTPUT_ROOT / f"gemma4_{model}_{run_name}_{split}"
    print(f"MASSIVE {split}: {len(sample)} examples, {len(manifest['taxonomy'])} scenarios -> {out}", flush=True)
    return hb.run_baseline(
        out, sample_dir, model_id=model_id, revision=revision, batch_size=batch_size,
        max_examples=max_examples, adapter_dir=adapter_dir, protocol=mu.PROTOCOL_VERSION,
        expected_sample_sha256=expected["splits"][split]["sample_sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(hb.MODELS), default=hb.DEFAULT_MODEL)
    parser.add_argument("--split", choices=mu.SPLITS, default="dev")
    parser.add_argument("--adapter-dir", type=Path, help="LoRA adapter to evaluate on top of the base model")
    parser.add_argument("--name", help="Run label in the default output folder name (default: base or the adapter's run folder)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-root", type=Path, default=SAMPLE_ROOT)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-examples", type=int)
    args = parser.parse_args()
    evaluate(model=args.model, split=args.split, adapter_dir=args.adapter_dir, output_dir=args.output_dir,
             name=args.name, sample_root=args.sample_root, batch_size=args.batch_size,
             max_examples=args.max_examples)
