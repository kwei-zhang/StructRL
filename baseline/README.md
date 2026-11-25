# Zero-shot baselines on Bitext

Every baseline runs on the same fixed **2,687-message validation set**: 10% of Bitext, stratified by intent with seed 42. All 27 intents are covered. Every model gets the same prompt, which lists all allowed labels and their category mapping but never the answer. Decoding is greedy with at most 64 new tokens. Each full output is scored by `utils.baseline_utils.score_output`, with no JSON repair, no extraction of JSON fragments, and no constrained decoding.

## GPT-2 (`GPT2/`, local)

Open [GPT2/run_baseline.ipynb](GPT2/run_baseline.ipynb) with the project's `.venv` kernel and run the cells in order. The notebook has five steps: configuration, preparing the 10% sample, loading GPT-2, generating and saving the CSV, and inspecting the results. If you only need the data, stop after step 2.

- The notebook reads the pinned Bitext CSV from `data/raw/`; the download link is in the [top-level README](../README.md#data-and-splits). The first time you run it, set `LOCAL_FILES_ONLY = False` so the model can be downloaded.
- The model cache defaults to `.cache/huggingface/`. An existing `HF_HOME` setting takes precedence.
- Outputs go to the git-ignored `baseline/GPT2/outputs/gpt2_bitext_10pct/`: `baseline.csv`, `predictions.jsonl`, `metrics.json`, `samples.jsonl`, `split.json`, `run_config.json`, and `token_lengths.json`. The Gemma runner and the GPT-2 training code read this folder's `samples.jsonl` and `split.json`. On Colab, the Gemma runner rebuilds them from the CSV.
- A run is complete only when `metrics.json` has `status=complete` and `evaluated=2687`. Rerunning the generation cell resumes from `predictions.jsonl`. If you change the model, seed, device, batch size, or generation settings, use a new `OUTPUT_DIR`.
- `split.json` lists `train_excluded_source_ids`: 953 rows outside the sample whose normalized message matches a validation message. Training splits exclude these rows. Duplicate detection covers Unicode, case, and whitespace normalization only. It does not catch semantic near-duplicates.

`baseline.csv` is UTF-8 with a BOM. A record can span several physical lines, so read it with a CSV parser.

| Column | Contents |
| --- | --- |
| `source_id` | Zero-based data-row index in the original CSV |
| `instruction`, `prompt` | Customer message and full model input |
| `expected_category`, `expected_intent`, `target_json` | Reference labels and JSON answer |
| `model_output` | Raw output, unrepaired |
| `json_valid`, `schema_compliant` | Strict JSON parse; required keys, types, and allowed values |
| `category_correct`, `intent_correct`, `all_correct` | Label checks |
| `reward`, `failure_reason` | Rule-based reward and the reason for any failure |
| `generated_tokens`, `hit_length_limit` | Output length, and whether generation reached the token limit |

Result (2026-11-16, CPU, float32, batch 16): every one of the 2,687 outputs failed strict JSON parsing and hit the 64-token limit, so every metric is 0%.

## Gemma 4 E4B and E2B (`Gemma4_E4B/`, `Gemma4_E2B/`, Colab)

Open [Gemma4_E4B/Colab_Gemma_E4B.ipynb](Gemma4_E4B/Colab_Gemma_E4B.ipynb) or [Gemma4_E2B/Colab_Gemma_E2B.ipynb](Gemma4_E2B/Colab_Gemma_E2B.ipynb) in Colab with an **L4 or A100**. A T4 does not support bfloat16. In bfloat16, E4B needs about 16 GB and E2B about 10 GB. The notebook goes through these steps:

1. Mounts Drive.
2. Gets the code: clones the branch set by `BRANCH` with a read-only `GITHUB_TOKEN` Colab secret, or falls back to `MyDrive/StructRL_colab/StructRL`.
3. Installs `transformers>=5.5`.
4. Rebuilds the validation sample.
5. Runs a 32-example smoke test, then the full set.

Each notebook writes to its own Drive folder, `MyDrive/StructRL_colab/outputs/gemma4_<model>_bitext_10pct`.

Both notebooks use the shared runner [utils/gemma_baseline.py](../utils/gemma_baseline.py), which also runs from the project root on any CUDA machine:

```bash
python -m utils.gemma_baseline --model e2b --prepare-sample
```

- Models: `google/gemma-4-E4B-it` at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (`--model e4b`, the default) and `google/gemma-4-E2B-it` at revision `4adf15748de9e1a0097b6274cee9c15836c41c37` (`--model e2b`). The two models share the chat template, tokenizer, stop tokens, and audio tower, so prompts, decoding, and attention settings are identical.
- The prompt is a single user turn through the chat template with `enable_thinking=False`. The run stops if a thinking marker appears in the rendered prompt or in the output. Batch size is 16. `hit_length_limit` means no stop token appeared within 64 tokens.
- The runner downloads the pinned Bitext CSV and rebuilds the 2,687-message sample. It refuses to run unless both the CSV hash and the sample hash match the GPT-2 split.
- Runs resume from `predictions.jsonl`. To stop after the current batch, create a `PAUSE` file in the output folder. Package versions and the GPU are recorded per session in `environment.json`. Changing the batch size, revision, or chat template requires a new output folder.
- `--adapter-dir` evaluates a LoRA adapter with the same decoding and records the adapter's hashes in `run_config.json`. The SFT trainer and the MASSIVE evaluation run adapters this way.

Results: E4B scored 85.37% all correct; see [results/gemma4_e4b/](../results/gemma4_e4b/). E2B has not been run yet.
