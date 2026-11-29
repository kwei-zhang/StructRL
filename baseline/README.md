# Baselines

This folder holds two kinds of baseline: zero-shot runs on Bitext, and the MASSIVE starting points for the DPO and GRPO stage (zero-shot and the Bitext SFT adapter). Every run uses greedy decoding with at most 64 new tokens and the same strict scorer.

## Bitext

Every Bitext baseline runs on the same fixed **2,687-message validation set**: 10% of Bitext, stratified by intent with seed 42. All 27 intents are covered. Every model gets the same prompt, which lists all allowed labels and their category mapping but never the answer. Decoding is greedy with at most 64 new tokens. Each full output is scored by `utils.baseline_utils.score_output`, with no JSON repair, no extraction of JSON fragments, and no constrained decoding.

### GPT-2 (`GPT2/`, local)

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

### Gemma 4 E4B and E2B (`Gemma4_E4B/`, `Gemma4_E2B/`, Colab)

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
- `--adapter-dir` evaluates a LoRA adapter with the same decoding and records the adapter's hashes in `run_config.json`. The SFT trainer and the MASSIVE runner evaluate adapters this way.

Results: E4B scored 85.37% all correct and E2B 78.23%.

### Gemma 3 1B (`Gemma3_1B/`, Colab)

Open [Gemma3_1B/Colab_Gemma3_1B.ipynb](Gemma3_1B/Colab_Gemma3_1B.ipynb) in Colab with an L4 or A100. It runs the same steps through the same runner, with `--model 1b`, and writes to `outputs/gemma3_1b_bitext_10pct` on Drive.

- Model: `google/gemma-3-1b-it` at revision `dcc83ea841ab6100d6b47a070329e1ba4cf78752`. It is gated: accept the Gemma license on Hugging Face and set an `HF_TOKEN` Colab secret. The notebook stops if the token is missing.
- It is a text-only decoder (`Gemma3ForCausalLM`), so it loads with plain `sdpa` attention. Its turns end with `<end_of_turn>`, and generation stops at `<end_of_turn>` or `<eos>`.
- Gemma 3 has no thinking mode. Its chat template ignores `enable_thinking=False`, so the thinking check never fires. Like Gemma 4's template, it trims the prompt, which drops the trailing newline after `Answer:`.
- The settings that differ between model families (attention, end-of-turn token, LoRA target modules, folder names) are fields of each `MODELS` entry in `utils/gemma_baseline.py`. The Gemma 4 values are unchanged.

## MASSIVE en-US (`MASSIVE/`, Colab)

[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) en-US is the dataset for the DPO and GRPO stage. After Bitext SFT, Gemma 4 E4B and E2B are near the ceiling on Bitext, so Bitext cannot show what DPO or GRPO add. The runs here are the starting points for that comparison: the zero-shot model, and the Bitext SFT adapter that DPO and GRPO start from.

MASSIVE uses the same task as Bitext with a different label list:

- The prompt builder, chat template (thinking disabled), greedy decoding, and strict scorer are all unchanged.
- MASSIVE `scenario` (18 labels) fills the `category` key, `intent` (60 labels) fills the `intent` key, and `utt` is the message.
- Every MASSIVE intent belongs to exactly one scenario, so the label mapping has the same shape as in Bitext.

### Data

[utils/massive_utils.py](../utils/massive_utils.py) downloads the official 1.1 tarball (about 40 MB, hash-checked) into `data/raw/massive/` and reads only `en-US`. The Hugging Face repo only has a loading script, which current `datasets` releases no longer run.

| Partition | Rows | Use |
| --- | --- | --- |
| `dev` | 2,033 | Validation: model selection and all comparisons |
| `test` | 2,974 | Final report only, after the DPO/GRPO settings are frozen |
| `train` | 11,514 | The `train` pool shared by DPO, GRPO, and PPO (11,473 after filtering) |

- `dev` and `test` are shuffled with seed 42 and checked against [data/splits/massive_en_v1/manifest.json](../data/splits/massive_en_v1/manifest.json).
- `build_pools` turns `train` into one shuffled pool, also called `train`, that DPO, GRPO, and PPO share. There is no SFT on MASSIVE. It drops two kinds of rows first: rows whose message also appears in dev or test (33 rows), and message groups whose copies carry different intents (8 rows). `load_pool("train")` rebuilds the pool and checks it against the manifest.
- The tracked manifest records the pool: 11,473 rows in 11,432 message groups. A smaller run takes a prefix of it (`max_prompts`), and every arm should use the same prefix. Regenerate the manifest with `python -m utils.massive_utils`.

### Running

Open [MASSIVE/Colab_MASSIVE.ipynb](MASSIVE/Colab_MASSIVE.ipynb) in Colab with an L4 or A100. The first code cell sets `MODEL` (`e4b`, `e2b`, or `1b` for Gemma 3 1B), `SPLIT` (keep `dev`), `SFT_RUN` (the Bitext SFT Drive folder, default `sft_full_1ep`), and `BRANCH`. The notebook runs these steps:

1. Prepares the split.
2. Runs a 32-example smoke test.
3. Evaluates the base model.
4. Evaluates the Bitext SFT adapter (`outputs/gemma4_<model>_<SFT_RUN>/best_adapter` on Drive, or `outputs/gemma3_1b_<SFT_RUN>/best_adapter` for Gemma 3 1B).
5. Compares the two and breaks down the errors.

Outputs go to `MyDrive/StructRL_colab/outputs/massive/`.

The notebook uses the runner [utils/massive_baseline.py](../utils/massive_baseline.py), which reuses `utils.gemma_baseline` unchanged and resumes from `predictions.jsonl`. To run it from the project root on any CUDA machine:

```bash
python -m utils.massive_baseline --model e4b --split dev
```

```bash
python -m utils.massive_baseline --model e4b --split dev --adapter-dir train/sft/Gemma4_E4B/outputs/gemma4_e4b_sft_full/best_adapter --name sft_full_1ep
```

By default, outputs go to the git-ignored `baseline/MASSIVE/outputs/`.

### Results

Gemma 4 E2B on MASSIVE dev (2,033 messages), 2026-11-24, Colab:

| Run | JSON valid | Schema | Category | Intent | All correct |
| --- | --- | --- | --- | --- | --- |
| Zero-shot (`gemma4_e2b_base_dev`) | 100.00% | 97.44% | 74.72% | 65.72% | 62.91% |
| Bitext SFT adapter (`gemma4_e2b_sft_full_1ep_dev`) | 100.00% | 99.41% | 78.60% | 68.27% | 67.98% |

Of the 651 SFT-adapter errors, 639 are wrong labels and 12 are schema violations, so DPO and GRPO mainly have to fix label choice.

Gemma 3 1B on MASSIVE dev (2,033 messages), 2026-11-27, Colab:

| Run | JSON valid | Schema | Category | Intent | All correct |
| --- | --- | --- | --- | --- | --- |
| Zero-shot (`gemma3_1b_base_dev`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Bitext SFT adapter (`gemma3_1b_sft_full_1ep_dev`) | 100.00% | 78.41% | 56.52% | 42.45% | 41.66% |

The zero-shot 1B model wraps its JSON in a Markdown code fence, which the strict scorer rejects. Of the 1,186 SFT-adapter errors, 747 are wrong labels and 439 are schema violations, so on 1B the RL stage also has to fix the format. The outputs are on Drive under `outputs/massive/`. E4B has not been run on MASSIVE yet.
