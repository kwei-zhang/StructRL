# StructRL
Evaluating structured instruction following in language models by comparing LoRA-based SFT, DPO, and GRPO across model capabilities and task difficulty, with a focus on valid JSON generation and accurate field classification.

## Experiment notebooks

| Model / Stage | Notebook | Results |
| --- | --- | --- |
| GPT-2 (124M) — Original Baseline | [GPT-2 baseline notebook](baseline/GPT2/run_baseline.ipynb) | [GPT-2 baseline CSV](baseline/GPT2/outputs/gpt2_bitext_10pct/baseline.csv) |
| GPT-2 (124M) — LoRA SFT Pilot | [GPT-2 SFT notebook](train/sft/GPT2/run_sft.ipynb) | [GPT-2 SFT CSV](train/sft/GPT2/outputs/gpt2_sft_medium_pilot/baseline.csv) |
| GPT-2 (124M) — DPO Pilot | [GPT-2 DPO notebook](train/dpo/GPT2/run_dpo.ipynb) | Paired SFT and DPO validation metrics in the final cell |
| GPT-2 (124M) — GRPO Pilot | [GPT-2 GRPO notebook](train/grpo/GPT2/run_grpo.ipynb) | Paired SFT and GRPO validation metrics in the final cell |
| Gemma 4 12B (MLX 4-bit, LM Studio) | [Gemma notebook](baseline/Gemma4_12B/LM_Studio_Gemma_12B.ipynb) | [Gemma CSV](baseline/Gemma4_12B/outputs/gemma4_12b_bitext_10pct/baseline.csv) |
| Gemma 4 E4B (bfloat16, transformers on Colab) | [Gemma E4B Colab notebook](baseline/Gemma4_E4B/Colab_Gemma_E4B.ipynb) | [85.37% all correct](results/gemma4_e4b/baseline/metrics.json) |
| Gemma 4 E4B — LoRA SFT Full, 1 epoch (Colab) | [Gemma E4B SFT Colab notebook](train/sft/Gemma4_E4B/Colab_SFT_Gemma_E4B.ipynb) | [99.89% all correct](results/gemma4_e4b/sft_full_1ep/metrics.json); see [results/gemma4_e4b/](results/gemma4_e4b/) |
| Gemma 4 E2B (bfloat16, transformers on Colab) | [Gemma E2B Colab notebook](baseline/Gemma4_E2B/Colab_Gemma_E2B.ipynb) | Not run yet |
| Gemma 4 E2B — LoRA SFT Full, 1 epoch (Colab) | [Gemma E2B SFT Colab notebook](train/sft/Gemma4_E2B/Colab_SFT_Gemma_E2B.ipynb) | Not run yet |
| Gemma 4 E4B / E2B on MASSIVE en-US — zero-shot and Bitext SFT adapter (Colab) | [MASSIVE Colab notebook](evaluation/massive/Colab_MASSIVE_Gemma.ipynb) | Not run yet |

Existing GPT-2 baseline code and results are grouped under `baseline/GPT2/`, GPT-2 LoRA SFT, DPO, and GRPO code and checkpoints under `train/sft/GPT2/`, `train/dpo/GPT2/`, and `train/grpo/GPT2/`, and Gemma files under `baseline/Gemma4_12B/`, `baseline/Gemma4_E4B/`, `baseline/Gemma4_E2B/`, `train/sft/Gemma4_E4B/`, and `train/sft/Gemma4_E2B/`. E4B and E2B each have their own baseline and SFT Colab notebooks and output folders. Both use the shared runner `baseline/Gemma4_E4B/hf_baseline.py` and trainer `train/sft/Gemma4_E4B/train_sft.py`, selected with `--model`.

## Run the GPT-2 baseline notebook

Open [baseline/GPT2/run_baseline.ipynb](baseline/GPT2/run_baseline.ipynb) to configure the experiment, prepare data, load GPT-2, generate predictions, and export a CSV in one notebook.

Prepare the environment from the project root (skip creation if `.venv` already exists):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open the notebook in VS Code, select the project's `.venv/bin/python` as the kernel, and run the cells in order or click **Run All**. The dependencies include `ipykernel`. You can also use an existing Jupyter environment with a Python kernel that has these dependencies installed.

The notebook has five steps: **Configuration → Prepare the 10% sample → Load GPT-2 → Generate and save the CSV → Inspect metrics and examples**. Data processing, scoring, and export helpers live in `utils/baseline_utils.py` for reuse and testing.

GPT-2 weights are loaded through Hugging Face; no OpenAI API key is required. The defaults use the existing model cache, CPU, batch size 16, and a 64-token generation limit, matching the first baseline run. The default model cache is `.cache/huggingface/`; an existing `HF_HOME` setting takes precedence.

Dependency versions are not yet fully pinned. Actual versions are recorded in `run_config.json`. See [PLAN.md](PLAN.md) for the full experiment plan.

## GPT-2 baseline on 10% of Bitext

Evaluate the unmodified `openai-community/gpt2` model on **2,687 / 26,872** examples (10%, rounded), randomly sampled by intent with `seed=42`, covering all 27 intents. The task is to output a JSON object with `category` and `intent`. Every prompt includes the full label mapping without revealing the answer to the current example.

Edit the configuration cell in the notebook to change settings. Set `LOCAL_FILES_ONLY = False` when downloading the model for the first time in a new environment. Place the original CSV at `data/raw/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv`, or set `CSV_PATH` to another location. [Download the pinned dataset revision](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv?download=true). This stage reads CSV directly and does not require `datasets`.

The main output is **`baseline/GPT2/outputs/gpt2_bitext_10pct/baseline.csv`**, encoded as UTF-8 with a BOM for use with Excel or pandas:

| Column | Contents |
| --- | --- |
| `source_id` | Zero-based data row index in the original CSV |
| `instruction`, `prompt` | Original customer message and complete model input |
| `expected_category`, `expected_intent`, `target_json` | Reference labels and JSON answer |
| `model_output` | Raw GPT-2 output, preserving line breaks without format repair |
| `json_valid`, `schema_compliant` | Whether the entire output is valid JSON and satisfies the required keys, types, and allowed values |
| `category_correct`, `intent_correct`, `all_correct` | Whether the labels and all constraints are correct |
| `reward`, `failure_reason` | Rule-based score and reason for failure |
| `generated_tokens`, `hit_length_limit` | Output length and whether generation reached the token limit |

Generation uses greedy decoding (`do_sample=False`) with at most 64 new tokens and no JSON-constrained decoding. A CSV record may span several physical lines; use a CSV parser to read it. Results are saved after each batch. Rerunning the generation cell resumes from `predictions.jsonl` and rebuilds the CSV; completed results are read without repeating inference. A full run is complete only when `metrics.json` has `status=complete` and `evaluated=2687`.

The same directory contains `samples.jsonl`, `split.json`, `run_config.json`, `token_lengths.json`, and `metrics.json`, recording samples, data checksums, model revision, package versions, and metrics. Choose a new `OUTPUT_DIR` when changing the seed, device, batch size, generation settings, or model to avoid mixing experiments. To prepare data only, stop after step 2; this does not load the model or generate predictions.

This fixed 10% is the **validation** set for comparing the baseline with later SFT, DPO, and GRPO runs on the same examples. The `train_excluded_source_ids` field in `split.json` also includes 953 unselected rows whose normalized messages match validation examples; exclude these from future training splits as well. Duplicate detection currently covers Unicode, case, and whitespace normalization, but not semantic near-duplicates. A final test split still needs to be created separately.

The first full run completed on 2026-11-16 using CPU, float32, and batch size 16, with approximately 601 seconds of generation time. All 2,687 outputs failed strict JSON parsing, so JSON validity, schema compliance, classification accuracy, and all-constraints success were **0%**, with mean reward 0. All outputs reached the 64-token limit. These results describe the original GPT-2 model under the current Medium prompt and generation budget; they do not establish its capabilities after fine-tuning. Every CSV record was checked against the raw predictions, reference answers, and recomputed scores, and all 7 existing tests passed.

## Gemma 4 12B baseline with LM Studio

Open [baseline/Gemma4_12B/LM_Studio_Gemma_12B.ipynb](baseline/Gemma4_12B/LM_Studio_Gemma_12B.ipynb) and run the cells in order. Start the LM Studio server at `http://127.0.0.1:1234` with the downloaded `google/gemma-4-12b` model available. This baseline uses its **MLX 4-bit** variant, with reasoning explicitly disabled, temperature 0, top-k 1, four concurrent requests, a 2,048-token context, and at most 64 output tokens. It uses the local API and requires no API key.

The same runner can also be started or resumed from the project root:

```bash
.venv/bin/python -m baseline.Gemma4_12B.lmstudio_baseline
```

The current run is **paused at the user's request**, with **1,176 / 2,687** predictions saved and **1,511** remaining. These partial results have 100% JSON validity and schema compliance, 96.17% category accuracy, and 88.44% intent/all-constraints accuracy. They are not final full-sample metrics. Rerun the notebook or command above to continue from the checkpoint.

To pause a future active run after its current batch without stopping LM Studio, create a pause marker from the project root:

```bash
touch baseline/Gemma4_12B/outputs/gemma4_12b_bitext_10pct/PAUSE
```

The runner saves the current batch, consumes the marker, and exits. Starting it again resumes normally. Check `metrics.json` for live status; the checkpoint takes precedence over this static snapshot.

Gemma reuses GPT-2's saved validation sample, source-row order, prompts, targets, and scoring helper. The complete assistant message is scored without JSON repair or constrained decoding. Each request has no conversation history or external tools. LM Studio applies Gemma's chat template, which differs from GPT-2's raw prompt input.

The output directory contains `baseline.csv`, `predictions.jsonl` (including full API responses), `metrics.json`, `model_metadata.json`, `run_config.json`, and copies of the original `samples.jsonl` and `split.json`. The recorded run also includes `environment.json` and `runtime_events.json` for runtime versions and a model-reload interruption. Check `metrics.json`: only `status=complete` and `evaluated=2687` indicate a completed run. Partial results are checkpointed after every batch; rerunning resumes safely and rebuilds the CSV. A process lock prevents simultaneous notebook and CLI runs from writing the same output. Completed results load without contacting the server. API failures are retried and then stop the run rather than becoming incorrect classifications.

`generated_tokens` comes from LM Studio's reported output-token count. The native API does not expose an explicit stop reason, so `hit_length_limit` means the reported count reached the 64-token budget. The exact weight revision is unavailable through this API; the local model identity, size, architecture, format, and quantization are recorded instead. This local 12B baseline is additional to the smaller Gemma model proposed for future training. Differences from GPT-2 also include prior training, tokenizer, quantization, chat template, and inference backend, so this comparison does not isolate parameter count or the effect of RL.

## Gemma 4 E4B and E2B baselines on Google Colab

Open [baseline/Gemma4_E2B/Colab_Gemma_E2B.ipynb](baseline/Gemma4_E2B/Colab_Gemma_E2B.ipynb) for E2B or [baseline/Gemma4_E4B/Colab_Gemma_E4B.ipynb](baseline/Gemma4_E4B/Colab_Gemma_E4B.ipynb) for E4B in Colab with an **L4 or A100** runtime. Each notebook runs only its own model and writes to its own Drive folder, `outputs/gemma4_<model>_bitext_10pct`. A T4 does not support bfloat16. In bfloat16, E4B (8B parameters with embeddings) needs about 16 GB and E2B (5B) about 10 GB. The notebook mounts Google Drive, gets the code (a private-repository clone of the branch set by `BRANCH` in the first code cell, using a read-only `GITHUB_TOKEN` Colab secret, or a project copy in Drive), installs `transformers>=5.5`, rebuilds the validation sample, runs a 32-example smoke test, and then runs the full set.

The runner [hf_baseline.py](baseline/Gemma4_E4B/hf_baseline.py) evaluates `google/gemma-4-E4B-it` at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` (`--model e4b`, the default) or `google/gemma-4-E2B-it` at revision `4adf15748de9e1a0097b6274cee9c15836c41c37` (`--model e2b`) in bfloat16. The two models share the chat template, tokenizer, stop tokens, and audio tower, so prompts, decoding, and attention settings are identical. It applies the chat template to a single user turn with `enable_thinking=False`, uses greedy decoding with at most 64 new tokens and batch size 16, and scores the decoded text without JSON repair. It stops if a thinking marker appears in the rendered prompt or the output. `hit_length_limit` is exact here: no stop token within 64 tokens.

The GPT-2 outputs are not tracked in git, so the runner downloads the pinned Bitext CSV and rebuilds the 2,687-example sample. It refuses to run unless both the CSV hash and the sample hash match the recorded GPT-2 split. Outputs are written to Drive and resume from `predictions.jsonl`. A `PAUSE` file works as it does for the 12B runner. Changing the batch size, revision, or chat template requires a new output directory. Package versions and the GPU are recorded per session in `environment.json`.

The runner can also be started from the project root on any CUDA machine:

```bash
python -m baseline.Gemma4_E4B.hf_baseline --model e2b --prepare-sample
```

Compared with the 12B baseline, this run uses unquantized weights and transformers instead of MLX 4-bit through LM Studio, so differences reflect backend and precision as well as model size.

## Gemma 4 E4B and E2B LoRA SFT on Google Colab

Open [train/sft/Gemma4_E2B/Colab_SFT_Gemma_E2B.ipynb](train/sft/Gemma4_E2B/Colab_SFT_Gemma_E2B.ipynb) for E2B or [train/sft/Gemma4_E4B/Colab_SFT_Gemma_E4B.ipynb](train/sft/Gemma4_E4B/Colab_SFT_Gemma_E4B.ipynb) for E4B in Colab with an **A100** runtime (recommended) or an **L4**. Getting the code works the same way as in the baseline notebooks. The first code cell sets `SFT_MODE` (`"full"` or `"pilot"`) and `EPOCHS` (both default to full, 1 epoch); each combination writes to its own Drive folder, `outputs/gemma4_<model>_sft_<mode>_<epochs>ep`. The notebook runs an optional 32-example sanity check, SFT, full validation, and a comparison with the same model's baseline metrics on Drive. The full mode trains on all 12,869 SFT-split examples; the archived E4B run used full mode with 1 epoch. A 1,080-example pilot is still available with `--mode pilot`. Unlike the GPT-2 DPO and GRPO runs, which start from the pilot SFT checkpoint, this run uses the full split. A strong full-SFT result may leave little headroom for RL comparisons. The archived 1-epoch run reached 99.89% all correct (2,684 of 2,687), up from 85.37% zero-shot; details are in [results/gemma4_e4b/](results/gemma4_e4b/).

The trainer [train_sft.py](train/sft/Gemma4_E4B/train_sft.py) uses the SFT split from `data/splits/bitext_medium_v1/`. Each example is the baseline's chat-template prompt (thinking disabled) followed by the target JSON and `<turn|>`, which is the token generation stops on. Only the JSON and `<turn|>` are supervised. Batches are left-padded so logits are computed only for the final positions, which avoids materializing the 262K-token vocabulary over the whole prompt. LoRA (r=8, alpha=16, dropout=0.05) is applied to `q/k/v/o_proj` and `gate/up/down_proj` of the text decoder only, on a bfloat16 base with float32 adapter weights. Training uses AdamW with learning rate 1e-4, a cosine schedule with 5% warmup, and an effective batch of 16 (8x2 on an A100; 4x4 with gradient checkpointing on an L4).

After each epoch the model is scored on the first 256 validation examples, and the best epoch's adapter is saved to `best_adapter/`. The full 2,687-example evaluation then loads the base model recorded in the run's `run_config.json` plus that adapter through `baseline/Gemma4_E4B/hf_baseline.py --adapter-dir`, with the same decoding and scoring as the baseline, and records the adapter's hashes in its `run_config.json`. Training restarts from the beginning after a disconnect; a completed training run is skipped on rerun, and the full evaluation resumes from its checkpoint.

From the project root on any CUDA machine:

```bash
python -m train.sft.Gemma4_E4B.train_sft --model e2b --mode full --epochs 1
```

## Gemma 4 on MASSIVE en-US (second dataset)

Open [evaluation/massive/Colab_MASSIVE_Gemma.ipynb](evaluation/massive/Colab_MASSIVE_Gemma.ipynb) in Colab (L4 or A100). It evaluates the base model and the Bitext SFT adapter (`outputs/gemma4_<model>_sft_full_1ep/best_adapter` on Drive) on [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) en-US. The task is the Bitext Medium task with a different label list: same prompt builder, chat template, greedy decoding, and strict scorer, with MASSIVE `scenario` (18) in the `category` key and `intent` (60) in the `intent` key. The Hugging Face repo only has a loading script that current `datasets` no longer runs, so [utils/massive_utils.py](utils/massive_utils.py) reads the pinned 1.1 tarball directly. MASSIVE `dev` (2,033) is the validation split; `test` (2,974) is reserved for the final report. Both are shuffled with seed 42 and checked against [data/splits/massive_en_v1/manifest.json](data/splits/massive_en_v1/manifest.json), which also lists the 33 train rows whose normalized message appears in dev or test, to exclude from later DPO and GRPO pools.

From the project root on any CUDA machine:

```bash
python -m evaluation.massive.run_massive_eval --model e4b --split dev
python -m evaluation.massive.run_massive_eval --model e4b --split dev --adapter-dir outputs/gemma4_e4b_sft_full_1ep/best_adapter
```

## GPT-2 LoRA SFT on Bitext (Medium protocol)

Open [train/sft/GPT2/run_sft.ipynb](train/sft/GPT2/run_sft.ipynb) or run the CLI entry point from the project root:

```bash
# 32-example sanity check (verifies completion-only loss & EOS stopping)
.venv/bin/python -m train.sft.GPT2.train_sft --mode sanity

# 1,080-example stratified SFT pilot + full 2,687 validation evaluation
.venv/bin/python -m train.sft.GPT2.train_sft --mode pilot

# Full SFT split (~12,869 examples)
.venv/bin/python -m train.sft.GPT2.train_sft --mode full
```

Leak-free group splits are saved in `data/splits/bitext_medium_v1/splits_manifest.json` after excluding all 3,640 validation and normalized-duplicate rows (`sft`: 12,869 rows / 12,017 groups; `preference`: 3,912 rows; `rl`: 3,871 rows; `test`: 2,580 rows). Prompt tokens and right-padding tokens are masked with `-100`, while target JSON tokens and the single terminal `<|endoftext|>` token remain supervised. LoRA (`r=8, alpha=16, dropout=0.05, fan_in_fan_out=True`) is applied to `c_attn`, `c_proj`, and `c_fc` (1,179,648 / 125,619,456 trainable parameters, 0.94%).

Comparison on the fixed **2,687-example validation set** (greedy decoding, `max_new_tokens=64`, strict scorer without JSON repair):

| Metric | Original GPT-2 | GPT-2 LoRA SFT Pilot (1,080 train, 3 epochs) | Delta |
| --- | --- | --- | --- |
| `json_valid` | 0.00% | **100.00%** | +100.00 pp |
| `schema_compliant` | 0.00% | **95.01%** | +95.01 pp |
| `category_correct` | 0.00% | **83.77%** | +83.77 pp |
| `intent_correct` | 0.00% | **54.30%** | +54.30 pp |
| `all_correct` | 0.00% | **53.41%** | +53.41 pp |
| `mean_reward` | 0.0000 | **0.7597** | +0.7597 |
| `length_limit_count` | 2,687 | **0** | -2,687 |

## Dataset selection

Decision (2026-11-16): start with **Bitext Customer Support** for the pilot and initial experiments. Keep **Salesforce xLAM Function Calling 60k** as an optional extension for more complex structured outputs.

| Dataset | Size | Project use | Status |
| --- | --- | --- | --- |
| [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | 26,872 examples; 27 intents | Classify customer messages and generate JSON containing `category` and `intent` | Selected for initial experiments |
| [Salesforce xLAM Function Calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | 60,000 examples | Generate function names and arguments from user requests and tool definitions | Optional later extension |

For Bitext, use `instruction` as the customer message, add explicit output-format instructions, and construct the target JSON from the existing `category` and `intent` labels. The original conversational `response` is not the target for this task.

Planned preparation: check for duplicate and near-duplicate messages, split the source examples before creating instruction variants, and prepare separate SFT, RL-prompt, preference, validation, and test datasets. Preference pairs must be constructed; neither dataset directly provides the chosen/rejected pairs needed for DPO.
