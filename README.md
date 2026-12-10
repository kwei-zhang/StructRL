# StructRL

Do DPO, GRPO, and PPO improve structured instruction following beyond supervised fine-tuning? The task is to classify a customer message and return only a JSON object such as `{"category": "ORDER", "intent": "cancel_order"}`. Outputs are scored strictly: no JSON repair and no constrained decoding.

The project runs in two stages:

1. **Bitext.** Each model gets a zero-shot baseline and then LoRA SFT on [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). GPT-2 (124M) also has DPO and GRPO pilots here.
2. **MASSIVE.** After SFT, Gemma 4 E4B and E2B are near the ceiling on Bitext. So DPO, GRPO, and PPO start from the Bitext SFT adapter and train on [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) en-US. There is no SFT on MASSIVE, and all three arms train on the same MASSIVE prompts.

The design, the reward, and the to-do list are in [PLAN.md](PLAN.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `baseline/<Model>/` | Baseline notebooks: zero-shot on Bitext, and the MASSIVE starting points for DPO/GRPO/PPO (`MASSIVE/`). See [baseline/README.md](baseline/README.md) |
| `train/<method>/<Model>/` | Training notebooks and entry points for each method (`sft`, `dpo`, `grpo`, `ppo`); see [train/README.md](train/README.md) |
| `utils/` | Shared code: prompts and strict scorer (`baseline_utils`), data splits (`data_utils`), GPT-2 SFT/DPO/GRPO (`sft_utils`, `dpo_utils`, `grpo_utils`), the Gemma 4 runner, SFT trainer, MASSIVE DPO trainer, and MASSIVE GRPO/PPO trainer (`gemma_baseline`, `gemma_sft`, `gemma_dpo`, `gemma_rl`), MASSIVE loading and runner (`massive_utils`, `massive_baseline`), and Hard v2 on Gemma (`gemma_hard`) |
| `data/splits/` | Tracked split manifests. Raw data is downloaded into the git-ignored `data/raw/` |
| `yuehengshi/` | Yueheng's own work: a Hard task variant, Qwen2.5-0.5B, and random-key GRPO. See [yuehengshi/README.md](yuehengshi/README.md) |

New code follows the same layout: a new method goes in `train/<method>/<Model>/`, and code shared by several notebooks goes in `utils/`. Every run writes to a git-ignored `outputs/` folder next to its notebook, or to Google Drive on Colab. Run outputs and weights are not committed.

## Running

**Gemma 4, Gemma 3 1B, and Gemma 2 2B run on Google Colab** (L4 or A100, bfloat16). Gemma 3 1B and Gemma 2 2B are gated, so its notebooks also need an `HF_TOKEN` Colab secret from an account that accepted the Gemma license. Each notebook mounts Drive and gets the code: it clones the branch set by `BRANCH` with a read-only `GITHUB_TOKEN` Colab secret, or falls back to a project copy at `MyDrive/StructRL_colab/StructRL`. It then installs its own packages and writes its outputs to `MyDrive/StructRL_colab/outputs/`. Any CUDA machine can also run the same entry points from the project root.

**GPT-2 runs locally** (CPU, MPS, or CUDA) in a Python 3.12 virtual environment:

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/python -m pip install -r requirements.txt
```

In VS Code, select `.venv/bin/python` as the notebook kernel. GPT-2 weights come from Hugging Face; set `LOCAL_FILES_ONLY = False` in the baseline notebook the first time you run it.

| Stage | Model | How to run |
| --- | --- | --- |
| Bitext baseline | GPT-2 | [baseline/GPT2/run_baseline.ipynb](baseline/GPT2/run_baseline.ipynb) |
| Bitext baseline | Gemma 4 E4B / E2B | [Colab_Gemma_E4B.ipynb](baseline/Gemma4_E4B/Colab_Gemma_E4B.ipynb) / [Colab_Gemma_E2B.ipynb](baseline/Gemma4_E2B/Colab_Gemma_E2B.ipynb), or `python -m utils.gemma_baseline --model e2b --prepare-sample` |
| Bitext baseline | Gemma 3 1B | [Colab_Gemma3_1B.ipynb](baseline/Gemma3_1B/Colab_Gemma3_1B.ipynb), or `python -m utils.gemma_baseline --model 1b --prepare-sample` |
| Bitext SFT | GPT-2 | [train/sft/GPT2/run_sft.ipynb](train/sft/GPT2/run_sft.ipynb), or `.venv/bin/python -m train.sft.GPT2.train_sft --mode pilot` |
| Bitext SFT | Gemma 4 E4B / E2B | [Colab_SFT_Gemma_E4B.ipynb](train/sft/Gemma4_E4B/Colab_SFT_Gemma_E4B.ipynb) / [Colab_SFT_Gemma_E2B.ipynb](train/sft/Gemma4_E2B/Colab_SFT_Gemma_E2B.ipynb), or `python -m utils.gemma_sft --model e2b --mode full --epochs 1` |
| Bitext SFT | Gemma 3 1B | [Colab_SFT_Gemma3_1B.ipynb](train/sft/Gemma3_1B/Colab_SFT_Gemma3_1B.ipynb), or `python -m utils.gemma_sft --model 1b --mode full --epochs 1` |
| Bitext DPO / GRPO | GPT-2 | [train/dpo/GPT2/run_dpo.ipynb](train/dpo/GPT2/run_dpo.ipynb) / [train/grpo/GPT2/run_grpo.ipynb](train/grpo/GPT2/run_grpo.ipynb) |
| MASSIVE baseline (zero-shot and Bitext SFT adapter) | Gemma 4 E4B / E2B, Gemma 3 1B | [baseline/MASSIVE/Colab_MASSIVE.ipynb](baseline/MASSIVE/Colab_MASSIVE.ipynb), or `python -m utils.massive_baseline --model e4b --split dev` |
| MASSIVE DPO | Gemma 4 E2B / Gemma 3 1B | [Colab_DPO_Gemma_E2B.ipynb](train/dpo/Gemma4_E2B/Colab_DPO_Gemma_E2B.ipynb) / [Colab_DPO_Gemma3_1B.ipynb](train/dpo/Gemma3_1B/Colab_DPO_Gemma3_1B.ipynb), or `python -m utils.gemma_dpo --model e2b --sft-adapter <best_adapter>` |
| MASSIVE GRPO | Gemma 4 E2B / Gemma 3 1B | [Colab_GRPO_Gemma_E2B.ipynb](train/grpo/Gemma4_E2B/Colab_GRPO_Gemma_E2B.ipynb) / [Colab_GRPO_Gemma3_1B.ipynb](train/grpo/Gemma3_1B/Colab_GRPO_Gemma3_1B.ipynb), or `python -m utils.gemma_rl --method grpo --model e2b --sft-adapter <best_adapter>` |
| MASSIVE PPO | Gemma 4 E2B / Gemma 3 1B | [Colab_PPO_Gemma_E2B.ipynb](train/ppo/Gemma4_E2B/Colab_PPO_Gemma_E2B.ipynb) / [Colab_PPO_Gemma3_1B.ipynb](train/ppo/Gemma3_1B/Colab_PPO_Gemma3_1B.ipynb), or `python -m utils.gemma_rl --method ppo --model e2b --sft-adapter <best_adapter>` |
| Hard v2 (zero-shot, SFT, GRPO, PPO, DPO, SFT control) | Gemma 4 E2B | [Colab_Hard_Gemma_E2B.ipynb](train/hard/Gemma4_E2B/Colab_Hard_Gemma_E2B.ipynb), or `python -m utils.gemma_hard <stage> --model e2b` |
| Hard v2 (zero-shot, SFT, GRPO, PPO, DPO, SFT control) | Gemma 2 2B | [Colab_Hard_Gemma2_2B.ipynb](train/hard/Gemma2_2B/Colab_Hard_Gemma2_2B.ipynb), or `python -m utils.gemma_hard <stage> --model 2b` |

## Results

GPT-2 runs are stored in local `outputs/` folders and Gemma runs on Google Drive; neither is committed. All numbers are on validation sets, from one training seed, with greedy decoding (64 new tokens) and the strict scorer. **All correct** means valid JSON, the correct schema, and both labels correct.

### Bitext (2,687 validation messages)

| Model | Method | JSON valid | Schema | Category | Intent | All correct |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-2 | Zero-shot | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| GPT-2 | LoRA SFT pilot (1,080 rows, 3 epochs) | 100.00% | 95.01% | 83.77% | 54.30% | 53.41% |
| GPT-2 | SFT pilot → DPO (lr 5e-6) | 100.00% | 95.83% | 84.11% | 54.75% | 53.70% |
| GPT-2 | SFT pilot → GRPO (lr 5e-6) | 100.00% | 96.39% | 83.89% | 55.19% | 54.30% |
| Gemma 4 E4B | Zero-shot | 100.00% | 99.93% | 91.70% | 87.23% | 85.37% |
| Gemma 4 E4B | LoRA SFT, full split, 1 epoch | 100.00% | 100.00% | 99.89% | 99.89% | 99.89% |
| Gemma 4 E2B | Zero-shot | 100.00% | 99.89% | 91.25% | 80.87% | 78.23% |
| Gemma 4 E2B | LoRA SFT, full split, 1 epoch | 100.00% | 100.00% | 99.89% | 99.74% | 99.74% |
| Gemma 3 1B | Zero-shot | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Gemma 3 1B | LoRA SFT, full split, 1 epoch | 100.00% | 100.00% | 99.89% | 99.37% | 99.33% |

DPO and GRPO change the GPT-2 pilot by less than 1 point at lr 5e-6 and hurt it at higher learning rates. `python -m train.summarize_runs` lists all six runs from the local outputs. GPT-2 full SFT (12,869 rows) reaches 99.1% all correct; that run is reported in [yuehengshi/README.md](yuehengshi/README.md).

### MASSIVE en-US (2,033 dev messages)

All correct, from the [MASSIVE runs](baseline/README.md#results), [train/RESULTS_MASSIVE_E2B.md](train/RESULTS_MASSIVE_E2B.md), and [train/RESULTS_MASSIVE_1B.md](train/RESULTS_MASSIVE_1B.md). The Bitext SFT adapter starts DPO, GRPO, and PPO; one seed each, so the numbers are preliminary.

| Model | Zero-shot | Bitext SFT adapter | + DPO | + GRPO | + PPO |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 E4B | Not run yet | Not run yet | Not run yet | Not run yet | Not run yet |
| Gemma 4 E2B | 62.91% | 67.98% | 79.05% | 85.05% | 81.26% |
| Gemma 3 1B | 0.00% | 41.66% | 54.16% | 78.50% | 56.07% |

## Data and splits

- **Bitext validation:** 2,687 of 26,872 rows (10%), stratified by intent with seed 42. Every Bitext result above uses this set. The Gemma runner rebuilds it from the pinned CSV and checks its hash.
- **Bitext training splits:** [data/splits/bitext_medium_v1/splits_manifest.json](data/splits/bitext_medium_v1/splits_manifest.json) has leak-free `sft`, `preference`, `rl`, and `test` splits. They exclude the 2,687 validation rows and 953 rows with duplicate messages, 3,640 rows in all.
- **MASSIVE:** `dev` (2,033) is the validation set; `test` (2,974) is reserved for the final report. [data/splits/massive_en_v1/manifest.json](data/splits/massive_en_v1/manifest.json) pins the split hashes and the label list (18 scenarios → `category`, 60 intents → `intent`). MASSIVE train, minus rows that repeat a dev or test message or carry conflicting intents, is one `train` pool of 11,473 messages. DPO, GRPO, and PPO all use it.
- The original Bitext CSV ([pinned revision](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv?download=true)) goes in `data/raw/` for local GPT-2 runs. The Gemma runner downloads it on its own.

Salesforce xLAM Function Calling is an optional later extension with more complex structured outputs.
