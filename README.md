# StructRL

Do DPO, GRPO, and PPO improve structured instruction following beyond supervised fine-tuning? The task is to classify a customer message and return only a JSON object such as `{"category": "ORDER", "intent": "cancel_order"}`. Outputs are scored strictly: no JSON repair and no constrained decoding.

The project runs in two stages:

1. **Bitext.** Each model gets a zero-shot baseline and then LoRA SFT on [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). After SFT the Gemma models are near the ceiling, so Bitext leaves no room for RL. GPT-2 (124M) also has small DPO and GRPO pilots here.
2. **MASSIVE.** DPO, GRPO, and PPO train on [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) en-US, on the same prompts for all three methods.
   - **Gemma 4 E2B and Gemma 3 1B** start from their Bitext SFT adapter, with no SFT on MASSIVE.
   - **GPT-2** cannot start there: its Bitext SFT adapter never outputs a MASSIVE label, so every sample gets the same reward (0.1) and RL has no signal. GPT-2 first gets a small MASSIVE warm-up SFT (10 messages per intent, 594 rows). An SFT control trained on the gold answers of the same RL pool measures what plain SFT gets from that data.

The report is [Project_Report_Template/StructRL_Report.pdf](Project_Report_Template/StructRL_Report.pdf) and the slides are [Presentation/StructRL_Slides.pdf](Presentation/StructRL_Slides.pdf). The original design and to-do list are in [PLAN.md](PLAN.md).

## Reward

Every RL method uses the same strict reward:

| Output | Reward |
| --- | --- |
| Not valid JSON | 0 |
| Valid JSON, wrong schema (keys, or a label outside the label set) | 0.1 |
| Correct schema | 0.3, plus 0.35 for each correct label (1.0 when both are correct) |

## Repository layout

| Path | Contents |
| --- | --- |
| `baseline/<Model>/` | Baseline notebooks: zero-shot on Bitext, and the MASSIVE starting points for DPO/GRPO/PPO (`MASSIVE/`). See [baseline/README.md](baseline/README.md) |
| `train/<method>/<Model>/` | Training notebooks and entry points for each method (`sft`, `dpo`, `grpo`, `ppo`, `hard`); see [train/README.md](train/README.md) |
| `utils/` | Shared code: prompts and strict scorer (`baseline_utils`), data splits (`data_utils`), GPT-2 SFT/DPO/GRPO (`sft_utils`, `dpo_utils`, `grpo_utils`), the Gemma runner, SFT trainer, MASSIVE DPO trainer, and MASSIVE GRPO/PPO trainer (`gemma_baseline`, `gemma_sft`, `gemma_dpo`, `gemma_rl`), MASSIVE loading and runner (`massive_utils`, `massive_baseline`), and Hard v2 on Gemma (`gemma_hard`) |
| `zishi/` | GPT-2 on MASSIVE: warm-up SFT, SFT control, DPO, and PPO (`gpt2_rl.py`), with Colab notebooks. Evaluation outputs are in `zishi/results/gpt2/`. See [zishi/README.md](zishi/README.md) |
| `yuehengshi/` | GPT-2 GRPO on MASSIVE (warm-up, SFT control, SFT then GRPO), the GPT-2 PPO used by `zishi/` (`ppo_utils.py`), the Hard task variant (SFT, DPO, GRPO, PPO), Qwen2.5-0.5B, and random-key GRPO. See [yuehengshi/README.md](yuehengshi/README.md) |
| `data/splits/` | Tracked split manifests. Raw data is downloaded into the git-ignored `data/raw/` |
| `Project_Report_Template/` | The final report (LaTeX source and PDF) |
| `Presentation/` | The slides (HTML and PDF); see [Presentation/README.md](Presentation/README.md) |

New code follows the same layout: a new method goes in `train/<method>/<Model>/`, and code shared by several notebooks goes in `utils/`. Runs write to a git-ignored `outputs/` folder next to their notebook, or to Google Drive on Colab. Model weights are never committed. The GPT-2 MASSIVE evaluation outputs (predictions, metrics, training logs) are committed in `zishi/results/gpt2/`.

## Running

**Gemma 4 and Gemma 3 1B run on Google Colab** (L4 or A100, bfloat16). Gemma 3 1B is gated, so its notebooks also need an `HF_TOKEN` Colab secret from an account that accepted the Gemma license. Each notebook mounts Drive and gets the code: it clones the branch set by `BRANCH` with a read-only `GITHUB_TOKEN` Colab secret, or falls back to a project copy at `MyDrive/StructRL_colab/StructRL`. It then installs its own packages and writes its outputs to `MyDrive/StructRL_colab/outputs/`. Any CUDA machine can also run the same entry points from the project root.

**GPT-2 on MASSIVE also runs on Colab** (float32, so any GPU works, including a T4), with the same Drive layout.

**GPT-2 on Bitext runs locally** (CPU, MPS, or CUDA) in a Python 3.12 virtual environment:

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
| Bitext DPO / GRPO pilots | GPT-2 | [train/dpo/GPT2/run_dpo.ipynb](train/dpo/GPT2/run_dpo.ipynb) / [train/grpo/GPT2/run_grpo.ipynb](train/grpo/GPT2/run_grpo.ipynb) |
| MASSIVE baseline (zero-shot and Bitext SFT adapter) | Gemma 4 E2B, Gemma 3 1B | [baseline/MASSIVE/Colab_MASSIVE.ipynb](baseline/MASSIVE/Colab_MASSIVE.ipynb), or `python -m utils.massive_baseline --model e2b --split dev` |
| MASSIVE DPO | Gemma 4 E2B / Gemma 3 1B | [Colab_DPO_Gemma_E2B.ipynb](train/dpo/Gemma4_E2B/Colab_DPO_Gemma_E2B.ipynb) / [Colab_DPO_Gemma3_1B.ipynb](train/dpo/Gemma3_1B/Colab_DPO_Gemma3_1B.ipynb), or `python -m utils.gemma_dpo --model e2b --sft-adapter <best_adapter>` |
| MASSIVE GRPO | Gemma 4 E2B / Gemma 3 1B | [Colab_GRPO_Gemma_E2B.ipynb](train/grpo/Gemma4_E2B/Colab_GRPO_Gemma_E2B.ipynb) / [Colab_GRPO_Gemma3_1B.ipynb](train/grpo/Gemma3_1B/Colab_GRPO_Gemma3_1B.ipynb), or `python -m utils.gemma_rl --method grpo --model e2b --sft-adapter <best_adapter>` |
| MASSIVE PPO | Gemma 4 E2B / Gemma 3 1B | [Colab_PPO_Gemma_E2B.ipynb](train/ppo/Gemma4_E2B/Colab_PPO_Gemma_E2B.ipynb) / [Colab_PPO_Gemma3_1B.ipynb](train/ppo/Gemma3_1B/Colab_PPO_Gemma3_1B.ipynb), or `python -m utils.gemma_rl --method ppo --model e2b --sft-adapter <best_adapter>` |
| MASSIVE warm-up SFT and SFT control | GPT-2 | [zishi/Colab_SFT_GPT2_MASSIVE.ipynb](zishi/Colab_SFT_GPT2_MASSIVE.ipynb) |
| MASSIVE DPO / PPO | GPT-2 | [zishi/Colab_DPO_GPT2_MASSIVE.ipynb](zishi/Colab_DPO_GPT2_MASSIVE.ipynb) / [zishi/Colab_PPO_GPT2_MASSIVE.ipynb](zishi/Colab_PPO_GPT2_MASSIVE.ipynb) |
| MASSIVE GRPO | GPT-2 | `yuehengshi/train_sft_massive.py` then `yuehengshi/train_grpo_massive.py`; the commands are in [yuehengshi/README.md](yuehengshi/README.md) |
| Hard v2 (zero-shot, SFT, GRPO, PPO, DPO, SFT control) | Gemma 4 E2B | [Colab_Hard_Gemma_E2B.ipynb](train/hard/Gemma4_E2B/Colab_Hard_Gemma_E2B.ipynb), or `python -m utils.gemma_hard <stage> --model e2b` |

## Results

All numbers are on validation sets, from one training seed, with greedy decoding (64 new tokens) and the strict scorer. **All correct** means valid JSON, the correct schema, and both labels correct. The test splits have not been run yet, so the numbers are preliminary.

### Bitext (2,687 validation messages)

| Model | Method | JSON valid | Schema | Category | Intent | All correct |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-2 | Zero-shot | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| GPT-2 | LoRA SFT pilot (1,080 rows, 3 epochs) | 100.00% | 95.01% | 83.77% | 54.30% | 53.41% |
| GPT-2 | SFT pilot → DPO (lr 5e-6) | 100.00% | 95.83% | 84.11% | 54.75% | 53.70% |
| GPT-2 | SFT pilot → GRPO (lr 5e-6) | 100.00% | 96.39% | 83.89% | 55.19% | 54.30% |
| GPT-2 | LoRA SFT, full (12,869 rows) | — | — | — | — | 99.1% |
| Gemma 4 E4B | Zero-shot | 100.00% | 99.93% | 91.70% | 87.23% | 85.37% |
| Gemma 4 E4B | LoRA SFT, full split, 1 epoch | 100.00% | 100.00% | 99.89% | 99.89% | 99.89% |
| Gemma 4 E2B | Zero-shot | 100.00% | 99.89% | 91.25% | 80.87% | 78.23% |
| Gemma 4 E2B | LoRA SFT, full split, 1 epoch | 100.00% | 100.00% | 99.89% | 99.74% | 99.74% |
| Gemma 3 1B | Zero-shot | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Gemma 3 1B | LoRA SFT, full split, 1 epoch | 100.00% | 100.00% | 99.89% | 99.37% | 99.33% |

The GPT-2 DPO and GRPO pilots (200 prompts each) change the SFT pilot by less than 1 point at lr 5e-6 and hurt it at higher learning rates. `python -m train.summarize_runs` lists these runs from the local outputs. The GPT-2 full SFT run is reported in [yuehengshi/README.md](yuehengshi/README.md). Gemma 4 E4B was run on Bitext only.

### MASSIVE en-US (2,033 dev messages): Gemma

All correct, from [train/RESULTS_MASSIVE_E2B.md](train/RESULTS_MASSIVE_E2B.md) and [train/RESULTS_MASSIVE_1B.md](train/RESULTS_MASSIVE_1B.md). DPO, GRPO, and PPO start from the Bitext SFT adapter. Fixed / regressed counts the dev rows each method turns from wrong to right and from right to wrong, compared with the adapter.

| Model | Zero-shot | Bitext SFT adapter | + DPO | + GRPO | + PPO |
| --- | --- | --- | --- | --- | --- |
| Gemma 4 E2B | 62.91% | 67.98% | 79.05% (238 / 13) | **85.05%** (368 / 21) | 81.26% (278 / 8) |
| Gemma 3 1B | 0.00% | 41.66% | 54.16% (353 / 99) | **78.50%** (789 / 40) | 56.07% (302 / 9) |

### MASSIVE en-US (2,033 dev messages): GPT-2

From [zishi/results/gpt2/](zishi/results/gpt2/) (warm-up SFT, SFT control, DPO, PPO) and [yuehengshi/README.md](yuehengshi/README.md) (GRPO). The Bitext SFT adapter scores 0.00%, and 1,205 GRPO steps from it stay at 0%. The runs below start from the 594-row warm-up SFT and train on the remaining 10,875 messages of the pool.

| Run | All correct | Fixed / regressed vs start |
| --- | --- | --- |
| Warm-up SFT (594 rows, 10 per intent) | 37.88% | — |
| + DPO | 2.66% | 5 / 721 |
| + GRPO, lr 1e-5 † | 54.06% | — |
| + PPO, lr 1e-5 | 60.50% | 515 / 55 |
| + GRPO, lr 5e-5 † | 68.0% | — |
| + PPO, lr 5e-5 | 68.52% | 660 / 37 |
| + PPO, lr 5e-5, separate LoRA critic | 71.52% | 725 / 41 |
| SFT control (gold answers of the same 10,875 messages, lr 2e-4) | 75.01% | — |
| SFT control, then GRPO † | 78.9% | — |
| SFT control, then PPO | **79.34%** | — |

† Yueheng's GRPO runs start from a separate warm-up SFT run (34.58% all correct) and a separate SFT control (74.8%) in `yuehengshi/`.

- **DPO collapses** by dropping the `intent` key, although almost every prompt yields a preference pair.
- **On the same data, plain SFT beats RL from the warm-up.** RL then adds about 4 points on top of SFT.
- **PPO is limited by its critic.** Training the critic on Monte Carlo returns (GAE λ = 1) does not help (68.67%). Giving the critic its own LoRA raises explained variance from about 0.15 to 0.50 and accuracy by 3 points, at about 1.9× the training time.

## Data and splits

- **Bitext validation:** 2,687 of 26,872 rows (10%), stratified by intent with seed 42. Every Bitext result above uses this set. The Gemma runner rebuilds it from the pinned CSV and checks its hash.
- **Bitext training splits:** [data/splits/bitext_medium_v1/splits_manifest.json](data/splits/bitext_medium_v1/splits_manifest.json) has leak-free `sft`, `preference`, `rl`, and `test` splits. They exclude the 2,687 validation rows and 953 rows with duplicate messages, 3,640 rows in all.
- **MASSIVE:** `dev` (2,033) is the validation set; `test` (2,974) is reserved for the final evaluation. [data/splits/massive_en_v1/manifest.json](data/splits/massive_en_v1/manifest.json) pins the split hashes and the label list (18 scenarios → `category`, 60 intents → `intent`). MASSIVE train, minus rows that repeat a dev or test message or carry conflicting intents, is one `train` pool of 11,473 messages. The Gemma DPO, GRPO, and PPO runs all use it. The GPT-2 runs take 594 of these messages for the warm-up SFT and drop 4 more whose text repeats a warm-up message, leaving 10,875 for RL and the SFT control.
- The original Bitext CSV ([pinned revision](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/430d1a89bd93bd1fa23c16f29dd53e73f0087443/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv?download=true)) goes in `data/raw/` for local GPT-2 runs. The Gemma runner downloads it on its own.
