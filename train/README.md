# Training

Each method lives in `train/<method>/<Model>/`. Every model is evaluated on the same 2,687-message Bitext validation set, with greedy decoding (64 new tokens) and the strict scorer from [baseline/README.md](../baseline/README.md). DPO and GRPO start from an SFT adapter. Each starts fresh: the two methods are never chained.

Training splits come from [data/splits/bitext_medium_v1/splits_manifest.json](../data/splits/bitext_medium_v1/splits_manifest.json). The splits are grouped by message and leak-free: they exclude all 3,640 validation and duplicate rows.

| Split | Rows | Used by |
| --- | --- | --- |
| `sft` | 12,869 | SFT; the 1,080-row pilot is a stratified subset |
| `preference` | 3,912 | DPO candidate prompts |
| `rl` | 3,871 | GRPO rollout prompts |
| `test` | 2,580 | Final report only |

Loss is computed only on the target JSON and the terminal stop token. Prompt and padding tokens are masked with `-100`.

## SFT

### GPT-2 (`sft/GPT2/`, local)

Open [sft/GPT2/run_sft.ipynb](sft/GPT2/run_sft.ipynb), or run from the project root:

```bash
.venv/bin/python -m train.sft.GPT2.train_sft --mode sanity
```

```bash
.venv/bin/python -m train.sft.GPT2.train_sft --mode pilot
```

```bash
.venv/bin/python -m train.sft.GPT2.train_sft --mode full
```

`sanity` overfits 32 examples, which checks the loss mask and EOS stopping. `pilot` trains on 1,080 rows and `full` on all 12,869. The pilot used these settings:

- LoRA r=8, alpha=16, dropout 0.05, `fan_in_fan_out=True`, applied to `c_attn`, `c_proj`, and `c_fc`. This gives 1,179,648 trainable parameters, 0.94% of the model.
- Learning rate 2e-4, 3 epochs, batch 8 × 2.
- The best epoch is chosen on the first 256 validation rows.

Outputs go to `sft/GPT2/outputs/gpt2_sft_medium_<mode>/`, which is git-ignored. The pilot scored 53.41% all correct ([results/pilot_sft/sft/](../results/pilot_sft/sft/)). The DPO and GRPO notebooks load its `best_adapter/`.

### Gemma 4 E4B and E2B (`sft/Gemma4_E4B/`, `sft/Gemma4_E2B/`, Colab)

Open [sft/Gemma4_E4B/Colab_SFT_Gemma_E4B.ipynb](sft/Gemma4_E4B/Colab_SFT_Gemma_E4B.ipynb) or [sft/Gemma4_E2B/Colab_SFT_Gemma_E2B.ipynb](sft/Gemma4_E2B/Colab_SFT_Gemma_E2B.ipynb) in Colab. An A100 is recommended; an L4 works with gradient checkpointing and a smaller micro-batch. The notebooks get the code the same way as the baseline notebooks.

The first code cell sets `SFT_MODE` (`"full"` or `"pilot"`) and `EPOCHS`, which default to full and 1. Each combination writes to its own Drive folder, `outputs/gemma4_<model>_sft_<mode>_<epochs>ep`. The notebook runs these steps:

1. An optional 32-example sanity check.
2. SFT.
3. Full validation.
4. A comparison with the same model's baseline metrics on Drive.

Both notebooks use the shared trainer [utils/gemma_sft.py](../utils/gemma_sft.py). To run it from the project root on any CUDA machine:

```bash
python -m utils.gemma_sft --model e2b --mode full --epochs 1
```

The command-line defaults are `--mode pilot --epochs 3`.

- Each training example is the baseline's chat-template prompt with thinking disabled, followed by the target JSON and `<turn|>`, the token generation stops on.
- Batches are left-padded so logits are computed only for the final positions. This avoids building the 262K-token vocabulary over the whole prompt.
- LoRA r=8, alpha=16, dropout 0.05 on `q/k/v/o_proj` and `gate/up/down_proj`, in the text decoder only. The base model is bfloat16; the adapter weights are float32.
- AdamW with learning rate 1e-4, a cosine schedule with 5% warmup, and an effective batch of 16: 8 × 2 on an A100, or 4 × 4 with `--gradient-checkpointing` on an L4.
- After each epoch, the model is scored on the first 256 validation rows, and the best epoch is saved to `best_adapter/`. The full 2,687-row evaluation then runs `utils.gemma_baseline` with that adapter on the base model recorded in the run's `run_config.json`.
- After a disconnect, training restarts from the beginning. A finished training run is skipped on rerun, and the full evaluation resumes from its checkpoint.

E4B, full split, 1 epoch: 99.89% all correct (2,684 / 2,687), up from 85.37% zero-shot ([results/gemma4_e4b/](../results/gemma4_e4b/)). E2B has not been run yet.

## DPO and GRPO

### GPT-2 on Bitext (`dpo/GPT2/`, `grpo/GPT2/`, local)

Both notebooks start from the GPT-2 SFT pilot adapter, which is also the frozen reference policy. Use the `.venv` kernel and run the cells in order.

- [dpo/GPT2/run_dpo.ipynb](dpo/GPT2/run_dpo.ipynb) samples 4 candidates (temperature 0.8) for each of 200 `preference` prompts. It ranks them with the strict reward and keeps one chosen/rejected pair per prompt, skipping ties. It then trains DPO with beta 0.1.
- [grpo/GPT2/run_grpo.ipynb](grpo/GPT2/run_grpo.ipynb) samples 4 answers for each of 200 `rl` prompts. It computes group-normalized advantages and updates LoRA with a KL penalty (beta 0.01, estimator `exp(r) - r - 1`).

Each run writes a timestamped folder under `outputs/`. After a run, regenerate the experiment log from every run's `summary.json`:

```bash
.venv/bin/python -m train.summarize_runs
```

The log, [EXPERIMENTS.md](EXPERIMENTS.md), lists all six pilots, at learning rates 5e-6, 2e-5, and 5e-5. Archived copies are in [results/pilot_sft/](../results/pilot_sft/). The best run of each method changes all correct by less than 1 point over the SFT pilot (DPO +0.30, GRPO +0.89 points at lr 5e-6).

### Gemma 4 on MASSIVE

This stage is planned but the code is not written yet. DPO and GRPO (possibly PPO) will start from the Bitext SFT adapter and use the MASSIVE `preference` and `rl` pools, with an SFT control trained on the `sft` pool. New code goes in `dpo/Gemma4/`, `grpo/Gemma4/`, and `ppo/Gemma4/`, with shared parts in `utils/`. See [PLAN.md](../PLAN.md) and [evaluation/massive/README.md](../evaluation/massive/README.md).
