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

Outputs go to `sft/GPT2/outputs/gpt2_sft_medium_<mode>/`, which is git-ignored. The pilot scored 53.41% all correct. The DPO and GRPO notebooks load its `best_adapter/`.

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

Full split, 1 epoch: E4B 99.89% all correct (2,684 / 2,687), up from 85.37% zero-shot; E2B 99.74% (2,680 / 2,687), up from 78.23%.

### Gemma 3 1B (`sft/Gemma3_1B/`, Colab)

Open [sft/Gemma3_1B/Colab_SFT_Gemma3_1B.ipynb](sft/Gemma3_1B/Colab_SFT_Gemma3_1B.ipynb). It uses the same trainer and settings with `--model 1b`, and writes to `outputs/gemma3_1b_sft_<mode>_<epochs>ep` on Drive. Two things follow the model rather than the code: the target JSON ends with `<end_of_turn>` instead of `<turn|>`, and LoRA targets `model.layers.N` instead of `model.language_model.layers.N` (182 modules, 6.5M trainable parameters, 0.65% of the model). The model is gated, so the notebook needs an `HF_TOKEN` Colab secret.

## DPO and GRPO

### GPT-2 on Bitext (`dpo/GPT2/`, `grpo/GPT2/`, local)

Both notebooks start from the GPT-2 SFT pilot adapter, which is also the frozen reference policy. Use the `.venv` kernel and run the cells in order.

- [dpo/GPT2/run_dpo.ipynb](dpo/GPT2/run_dpo.ipynb) samples 4 candidates (temperature 0.8) for each of 200 `preference` prompts. It ranks them with the strict reward and keeps one chosen/rejected pair per prompt, skipping ties. It then trains DPO with beta 0.1.
- [grpo/GPT2/run_grpo.ipynb](grpo/GPT2/run_grpo.ipynb) samples 4 answers for each of 200 `rl` prompts. It computes group-normalized advantages and updates LoRA with a KL penalty (beta 0.01, estimator `exp(r) - r - 1`).

Each run writes a timestamped folder under `outputs/`. After a run, regenerate the experiment log from every run's `summary.json`:

```bash
.venv/bin/python -m train.summarize_runs
```

It writes the log to `train/EXPERIMENTS.md`, which is not tracked in git. The log lists all six pilots, at learning rates 5e-6, 2e-5, and 5e-5. The best run of each method changes all correct by less than 1 point over the SFT pilot (DPO +0.30, GRPO +0.89 points at lr 5e-6).

### Gemma 4 on MASSIVE

DPO, GRPO, and PPO start from the Bitext SFT adapter and share the MASSIVE `train` pool (11,473 messages). There is no SFT on MASSIVE. See [PLAN.md](../PLAN.md) and the MASSIVE section of [baseline/README.md](../baseline/README.md). All three have E2B Colab notebooks that read the SFT adapter from `outputs/gemma4_e2b_sft_full_1ep/best_adapter` on Drive and write to `outputs/massive/<method>/`. Gemma 3 1B has the same three notebooks in `<method>/Gemma3_1B/`. They read `outputs/gemma3_1b_sft_full_1ep/best_adapter` and write to `outputs/massive/<method>/gemma3_1b_sft_full_1ep/`, with the same defaults, so the generation budget per arm matches E2B.

E2B results on MASSIVE dev, one seed each, all correct: SFT adapter 67.98%, DPO 79.05%, PPO 81.26%, GRPO 85.05%. The details, costs, and caveats are in [RESULTS_MASSIVE_E2B.md](RESULTS_MASSIVE_E2B.md).

Gemma 3 1B results on MASSIVE dev, same settings, one seed each, all correct: SFT adapter 41.66%, DPO 54.16%, PPO 56.07%, GRPO 78.50%. See [RESULTS_MASSIVE_1B.md](RESULTS_MASSIVE_1B.md).

#### DPO (`dpo/Gemma4_E2B/`, Colab)

Open [dpo/Gemma4_E2B/Colab_DPO_Gemma_E2B.ipynb](dpo/Gemma4_E2B/Colab_DPO_Gemma_E2B.ipynb) in Colab with an L4 or A100. It loads the E2B Bitext SFT adapter from `outputs/gemma4_e2b_sft_full_1ep/best_adapter` on Drive and writes to `outputs/massive/dpo/`. The shared trainer is [utils/gemma_dpo.py](../utils/gemma_dpo.py), which runs in four steps:

1. **Candidates.** For each of the 11,473 `train` prompts (or the first `--max-prompts`), it samples 8 completions from the frozen SFT adapter. Sampling uses temperature 1.0 only, with no top-k or top-p, and each completion is scored with the strict scorer. The token ids of each completion are saved, so DPO scores exactly what was sampled. Sampling resumes from the last complete batch.
2. **Pairs.** For each prompt, the highest-reward distinct completion is chosen and the lowest rejected. Prompts whose candidates all get the same reward are dropped. `pair_stats.json` records the retention rate, the drop reasons, the reward gaps, sampling diversity, and the generation cost. No corrupted negatives or gold targets are used.
3. **DPO.** The SFT adapter is the starting policy, with the same LoRA configuration. The sigmoid loss uses beta 0.1, learning rate 1e-5, cosine schedule with 10% warmup, 16 pairs per update, and 2 epochs. Dropout is disabled, so the policy equals the reference before the first update. The reference is the frozen SFT adapter: its log-probabilities are cached once, and the run stops if they match the base model's. The best epoch is chosen on the first 256 dev messages; epoch 0 is the SFT adapter itself.
4. **Evaluation.** The best adapter runs on all 2,033 dev messages through `utils.massive_baseline`. It is compared with the SFT adapter's dev run row by row: fixed and regressed rows, with a two-sided sign test. The results go to `summary.json`.

Candidate folders are named by sampling settings (`candidates_k8_t1`) and run folders by DPO settings (`gemma4_e2b_dpo_b0.1_lr1e-05_2ep`), so a beta or learning-rate sweep reuses the same candidates. From the project root on any CUDA machine:

```bash
python -m utils.gemma_dpo --model e2b --sft-adapter train/sft/Gemma4_E2B/outputs/gemma4_e2b_sft_full/best_adapter
```

`--max-prompts 32` runs a quick end-to-end check in separate `_n32` folders.

#### GRPO and PPO (`grpo/Gemma4_E2B/`, `ppo/Gemma4_E2B/`, Colab)

Open [grpo/Gemma4_E2B/Colab_GRPO_Gemma_E2B.ipynb](grpo/Gemma4_E2B/Colab_GRPO_Gemma_E2B.ipynb) or [ppo/Gemma4_E2B/Colab_PPO_Gemma_E2B.ipynb](ppo/Gemma4_E2B/Colab_PPO_Gemma_E2B.ipynb) in Colab with an L4 or A100. Both use the shared trainer [utils/gemma_rl.py](../utils/gemma_rl.py) and differ only in the advantage estimate:

- **Rollouts.** Each step samples 8 completions for each of 8 prompts from the current policy (64 completions; temperature 1.0, no top-k or top-p) and scores them with the strict scorer. One pass over the 11,473 prompts is 1,435 steps. Both methods use the same defaults, so they get the same generation budget.
- **Reference.** The SFT adapter is loaded twice on one base model: as the trainable policy and as a frozen reference. The first step checks that the reference differs from the base model and equals the fresh policy.
- **GRPO.** The advantage is the reward standardized within each prompt's group. The loss adds a k3 KL penalty (beta 0.04). With one update per rollout batch, the ratio is 1 and the clip is inactive.
- **PPO.** A value head (one hidden layer of 256) on the final hidden state is the critic; it does not backpropagate into the backbone. Each token gets a KL penalty of 0.05 × (log pi_old − log pi_ref) as negative reward, and the strict reward is added at the last token. GAE (gamma 1, lambda 0.95) gives whitened advantages. The policy and value losses are clipped at 0.2, and each step makes 2 updates. The first 20 steps train only the value head.
- **Selection and evaluation.** Every 100 steps the policy is evaluated with greedy decoding on the first 256 dev messages; step 0 is the SFT adapter. The best step is saved as `best_adapter` and evaluated on the full dev split as in DPO, with the paired comparison against the SFT adapter in `summary.json`.
- **Resuming.** A checkpoint (adapter, optimizer, value head, history) is saved every 25 steps. Rerunning the training cell after a disconnect resumes from it with the same prompt order and sampling seeds. Every rollout is logged to `rollouts.jsonl`.

Run folders are named by settings, for example `gemma4_e2b_grpo_g8_p8_b0.04_lr1e-05_1ep` and `gemma4_e2b_ppo_g8_p8_kl0.05_lr1e-05_1ep`. From the project root on any CUDA machine:

```bash
python -m utils.gemma_rl --method grpo --model e2b --sft-adapter train/sft/Gemma4_E2B/outputs/gemma4_e2b_sft_full/best_adapter
```

`--max-prompts N` uses the same prefix of `train` as the other arms, and `--max-steps N` stops early; both get their own folder suffix.

### Gemma 4 E2B and Gemma 2 2B on Hard v2 (`hard/Gemma4_E2B/`, `hard/Gemma2_2B/`, Colab)

Hard v2 is Yueheng's harder Bitext task ([yuehengshi/README.md](../yuehengshi/README.md)): each prompt names its own JSON keys, such as `{"ticket": {"area": "ORDER", "need": "cancel_order"}}`, and the 2,687 validation messages are scored in four sets, A–D = {seen, held-out key names} × {seen, unseen wordings}. [utils/gemma_hard.py](../utils/gemma_hard.py) runs it on Gemma with the same prompts, sets, and scorer as the GPT-2 and Qwen runs (it imports `yuehengshi/hard_task.py` unchanged) and the shared Gemma trainers:

- **Zero-shot** on A–D.
- **Hard SFT** from the base model on the `sft` split with seen key names and seen wordings (`utils/gemma_sft.py` with a Hard data hook). The best epoch is chosen on A[:256].
- **GRPO and PPO** from the Hard SFT adapter on the 3,871 `rl` prompts with random key names (`utils/gemma_rl.py` with a Hard task; MASSIVE defaults: 8 × 8 completions per step, lr 1e-5, so 484 steps).
- **DPO** with on-policy pairs from the Hard SFT adapter on the same prompts (`utils/gemma_dpo.py`; no gold targets).
- **SFT control**: continued SFT of the Hard SFT adapter on the same `rl` rows and random keys with gold targets.

GRPO, PPO, and DPO keep their final checkpoint, as the GPT-2 and Qwen Hard runs did, because A[:256] is the only selection set without held-out names or wordings. Every adapter is evaluated on A–D (validation, then test once settings are frozen), and post-SFT runs are compared row by row with the Hard SFT adapter on each set.

Open [hard/Gemma4_E2B/Colab_Hard_Gemma_E2B.ipynb](hard/Gemma4_E2B/Colab_Hard_Gemma_E2B.ipynb) on an A100 or G4. An L4 or a T4 also works: the notebook shrinks the micro-batches and turns on gradient checkpointing, keeping the effective batch sizes, and a T4 (no bfloat16 hardware) is several times slower. The `RUN` switches choose the stages; every stage resumes from Drive (`outputs/hardv2/`) after a disconnect. From the project root on any CUDA machine:

```bash
python -m utils.gemma_hard zero-shot --model e2b
python -m utils.gemma_hard sft --model e2b --mode full --epochs 1
python -m utils.gemma_hard grpo --model e2b --sft-dir train/hard/Gemma4_E2B/outputs/gemma4_e2b_hardv2_sft_full_1ep
python -m utils.gemma_hard eval --model e2b --run-dir <run folder> --split test --compare-to <Hard SFT folder>
```

`ppo`, `dpo`, and `sft-control` take the same `--sft-dir`.

**Gemma 2 2B** (`--model 2b`, `google/gemma-2-2b-it`) uses the same stages and settings in [hard/Gemma2_2B/Colab_Hard_Gemma2_2B.ipynb](hard/Gemma2_2B/Colab_Hard_Gemma2_2B.ipynb). It is gated (accept the license and set `HF_TOKEN`), runs with eager attention so that Gemma 2's attention soft-capping is applied, and uses the Gemma 3 turn markers (`<end_of_turn>`) and LoRA targets. Its notebook copies the code from the Drive project folder by default (`CODE_SOURCE = "drive"`) and starts with only zero-shot and Hard SFT switched on.

Both notebooks write `outputs/hardv2/RESULTS_HARD_<model>_val.md` (and `_test.md`) on Drive with `gemma_hard.write_report`: per-set tables in the layout of the other results files. Run folders stay on Drive. No results yet.
