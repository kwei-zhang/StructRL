# Results from the GPT-2 LoRA SFT pilot

Every run here starts from the same GPT-2 LoRA SFT pilot adapter (1,080 training examples, 3 epochs) and is evaluated on the fixed 2,687-example validation split. Decoding is greedy with a 64-token budget, and outputs are scored strictly without JSON repair. All DPO and GRPO pilots use 200 prompts, seed 42, and the v1 reward, which gives partial credit per label. The full experiment log, regenerated from each run's `summary.json`, is in [train/EXPERIMENTS.md](../../train/EXPERIMENTS.md).

| Folder | Method | Learning rate | All-correct | Delta vs SFT (pp) |
| --- | --- | --- | --- | --- |
| [sft/](sft/) | LoRA SFT pilot | 2e-4 | 53.41% | — |
| [dpo/gpt2_dpo_pilot_20261122T210554199258Z](dpo/gpt2_dpo_pilot_20261122T210554199258Z/) | DPO, beta 0.1 | 5e-6 | 53.70% | +0.30 |
| [dpo/gpt2_dpo_pilot_20261122T223245491387Z](dpo/gpt2_dpo_pilot_20261122T223245491387Z/) | DPO, beta 0.1 | 5e-5 | 44.99% | -8.41 |
| [dpo/gpt2_dpo_pilot_20261122T224850558875Z](dpo/gpt2_dpo_pilot_20261122T224850558875Z/) | DPO, beta 0.1 | 2e-5 | 53.07% | -0.33 |
| [grpo/gpt2_grpo_pilot_20261122T222249316727Z](grpo/gpt2_grpo_pilot_20261122T222249316727Z/) | GRPO, beta 0.01 | 5e-6 | 54.30% | +0.89 |
| [grpo/gpt2_grpo_pilot_20261122T224005254735Z](grpo/gpt2_grpo_pilot_20261122T224005254735Z/) | GRPO, beta 0.01 | 5e-5 | 51.62% | -1.79 |
| [grpo/gpt2_grpo_pilot_20261122T225619282528Z](grpo/gpt2_grpo_pilot_20261122T225619282528Z/) | GRPO, beta 0.01 | 2e-5 | 52.44% | -0.97 |

## Files in each run folder

| File | Contents |
| --- | --- |
| `summary.json` | Configuration, data source IDs, training diagnostics, and SFT and trained validation metrics |
| `metrics.json`, `predictions.jsonl` | Validation metrics and the raw output and scores for each of the 2,687 examples from the trained model |
| `sft_metrics.json` | That run's own re-evaluation of the SFT adapter |
| `notebook.ipynb` | The executed notebook with all printed outputs |
| `training_pairs.jsonl` | DPO only: the chosen and rejected answers used for training |
| `training_history.json`, `rollouts.jsonl` | GRPO only: per-step metrics, plus every sampled group with its rewards and advantages |

Each run's SFT re-evaluation produced outputs identical to `sft/predictions.jsonl`, so only one copy is kept. The executed notebook for the first GRPO run, at learning rate 5e-6, was overwritten before it could be archived. Its summary, history, rollouts, and predictions are complete.

Model weights are not committed, following the repository's `.gitignore`. The LoRA adapters stay in the git-ignored folders `train/*/GPT2/outputs/` on the machine that trained them. Summary files store paths relative to those original folders.
