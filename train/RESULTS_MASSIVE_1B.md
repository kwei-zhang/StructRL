# Gemma 3 1B on MASSIVE: DPO, GRPO, and PPO

Results as of 2026-11-28. Each method has one run with one seed (42) and the same hyperparameters as the E2B runs in [RESULTS_MASSIVE_E2B.md](RESULTS_MASSIVE_E2B.md), so treat these numbers as preliminary (see [PLAN.md](../PLAN.md)).

All three runs start from the Gemma 3 1B Bitext SFT adapter (`outputs/gemma3_1b_sft_full_1ep/best_adapter`) and train on the same shared MASSIVE `train` pool of 11,473 messages. The pool hash (`3a02692a…`, the same pool as E2B) and the adapter hashes (`4b1061aa…` for the weights) match in every run's config. Each run is scored on all 2,033 MASSIVE dev messages with greedy decoding, at most 64 new tokens, and the strict scorer. Test has not been run yet.

The numbers come from each run's `summary.json` (and `metrics.json` for the two baselines) on Drive, under `MyDrive/StructRL_colab/outputs/massive/`. They are not tracked in git.

## Starting point on Bitext

| Run | JSON valid | Schema | Category | Intent | All correct |
| --- | --- | --- | --- | --- | --- |
| Zero-shot (`gemma3_1b_bitext_10pct`) | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| LoRA SFT, full split, 1 epoch (`gemma3_1b_sft_full_1ep`) | 100.00% | 100.00% | 99.89% | 99.37% | 99.33% |

These are scored on the 2,687-row Bitext validation set. The 18 SFT errors are all wrong labels. The SFT run trained for 1,615 s (805 steps).

## Dev results

| Model | Schema | Category | Intent | All correct | Δ all correct vs SFT | Fixed / regressed | Sign test p | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 0.00% | 0.00% | 0.00% | 0.00% | — | — | — | 0.000 |
| Bitext SFT adapter | 78.41% | 56.52% | 42.45% | 41.66% | — | — | — | 0.582 |
| DPO | 92.47% | 66.40% | 55.44% | 54.16% | +12.49 | 353 / 99 | 1.7e-34 | 0.700 |
| PPO | 90.90% | 66.31% | 57.21% | 56.07% | +14.41 | 302 / 9 | 3.3e-77 | 0.706 |
| **GRPO** | **99.85%** | **85.69%** | **78.65%** | **78.50%** | **+36.84** | 789 / 40 | 1.5e-181 | **0.875** |

The zero-shot model scores 0% on both datasets. In the MASSIVE outputs checked, it wraps its JSON in a Markdown code fence (```` ```json … ``` ````), which the strict scorer rejects. After SFT, JSON validity is 100% for every model. Fixed and regressed rows count dev messages whose `all_correct` changed relative to the SFT adapter, and the sign test is two-sided on those rows.

Unlike E2B, the 1B SFT adapter still breaks the schema often, so its errors are a mix of both kinds:

| Model | Wrong label | Schema violation |
| --- | --- | --- |
| Bitext SFT adapter | 747 | 439 |
| DPO | 779 | 153 |
| PPO | 708 | 185 |
| GRPO | 434 | 3 |

## Findings

- **GRPO is far ahead.** It beats PPO by 22.4 points and DPO by 24.3 points on all correct. It is the only method that nearly removes schema violations (439 → 3), and it gains 36.2 points on intent, against 13.0 (DPO) and 14.8 (PPO).
- **The ranking matches E2B (GRPO > PPO > DPO), but the gaps are much wider.** On E2B, GRPO led PPO by 3.8 points. DPO and PPO gain about as much on 1B as on E2B (+12.5 and +14.4 vs +11.1 and +13.3), while GRPO gains more than twice as much (+36.8 vs +17.1).
- **PPO again has the fewest regressions** (9 rows, against 40 for GRPO and 99 for DPO), but it still leaves 185 schema violations.
- **DPO removes more schema violations than PPO (439 → 153) but regresses the most rows.** The 1B adapter samples more varied text than E2B (1.93 distinct completions per prompt, against 1.47), so DPO keeps more pairs: 3,809 of 11,473 prompts (33% retention, against 24%). Of the dropped prompts, 6,301 had 8 identical candidates and 1,363 had equal rewards. Most rejected candidates are schema violations (3,053 of 3,809), and only 51.7% of chosen candidates are fully correct, so many pairs teach format rather than labels. The reward gaps cluster at 0.2 (1,389 pairs) and 0.9 (1,366 pairs).
- **The three methods drew the same number of samples.** Each one sampled 8 completions for every pool prompt: 91,784 completions and about 1.42M generated tokens (DPO 1,417,762, GRPO 1,429,751, PPO 1,423,544).

## Run details

| Method | Run folder | Key settings | Selected checkpoint | Subset all correct (256 dev) |
| --- | --- | --- | --- | --- |
| DPO | `dpo/gemma3_1b_sft_full_1ep/gemma3_1b_dpo_b0.1_lr1e-05_2ep` | beta 0.1, lr 1e-5, 2 epochs, 16 pairs per update; candidates `candidates_k8_t1` (8 per prompt, temperature 1.0) | epoch 2 of 2 (step 478) | 58.59% |
| GRPO | `grpo/gemma3_1b_sft_full_1ep/gemma3_1b_grpo_g8_p8_b0.04_lr1e-05_1ep` | 8 prompts × 8 samples per step, k3 KL beta 0.04, lr 1e-5, 1 epoch (1,435 steps) | step 1400 of 1435 | 82.42% (step 0: 42.58%) |
| PPO | `ppo/gemma3_1b_sft_full_1ep/gemma3_1b_ppo_g8_p8_kl0.05_lr1e-05_1ep` | 8 × 8 per step, per-token KL 0.05, 2 PPO epochs, clip 0.2, GAE λ 0.95, 20 critic warm-up steps, lr 1e-5 | step 1300 of 1435 | 62.50% (step 0: 42.58%) |

At its selected epoch, DPO had a train loss of 0.082, a reward accuracy of 0.977, and a mean margin of 4.86. It fits its pairs much more tightly than E2B DPO did (0.474, 0.823, and 0.90), yet gains about the same on dev.

All three runs train the same LoRA parameters (6,522,880, 0.65% of the model). PPO adds a value head with 295,425 parameters.

### Cost (A100 80GB)

| Method | Generation | Updates | Subset evaluation | Total |
| --- | --- | --- | --- | --- |
| DPO | 3,207 s (candidates, 1 session) | 606 s, plus 92 s to cache reference log-probabilities | — | about 1.1 h |
| GRPO | 3,054 s | 4,568 s (1,435 optimizer updates) | 420 s | about 2.2 h |
| PPO | 3,085 s | 9,218 s (2,870 optimizer updates) | 412 s | about 3.5 h |

The full dev evaluation takes another 3–4 minutes per run (about 205 s of generation).

## Caveats

1. **Checkpoint selection used the first 256 dev messages,** and those messages are also part of the 2,033-row dev score, so the dev numbers are slightly optimistic. MASSIVE test has not been run.
2. **One seed and one configuration per method,** copied from E2B without tuning for 1B. DPO picked its last epoch, and GRPO picked step 1400 of 1435, so both may improve with longer training. GRPO and PPO have not been compared with each other row by row; each has only been compared with the SFT adapter.
3. **Why PPO lags GRPO so much on 1B has not been studied.** The training logs (KL, clip fraction, value loss, explained variance) are in each run's `training_history.json` and have not been analyzed yet.
4. **The zero-shot 0% reflects the strict format rule,** not necessarily a lack of label knowledge. The scorer never strips code fences, by design. Only part of the MASSIVE zero-shot outputs was inspected, and none of the Bitext ones.
