# Gemma 4 E2B on MASSIVE: DPO, GRPO, and PPO

Results as of 2026-11-27. Each method has one run with one seed (42) and one set of hyperparameters, so treat these numbers as preliminary (see [PLAN.md](../PLAN.md)).

All three runs start from the E2B Bitext SFT adapter (`outputs/gemma4_e2b_sft_full_1ep/best_adapter`) and train on the same shared MASSIVE `train` pool of 11,473 messages. The pool hash (`3a02692a…`) and the adapter hashes match in every run's config. Each run is scored on all 2,033 MASSIVE dev messages with greedy decoding, at most 64 new tokens, and the strict scorer. Test has not been run yet.

The numbers come from each run's `summary.json` on Drive, under `MyDrive/StructRL_colab/outputs/massive/`. They are not tracked in git.

## Dev results

| Model | Schema | Category | Intent | All correct | Δ all correct vs SFT | Fixed / regressed | Sign test p | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Zero-shot | 97.44% | 74.72% | 65.72% | 62.91% | — | — | — | 0.784 |
| Bitext SFT adapter | 99.41% | 78.60% | 68.27% | 67.98% | — | — | — | 0.813 |
| DPO | 99.95% | 85.98% | 79.59% | 79.05% | +11.07 | 238 / 13 | 1.1e-54 | 0.879 |
| PPO | 99.85% | 87.95% | 81.41% | 81.26% | +13.28 | 278 / 8 | 1.7e-71 | 0.892 |
| **GRPO** | **100.00%** | **89.13%** | **85.10%** | **85.05%** | **+17.07** | 368 / 21 | 4.7e-83 | **0.910** |

JSON validity is 100% for every model. Fixed and regressed rows count dev messages whose `all_correct` changed relative to the SFT adapter, and the sign test is two-sided on those rows.

The remaining errors are almost all wrong labels:

| Model | Wrong label | Schema violation |
| --- | --- | --- |
| Bitext SFT adapter | 639 | 12 |
| DPO | 425 | 1 |
| PPO | 378 | 3 |
| GRPO | 304 | 0 |

## Findings

- **GRPO is best on every metric.** It beats PPO by 3.8 points and DPO by 6.0 points on all correct, and it is the only run with no schema violations.
- **PPO comes second and has the fewest regressions** (8 rows). Its updates take almost twice as long as GRPO's, because it makes 2 updates per step and also trains a value head.
- **DPO is the cheapest run, but its signal is thin.** The SFT adapter samples nearly the same text every time: 1.47 distinct completions per prompt on average. Of 11,473 prompts, 7,866 were dropped because all 8 candidates were identical and 856 because all rewards were equal. That leaves 2,751 pairs (24% retention).
- **The three methods drew the same number of samples.** Each one sampled 8 completions for every pool prompt: 91,784 completions and about 1.42M generated tokens. DPO scores its samples once, offline, from the frozen SFT adapter. GRPO and PPO sample from the current policy at each step.
- **The format problem is solved.** Every method's gain comes from label choice, especially intent: +11.3 (DPO), +13.1 (PPO), and +16.8 (GRPO) points.

## Run details

| Method | Run folder | Key settings | Selected checkpoint | Subset all correct (256 dev) |
| --- | --- | --- | --- | --- |
| DPO | `dpo/gemma4_e2b_sft_full_1ep/gemma4_e2b_dpo_b0.1_lr1e-05_2ep` | beta 0.1, lr 1e-5, 2 epochs, 16 pairs per update; candidates `candidates_k8_t1` (8 per prompt, temperature 1.0) | epoch 1 of 2 (step 172) | 79.69% |
| GRPO | `grpo/gemma4_e2b_sft_full_1ep/gemma4_e2b_grpo_g8_p8_b0.04_lr1e-05_1ep` | 8 prompts × 8 samples per step, k3 KL beta 0.04, lr 1e-5, 1 epoch (1,435 steps) | step 1435 of 1435 | 88.28% (step 0: 68.75%) |
| PPO | `ppo/gemma4_e2b_sft_full_1ep/gemma4_e2b_ppo_g8_p8_kl0.05_lr1e-05_1ep` | 8 × 8 per step, per-token KL 0.05, 2 PPO epochs, clip 0.2, GAE λ 0.95, 20 critic warm-up steps, lr 1e-5 | step 1100 of 1435 | 82.81% (step 0: 69.14%) |

At its selected epoch, DPO had a train loss of 0.474, a reward accuracy of 0.823, and a mean margin of 0.90.

### Cost (A100 80GB)

| Method | Generation | Updates | Subset evaluation | Total |
| --- | --- | --- | --- | --- |
| DPO | 3,588 s (candidates, 2 sessions) | 611 s, plus 63 s to cache reference log-probabilities | — | about 1.2 h |
| GRPO | 3,753 s | 6,222 s (1,435 optimizer updates) | 562 s | about 2.9 h |
| PPO | 3,598 s | 11,475 s (2,870 optimizer updates) | 555 s | about 4.3 h |

The full dev evaluation takes another 4–5 minutes per run.

## Caveats

1. **GRPO picked its last step,** so it may not have converged yet; a longer run could improve it further. PPO peaked at step 1100 and dropped on the subset after that.
2. **Checkpoint selection used the first 256 dev messages,** and those messages are also part of the 2,033-row dev score, so the dev numbers are slightly optimistic. MASSIVE test has not been run.
3. **One seed and one configuration per method.** The DPO beta and learning rate have not been tuned. GRPO and PPO have not been compared with each other row by row; each has only been compared with the SFT adapter.
4. **Step 0 is the same SFT adapter in both RL runs,** yet its subset score differs by one message (68.75% vs 69.14%). That shows the size of the evaluation noise at the 256-message scale.
5. **The first E2B DPO run used the old `preference` pool** (2,879 prompts, in `gemma4_e2b_sft_full_1ep_old_preference_pool/`). It is not comparable to these runs and is left out.
