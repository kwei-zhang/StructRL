# yuehengshi/ — GPT-2 and Qwen2.5-0.5B: Hard difficulty (v1, v2), MASSIVE, SFT, and GRPO

Personal workspace for experiments that are not yet part of the shared pipeline. Everything here reuses the
shared code in `utils/` (data splits, prompts, scorer, LoRA, training loop, greedy evaluation) without
modifying it. Training outputs go to `yuehengshi/outputs/` (gitignored).

Last updated: 2026-12-04. Machine: MacBook Pro M1 Pro, 16 GB, MPS. All runs use data seed 42, the fixed
2,687-message validation set (and the 2,580-message test split where stated), and greedy decoding with 64
new tokens. All numbers below are validation numbers from one training seed unless stated otherwise.
The MASSIVE runs use the shared MASSIVE protocol instead (all 2,033 dev messages; see "GPT-2 on MASSIVE").

## Status summary

**What was tried**

1. GPT-2 Medium full SFT (99% val / 99.5% test): Medium is saturated, so RL gains there are unmeasurable.
2. Hard v1 (per-example key names described in the prompt): SFT pilot, GRPO pilot, SFT full. Found a
   positional shortcut (all training templates name the category first).
3. Hard v2: both field orders in training plus four eval sets A–D = {seen, held-out key names} x
   {seen, unseen wordings}. SFT pilot/full and GRPO from each.
4. GRPO with **random key names** in RL prompts, against an SFT control on the same rows and keys
   (lr 2e-4 and lr 2e-5).
5. Second model: Qwen2.5-0.5B-Instruct zero-shot and SFT pilot on Hard v2.
6. GRPO lr sweep (5e-5, 1e-4) and DPO on the same random-key rows (2026-11-24).
7. GRPO lr 5e-5 seeds 43/44, SFT control at lr 5e-5, DPO with an NLL term, and training-only wordings
   in RL/SFT-control prompts (2026-11-25).
8. What makes GRPO work (2026-11-26): two more SFT control settings, online RFT (on-policy, correct
   samples only), GRPO with a binary reward, and iterative DPO without gold pairs (rounds 2–4).
9. PPO and second seeds (2026-11-30): PPO with a learned value head (seed 42), and seed 43 of online RFT and
   of binary-reward GRPO.
10. GPT-2 on MASSIVE (2026-12-01 to 12-04), on the shared MASSIVE protocol and Kaiwei's Gemma GRPO settings:
    GRPO straight from the Bitext SFT adapter (as the Gemma runs), a 594-row warm-up SFT, then GRPO, an SFT
    control on the same rows (two learning rates each), and GRPO on top of the SFT control.

**Results that are solid** (differences of tens of points on 2,687 examples, paired tests)

| Finding | Evidence |
|---|---|
| v2 removes the v1 positional shortcut | A = B for every model (v1 gap: 10–17 points) |
| GPT-2 memorizes training key names | SFT full: A 99.0%, C 47.9%, D 39.0%; 74% of C failures use a training key name |
| GRPO with seen key names cannot fix it | 2.8% of groups had reward variance; C +1.7 points |
| GRPO with random key names fixes much of it, from reward alone | C 47.9% to 83.0% (1,001 fixed / 58 regressed) |
| A stronger base model does not have the problem | Qwen SFT pilot (1,080 rows): A 97.4%, C 95.5%, D 90.8%; no C failure uses a training key name |
| GRPO vs SFT on the same random-key data, at matched lr 2e-5 (3 training seeds, **test split**) | C: GRPO 80.8% ± 2.1 vs SFT 65.3% ± 2.6 (+15.5, every seed p<1e-50); B: −4.6; D: −3.4 |
| The C gain is not just more updates | Budget-matched SFT (2 epochs, 484 updates): C 74.5% vs GRPO 82.9% (332 / 115 fixed / regressed); D tie (46.6 vs 46.0, n.s.) |
| Validation and test agree | Every GPT-2 Hard v2 model is within 2 points between val and test on every set |
| **GRPO at lr 5e-5 beats every SFT and DPO run on every set** (3 training seeds, test) | A/B/C/D 99.5 / 99.5 / 99.5 / 74.2 ± 4.9. Vs SFT at the same lr 5e-5 (3 seeds: 99.1 / 95.3 / 74.8 / 45.2): B +4.2, C +24.7, D +29.0 |
| GRPO's gain is not an under-trained SFT control (test) | Six SFT settings (lr 2e-5 to 2e-4, 1–2 epochs): D at most 58.1; the only one that matches C (lr 2e-4, 99.3) drops B to 87.7 |
| Negative samples are not needed: online RFT reaches GRPO's level (test, 2 RFT seeds) | Training only on the policy's own fully correct samples: B 99.5, D 73.3 / 77.4 (GRPO seeds: 69.3–79.1); vs SFT lr 5e-5: D 714 / 35 and 789 / 3 fixed / regressed. C is 0.6 points below GRPO in both seeds (98.8) |
| Iterative DPO fixes C round by round, but not D (test, one seed) | Rounds 1→4 without gold pairs: C 59.8 → 74.1 → 87.2 → 94.2 (893 / 5); D 55.3 → 54.4 (n.s.); still below GRPO on C and D after 4 rounds |
| DPO's loss on unseen wordings comes from gold-as-chosen pairs | Without gold pairs (736 on-policy pairs): B 99.3 vs 70.3 with gold; lowering the NLL weight to 0.1 makes B/D worse, not better |
| On Qwen, all three post-SFT methods reach about 99% on every set, and GRPO is not better than SFT | Test D: SFT pilot 91.4, SFT control 99.2, GRPO 99.0, DPO + NLL 98.7; GRPO vs SFT control n.s. on every set |
| D failures are one unseen wording | GRPO lr 5e-5 scores 98–99% on one unseen wording and 40–61% on the other ("Nest two string fields inside ...") |
| DPO with gold targets as "chosen" collapses | A 2.8%, mostly invalid JSON (repeated key tokens) |
| MASSIVE: GPT-2 cannot start GRPO from its Bitext SFT adapter | 0% schema-compliant on dev and in every sample; 1,205 GRPO steps (Colab) stay at 0% |
| MASSIVE: GRPO adds to a full SFT on the same rows (dev, one seed) | SFT 74.8% → SFT then GRPO 78.9% (129 / 45 fixed / regressed, p = 1.4e-10) |
| MASSIVE: starting from the same warm-up, SFT beats GRPO at the learning rates tried (dev, one seed) | SFT lr 2e-4 74.8% vs GRPO lr 5e-5 68.0% (75 / 212, p = 2.6e-16); at the same lr 1e-5, GRPO wins (54.1% vs 47.7%) |

**Results that are not solid yet**

- DPO runs are one seed each. No DPO variant matches GRPO: with gold pairs it fixes C but loses B/D, and
  without them it keeps B but fixes C much less (59.8%), because only 19% of prompts give a pair. Four
  rounds of resampling bring C to 94.2% but leave D at 54%.
- PPO (one seed) has the best D of any GPT-2 model: 85.5, against 69.3–79.1 for the three GRPO seeds, from
  the category-first wording (72% vs 40–61%). A/B are 0.4 points lower than GRPO. GRPO's D varies by 10 points
  across seeds, and PPO also makes 2 updates per rollout batch, so this needs PPO seeds 43/44 (finding 43).
- The shaped reward does not clearly help D. Binary-reward GRPO seed 42 got D 63.1, but seed 43 gets 73.4,
  inside the shaped seeds' range (69.3–79.1), and fails on the other wording (finding 45).
- Training-only wordings in RL prompts made GRPO worse (one seed): one seen wording broke (A 81%), and D
  did not improve.
- Qwen vs GPT-2 differs in size, pretraining, instruction tuning and tokenizer, so the gap cannot be
  attributed to model size alone. Qwen numbers are one seed.
- MASSIVE (GPT-2): one seed, dev only, and the learning rate was not swept for either method (SFT: 1e-5 and
  2e-4; GRPO: 1e-5 and 5e-5). GRPO at lr 5e-5 reached its best dev[:256] score late (step 1,200 of 1,360).

**Questions for the team**

1. Adopt Hard v2 (or a variant) as the shared Hard definition? Held-out names `kind`/`type` are ambiguous
   (Qwen swaps values for them); changing the pool would invalidate current C/D numbers.
2. DPO pairs: on-policy pairs are safe but cover only 16–19% of prompts; gold-as-chosen pairs collapse the
   model without an NLL term and hurt unseen wordings with it. Which DPO variant goes in the report (on-policy
   only, or RPO-style DPO + NLL), and is it fine to report both?
3. Second model: Gemma 4 E4B saturates Medium after SFT (99.89%), and Qwen nearly saturates Hard v2 after
   a small SFT. Would running Gemma 4 E2B on Hard v2 (Colab) give the second model RL headroom (D set)?
4. MASSIVE: the Gemma GRPO gains (E2B +17.1, 1B +36.8 points) are measured against a Bitext SFT adapter that
   has seen no MASSIVE labels. On GPT-2, an SFT on the same MASSIVE pool beats GRPO from the same start. Should
   the Gemma runs get the same SFT control (and SFT then GRPO) before the report compares RL with SFT?

## Files

| File | Purpose |
|---|---|
| `hard_task.py` | Hard difficulty: per-example structure spec, prompt builder, target JSON, scorer |
| `train_sft_hard.py` | LoRA SFT on Hard (`--version v1/v2`, `--mode sanity/pilot/full`, optional `--train-split rl --train-keys random --init-adapter` control); evaluates all eval sets |
| `grpo_utils.py` | GRPO: grouped sampling, group-normalized advantages, policy-gradient + KL step; `rft_advantages` for online rejection-sampling fine-tuning |
| `train_dpo_hard.py` | DPO on Hard: samples 8 completions per RL prompt from the SFT adapter, builds pairs, trains with `utils/dpo_utils.train_dpo` (memory-light log-probs) |
| `Colab_Qwen_Hard.ipynb` | Colab (free T4 is enough): Qwen2.5-0.5B SFT pilot, GRPO, SFT control, DPO+NLL and test eval on Hard v2, outputs on Drive |
| `train_grpo_hard.py` | GRPO on Hard (`--version v1/v2`, `--rl-keys seen/random`), starting from a Hard SFT adapter. Ablations: `--reward binary` (1 only if fully correct), `--advantage rft` (train only on fully correct samples) |
| `train_ppo_hard.py` | PPO on Hard with the same rollouts, prompts, reward, lr and steps as GRPO; learned value head, GAE, clipped policy and value losses, 2 updates per step, 20 critic warm-up steps |
| `ppo_utils.py` | PPO targets and update for the GPT-2/Qwen policy; `gae`, `make_value_head` and `ppo_targets` are imported unchanged from Kaiwei's `utils/gemma_rl.py`, so both PPO runs use the same estimator |
| `models.py` | Model registry: GPT-2 (raw prompt) and Qwen2.5-0.5B-Instruct (chat template, LoRA on all projections) |
| `make_figures.py` | Report figures, the main test table and the GPT-2 ablation table (`figures/`) from the saved summaries |
| `eval_zero_shot_hard.py` | Zero-shot evaluation of a base model on all Hard eval sets |
| `eval_test_hard.py` | Evaluate saved Hard adapters on the test split (2,580 messages), all eval sets |
| `eval_test_medium.py` | Evaluate a Medium adapter on the held-out test split |
| `massive_task.py` | MASSIVE warm-up split (labelled rows per intent) and the RL pool that remains; pool, prompt and scorer are Kaiwei's (`utils/massive_utils.py`, `utils/baseline_utils.py`) |
| `probe_massive_start.py` | Before RL on MASSIVE: greedy dev evaluation of an adapter, and the share of sampled groups with reward variance and with a correct sample |
| `train_sft_massive.py` | LoRA SFT on MASSIVE: warm-up (`--per-intent`, writes `split.json`) or SFT control on the RL pool (`--train-on rl --split`) |
| `train_grpo_massive.py` | GRPO on MASSIVE with Kaiwei's Gemma GRPO settings (`utils/gemma_rl.RLConfig`, `group_advantages`, `step_prompts`); `--rl-split` trains on the pool left by a warm-up |
| `analyze_massive.py` | Row-level comparison of MASSIVE dev runs: the error table and fixed / regressed counts with a sign test |
| `Colab_GPT2_GRPO_MASSIVE.ipynb` | Colab (free T4): full GRPO on MASSIVE straight from GPT-2's Bitext SFT adapter, outputs on Drive |

Run from the repository root:

```bash
.venv/bin/python yuehengshi/train_sft_hard.py --mode pilot --batch-size 4 --grad-accum-steps 4
.venv/bin/python yuehengshi/train_grpo_hard.py
# Hard v2
.venv/bin/python yuehengshi/train_sft_hard.py --version v2 --mode full --batch-size 2 --grad-accum-steps 8 --zero-shot-size 0
.venv/bin/python yuehengshi/train_grpo_hard.py --version v2 --sft-adapter yuehengshi/outputs/gpt2_sft_hardv2_full/best_adapter \
    --num-prompts 3871 --eval-every 48 --micro-batch 8 --run-name gpt2_grpo_hardv2_fromfull
# Random-key GRPO (data seed fixed at 42; --train-seed changes sampling/shuffling only)
.venv/bin/python yuehengshi/train_grpo_hard.py --version v2 --rl-keys random --sft-adapter yuehengshi/outputs/gpt2_sft_hardv2_full/best_adapter \
    --num-prompts 3871 --eval-every 48 --micro-batch 8 --train-seed 43 --run-name gpt2_grpo_hardv2_randomkeys_s43
.venv/bin/python yuehengshi/train_grpo_hard.py --version v2 --rl-keys random --sft-adapter yuehengshi/outputs/gpt2_sft_hardv2_full/best_adapter \
    --num-prompts 3871 --eval-every 48 --micro-batch 8 --lr 5e-5 --run-name gpt2_grpo_hardv2_randomkeys_lr5e-5
# Ablations with the same sampling and step count: binary reward; online RFT (only fully correct samples)
.venv/bin/python yuehengshi/train_grpo_hard.py --version v2 --rl-keys random --sft-adapter yuehengshi/outputs/gpt2_sft_hardv2_full/best_adapter \
    --num-prompts 3871 --eval-every 48 --micro-batch 8 --lr 5e-5 --reward binary --run-name gpt2_grpo_hardv2_randomkeys_binary_lr5e-5
.venv/bin/python yuehengshi/train_grpo_hard.py --version v2 --rl-keys random --sft-adapter yuehengshi/outputs/gpt2_sft_hardv2_full/best_adapter \
    --num-prompts 3871 --eval-every 48 --micro-batch 8 --lr 5e-5 --advantage rft --run-name gpt2_rft_hardv2_randomkeys_lr5e-5
# PPO with the same rollouts and budget as GRPO (PPO settings as in utils/gemma_rl.py; per-token KL coef 0.01)
.venv/bin/python yuehengshi/train_ppo_hard.py --version v2 --rl-keys random --sft-adapter yuehengshi/outputs/gpt2_sft_hardv2_full/best_adapter \
    --num-prompts 3871 --eval-every 48 --micro-batch 8 --lr 5e-5 --run-name gpt2_ppo_hardv2_randomkeys_lr5e-5
# DPO on random keys: sample pairs and train (pairs saved to OUT/training_pairs.jsonl; --pairs-file reuses them).
# Sampling and training in one process can run out of MPS memory; if so, rerun with --pairs-file.
.venv/bin/python yuehengshi/train_dpo_hard.py --sft-adapter yuehengshi/outputs/gpt2_sft_hardv2_full/best_adapter
.venv/bin/python yuehengshi/eval_test_hard.py yuehengshi/outputs/gpt2_sft_hardv2_full
.venv/bin/python yuehengshi/eval_test_medium.py train/sft/GPT2/outputs/gpt2_sft_medium_full/best_adapter yuehengshi/outputs/test_medium_full
# MASSIVE: warm-up SFT (10 rows per intent), then GRPO, SFT control, and GRPO on top of the SFT control
W=yuehengshi/outputs/gpt2_sft_massive_warmup10
.venv/bin/python yuehengshi/train_sft_massive.py --per-intent 10 --epochs 3 --batch-size 2 --grad-accum-steps 8 --run-name gpt2_sft_massive_warmup10
.venv/bin/python yuehengshi/train_grpo_massive.py --sft-adapter $W/best_adapter --rl-split $W/split.json \
    --learning-rate 5e-5 --run-name gpt2_grpo_massive_warmup10_lr5e-5
.venv/bin/python yuehengshi/train_sft_massive.py --train-on rl --split $W/split.json --init-adapter $W/best_adapter \
    --epochs 1 --batch-size 2 --grad-accum-steps 8 --output-dir yuehengshi/outputs/gpt2_sftctrl_massive_warmup10
.venv/bin/python yuehengshi/train_grpo_massive.py --sft-adapter yuehengshi/outputs/gpt2_sftctrl_massive_warmup10/best_adapter \
    --rl-split $W/split.json --learning-rate 5e-5 --run-name gpt2_sft_then_grpo_massive_lr5e-5
.venv/bin/python yuehengshi/analyze_massive.py warmup=$W sft=yuehengshi/outputs/gpt2_sftctrl_massive_warmup10 \
    sft_then_grpo=yuehengshi/outputs/gpt2_sft_then_grpo_massive_lr5e-5
```

On a 16 GB Mac, prefix long runs with
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 caffeinate -i` so the run fails
fast instead of swapping and the machine does not sleep.

## Hard difficulty (v1) — how it is defined

PLAN.md describes Hard only in prose; this is one concrete implementation for discussion.

- Each message gets a deterministic structure (from `source_id` and the seed): outer key from
  `classification/result/ticket/prediction`, category alias from `topic/department/group/area`, intent alias
  from `action/request/label/need` (64 structures). The prompt describes the structure in words.
- Target example: `{"ticket": {"department": "ORDER", "request": "cancel_order"}}`.
- 3 "seen" wording templates are used for training and seen evaluation; 2 "unseen" templates appear only in
  evaluation.
- Scorer: same five metrics and reward formula as `utils.baseline_utils.score_output`, applied to the
  example's structure. Key order is ignored; duplicate keys are rejected as invalid JSON.

## Results

### Medium (existing shared protocol)

| Model | Train rows | Val all-correct | Test all-correct |
|---|---|---|---|
| GPT-2 zero-shot | 0 | 0.0% | — |
| SFT pilot | 1,080 | 53.4% | 55.4% |
| SFT full | 12,869 | 99.1% | 99.5% |

- The zero-shot baseline and the SFT pilot (53.41%) reproduce the saved notebook outputs exactly.
- Full SFT used batch 4 x accumulation 4 (same effective batch 16) because batch 8 swaps on 16 GB.
- Medium full SFT leaves under 1 point of headroom, so DPO/GRPO gains on Medium would be unmeasurable.

### Hard

| Run | JSON | Schema | Category | Intent | All-correct | Reward |
|---|---|---|---|---|---|---|
| GPT-2 zero-shot (seen, 256) | 0% | 0% | 0% | 0% | 0% | 0.00 |
| SFT pilot, seen | 99.96% | 88.1% | 75.4% | 43.2% | 40.3% | 0.662 |
| SFT pilot, unseen | 91.6% | 68.1% | 66.7% | 33.2% | 30.8% | 0.522 |
| GRPO pilot, seen | 100% | 97.6% | 78.1% | 44.5% | 40.5% | 0.719 |
| GRPO pilot, unseen | 94.5% | 74.2% | 70.9% | 34.3% | 30.9% | 0.566 |
| SFT full, seen | 100% | 100% | 99.7% | 99.1% | 99.1% | 0.996 |
| SFT full, unseen | 95.3% | 82.8% | 85.9% | 82.2% | 82.2% | 0.838 |

SFT pilot = the same 1,080 messages as the Medium pilot; SFT full = all 12,869 SFT rows; Hard SFT used
batch 4 x 4 (pilot) and 2 x 8 (full) to fit in memory.

GRPO pilot settings: start from the Hard SFT pilot; 512 RL-split prompts with seen templates; 8 prompts x
8 samples per step, 64 steps; lr 2e-5; KL beta 0.01 (k3 estimator vs the frozen SFT adapter);
temperature 1.0; one update per rollout batch. About 12.5 minutes of training.

## Findings

1. **GRPO pilot improves format, not classification.** Seen schema violations drop from 320 to 65, and
   unseen invalid JSON drops from 225 to 147, which also transfers to unseen templates. All-correct is
   unchanged (seen: 260 fixed vs 255 regressed). Repaired outputs become "valid structure, wrong intent",
   which earns 0.3–0.65 reward, so structure is the cheapest reward to gain. The pilot is small
   (1/8 of the RL split).
2. **More SFT data saturates Hard on seen templates (40% to 99%) but not on unseen ones (82%).**
3. **The unseen gap comes from a positional shortcut.** On unseen templates the score is 99.1% for one
   and 64.6% for the other. The weak template is the only one that names the intent field before the
   category field. Every training template names the category first, so the model learned "first quoted
   inner key = category". Failures show swapped values and duplicate keys, for example
   `{"topic": "REFUND", "topic": "check_refund_policy"}`.
4. **Consequence for RL:** GRPO prompts with seen templates always reward this shortcut, so RL gets no
   signal against it. The current "unseen" metric is therefore confounded by template design.

## Open questions raised after Hard v1 (see the status summary for current ones)

1. Adopt this Hard definition, the field-alias version in PLAN, or a revised Hard v2? Proposed v2:
   training templates in both field orders, plus a held-out test set with **unseen key names** and unseen
   wordings, so generalization cannot come from memorized names or positions.
2. Should the reward weights change? Valid structure with wrong labels currently earns 0.3.
3. Who implements Easy and the mixed-difficulty SFT pipeline? PLAN trains one checkpoint on all levels,
   so any Hard change requires retraining that checkpoint.
4. GRPO from a weak start (SFT pilot) needs a matched-data SFT control (SFT on the same RL-split rows) to
   separate the effect of RL from the extra labeled data.

## Hard v2 — definition

Protocol `bitext-hard-zero-shot-v2` (v1 code path is unchanged and reproduces v1 outputs exactly).

- **Both field orders in training.** 4 seen templates: two name the category field first, two name the intent
  field first. This removes the v1 positional shortcut.
- **Held-out key names.** A second key pool never appears in training: outer
  `record/output/response/entry`, category `bucket/sector/domain/segment`, intent `kind/purpose/task/type`.
- 2 unseen templates (one per field order), evaluation only.
- Four evaluation sets on the same 2,687 validation messages:

| Set | Key names | Wording templates |
|---|---|---|
| A | seen | seen |
| B | seen | unseen |
| C | held-out | seen |
| D | held-out | unseen |

Checkpoint selection uses the first 256 rows of A. Training data contains zero held-out key names.

## Hard v2 — results (all-correct; schema in parentheses)

| Run | A | B | C | D |
|---|---|---|---|---|
| GPT-2 zero-shot (A, 256) | 0% | — | — | — |
| SFT pilot (1,080) | 39.9% (87.8) | 38.9% (87.6) | 2.8% (8.0) | 0.8% (1.7) |
| GRPO from SFT pilot (512 prompts, 64 steps) | 43.2% (98.3) | 42.8% (98.3) | 2.9% (7.1) | 0.4% (0.8) |
| SFT full (12,869) | 99.0% (100) | 99.0% (100) | 47.9% (48.3) | 39.0% (39.3) |
| GRPO from SFT full (3,871 prompts, 483 steps) | 98.8% (100) | 98.8% (100) | 49.6% (50.2) | 40.1% (40.5) |

JSON validity is at least 99% everywhere. GRPO settings match the v1 pilot except micro-batch 8 (memory).
Run times on the M1 Pro: SFT pilot 9 min, SFT full 98 min, GRPO pilot 23 min, GRPO full 94 min.

Paired comparison, GRPO vs its SFT start (rows fixed / regressed, two-sided sign test):

| Comparison | A | B | C | D |
|---|---|---|---|---|
| GRPO pilot vs SFT pilot | 279 / 192 (p<1e-4) | 283 / 180 (p<1e-5) | 29 / 25 (n.s.) | 3 / 14 (p=0.01) |
| GRPO full vs SFT full | 7 / 12 (n.s.) | 7 / 11 (n.s.) | 58 / 13 (p<1e-7) | 55 / 27 (p=0.003) |

## Hard v2 — findings

5. **The positional shortcut is gone.** A and B are equal for every model (v1 had a 10–17 point gap).
6. **Held-out key names are the real generalization gap.** Full SFT reaches 99% on seen names but 48% (C)
   and 39% (D) on held-out names; the pilot is near 0%. Failures are not invalid JSON: the model writes a
   memorized training key instead of the requested one (SFT full, C: 1,036 of 1,399 failures contain a
   seen key name, e.g. `"label"` for requested `"type"`).
7. **The outer key copies well; the category key does not.** On C failures from SFT full, the outer key is
   correct in 99% of cases and the intent key in 85%, but the category key in only 20%. Some outputs put
   the right keys in the wrong roles, e.g. `{"record": {"task": "INVOICE", "bucket": "check_invoice"}}`.
8. **GRPO from the pilot again improves format on seen names** (schema 88% to 98%, all-correct +3.3 to
   +3.9 points, significant), unlike v1 where the all-correct change was zero. It does not help with
   held-out names and slightly hurts D.
9. **GRPO from full SFT gives a small but significant gain on held-out names** (C +1.7, D +1.1 points),
   with no change on A/B, although RL prompts only use seen names. Single seed; needs seeds 43/44 before
   claiming it.

## Hard v2 — random-key RL vs matched SFT control

GRPO from full SFT barely moved C/D because RL prompts used seen key names: the SFT model already solves
them, so 97% of groups had identical rewards (no gradient). Fix: RL prompts with **random key names**
(`RANDOM_KEY_POOL` in `hard_task.py`, 144 words disjoint from the seen and held-out pools; 3,868 distinct
structures over 3,871 prompts). Seen wording templates only. Both runs start from SFT full and use the same
3,871 RL-split rows with the same random keys:

- **GRPO (random keys):** same settings as before (483 steps, lr 2e-5, beta 0.01, micro-batch 8).
  25% of groups had signal (vs 2.8%); sample all-correct rose from 30% (first 32 steps) to 84% (last 32).
- **SFT control (random keys):** continued SFT of the SFT full adapter on the same rows with gold targets,
  1 epoch (242 updates), lr 2e-4 or lr 2e-5 (= GRPO lr), batch 2 x 8 (`train_sft_hard.py --train-split rl --train-keys random --init-adapter`).

| Run | A | B | C | D |
|---|---|---|---|---|
| SFT full (start) | 99.0% | 99.0% | 47.9% | 39.0% |
| GRPO, seen keys | 98.8% | 98.8% | 49.6% | 40.1% |
| SFT control, random keys, lr 2e-4 | 98.6% | 88.2% | **98.6%** | **59.4%** |
| SFT control, random keys, lr 2e-5 | 98.8% | **98.2%** | 68.3% | 52.5% |
| GRPO, random keys, lr 2e-5 | 98.6% | 96.7% | 83.0% | 47.3% |

Paired, GRPO vs SFT control (fixed / regressed):

| Control | A | B | C | D |
|---|---|---|---|---|
| lr 2e-4 | 10 / 11 (n.s.) | 235 / 9 | 13 / 431 | 197 / 522 |
| lr 2e-5 | 5 / 12 (n.s.) | 9 / 51 | 482 / 85 | 168 / 308 |

All non-A differences have p<1e-7.

10. **Training on random key names is what fixes held-out names.** Both methods raise C far above SFT full
    (+35 and +51 points). RL can learn it from the reward alone, without gold targets.
11. **The B-set forgetting of the lr 2e-4 control was a learning-rate effect, not an SFT-vs-RL effect.** At
    the same lr as GRPO, the SFT control keeps B at 98.2% (GRPO 96.7%).
12. **At matched lr, GRPO is better on held-out names with seen wordings, worse with unseen wordings.** C:
    GRPO 83.0% vs SFT 68.3% (+14.7). D: GRPO 47.3% vs SFT 52.5% (-5.2). RL learns the copying skill faster
    per update on the prompt style it trains on, but transfers less to new wordings.
13. GRPO needs no gold labels, only the reward function, but costs about 4x the wall-clock time
    (8 samples per prompt).

### Seeds 43/44, budget-matched control, and test split

Training seeds 42/43/44 (`--train-seed`; data, specs and eval sets unchanged). Budget-matched control: SFT
control at lr 2e-5 for 2 epochs (484 updates, vs GRPO 483). All final models were also evaluated on the
test split (2,580 messages, no overlap with train or validation, `eval_test_hard.py`).

Test split, all-correct (mean ± std over 3 training seeds, range in brackets):

| Run | A | B | C | D |
|---|---|---|---|---|
| SFT full (start) | 99.5% | 99.4% | 47.4% | 37.1% |
| GRPO, seen keys | 99.5% | 99.5% | 49.7% | 38.4% |
| SFT control, random keys, lr 2e-4 | 99.3% | 87.7% | **99.3%** | **58.1%** |
| SFT control, random keys, lr 2e-5 (3 seeds) | 99.3 ± 0.1 | **99.1 ± 0.2** | 65.3 ± 2.6 [63.3–68.2] | 49.4 ± 1.7 [47.7–51.0] |
| SFT control, random keys, lr 2e-5, 2 epochs | 99.1% | 97.6% | 74.5% | 46.6% |
| GRPO, random keys, lr 2e-5 (3 seeds) | 99.5 ± 0.1 | 94.5 ± 2.3 [91.9–96.2] | 80.8 ± 2.1 [78.6–82.9] | 46.1 ± 0.1 [46.0–46.2] |

Validation means over the same 3 seeds: control 98.8 / 98.4 / 65.1 / 50.6, GRPO 98.6 / 94.6 / 81.0 / 47.5.

Paired on test, GRPO vs control (fixed / regressed):

| Comparison | A | B | C | D |
|---|---|---|---|---|
| seed 42 vs lr 2e-5 control seed 42 | 7 / 6 | 7 / 77 | 463 / 84 | 156 / 286 |
| seed 43 vs control seed 43 | 9 / 2 | 7 / 107 | 520 / 64 | 209 / 248 (p=0.08) |
| seed 44 vs control seed 44 | 7 / 5 | 8 / 199 | 458 / 94 | 195 / 288 |
| seed 42 vs 2-epoch control | 17 / 7 (p=0.06) | 25 / 60 (p<1e-3) | 332 / 115 (p<1e-24) | 148 / 163 (n.s.) |
| GRPO seen keys vs SFT full | 6 / 4 | 6 / 4 | 64 / 6 (p<1e-12) | 52 / 17 (p<1e-4) |

A is n.s. everywhere; other cells p<1e-4 unless noted.

18. **The C advantage of GRPO over the lr-matched SFT control holds across seeds and on test**: +15.5
    points, with a seed spread of about 2 points. It is not explained by update count: with the same
    number of updates, SFT reaches 74.5%, still 8 points below GRPO.
19. **GRPO costs more on unseen wordings.** B drops 3–7 points depending on the seed (SFT control:
    under 1 point). On D, GRPO is 3.4 points below the 1-epoch control and equal to the 2-epoch control.
    More SFT on the RL prompts also slowly trades D for C (2 epochs vs 1 epoch, seed 42: C +6, D −4).
20. **The small seen-key GRPO gain (finding 9) is real**: on test it is C +2.3, D +1.3, with A/B unchanged.
21. Validation and test numbers agree within 2 points for every model, so the validation-based findings
    above carry over.

### GRPO lr sweep and DPO on random keys (2026-11-24, one training seed)

All runs start from SFT full and use the same 3,871 RL-split rows with the same random keys.

- **GRPO lr 5e-5 and 1e-4:** otherwise identical to the lr 2e-5 runs (483 steps). At lr 5e-5, sample
  all-correct on RL prompts reached 100% by the end (no groups with signal left).
- **DPO (`train_dpo_hard.py`):** 8 samples per prompt from SFT full (temperature 1.0, as in GRPO). Sample
  all-correct was 8.8%. One pair per prompt: best vs worst sample when rewards differ; gold target vs worst
  sample when no sample is fully correct; skipped when all 8 are correct. 3,775 pairs (3,168 gold vs worst,
  607 best vs worst, 96 skipped). Kaiwei's settings: beta 0.1, lr 2e-5, 1 epoch, no NLL term.
  - **DPO, all pairs:** batch 4 (944 updates; batch 8 ran out of memory).
  - **DPO, on-policy pairs only:** the 607 best-vs-worst pairs, batch 8 (76 updates). No gold targets used.

Test split, all-correct (validation in parentheses):

| Run | A | B | C | D |
|---|---|---|---|---|
| SFT full (start) | 99.5 | 99.4 | 47.4 | 37.1 |
| SFT control, lr 2e-4 | 99.3 | 87.7 | 99.3 | 58.1 |
| SFT control, lr 2e-5 (3 seeds) | 99.3 | 99.1 | 65.3 | 49.4 |
| GRPO, lr 2e-5 (3 seeds) | 99.5 | 94.5 | 80.8 | 46.1 |
| **GRPO, lr 5e-5** | **99.5** (98.7) | **99.5** (98.5) | **99.4** (98.7) | **69.3** (70.4) |
| GRPO, lr 1e-4 | 99.5 (98.5) | 96.6 (95.6) | 99.3 (98.5) | 51.6 (52.7) |
| DPO, on-policy pairs only | 98.4 (97.4) | 99.1 (98.5) | 62.3 (59.2) | 56.8 (55.4) |
| DPO, all pairs (gold fallback) | 2.8 (2.6) | 0.5 (0.7) | 12.0 (11.8) | 6.3 (6.2) |

Paired on test (fixed / regressed):

| Comparison | A | B | C | D |
|---|---|---|---|---|
| GRPO lr 5e-5 vs SFT control lr 2e-4 | 12 / 7 (n.s.) | 311 / 7 | 12 / 8 (n.s.) | 383 / 92 |
| DPO on-policy vs SFT control lr 2e-5 (seed 42) | 2 / 27 | 15 / 10 (n.s.) | 195 / 347 | 363 / 214 |
| DPO on-policy vs GRPO lr 2e-5 (seed 42) | 4 / 30 | 86 / 11 | 186 / 717 | 600 / 321 |

Non-n.s. cells have p<1e-5.

22. **The learning rate decided the GRPO vs SFT comparison.** At lr 5e-5, GRPO matches the best SFT control
    on A and C (99%+) and beats it by 11–12 points on B and D. The earlier "GRPO transfers worse to new
    wordings" (finding 19) was an lr 2e-5 effect. lr 1e-4 is too high: C stays at 99%, but B and D drop.
23. **D is now the remaining gap.** Held-out names with unseen wordings top out at 69% (GRPO lr 5e-5); the RL
    prompts only use seen wordings.
24. **DPO with gold targets as "chosen" collapses.** Train loss went to 0.009 and 99.8% of pairs got a positive
    margin, but generation degenerated into repeated key tokens (`{"ticket": {"actionchanaction...`),
    76% invalid JSON on A. Likely cause: the gold answers are far from what the model samples, so the loss can be lowered
    by pushing the rejected answers down without keeping the chosen ones likely. Plain DPO needs an NLL
    term on the chosen answer, a higher beta, or on-policy pairs.
25. **On-policy DPO is stable but weaker than GRPO on C.** With 607 pairs and 76 updates it beats the
    lr 2e-5 GRPO and SFT on D (56.8%), but trails them on C and loses 1 point on A. It uses only the 16% of
    prompts where samples disagree.

### Seeds 43/44 at lr 5e-5, lr-matched SFT control, DPO + NLL, extra wordings (2026-11-25)

- **SFT control, lr 5e-5:** same rows, keys and settings as the other SFT controls (1 epoch, 242 updates).
- **GRPO lr 5e-5, seeds 43 and 44:** the lr 5e-5 run above with `--train-seed 43/44`.
- **DPO + NLL:** all 3,775 pairs from the DPO run above (`--pairs-file`), beta 0.5, plus 1.0 x the
  per-token NLL of the chosen answer (RPO-style; `--nll-alpha 1.0`), batch 4, lr 2e-5, 1 epoch.
- **Mixed wordings (`--rl-templates mixed` / `--train-templates mixed`):** each RL-split prompt uses one of
  the 4 seen wordings or 6 new training-only wordings (`V2_RL_TEMPLATES`; never used in evaluation, no
  4-gram overlap with the unseen wordings). Same rows and key names. GRPO lr 5e-5 and SFT control lr 5e-5.

Test split, all-correct (validation in parentheses):

| Run | A | B | C | D |
|---|---|---|---|---|
| SFT control, lr 5e-5 | 99.1 (98.1) | 93.6 (93.5) | 76.2 (75.2) | 46.9 (48.0) |
| GRPO, lr 5e-5, seed 42 | 99.5 (98.7) | 99.5 (98.5) | 99.4 (98.7) | 69.3 (70.4) |
| GRPO, lr 5e-5, seed 43 | 99.6 (99.0) | 99.5 (99.0) | 99.5 (98.7) | 79.1 (79.7) |
| GRPO, lr 5e-5, seed 44 | 99.4 (98.5) | 99.4 (98.7) | 99.5 (98.5) | 74.1 (75.3) |
| **GRPO, lr 5e-5 (mean ± sd, 3 seeds)** | **99.5 ± 0.1** | **99.5 ± 0.1** | **99.5 ± 0.1** | **74.2 ± 4.9** |
| DPO + NLL (beta 0.5), all pairs | 99.5 (99.0) | 70.3 (71.4) | 97.7 (97.7) | 34.8 (37.4) |
| GRPO, lr 5e-5, mixed wordings | 81.1 (78.0) | 96.0 (96.2) | 79.1 (78.0) | 70.1 (70.6) |
| SFT control, lr 5e-5, mixed wordings | 97.3 (96.1) | 92.4 (92.8) | 71.3 (71.4) | 51.2 (52.4) |

Paired on test (fixed / regressed; sign-test p):

| Comparison | A | B | C | D |
|---|---|---|---|---|
| GRPO seed 42 vs SFT control lr 5e-5 | 16 / 6 (0.05) | 156 / 5 | 603 / 4 | 637 / 59 |
| GRPO seed 43 vs SFT control lr 5e-5 | 16 / 3 (0.004) | 157 / 4 | 604 / 3 | 853 / 23 |
| GRPO seed 44 vs SFT control lr 5e-5 | 17 / 9 (n.s.) | 156 / 7 | 604 / 4 | 775 / 75 |
| DPO + NLL vs SFT control lr 5e-5 | 15 / 5 (0.04) | 2 / 602 | 560 / 6 | 46 / 358 |
| GRPO mixed vs GRPO seed 42 | 5 / 479 | 3 / 92 | 4 / 528 | 307 / 288 (n.s.) |
| SFT control mixed vs SFT control | 3 / 49 | 11 / 43 | 30 / 157 | 148 / 37 |

Cells without a p-value have p<1e-5.

Accuracy by wording (test, all-correct %):

| Run | seen0 | seen1 | seen2 | seen3 | unseen0 | unseen1 |
|---|---|---|---|---|---|---|
| SFT full (start), D | | | | | 31 | 43 |
| SFT control lr 5e-5, D | | | | | 74 | 20 |
| GRPO lr 5e-5, D (seeds 42/43/44) | | | | | 99 / 98 / 99 | 40 / 61 / 49 |
| DPO + NLL, B / D | | | | | 99 / 69 | 42 / 1 |
| GRPO mixed, A | 100 | 22 | 100 | 100 | | |
| GRPO mixed, D | | | | | 99 | 41 |
| Qwen SFT pilot, D | | | | | 97 | 88 |

26. **GRPO beats SFT at the same learning rate, on every seed.** Against the lr 5e-5 SFT control, all three
    GRPO seeds gain about 6 points on B, 23 on C and 22–32 on D (p<1e-37 each), with A equal. GRPO lr 5e-5
    is also better than the best SFT control from any lr (lr 2e-4: B 87.7, D 58.1). This replaces the
    one-seed claim in finding 22.
27. **D depends on the seed (69–79%), and the variance is in one wording.** Every GRPO seed solves the
    intent-first unseen wording on held-out names (98–99%); the "Nest two string fields inside ..." wording
    stays at 40–61%, mostly schema violations (the same wording is where Qwen drops the outer key, finding 16).
28. **DPO + NLL no longer collapses, but overfits the seen wordings.** C reaches 97.7% (close to GRPO), A is
    unchanged, but B drops from 93.6% to 70.3% and D to 34.8%. Almost all of the loss is on the category-first
    unseen wording (B 42%, D 1%). The ablations below show the cause is the gold-as-chosen pairs, not the
    NLL term (finding 35).
29. **Training-only wordings did not help D and hurt GRPO.** With mixed wordings, GRPO D stays at 70.1%
    (n.s. vs seed 42), while one seen wording (seen1, intent first, same opening as seen0) drops to 22%: the
    model puts the category value under the first-named key. The SFT control gets +4 on D but loses on
    A, B and C. More varied wording in the RL prompts is not enough; the unseen1 failure needs a different fix.
30. **Qwen SFT pilot on test:** A/B/C/D 98.3 / 98.2 / 96.6 / 92.5 (validation 97.4 / 97.3 / 95.5 / 90.8).
    Its D failures are also mostly the unseen1 wording (88% vs 97% for unseen0).

### DPO ablations and SFT control seeds 43/44 (2026-11-25)

- **SFT control lr 5e-5, seeds 43/44:** as above with `--train-seed 43/44`.
- **DPO + NLL, no gold:** resampled 8 per prompt with `--no-gold-fallback`; a pair only when sample rewards
  differ, chosen = best sample. 736 pairs (3,039 prompts skipped with no reward variance, 96 all correct).
  beta 0.5, NLL alpha 1.0.
- **DPO + NLL alpha 0.1:** the same 3,775 pairs (84% gold vs worst) as DPO + NLL, NLL weight 0.1.

Test split, all-correct (validation in parentheses):

| Run | A | B | C | D |
|---|---|---|---|---|
| SFT control lr 5e-5, seed 43 | 99.2 (98.6) | 95.9 (95.6) | 73.2 (73.5) | 43.5 (45.2) |
| SFT control lr 5e-5, seed 44 | 99.0 (98.1) | 96.4 (96.2) | 75.1 (74.7) | 45.3 (46.2) |
| **SFT control lr 5e-5 (mean ± sd, 3 seeds)** | 99.1 ± 0.1 | 95.3 ± 1.5 | 74.8 ± 1.5 | 45.2 ± 1.7 |
| **GRPO lr 5e-5 (mean ± sd, 3 seeds)** | 99.5 ± 0.1 | 99.5 ± 0.1 | 99.5 ± 0.1 | 74.2 ± 4.9 |
| DPO + NLL, all pairs (alpha 1.0) | 99.5 (99.0) | 70.3 (71.4) | 97.7 (97.7) | 34.8 (37.4) |
| DPO + NLL, all pairs, alpha 0.1 | 98.3 (97.9) | 66.5 (67.8) | 89.0 (88.1) | 26.4 (29.0) |
| DPO + NLL, no gold (736 pairs) | 99.3 (98.8) | 99.3 (98.7) | 59.8 (58.7) | 55.3 (55.0) |
| DPO, on-policy pairs, no NLL (607 pairs, beta 0.1) | 98.4 (97.4) | 99.1 (98.5) | 62.3 (59.2) | 56.8 (55.4) |

Paired on test (fixed / regressed; p<1e-5 unless given):

| Comparison | A | B | C | D |
|---|---|---|---|---|
| DPO no gold vs DPO + NLL (gold) | 3 / 7 (n.s.) | 751 / 4 | 4 / 982 | 774 / 246 |
| DPO alpha 0.1 vs alpha 1.0 | 0 / 31 | 25 / 124 | 4 / 229 | 2 / 221 |
| GRPO seed 42 vs DPO no gold | 10 / 6 (n.s.) | 10 / 6 (n.s.) | 1,028 / 5 | 726 / 364 |

By wording (test): DPO no gold keeps both unseen wordings on B (99 / 99) and gets D 59 / 52; with gold pairs
the category-first unseen wording drops to B 42 / D 1 (alpha 1.0) and B 39 / D 0 (alpha 0.1).

35. **The gold-as-chosen pairs cause DPO's loss on unseen wordings, not the NLL term.** Removing the gold pairs
    brings B back to 99.3% (751 fixed / 4 regressed). Lowering the NLL weight to 0.1 makes every set worse
    (B 66.5, D 26.4), so the NLL term is what keeps the gold pairs from collapsing the model, not what causes
    the forgetting. The DPO term itself, pushing gold JSON up against the model's own samples, is what drives
    the category-first unseen wording to 0–1% on D.
36. **Without gold pairs, DPO is safe but too sparse.** Only 19% of prompts have samples with different rewards,
    so DPO no gold fixes C much less than GRPO (59.8 vs 99.4; 1,028 / 5). It is close to on-policy DPO without
    NLL (62.3 / 56.8), so the NLL term adds little there. GRPO uses the same reward signal but keeps
    resampling as the policy changes, which gives it signal on more prompts over training.
37. **GRPO's advantage over SFT holds against 3 control seeds.** The lr 5e-5 SFT control is stable across seeds
    (C 74.8 ± 1.5, D 45.2 ± 1.7); GRPO is +24.7 on C and +29.0 on D on average, and its worst seed (D 69.3)
    is still 22 points above the best control seed (46.9).

### What makes GRPO work: SFT sweep, online RFT, binary reward, iterative DPO (2026-11-26)

GPT-2, same 3,871 random-key RL-split rows, all starting from full SFT; one training seed unless stated.

- **SFT control, more training:** lr 5e-5 for 2 epochs (484 updates) and lr 1e-4 for 1 epoch. With the earlier
  lr 2e-5 (1 and 2 epochs), lr 5e-5 and lr 2e-4 runs this gives six SFT settings.
- **Online RFT (`--advantage rft`):** GRPO's sampling, KL term, lr and 483 steps, but the loss is the NLL of the
  policy's own fully correct samples (weight n/k on each of the k correct samples in a step, 0 on the rest).
  No baseline and no negative samples; prompts where all 8 samples are correct still train.
- **GRPO, binary reward (`--reward binary`):** reward 1 only for a fully correct answer; no partial credit for
  valid JSON or the right schema.
- **Iterative DPO without gold pairs:** rounds 2–4 after "DPO + NLL, no gold" (round 1). Each round samples
  8 completions per RL prompt from the previous round's adapter, which is also the reference model; pairs
  are best vs worst sample when rewards differ; beta 0.5, NLL alpha 1.0, 1 epoch.

![Ablations](figures/ablations.png)

Test split, all-correct (validation in parentheses):

| Run | Updates | A | B | C | D |
|---|---|---|---|---|---|
| SFT control lr 2e-5, 1 epoch (seed 42) | 242 | 99.4 (98.8) | 98.9 (98.2) | 68.2 (68.3) | 51.0 (52.5) |
| SFT control lr 2e-5, 2 epochs | 484 | 99.1 (98.5) | 97.6 (97.1) | 74.5 (73.9) | 46.6 (47.9) |
| SFT control lr 5e-5, 1 epoch (3 seeds) | 242 | 99.1 ± 0.1 | 95.3 ± 1.5 | 74.8 ± 1.5 | 45.2 ± 1.7 |
| SFT control lr 5e-5, 2 epochs | 484 | 99.3 (99.0) | 96.8 (96.8) | 88.6 (88.1) | 51.2 (51.7) |
| SFT control lr 1e-4, 1 epoch | 242 | 99.3 (98.7) | 91.0 (91.2) | 89.3 (88.9) | 51.7 (51.7) |
| SFT control lr 2e-4, 1 epoch | 242 | 99.3 (98.6) | 87.7 (88.2) | 99.3 (98.6) | 58.1 (59.4) |
| Iterative DPO, round 1 (= DPO + NLL, no gold) | 184 | 99.3 (98.8) | 99.3 (98.7) | 59.8 (58.7) | 55.3 (55.0) |
| Iterative DPO, round 2 | +243 | 99.3 (98.6) | 99.3 (98.5) | 74.1 (73.8) | 55.0 (55.5) |
| Iterative DPO, round 3 | +185 | 99.5 (98.7) | 99.5 (98.6) | 87.2 (86.9) | 58.6 (60.0) |
| Iterative DPO, round 4 | +114 | 99.4 (98.7) | 99.4 (98.7) | 94.2 (93.5) | 54.4 (55.6) |
| **Online RFT** | 483 | 99.5 (98.7) | 99.5 (98.7) | 98.8 (98.0) | 73.3 (73.4) |
| **GRPO, binary reward** | 483 | 99.3 (98.4) | 99.3 (98.4) | 99.3 (98.5) | 63.1 (64.8) |
| GRPO, shaped reward (3 seeds) | 483 | 99.5 ± 0.1 | 99.5 ± 0.1 | 99.5 ± 0.1 | 74.2 ± 4.9 |

Paired on test (fixed / regressed; p<1e-5 unless given):

| Comparison | A | B | C | D |
|---|---|---|---|---|
| GRPO seed 42 vs SFT lr 1e-4 | 10 / 6 (n.s.) | 223 / 6 | 267 / 6 | 510 / 54 |
| GRPO seed 42 vs SFT lr 5e-5, 2 epochs | 9 / 6 (n.s.) | 74 / 6 | 286 / 7 | 514 / 46 |
| RFT vs SFT lr 5e-5 | 14 / 2 (0.004) | 153 / 1 | 584 / 2 | 714 / 35 |
| RFT vs GRPO seed 42 | 8 / 6 (n.s.) | 7 / 6 (n.s.) | 9 / 26 (0.006) | 249 / 148 |
| RFT vs GRPO seed 43 | 4 / 5 (n.s.) | 4 / 5 (n.s.) | 7 / 26 (0.001) | 34 / 185 |
| RFT vs GRPO seed 44 | 8 / 4 (n.s.) | 8 / 5 (n.s.) | 9 / 27 (0.004) | 156 / 177 (n.s.) |
| Binary vs GRPO seed 42 | 4 / 7 (n.s.) | 4 / 7 (n.s.) | 5 / 9 (n.s.) | 41 / 202 |
| Binary vs GRPO seed 43 | 5 / 11 (n.s.) | 5 / 10 (n.s.) | 5 / 11 (n.s.) | 12 / 425 |
| Binary vs GRPO seed 44 | 3 / 4 (n.s.) | 2 / 3 (n.s.) | 1 / 6 (n.s.) | 1 / 284 |
| Iterative DPO round 4 vs round 1 | 8 / 6 (n.s.) | 9 / 7 (n.s.) | 893 / 5 | 283 / 306 (n.s.) |
| GRPO seed 42 vs iterative DPO round 4 | 7 / 5 (n.s.) | 6 / 4 (n.s.) | 139 / 4 | 478 / 93 |

Iterative DPO, per round (8 samples per prompt, 3,871 prompts, temperature 1):

| Round | Sampled from | Samples fully correct | Pairs | Prompts skipped: all correct / no reward variance | Test C | Test D |
|---|---|---|---|---|---|---|
| 1 | full SFT | 8.8% | 736 | 96 / 3,039 | 59.8 | 55.3 |
| 2 | round 1 | 36.4% | 970 | 934 / 1,967 | 74.1 | 55.0 |
| 3 | round 2 | 66.3% | 737 | 2,170 / 964 | 87.2 | 58.6 |
| 4 | round 3 | 86.0% | 455 | 3,065 / 351 | 94.2 | 54.4 |

Accuracy on D by wording (test, all-correct %; intent-first unseen0 / category-first unseen1, about 1,290 rows each):

| Run | unseen0 | unseen1 |
|---|---|---|
| Full SFT (start) | 31 | 43 |
| SFT lr 5e-5, 1 epoch / 2 epochs | 74 / 84 | 20 / 19 |
| SFT lr 1e-4 / lr 2e-4 | 87 / 77 | 16 / 39 |
| Iterative DPO rounds 1 / 2 / 3 / 4 | 59 / 67 / 79 / 79 | 52 / 43 / 38 / 30 |
| Online RFT | 91 | 56 |
| GRPO, binary reward | 98 | 28 |
| GRPO, shaped reward (seeds 42 / 43 / 44) | 99 / 98 / 99 | 40 / 61 / 49 |

Almost all remaining D errors in every run are the key-role swap described in finding 34 (category value
under the intent key), counted as schema violations.

During training the three online methods look the same on the RL prompts: samples fully correct (50-step means)
rise from about 45% to 98% for shaped GRPO, binary GRPO and RFT alike. The share of prompts that contribute to
the gradient differs: for GRPO, groups with reward variance fall from about 31% to 5%; for RFT, groups with at
least one correct sample rise from 60% to 99%.

39. **More SFT does not reach GRPO.** Across six SFT settings, C rises with the size of the update (68 → 99 from
    lr 2e-5 to lr 2e-4), but B falls (99 → 88) and D stays between 45 and 58. On the category-first wording,
    more SFT makes things worse: 16–20% at lr 5e-5 (1 or 2 epochs) and lr 1e-4, against 43% for the start model.
    GRPO beats both new settings on B, C and D (D: 510 / 54 and 514 / 46). GRPO's gain is not explained by an
    under-trained control.
40. **Online RFT matches GRPO: the policy's own correct samples are enough.** Learning only from fully correct
    on-policy samples, with no baseline and no negative samples, gives B 99.5 and D 73.3 (GRPO seeds 69.3–79.1);
    C is 0.6 points lower than GRPO (98.8; 26–27 regressed vs 7–9 fixed per seed). So, on this task, pushing down
    wrong samples is not what makes GRPO better than SFT. Beyond on-policy sampling, RFT still differs from the
    SFT control in three ways: it trains only on prompts it can already solve, it has a KL term, and it makes
    483 updates instead of 242. The 2-epoch control (484 updates) rules out the update count. The errors are
    spread differently: RFT gets 91% on the intent-first wording (GRPO 98–99) and 56% on the category-first one
    (GRPO 40–61).
41. **The shaped reward seems to help D (one seed).** Binary-reward GRPO learns the RL prompts as fast as shaped
    GRPO and ties it on A/B/C, but D is 63.1, below all three shaped seeds (fixed / regressed 41 / 202,
    12 / 425, 1 / 284). The loss is on the category-first wording (28% vs 40–61%). This fits the reward design:
    the key-role swap is a schema violation. The shaped reward therefore scores a correctly bound answer with a
    wrong label (at least 0.3) above a swapped one (0.1), while the binary reward gives both 0.
    Seed 43 does not replicate this (finding 45).
42. **Iterative DPO improves C each round but not D, and costs more than GRPO.** Resampling from the latest
    model raises the share of correct samples on RL prompts (8.8 → 36 → 66 → 86%) and C (59.8 → 94.2;
    893 / 5 vs round 1). D does not move (55.3 → 54.4, n.s.): the intent-first wording improves (59 → 79),
    while the category-first one drops (52 → 30). After 4 rounds (123 min, 4x GRPO's samples) it is still below
    GRPO on C (139 / 4) and D (478 / 93). Sampling from the current model closes most of the C gap, but DPO on
    best-vs-worst pairs does not fix the D failure.

Taken together: on GPT-2 the ingredients that matter are sampling from the current policy throughout training
and a correctness signal from the reward. Negative samples and the group baseline add little (RFT ≈ GRPO).
Partial credit for the schema made no reliable difference once a second binary seed was run (finding 45).

### PPO, and second seeds of online RFT and binary-reward GRPO (2026-11-30)

GPT-2, same 3,871 random-key RL-split rows, all starting from full SFT.

- **PPO (`train_ppo_hard.py`, seed 42):** GRPO's rollouts (8 prompts x 8 samples per step, temperature 1,
  483 steps, lr 5e-5), but the advantage comes from a learned value head instead of the group mean and std:
  an MLP on the policy's detached final hidden states, GAE (gamma 1, lambda 0.95), advantages whitened over
  all tokens of the batch. The KL to the SFT reference is a per-token penalty in the reward (0.01). Clipped
  policy and value losses (0.2), 2 optimizer updates per rollout batch (966 in total), and 20 critic warm-up
  steps with the policy frozen. The PPO settings are copied from Kaiwei's Gemma PPO (`utils/gemma_rl.py`)
  without tuning.
- **Seed 43 of online RFT and of binary-reward GRPO**, to check findings 40 and 41.

Test split, all-correct (validation in parentheses):

| Run | A | B | C | D |
|---|---|---|---|---|
| GRPO, shaped reward, seeds 42 / 43 / 44 | 99.5 / 99.6 / 99.4 | 99.5 / 99.5 / 99.4 | 99.4 / 99.5 / 99.5 | 69.3 / 79.1 / 74.1 |
| Online RFT, seed 43 | 99.6 (98.7) | 99.5 (98.7) | 98.8 (98.3) | 77.4 (77.2) |
| GRPO, binary reward, seed 43 | 99.6 (98.8) | 99.6 (98.8) | 99.5 (98.7) | 73.4 (73.6) |
| **PPO, seed 42** | 99.1 (98.3) | 99.1 (98.3) | 99.2 (98.2) | **85.5** (85.3) |

Paired on test (fixed / regressed; p<1e-5 unless given):

| Comparison | A | B | C | D |
|---|---|---|---|---|
| PPO vs GRPO seed 42 | 4 / 14 (0.03) | 4 / 14 (0.03) | 6 / 12 (n.s.) | 437 / 21 |
| PPO vs GRPO seed 43 | 4 / 17 (0.007) | 4 / 16 (0.01) | 4 / 12 (n.s.) | 195 / 31 |
| PPO vs GRPO seed 44 | 7 / 15 (n.s.) | 6 / 14 (n.s.) | 6 / 13 (n.s.) | 309 / 15 |
| PPO vs online RFT seed 43 | 3 / 16 (0.004) | 4 / 16 (0.01) | 21 / 11 (n.s.) | 249 / 41 |
| PPO vs SFT lr 5e-5 (seed 42) | 16 / 16 (n.s.) | 157 / 16 | 601 / 8 | 1,020 / 26 |
| PPO vs iterative DPO round 4 | 8 / 16 (n.s.) | 8 / 16 (n.s.) | 141 / 12 | 811 / 10 |
| RFT seed 43 vs GRPO seed 42 | 7 / 4 (n.s.) | 7 / 5 (n.s.) | 8 / 24 (0.007) | 289 / 81 |
| RFT seed 43 vs GRPO seed 43 | 5 / 5 (n.s.) | 5 / 5 (n.s.) | 6 / 24 (0.001) | 56 / 100 (0.0005) |
| RFT seed 43 vs GRPO seed 44 | 9 / 4 (n.s.) | 8 / 4 (n.s.) | 5 / 22 (0.002) | 165 / 79 |
| RFT seed 43 vs RFT seed 42 | 4 / 3 (n.s.) | 3 / 2 (n.s.) | 14 / 13 (n.s.) | 158 / 51 |
| Binary seed 43 vs GRPO seed 42 | 8 / 5 (n.s.) | 8 / 5 (n.s.) | 8 / 7 (n.s.) | 282 / 178 |
| Binary seed 43 vs GRPO seed 43 | 6 / 6 (n.s.) | 6 / 5 (n.s.) | 7 / 8 (n.s.) | 92 / 240 |
| Binary seed 43 vs GRPO seed 44 | 9 / 4 (n.s.) | 8 / 3 (n.s.) | 5 / 5 (n.s.) | 228 / 246 (n.s.) |
| Binary seed 43 vs binary seed 42 | 7 / 1 (n.s.) | 7 / 1 (n.s.) | 7 / 2 (n.s.) | 423 / 158 |
| Binary seed 43 vs RFT seed 43 | 1 / 1 (n.s.) | 1 / 0 (n.s.) | 18 / 1 (8e-5) | 76 / 180 |

Accuracy on D by wording (test, all-correct %; intent-first unseen0 / category-first unseen1):

| Run | unseen0 | unseen1 |
|---|---|---|
| GRPO, shaped reward (seeds 42 / 43 / 44) | 99 / 98 / 99 | 40 / 61 / 49 |
| Online RFT (seeds 42 / 43) | 91 / 94 | 56 / 61 |
| GRPO, binary reward (seeds 42 / 43) | 98 / 86 | 28 / 60 |
| PPO (seed 42) | 99 | 72 |

PPO during training (50-step means):
- **Learning speed.** Samples fully correct go 26% (steps 1–50, 20 of them critic warm-up) → 53 → 66 → 77 →
  90% (steps 201–250), then 95–97%. GRPO seed 42 is at 77% and 89% for steps 201–250 and 251–300, so PPO is
  about 50 steps ahead from mid-training.
- **The value head learns little beyond the batch mean.** Explained variance is −0.53 over steps 1–50,
  0.00–0.12 for steps 51–450 and 0.23 at the end. The mean value tracks the batch's mean return (0.56 / 0.56
  for steps 51–100, 0.95 / 0.95 for steps 401–450). In practice it is a running batch-level baseline, not a
  per-prompt one.
- **Clipping almost never binds.** The clip fraction is 0.1–0.3%, and the approximate KL to the rollout
  policy is about 0, so the second update per batch stays close to on-policy.
- **KL to the reference.** It ends at 0.43–0.45 per token (GRPO seed 42: 0.38 over its last 100 steps; both
  are unbiased estimates of the same KL).
- **Cost.** Training took 136 min (16.9 s per step), 1.6x GRPO, because of the extra value and reference
  passes and the second update.

43. **PPO gets the best D of any GPT-2 model (one seed).** D is 85.5, 6 points above the best of three GRPO
    seeds (195 / 31 fixed / regressed vs seed 43) and at least 27 points above every SFT and DPO run. The gain is on
    the category-first wording (72% vs 40–61% for GRPO), which is the key-role swap of finding 34. A and B are
    0.4 points lower than GRPO (4 / 14–17 rows, p 0.007–0.03 against two of the three seeds), and C ties.
    Two differences from GRPO could explain it:
    - The baseline is batch-level, so a prompt where all 8 samples get the same reward still gets a nonzero
      advantage when other prompts in the batch do better or worse (in GRPO it gets zero).
    - PPO makes 2 updates per rollout batch (966 instead of 483).

    GRPO's D varies by 10 points across seeds, so PPO seeds 43/44 are needed before reporting PPO > GRPO.
44. **Online RFT replicates (finding 40 holds with two seeds).** Seed 43 gets D 77.4 (seed 42: 73.3; GRPO
    69.3–79.1) and B 99.5. C is again 98.8, below GRPO in all six RFT / GRPO seed pairs (5–9 fixed vs 22–27
    regressed, p<0.01 each). So the negative samples and the group baseline are worth only these 0.6–0.7 points
    on C. Binary-reward GRPO seed 43, which does use negative samples, gets C 99.5 (18 / 1 against RFT
    seed 43).
45. **The binary-reward result does not replicate, so finding 41 is withdrawn.** Binary seed 43 gets D 73.4,
    inside the shaped seeds' range: 282 / 178, 92 / 240 and 228 / 246 (n.s.) against seeds 42 / 43 / 44. Its
    errors are on the opposite wording from seed 42: 86 / 60 (intent-first / category-first), against
    98 / 28. Two binary seeds (63.1 and 73.4, mean 68.2) against three shaped ones (mean 74.2) cannot show that
    partial credit helps D. The seed-to-seed spread on D (about 10 points for both rewards) is larger than the
    difference between them.

Updated summary for GPT-2:
- **What matters:** sampling from the current policy throughout training, plus a correctness signal from the
  reward.
- **What adds little:**
  - Negative samples (RFT ≈ GRPO, apart from 0.6 points on C).
  - The partial-credit reward.
- **Untested so far:** whether PPO's learned batch-level baseline and second update add something on the
  hardest wording; one seed suggests they might.

### Compute cost (training only, evaluation excluded)

Same 3,871 RL-split rows for every method. GPT-2 on an M1 Pro (MPS), Qwen on a Colab T4.

| Model | Method | Labels used | Sampled completions | Optimizer updates | Sampling | Training | Total |
|---|---|---|---|---|---|---|---|
| GPT-2 | SFT control (lr 5e-5, 1 epoch) | gold JSON | 0 | 242 | — | 11 min | 11 min |
| GPT-2 | DPO + NLL, all pairs | gold JSON + reward | 30,968 (once, from SFT) | 944 | 31 min | 17 min | 49 min |
| GPT-2 | DPO + NLL, no gold | reward | 30,968 (once, from SFT) | 184 | 28 min | 3 min | 31 min |
| GPT-2 | GRPO (lr 5e-5, 3 seeds) | reward | 30,912 (on-policy, every step) | 483 | inside training | 84–87 min | 84–87 min |
| GPT-2 | SFT control (lr 1e-4, 1 epoch) | gold JSON | 0 | 242 | — | 10 min | 10 min |
| GPT-2 | SFT control (lr 5e-5, 2 epochs) | gold JSON | 0 | 484 | — | 20 min | 20 min |
| GPT-2 | Iterative DPO + NLL, no gold, 4 rounds | reward | 123,872 (4 x 30,968, once per round) | 726 | 110 min | 12 min | 123 min |
| GPT-2 | Online RFT (2 seeds) | reward | 30,912 (on-policy) | 483 | inside training | 84 min | 84 min |
| GPT-2 | GRPO, binary reward (2 seeds) | reward | 30,912 (on-policy) | 483 | inside training | 84 min | 84 min |
| GPT-2 | PPO (learned value head) | reward | 30,912 (on-policy) | 966 (2 per batch) | inside training | 136 min | 136 min |
| Qwen | SFT control | gold JSON | 0 | 242 | — | 19 min | 19 min |
| Qwen | DPO + NLL | gold JSON + reward | 30,968 (once) | 694 | 46 min | 22 min | 68 min |
| Qwen | GRPO | reward | 30,912 (on-policy) | 483 | inside training | 174 min | 174 min |

GRPO training time includes a 256-row validation check every 48 steps. The reward uses the gold labels, so
every method needs labels; only SFT and gold-pair DPO need the full target JSON.

38. **DPO and GRPO draw the same number of samples; GRPO costs 1.7–2.8x DPO and about 8x SFT on GPT-2.** The
    difference between them is when the samples are drawn: DPO samples once from the SFT model, GRPO samples
    from the current policy at every step (8 prompts at a time, so generation is less batched).

## Qwen2.5-0.5B-Instruct on Hard v2

Second model, run locally: `Qwen/Qwen2.5-0.5B-Instruct` (494M, revision `7ae55760`), the fallback model in
PLAN. The Hard prompt text is identical; it is wrapped as one user turn with Qwen's chat template (default
system prompt), and the target JSON ends with `<|im_end|>`. LoRA r=8/alpha 16/dropout 0.05 on
`q/k/v/o/gate/up/down_proj`, fp32, gradient checkpointing (needed on 16 GB), batch 4 x 4, lr 2e-4,
3 epochs; same 1,080 pilot messages as GPT-2. Training took 32 minutes.

```bash
.venv/bin/python yuehengshi/eval_zero_shot_hard.py --model qwen0.5b --size 256
.venv/bin/python yuehengshi/train_sft_hard.py --model qwen0.5b --version v2 --mode pilot --batch-size 4 --grad-accum-steps 4 --zero-shot-size 0
```

| Run (all-correct, schema in parentheses) | A | B | C | D |
|---|---|---|---|---|
| Qwen zero-shot (256 per set) | 0.0% (1.6) | 0.8% (1.2) | 0.4% (1.6) | 0.8% (2.7) |
| GPT-2 SFT pilot (1,080) | 39.9% (87.8) | 38.9% (87.6) | 2.8% (8.0) | 0.8% (1.7) |
| GPT-2 SFT full (12,869) | 99.0% (100) | 99.0% (100) | 47.9% (48.3) | 39.0% (39.3) |
| **Qwen SFT pilot (1,080)** | **97.4%** (99.9) | **97.3%** (99.9) | **95.5%** (98.1) | **90.8%** (93.2) |

14. **Zero-shot Qwen is no better than GPT-2 under the strict scorer.** Half of its outputs are invalid
    (Markdown fences, extra text); the rest use a flat or wrong structure. It does attempt the requested
    key names.
15. **With the same 1,080 examples, Qwen beats GPT-2 trained on 12x more data on every set.** It does not
    memorize key names: none of its C failures contain a training key name (GPT-2 full: 74% of failures).
16. **Remaining Qwen errors are different in kind.** C: 122 failures, all with correct keys, either a wrong
    intent or swapped roles for ambiguous held-out names (e.g. `"kind"` read as the category). D: 137 of 247
    failures drop the outer key for one unseen wording ("Nest two string fields inside ..."), giving
    `{"bucket": ..., "kind": ...}}`; that template scores 85.9% vs 95.5% for the other.
17. Consequence: with Qwen, the key-name generalization gap that motivated random-key RL nearly disappears
    after a small SFT; remaining headroom is 3–9 points (intent accuracy and one wording).

### Qwen: GRPO, DPO + NLL and SFT control (Colab T4, 2026-11-25)

Run with `Colab_Qwen_Hard.ipynb` (fp32, T4), same settings as the GPT-2 lr 5e-5 runs, starting from a Qwen SFT
pilot retrained on Colab (it differs slightly from the local MPS pilot: test D 91.4 vs 92.5). RL split
3,871 rows with random key names; one training seed each.

- **GRPO lr 5e-5:** sample all-correct on RL prompts rose from about 60% to 95% within 60 steps (GPT-2 took
  about 300 steps); see `figures/grpo_training_signal.png`.
- **DPO + NLL (beta 0.5, alpha 1):** 2,773 pairs, of which 2,151 best vs worst (on-policy) and 622 gold vs
  worst; 1,098 prompts skipped because all 8 samples were correct. On GPT-2 84% of pairs used gold targets.
- **SFT control lr 5e-5:** gold targets on the same rows and keys, 1 epoch.

Test split, all-correct (validation in parentheses):

| Run | A | B | C | D |
|---|---|---|---|---|
| Qwen SFT pilot (Colab) | 98.0 (97.3) | 98.1 (97.4) | 96.3 (95.2) | 91.4 (89.6) |
| Qwen SFT control, lr 5e-5 | **99.3** (99.0) | **99.3** (99.0) | **99.3** (98.9) | **99.2** (99.0) |
| Qwen GRPO, lr 5e-5 | 99.0 (97.8) | 99.0 (97.7) | 99.0 (98.0) | 99.1 (98.0) |
| Qwen DPO + NLL | 98.8 (98.4) | 98.0 (98.1) | 98.9 (98.3) | 98.7 (97.9) |

Paired on test (fixed / regressed; sign-test p):

| Comparison | A | B | C | D |
|---|---|---|---|---|
| GRPO vs SFT pilot | 41 / 16 (0.001) | 40 / 17 (0.003) | 86 / 15 | 214 / 15 |
| DPO + NLL vs SFT pilot | 40 / 21 (0.02) | 34 / 37 (n.s.) | 84 / 16 | 210 / 21 |
| SFT control vs SFT pilot | 40 / 6 | 38 / 7 | 82 / 4 | 207 / 4 |
| GRPO vs SFT control | 10 / 19 (n.s.) | 10 / 18 (n.s.) | 9 / 16 (n.s.) | 12 / 16 (n.s.) |
| DPO + NLL vs SFT control | 7 / 22 (0.008) | 6 / 40 | 9 / 19 (n.s.) | 8 / 22 (0.02) |

Cells without a p-value have p<1e-5.

31. **On Qwen, every method closes the D gap.** The unseen1 wording goes from 86.3% (SFT pilot) to 99%
    after GRPO, DPO + NLL or SFT control; the pilot's 145 invalid-JSON and 42 schema failures on D disappear.
    The remaining errors (about 1%) are almost all wrong intent labels, which none of the methods fixes.
32. **GRPO is not better than SFT on Qwen.** GRPO and the lr-matched SFT control differ by 0.1–0.3 points
    (n.s. on every set). The RL task was too easy for Qwen: its samples were 95% correct within 60 steps.
    On GPT-2 the same comparison gave GRPO +23 (C) and +27 (D). RL's advantage shows up where the SFT model
    has a systematic failure that sampling can still find correct answers for.
33. **DPO + NLL does not lose B/D on Qwen**, unlike GPT-2 (finding 28). The difference matches the pair mix:
    78% of Qwen pairs are on-policy, against 16% on GPT-2. It is still slightly below SFT control on A, B, D.

## Report figures, main table, and the D failure mode (2026-11-25)

`make_figures.py` writes `figures/main_results.png`, `figures/grpo_training_signal.png` and
`figures/main_results.md` from the test summaries (Qwen results are read from `outputs/colab_qwen_hardv2/`,
copied from Google Drive). Rerun it after new seeds finish.

![Main results](figures/main_results.png)

![GRPO training signal](figures/grpo_training_signal.png)

Zero-shot ("Original") is 0–1% on every set for both models under the strict scorer (see the Hard v2
results and the Qwen section), so it is left out of the figure.

**What goes wrong on D (GPT-2).** Almost all D failures come from the category-first unseen wording
`"{ck}" (the category) and "{ik}" (the intent)`. In every model the inner object lists the **category
value first**; the error is which key name goes first. On that wording (1,295 test rows):

| Run | First key correct (ck), all correct | First key = intent key, value = category | Other |
|---|---|---|---|
| SFT control lr 5e-5 | 264 | 1,026 | 5 |
| GRPO lr 5e-5, seed 42 | 515 | 764 | 16 |
| GRPO lr 5e-5, seed 43 | 785 | 447 | 63 |
| GRPO lr 5e-5, seed 44 | 639 | 589 | 67 |

Example (`outer=record, ck=bucket, ik=kind`): output `{"record": {"kind": "REFUND", "bucket": "track_refund"}}`.
Both key names are copied from the prompt and the outer key is right, but the category is written under the
intent key. So the model has learned "category value first" and picks the first key by a surface cue that
this wording breaks. Relative to the SFT control, GRPO fixes 25–51% of these rows depending on the seed.

34. **The remaining GPT-2 gap is key-to-role binding on one wording, not copying.** On D, key names are copied
    correctly in nearly every output; the failure is attaching the category to the right name when the prompt
    says `"X" (the category)`. A reward that only checks the final JSON gives GRPO the signal to fix this, and
    gets this wording to 40–61%. The lr-matched SFT control gets 20%, below the 43% of the SFT model it
    starts from.

## GPT-2 on MASSIVE (2026-12-01 to 2026-12-04)

The team compares models on MASSIVE (en-US) under Kaiwei's shared protocol (`utils/massive_utils.py`,
`massive-en-medium-zero-shot-v1`): the 11,473-message `train` pool, all 2,033 dev messages, the Medium prompt,
the strict scorer and shaped reward (`utils/baseline_utils.score_output`), greedy decoding with 64 new tokens.
GRPO uses Kaiwei's Gemma GRPO settings unchanged (`RLConfig(method="grpo")` in `utils/gemma_rl.py`): 8 prompts x
8 samples per step, lr 1e-5 with a 10-step warm-up, k3 KL beta 0.04, one epoch over the pool, the best step on
the first 256 dev messages (checked every 100 steps), then all of dev. Only the learning rate is changed, where
stated. One training seed (42); dev only, test not run yet.

### GPT-2 cannot start GRPO from its Bitext SFT adapter

The Gemma runs start GRPO directly from their Bitext SFT adapters. GPT-2's adapter (Kaiwei's
`train/sft/GPT2/outputs/gpt2_sft_medium_full`) writes valid JSON on MASSIVE but always uses Bitext's upper-case
categories, so no answer is schema-compliant and every sample gets the same reward (0.1). GRPO has no gradient.

| Start | Dev schema | Dev all correct | Samples (200 train prompts x 8): schema / all correct | Prompts with a correct sample |
|---|---|---|---|---|
| Bitext SFT adapter | 0.00% | 0.00% | 0.0% / 0.0% | 0% |
| Bitext SFT adapter, 1 epoch (`gpt2_sft_medium_full_1ep`) | 0.00% | 0.00% | 0.0% / 0.0% | 0% |
| After the 594-row warm-up SFT | 95.47% | 34.58% | 66.3% / 19.9% | 50.5% |

Full GRPO from the Bitext adapter (`Colab_GPT2_GRPO_MASSIVE.ipynb`, free T4, all 11,473 rows) confirms it: it
stopped at step 1,205 of 1,435 (Colab quota, 3.9 h) with 0% schema-compliant samples at every logged step and
0% all correct on dev[:256] at every evaluation (record in
`outputs/gpt2_grpo_massive_from_bitext_colab/RESULT.md`). A local 200-step trial at lr 5e-5 also stayed at 0%.

**Warm-up SFT.** 10 labelled pool rows per intent (594 rows), 3 epochs at lr 2e-4 from the Bitext adapter
(8 min). These rows, and 4 pool rows with the same text, are removed from the pool; every later run trains for
one epoch on the remaining **10,875-row RL pool**, so GRPO and the SFT control see the same rows. This uses
594 labelled rows that the Gemma runs do not use, so GPT-2 and Gemma numbers are not directly comparable.

### Results (all 2,033 dev messages)

| Run | Starts from | lr | Updates | Schema | Category | Intent | All correct | Mean reward | Wrong label | Schema violation |
|---|---|---|---|---|---|---|---|---|---|---|
| Warm-up SFT | Bitext adapter | 2e-4 | 3 epochs | 95.47% | 59.17% | 35.07% | 34.58% | 0.618 | 1,238 | 91 |
| SFT control | warm-up | 1e-5 | 680 | 98.13% | 70.68% | 47.71% | 47.71% | 0.709 | 1,025 | 37 |
| GRPO | warm-up | 1e-5 | 1,360 | 99.51% | 75.95% | 54.06% | 54.06% | 0.753 | 924 | 9 |
| GRPO | warm-up | 5e-5 | 1,360 | 99.75% | 81.75% | 68.03% | 68.03% | 0.823 | 645 | 5 |
| SFT control | warm-up | 2e-4 | 680 | 99.51% | 85.19% | 74.77% | 74.77% | 0.858 | 503 | 10 |
| **SFT then GRPO** | SFT control lr 2e-4 | 5e-5 | 1,360 | 99.66% | **87.01%** | **78.90%** | **78.90%** | **0.879** | **422** | 7 |

Invalid JSON is 0 or 1 row in every run. SFT updates use 16 gold rows; GRPO updates use 64 sampled completions
(8 prompts x 8). Outputs: `outputs/gpt2_sft_massive_warmup10`, `gpt2_sftctrl_massive_warmup10{,_lr1e-5}`,
`gpt2_grpo_massive_warmup10{,_lr5e-5}`, `gpt2_sft_then_grpo_massive_lr5e-5`.

Paired on all correct (`analyze_massive.py`; fixed / regressed rows, two-sided sign test):

| Comparison | Fixed | Regressed | p |
|---|---|---|---|
| GRPO lr 1e-5 vs SFT lr 1e-5 (same lr) | 190 | 61 | 1.3e-16 |
| GRPO lr 5e-5 vs GRPO lr 1e-5 | 329 | 45 | 1.9e-54 |
| GRPO lr 1e-5 vs SFT lr 2e-4 | 46 | 467 | 8.7e-89 |
| GRPO lr 5e-5 vs SFT lr 2e-4 | 75 | 212 | 2.6e-16 |
| SFT then GRPO vs SFT lr 2e-4 | 129 | 45 | 1.4e-10 |

GRPO training (means over the first and last 100 steps; "signal" is the share of groups whose 8 rewards differ):

| Run | Signal | k3 KL | Sample all correct | dev[:256]: start → best step → last |
|---|---|---|---|---|
| GRPO lr 1e-5 | 89% → 48% | 0.012 → 0.090 | 23% → 48% | 34.4 → 56.6 (1200) → 56.2 |
| GRPO lr 5e-5 | 69% → 33% | 0.055 → 0.098 | 29% → 63% | 34.4 → 70.7 (1200) → 69.9 |
| SFT then GRPO lr 5e-5 | 48% → 24% | 0.010 → 0.024 | 70% → 76% | 79.3 → 84.4 (1300) → 82.8 |

46. **GPT-2 needs labelled MASSIVE rows before GRPO can learn.** From the Bitext adapter every sample breaks the
    schema in the same way, so no group has a reward difference to learn from; 594 labelled rows (5% of the pool)
    are enough to give half of the prompts a correct sample.
47. **At the same learning rate, GRPO learns more from the same rows than SFT.** At lr 1e-5, GRPO 54.1% vs SFT
    47.7% (190 / 61). The two are not matched on updates: GRPO makes 1,360 updates on sampled completions, SFT
    680 on gold rows.
48. **The learning rate explains most of the first SFT vs GRPO gap, but not all of it.** At Kaiwei's lr 1e-5,
    GRPO is 20.7 points below the SFT control at the usual SFT lr 2e-4. GRPO at lr 5e-5 gains 14.0 points, but
    is still 6.8 points below that SFT (75 / 212). GRPO at lr 5e-5 reached its best dev[:256] score late (step
    1,200 of 1,360), so a second epoch might still help; that, and a wider lr sweep for both methods, is untested.
49. **GRPO adds to the SFT control: SFT then GRPO is the best GPT-2 run on MASSIVE (78.9%).** It is 4.1 points
    above the SFT it starts from (129 / 45); wrong labels drop from 503 to 422, mostly on intent (+4.1) rather
    than category (+1.8). It uses no new rows: GRPO trains on the same 10,875 rows the SFT control already saw,
    and the reward uses their gold labels.
50. **Implication for the Gemma comparison.** The Gemma GRPO gains (E2B 67.98% → 85.05%, 1B 41.66% → 78.50%;
    `train/RESULTS_MASSIVE_*.md`) are measured against Bitext SFT adapters that have seen no MASSIVE labels. On
    GPT-2, an SFT on the MASSIVE pool beats GRPO from the same start, and GRPO helps most on top of it. Whether
    this holds for Gemma needs the same SFT control there (question 4 in the status summary).

Compute (training only, M1 Pro MPS; GRPO times include the dev[:256] check every 100 steps):

| Run | Labels used | Sampled completions | Optimizer updates | Time |
|---|---|---|---|---|
| Warm-up SFT (594 rows, 3 epochs) | gold JSON | 0 | 3 epochs | 8 min |
| SFT control (lr 1e-5 or 2e-4) | gold JSON | 0 | 680 | 42 min |
| GRPO (lr 1e-5, 5e-5, or from the SFT control) | reward | 87,040 (on-policy) | 1,360 | 5.5–5.6 h |
| GRPO from the Bitext adapter (Colab T4, cut off) | reward | 77,120 | 1,205 | 3.9 h |

## Next steps (proposed)

- Adopt v2 (or a variant) as the team's Hard definition; C/D give RL methods measurable headroom on top of
  full SFT, which v1 and Medium do not.
- Done 2026-11-24: seeds 43/44, budget-matched control, test-split evaluation (see "Seeds 43/44,
  budget-matched control, and test split").
- Done 2026-11-24: GRPO lr sweep and DPO (see "GRPO lr sweep and DPO on random keys").
- Done 2026-11-25: GRPO lr 5e-5 seeds 43/44, SFT control at lr 5e-5, DPO + NLL, mixed wordings (see
  "Seeds 43/44 at lr 5e-5, ...").
- Done 2026-11-25: Qwen GRPO, SFT control and DPO + NLL on Colab (see "Qwen: GRPO, DPO + NLL and SFT control").
- Done 2026-11-25: DPO ablations (no gold pairs; NLL weight 0.1) and SFT control seeds 43/44 (see "DPO
  ablations and SFT control seeds 43/44").
- Done 2026-11-26: what makes GRPO work (SFT control lr 1e-4 and lr 5e-5 for 2 epochs, online RFT, GRPO with a
  binary reward, iterative DPO rounds 2–4; see "What makes GRPO work").
- Done 2026-11-30: PPO on GPT-2 Hard v2 (seed 42) and seed 43 of online RFT and binary-reward GRPO (see "PPO,
  and second seeds of online RFT and binary-reward GRPO").
- PPO seeds 43/44 (about 2.5 h each on MPS, with test evaluation), to check finding 43.
- To separate PPO's two differences from GRPO: PPO with 1 update per rollout batch, or GRPO with 2.
- Done 2026-11-25: D failure analysis and report figures (see "Report figures, main table, and the D failure mode").
- Done 2026-12-04: GPT-2 on MASSIVE: GRPO from the Bitext adapter, warm-up SFT, GRPO and SFT control at two
  learning rates, SFT then GRPO (see "GPT-2 on MASSIVE").
- MASSIVE: an SFT control (and SFT then GRPO) for Gemma, so the report can compare RL with SFT there (question 4).
- MASSIVE (GPT-2): a second seed of SFT then GRPO, and test-split evaluation of the main runs.
