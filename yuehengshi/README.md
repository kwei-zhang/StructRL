# yuehengshi/ — GPT-2 and Qwen2.5-0.5B: Hard difficulty (v1, v2), SFT, and GRPO

Personal workspace for experiments that are not yet part of the shared pipeline. Everything here reuses the
shared code in `utils/` (data splits, prompts, scorer, LoRA, training loop, greedy evaluation) without
modifying it. Training outputs go to `yuehengshi/outputs/` (gitignored).

Last updated: 2026-11-24 (evening). Machine: MacBook Pro M1 Pro, 16 GB, MPS. All runs use data seed 42, the fixed
2,687-message validation set (and the 2,580-message test split where stated), and greedy decoding with 64
new tokens. All numbers below are validation numbers from one training seed unless stated otherwise.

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
| **GRPO at lr 5e-5 is the best model on every set** (one seed, test) | A/B/C/D 99.5 / 99.5 / 99.4 / 69.3. Vs the best SFT (lr 2e-4): B +11.8 (311 / 7), D +11.2 (383 / 92), A and C equal |
| DPO with gold targets as "chosen" collapses | A 2.8%, mostly invalid JSON (repeated key tokens) |

**Results that are not solid yet**

- GRPO lr 5e-5 is one training seed; seeds 43/44 are needed before reporting it as the headline result.
  SFT was tried at lr 2e-5 and 2e-4 only, so an SFT control at lr 5e-5 is still missing.
- DPO with on-policy pairs only (607 pairs) is one seed; its D score (56.8% test) is above the lr 2e-5
  methods but below GRPO lr 5e-5 and SFT lr 2e-4.
- Qwen vs GPT-2 differs in size, pretraining, instruction tuning and tokenizer, so the gap cannot be
  attributed to model size alone. Qwen numbers are one seed, validation only.

**Questions for the team**

1. Adopt Hard v2 (or a variant) as the shared Hard definition? Held-out names `kind`/`type` are ambiguous
   (Qwen swaps values for them); changing the pool would invalidate current C/D numbers.
2. DPO pairs: on-policy pairs work but cover only 16% of prompts; gold-as-chosen pairs collapse the model
   without an extra NLL term. Is DPO + NLL on the chosen answer (RPO-style) acceptable as "DPO" for the report?
3. Second model: Gemma 4 E4B saturates Medium after SFT (99.89%), and Qwen nearly saturates Hard v2 after
   a small SFT. Would running Gemma 4 E2B on Hard v2 (Colab) give the second model RL headroom (D set)?

## Files

| File | Purpose |
|---|---|
| `hard_task.py` | Hard difficulty: per-example structure spec, prompt builder, target JSON, scorer |
| `train_sft_hard.py` | LoRA SFT on Hard (`--version v1/v2`, `--mode sanity/pilot/full`, optional `--train-split rl --train-keys random --init-adapter` control); evaluates all eval sets |
| `grpo_utils.py` | GRPO: grouped sampling, group-normalized advantages, policy-gradient + KL step |
| `train_dpo_hard.py` | DPO on Hard: samples 8 completions per RL prompt from the SFT adapter, builds pairs, trains with `utils/dpo_utils.train_dpo` (memory-light log-probs) |
| `Colab_Qwen_Hard.ipynb` | Colab (free T4 is enough): Qwen2.5-0.5B SFT pilot, GRPO, SFT control, DPO+NLL and test eval on Hard v2, outputs on Drive |
| `train_grpo_hard.py` | GRPO on Hard (`--version v1/v2`, `--rl-keys seen/random`), starting from a Hard SFT adapter |
| `models.py` | Model registry: GPT-2 (raw prompt) and Qwen2.5-0.5B-Instruct (chat template, LoRA on all projections) |
| `eval_zero_shot_hard.py` | Zero-shot evaluation of a base model on all Hard eval sets |
| `eval_test_hard.py` | Evaluate saved Hard adapters on the test split (2,580 messages), all eval sets |
| `eval_test_medium.py` | Evaluate a Medium adapter on the held-out test split |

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
# DPO on random keys: sample pairs and train (pairs saved to OUT/training_pairs.jsonl; --pairs-file reuses them).
# Sampling and training in one process can run out of MPS memory; if so, rerun with --pairs-file.
.venv/bin/python yuehengshi/train_dpo_hard.py --sft-adapter yuehengshi/outputs/gpt2_sft_hardv2_full/best_adapter
.venv/bin/python yuehengshi/eval_test_hard.py yuehengshi/outputs/gpt2_sft_hardv2_full
.venv/bin/python yuehengshi/eval_test_medium.py train/sft/GPT2/outputs/gpt2_sft_medium_full/best_adapter yuehengshi/outputs/test_medium_full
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

## Next steps (proposed)

- Adopt v2 (or a variant) as the team's Hard definition; C/D give RL methods measurable headroom on top of
  full SFT, which v1 and Medium do not.
- Done 2026-11-24: seeds 43/44, budget-matched control, test-split evaluation (see "Seeds 43/44,
  budget-matched control, and test split").
- Done 2026-11-24: GRPO lr sweep and DPO (see "GRPO lr sweep and DPO on random keys").
- Seeds 43/44 for GRPO lr 5e-5, and an SFT control at lr 5e-5, before reporting GRPO lr 5e-5 as the
  headline result.
- DPO with an NLL term on the chosen answer (or beta 0.5) on all 3,775 pairs, so DPO uses as much data as
  GRPO and SFT.
- Qwen: GRPO from the Qwen SFT pilot (needs `grpo_utils.completion_token_logps` generalized beyond GPT-2), and
  evaluate final models on the test split.
- Mix random-key prompts with both seen and unseen-style wordings to avoid the B/D forgetting.
