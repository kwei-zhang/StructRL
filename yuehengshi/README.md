# yuehengshi/ — GPT-2 full SFT, Hard difficulty, and GRPO pilot

Personal workspace for experiments that are not yet part of the shared pipeline. Everything here reuses the
shared code in `utils/` (data splits, prompts, scorer, LoRA, training loop, greedy evaluation) without
modifying it. Training outputs go to `yuehengshi/outputs/` (gitignored).

Last updated: 2026-11-22. Machine: MacBook Pro M1 Pro, 16 GB, MPS. All runs use seed 42, the fixed
2,687-message validation set, and greedy decoding with 64 new tokens.

## Files

| File | Purpose |
|---|---|
| `hard_task.py` | Hard difficulty: per-example structure spec, prompt builder, target JSON, scorer |
| `train_sft_hard.py` | LoRA SFT on Hard (`--mode sanity/pilot/full`), evaluates seen + unseen templates |
| `grpo_utils.py` | GRPO: grouped sampling, group-normalized advantages, policy-gradient + KL step |
| `train_grpo_hard.py` | GRPO pilot on Hard, starting from a Hard SFT adapter |
| `eval_test_medium.py` | Evaluate a Medium adapter on the held-out test split |

Run from the repository root:

```bash
.venv/bin/python yuehengshi/train_sft_hard.py --mode pilot --batch-size 4 --grad-accum-steps 4
.venv/bin/python yuehengshi/train_grpo_hard.py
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

## Open questions for the team

1. Adopt this Hard definition, the field-alias version in PLAN, or a revised Hard v2? Proposed v2:
   training templates in both field orders, plus a held-out test set with **unseen key names** and unseen
   wordings, so generalization cannot come from memorized names or positions.
2. Should the reward weights change? Valid structure with wrong labels currently earns 0.3.
3. Who implements Easy and the mixed-difficulty SFT pipeline? PLAN trains one checkpoint on all levels,
   so any Hard change requires retraining that checkpoint.
4. GRPO from a weak start (SFT pilot) needs a matched-data SFT control (SFT on the same RL-split rows) to
   separate the effect of RL from the extra labeled data.

## Next steps (proposed)

- Decide the final Hard definition (v1 or v2) and give it a new protocol version before full runs.
- Run full-RL-split GRPO (about 3,900 prompts, about 1.5 h) from the chosen SFT start, with the
  matched-data SFT control.
- Run multiple seeds (42/43/44) before claiming any difference: pilot GRPO changes are within noise.
