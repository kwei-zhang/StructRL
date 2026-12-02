# GPT-2 DPO and PPO from the Bitext SFT adapter, on Bitext and MASSIVE (Zishi)

Status on 2026-12-02: the code and four Colab notebooks are ready, and every path has been run end to end on a CPU with
real GPT-2. **No Colab GPU run has been done yet**, so there are no full-scale results. The CPU checks below already
show one important result: **GPT-2's Bitext SFT adapter does not transfer to the MASSIVE labels**, so DPO and PPO on
MASSIVE have almost no learning signal from it.

## Questions

1. **Bitext:** do DPO and PPO improve the GPT-2 SFT pilot (53.41% all correct) when they use the full `preference` and
   `rl` splits? The earlier GPT-2 DPO and GRPO pilots used 200 prompts each and moved all correct by less than 1 point.
2. **MASSIVE:** starting from the GPT-2 Bitext SFT adapter, do DPO and PPO on MASSIVE improve it, as they did for
   Gemma 4 E2B (SFT adapter 67.98% → DPO 79.05%, PPO 81.26%) and Gemma 3 1B (41.66% → 54.16%, 56.07%)?

## Files

| File | What it is |
| --- | --- |
| [gpt2_rl.py](gpt2_rl.py) | Data, SFT reuse or training, the Bitext and MASSIVE tasks, DPO, PPO, evaluation, and the results report. Every stage resumes after a disconnect. |
| [Colab_DPO_GPT2_Bitext.ipynb](Colab_DPO_GPT2_Bitext.ipynb), [Colab_PPO_GPT2_Bitext.ipynb](Colab_PPO_GPT2_Bitext.ipynb) | Question 1 on Colab |
| [Colab_DPO_GPT2_MASSIVE.ipynb](Colab_DPO_GPT2_MASSIVE.ipynb), [Colab_PPO_GPT2_MASSIVE.ipynb](Colab_PPO_GPT2_MASSIVE.ipynb) | Question 2 on Colab |
| [check_massive_transfer.py](check_massive_transfer.py) | Scores a GPT-2 Bitext SFT adapter on MASSIVE dev and classes every predicted label as MASSIVE, Bitext, or invented |
| [make_notebooks.py](make_notebooks.py) | Regenerates the four notebooks |

Outside this folder, [utils/dpo_utils.py](../utils/dpo_utils.py) `train_dpo` gained an optional `grad_accum_steps`
argument (default 1, so the existing GPT-2 DPO notebook behaves exactly as before).

## Setup

Both tasks reuse the project's prompts, the strict scorer, and its reward (0 invalid JSON, 0.1 valid JSON with a wrong
schema, 0.3 + 0.7 × label accuracy otherwise). Evaluation is greedy with at most 64 new tokens. GPT-2 trains in
float32, so any Colab GPU works, including a T4.

| | Bitext | MASSIVE |
| --- | --- | --- |
| Starting adapter | GPT-2 Bitext SFT pilot (1,080 rows, 3 epochs) | GPT-2 Bitext SFT, full (12,869 rows) by default, as the Gemma MASSIVE runs |
| DPO prompts | Every distinct `preference` message | The shared MASSIVE `train` pool (11,473 messages) |
| PPO prompts | The 3,871 `rl` rows (483 steps) | The same pool, in the first-epoch order of `utils/gemma_rl.py` (1,434 steps) |
| Evaluation | 2,687 Bitext validation messages | 2,033 MASSIVE dev messages; the SFT adapter is scored on dev first as the reference |
| DPO | 8 samples per prompt at temperature 1 from the frozen SFT adapter; best vs worst distinct answer, ties dropped; beta 0.1, lr 5e-6, 1 epoch, 4 pairs per step | Same sampling; beta 0.1, lr 1e-5, 2 epochs, 4 × 4 pairs per step (the Gemma MASSIVE DPO settings) |
| PPO | Yueheng's GPT-2 PPO (`yuehengshi/ppo_utils.py`): 8 prompts × 8 samples per step, value head, GAE, 2 clipped updates per step, 20 critic warm-up steps; lr 1e-5, KL 0.01; final checkpoint | Same PPO; lr 1e-5, KL 0.05; the checkpoint with the best dev[:256] all correct (as the Gemma GRPO and PPO runs) |

Each run is compared row by row with the SFT adapter: rows fixed and regressed, and a two-sided sign test.

## Experiments so far (CPU, real GPT-2)

These ran on a laptop CPU with small sizes, to check the code and the MASSIVE starting point. Except for experiment 1,
the accuracy numbers are on a few dozen messages and are not results of the full method.

### 1. The GPT-2 Bitext SFT pilot reproduces

`train/sft/GPT2` settings (1,080 rows, 3 epochs, lr 2e-4, LoRA r 8), scored on the first 256 Bitext validation
messages after each epoch:

| Epoch | Train loss | JSON valid | Schema | Category | Intent | All correct |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.153 | 100.0% | 71.1% | 49.2% | 24.2% | 14.8% |
| 2 | 0.243 | 100.0% | 93.4% | 78.5% | 48.0% | 46.1% |
| 3 | 0.160 | 100.0% | 92.6% | 82.4% | 56.3% | **54.3%** |

This matches the recorded pilot (53.41% on all 2,687 messages), so the Colab notebooks can rebuild the adapter.

### 2. The Bitext SFT adapter does not transfer to MASSIVE

The pilot adapter on the first 64 MASSIVE dev messages (`check_massive_transfer.py`):

| JSON valid | Schema | Category | Intent | All correct | Mean reward |
| --- | --- | --- | --- | --- | --- |
| 90.6% | **0.0%** | 0.0% | 0.0% | **0.0%** | 0.091 |

58 outputs are valid JSON with a wrong schema and 6 are invalid JSON. Where the labels in the 58 valid outputs come from:

| Field | MASSIVE label | Bitext label | Invented |
| --- | --- | --- | --- |
| category | **0** | 22 | 36 (for example `DELTA`, `SHORT`, `Coffee`) |
| intent | **0** | 2 | 56, mostly words from the message |

Examples:

| Message | Output | Target |
| --- | --- | --- |
| play next song | `{"category": "DELIVERY", "intent": "play_next_song"}` | play / play_music |
| prepare my morning coffee | `{"category": "Coffee", "intent": "coffee"}` | iot / iot_coffee |
| tell me who send the email about the … | `{"category": "DELIVERY", "intent": "news_edit"}` | email / email_query |

GPT-2 keeps the JSON format but never takes a label from the MASSIVE list in the prompt.

### 3. DPO and PPO on MASSIVE get no label signal

- **DPO sampling** (16 train prompts × 8 samples at temperature 1): none of the 128 samples is schema compliant
  (111 wrong schema, 17 invalid JSON; mean reward 0.087). 10 prompts give a pair, and in every pair the only
  difference is valid JSON (0.1) against invalid JSON (0). 6 prompts are dropped because all their samples tie.
- **PPO** (4 steps of 4 prompts × 8 samples): the share of schema-compliant samples is 0% at every step, with mean
  rewards from 0.081 to 0.094. The groups with a reward spread (50–100%) again only differ in JSON validity.
- After DPO and PPO, dev[:64] all correct stays at 0% (JSON valid 92.2% after DPO).

The strict reward only rises above 0.1 when both labels are MASSIVE labels. GPT-2 never samples such an answer, so DPO
and PPO can only learn to emit valid JSON.

### 4. Pipeline checks

All passed:

- **Bitext:** DPO and PPO ran from a small SFT adapter (80 steps on 32 rows): candidate sampling, pairs, training,
  evaluation, the comparison with SFT, and the report.
- **Resuming:** a PPO run stopped at step 3 resumed from its step-2 checkpoint, and its log has steps 1, 2, and 3
  exactly once. Finished runs are skipped on a rerun. Smoke-test runs are not listed as results.
- **MASSIVE:** the SFT adapter was scored on dev as the reference. PPO saved the best dev-subset checkpoint and
  evaluated that adapter.
- **Gradient accumulation in `train_dpo`:** on 6 pairs, 6 × 1 and 2 × 3 give the same loss (0.596591 vs 0.596590).
- **Memory:** 16 MASSIVE pairs per micro-batch ran out of memory on the CPU machine. MASSIVE prompts are 435–459
  GPT-2 tokens and the loss needs logits over the 50k vocabulary, so the MASSIVE DPO notebook uses 4 pairs × 4
  accumulated steps.

## Why GPT-2 behaves differently from Gemma

- **Bitext SFT never makes GPT-2 read the label list.** Every Bitext training prompt contains the same 11 categories
  and 27 intents, so GPT-2 can lower the loss by memorizing message → label and ignoring the list. On MASSIVE the list
  changes, and GPT-2 does not look at it.
- **Gemma reads the list without being taught.** Gemma models are instruction-tuned and much larger, so choosing from
  options given in the prompt already works; LoRA SFT mainly changes the output format. Gemma 3 1B scores 0% zero-shot (on Bitext
  because it wraps the JSON in a code fence), yet 41.66% on MASSIVE once the Bitext SFT adapter fixes the format.
- **GPT-2 can learn to read the prompt when training requires it.** In Yueheng's Hard task every prompt names its own
  keys: GPT-2 SFT reaches about 75% on held-out key names, and GRPO about 99%.

## Next step (proposed, not implemented)

Give GPT-2 a starting point on MASSIVE before DPO and PPO:

1. A small MASSIVE SFT (for example 1,080 messages stratified by intent from the `train` pool, the size of the Bitext
   pilot), continued from the Bitext adapter. Those messages leave the DPO and PPO pool.
2. Score it on MASSIVE dev. If it is near 0% or near 100%, change the size: DPO and PPO need room in both directions.
3. Run DPO and PPO on the rest of the pool and compare with that SFT adapter on dev.

Before spending GPU time on the MASSIVE notebooks as they are, check the full Bitext adapter with
`check_massive_transfer.py`. It is untested on MASSIVE, but it was trained longer on the same fixed list and is
expected to behave like the pilot.

## How to run on Colab

1. Upload the project folder to `MyDrive/StructRL_colab/StructRL`. It needs `zishi/`, `utils/`,
   `yuehengshi/__init__.py`, `yuehengshi/grpo_utils.py`, `yuehengshi/ppo_utils.py`, `yuehengshi/hard_task.py`, and
   `data/splits/`. Alternatively, set `CODE_SOURCE = "github"` with a `GITHUB_TOKEN` secret to clone this branch.
2. Open one of the four notebooks (**File → Upload notebook**), pick any GPU, and **Run all**. No secrets are needed:
   GPT-2, Bitext, and MASSIVE are not gated.
3. The first notebook to run trains the GPT-2 Bitext SFT adapter (`SFT_MODE`: `pilot` for Bitext, `full` for MASSIVE),
   unless `outputs/gpt2/sft/gpt2_sft_medium_<mode>/` already exists on Drive. All notebooks share it.

Outputs stay on Drive under `MyDrive/StructRL_colab/outputs/gpt2/` and are not committed:

| Path | Contents |
| --- | --- |
| `sft/gpt2_sft_medium_<mode>/` | The SFT adapter and its Bitext validation predictions |
| `sft_eval/<sft>/massive_dev/` | The SFT adapter on MASSIVE dev (the MASSIVE reference) |
| `<task>/dpo/<sft>/` | Candidates, pairs, and DPO runs (`adapter/`, `eval/predictions.jsonl`, `summary.json`) |
| `<task>/ppo/<sft>/` | PPO runs (`checkpoint/` while training, `best_adapter/` on MASSIVE, `train_log.json`, `eval/`, `summary.json`) |
| `RESULTS_GPT2_<task>_<sft>.md` and `.json` | Every finished run of the task against its SFT adapter |

The same code runs without Colab, for example `python -m zishi.check_massive_transfer --sft-dir <run> --limit 64`.
