# StructRL plan

Updated: 2026-11-28. For how to run things and the current numbers, see [README.md](README.md).

## 1. Research question

Can preference optimization (DPO) and on-policy RL (GRPO and PPO) improve a structured classification task beyond supervised fine-tuning? Specifically:

- **Strong models, new data.** Gemma 4 E4B and E2B reach 85% or more zero-shot on Bitext, and E4B reaches 99.89% after one epoch of SFT. Bitext leaves no headroom for them. On MASSIVE, starting from the Bitext SFT adapter and with no SFT on MASSIVE, do DPO, GRPO, and PPO improve on that adapter, and which helps most on the same prompts?
- **Weak model.** On Bitext, GPT-2 (124M) has a lot of headroom after a small SFT. Do DPO and GRPO add anything there?

Input: a customer message plus the allowed labels and explicit JSON output rules. Output: only a JSON object with the correct `category` and `intent`.

RL formulation: the state is the prompt and the tokens generated so far, the action is the next token, and one full response is an episode. The response earns a terminal reward based on its format and labels.

## 2. Task, scoring, and reward (fixed)

Medium protocol, shared by both datasets:

```json
{"category":"ORDER","intent":"cancel_order"}
```

The prompt lists every allowed label and its category, but never the answer for the current example. GPT-2 receives the raw prompt. Gemma receives a single user turn through its chat template, with thinking disabled.

Strict scoring (`utils.baseline_utils.score_output`):

| Metric | Definition |
| --- | --- |
| JSON valid | The whole response parses as strict JSON. Surrounding whitespace is allowed; Markdown, explanations, duplicate keys, and NaN are not |
| Schema compliant | A JSON object with exactly the keys `category` and `intent`, both strings, each an allowed label. The scorer does not check whether the intent belongs to the chosen category |
| Category / intent accuracy | Computed over all examples. Parse failures and missing fields count as wrong |
| All correct | Format, schema, and both labels correct. This is the primary metric |

The scorer never repairs JSON, never extracts JSON fragments, and never uses constrained decoding. Evaluation always uses greedy decoding with 64 new tokens.

Reward, where `P` = parsed, `S` = schema compliant, and `A` = fraction of the two labels that are correct:

```text
R = 0.1 * P + 0.2 * P * S + 0.7 * P * S * A
```

Invalid JSON earns 0, a wrong structure 0.1, the correct structure with both labels wrong 0.3, and a fully correct answer 1. The same reward ranks DPO candidates and drives GRPO and PPO. Report the individual metrics as well: mean reward alone does not show improvement.

## 3. Stage A: Bitext (mostly done)

Data: 26,872 rows, 27 intents, at the pinned revision `430d1a89`.

- Validation set: 2,687 rows, stratified with seed 42.
- Grouped, leak-free training splits in [data/splits/bitext_medium_v1/](data/splits/bitext_medium_v1/splits_manifest.json):

| Split | Rows |
| --- | --- |
| `sft` | 12,869 |
| `preference` | 3,912 |
| `rl` | 3,871 |
| `test` | 2,580 |

| Model | Zero-shot | SFT | DPO | GRPO |
| --- | --- | --- | --- | --- |
| GPT-2 | Done (0%) | Pilot done (53.41%); full SFT reported by Yueheng (99.1%) | Pilot done (best +0.30 pp) | Pilot done (best +0.89 pp) |
| Gemma 4 E4B | Done (85.37%) | Full, 1 epoch, done (99.89%) | Not planned (no headroom) | Not planned (no headroom) |
| Gemma 4 E2B | Done (78.23%) | Full, 1 epoch, done (99.74%) | Not planned (no headroom) | Not planned (no headroom) |
| Gemma 3 1B | Done (0%, code-fenced JSON) | Full, 1 epoch, done (99.33%) | Not planned (no headroom) | Not planned (no headroom) |

Yueheng's Hard variant (per-example key names, with held-out and random key names) is an additional GPT-2/Qwen study. GPT-2 SFT saturates the seen key names, and the held-out names leave measurable headroom for RL. See [yuehengshi/README.md](yuehengshi/README.md).

## 4. Stage B: MASSIVE en-US RL (in progress)

Data ([baseline/README.md](baseline/README.md#massive-en-us-gemma4_massive-colab)):

- Labels: 18 scenarios (`category`) and 60 intents (`intent`).
- `dev` (2,033 rows) is for model selection.
- `test` (2,974 rows) is only for the final report.
- `train` forms one pool, also called `train` (11,473 rows). It leaves out rows whose message appears in dev or test, and message groups whose copies carry different intents. DPO, GRPO, and PPO all use this pool, so the three arms see the same prompts. There is no SFT on MASSIVE.

Experiment matrix for each model (E4B and E2B), all evaluated on MASSIVE dev:

| Arm | Starts from | Training data |
| --- | --- | --- |
| Zero-shot | Base model | — |
| Bitext SFT | Bitext SFT adapter | — (transfer only) |
| DPO | Bitext SFT adapter | Pairs built from the MASSIVE `train` pool |
| GRPO | Bitext SFT adapter | Rollouts on the MASSIVE `train` pool, with the reward above |
| PPO | Bitext SFT adapter | Rollouts on the MASSIVE `train` pool, with the reward above and a learned value head |

Rules:

- DPO, GRPO, and PPO each start fresh from the same Bitext SFT adapter, with new optimizer states, and are never chained. The frozen reference policy is that adapter, not the base model. Check this, because on the PEFT path the reference can silently fall back to the base model.
- Keep the LoRA configuration and the set of trainable parameters the same across arms of one model.
- DPO pairs:
  - Sample several candidates per prompt from the SFT adapter.
  - Use the higher-reward candidate as chosen and the lower one as rejected.
  - Drop identical responses and ties.
  - Record the retention rate and the reward gaps.
  - Do not use artificially corrupted negatives or an external teacher.
- GRPO:
  - Log mean reward, within-group reward std, the share of zero-variance groups, output length, the truncation rate, and the KL.
  - Prompts where every sample gets the same reward give no signal. Check generation diversity first.
- PPO:
  - The policy is the LoRA SFT adapter, as in the other arms. The critic is a scalar value head on the policy's last hidden state, so the backbone is shared and no second copy of the model is loaded. The value head starts from scratch; warm it up on SFT rollouts for a few steps before the first policy update.
  - The reward model is the strict scorer, not a learned one. The scorer's reward comes at the last token, and every token also gets a KL penalty `-beta_kl * (log pi - log pi_ref)` against the frozen SFT adapter.
  - Advantages use GAE (gamma 1, lambda 0.95), whitened per rollout batch. The policy loss is clipped (epsilon 0.2), the value loss is clipped too, and each rollout batch gets a few optimization epochs.
  - Log mean reward, KL, clip fraction, value loss, the critic's explained variance, entropy, output length, and the truncation rate.
- GRPO and PPO get the same generation budget (prompts × samples per prompt), so the comparison is between a group-relative baseline and a learned critic, not between amounts of sampling.
- DPO, GRPO, and PPO use the same prompts. If a run uses only part of `train`, every arm uses the same prefix (`max_prompts`).
- Count total cost per arm: training time, GPU, generated tokens, and update steps. For DPO, include candidate generation.

## 5. Reporting

- Choose all settings on dev only. Then run test once per frozen configuration.
- Report every metric by model and arm, in percentage points relative to the Bitext SFT starting point.
- Use paired comparisons on the same rows: rows fixed vs. regressed, with a sign test.
- Use training seeds 42, 43, and 44 if the budget allows. With one seed, label results as preliminary.
- Discuss these limitations:
  - The starting models differ in more than parameter count.
  - Bitext is templated and synthetic.
  - There is no SFT control on MASSIVE. The reward is computed from the gold labels, so a gain cannot be separated from simply training on MASSIVE labels.
  - Duplicate detection covers normalized exact matches only.

## 6. To do

- [x] E2B zero-shot baseline and full SFT on Bitext (Colab).
- [x] MASSIVE dev: zero-shot and Bitext SFT adapter for E2B (Colab).
- [ ] MASSIVE dev: zero-shot and Bitext SFT adapter for E4B (Colab).
- [x] Regenerate `data/splits/massive_en_v1/manifest.json` with the shared `train` pool.
- [x] Gemma DPO on MASSIVE: trainer `utils/gemma_dpo.py`, E2B notebook in `train/dpo/Gemma4_E2B/`.
- [x] Run E2B DPO on Colab (beta 0.1, lr 1e-5): 79.05% all correct on dev. See [train/RESULTS_MASSIVE_E2B.md](train/RESULTS_MASSIVE_E2B.md).
- [ ] Tune the E2B DPO beta and learning rate on dev.
- [x] Gemma GRPO and PPO on MASSIVE: trainer `utils/gemma_rl.py`, E2B notebooks in `train/grpo/Gemma4_E2B/` and `train/ppo/Gemma4_E2B/`.
- [x] Run E2B GRPO and PPO on Colab with the same prompts and generation budget: GRPO 85.05%, PPO 81.26% all correct on dev.
- [x] Gemma 3 1B support: `MODELS["1b"]` in `utils/gemma_baseline.py` and Colab notebooks in `baseline/Gemma3_1B/` and `train/<method>/Gemma3_1B/`.
- [x] Gemma 3 1B on Colab: Bitext zero-shot (0%) and full SFT (99.33%), MASSIVE dev (zero-shot 0%, SFT adapter 41.66%), then DPO 54.16%, GRPO 78.50%, and PPO 56.07% all correct with the E2B settings. See [train/RESULTS_MASSIVE_1B.md](train/RESULTS_MASSIVE_1B.md).
- [ ] Gemma 4 E2B on Hard v2 (Yueheng's question 3): code in `utils/gemma_hard.py`, notebook `train/hard/Gemma4_E2B/`. Run zero-shot, Hard SFT, then GRPO, PPO, DPO, and the SFT control on Colab.
- [ ] Gemma 2 2B on Hard v2: same code (`--model 2b`), notebook `train/hard/Gemma2_2B/`. Run zero-shot and Hard SFT first; run GRPO, PPO, DPO, and the control only if SFT leaves room on C and D.
- [ ] Freeze configurations, then evaluate on MASSIVE test (and Bitext test for the Bitext models).

## 7. Earlier design (superseded)

The original plan trained one GPT-2 checkpoint on mixed Easy, Medium, and Hard output formats:

| Level | Target |
| --- | --- |
| Easy | `{"intent": ...}` |
| Medium | Flat category + intent |
| Hard | Nested and aliased keys |

Gemma or Qwen2.5-0.5B was the second model. Only Medium was adopted as the shared protocol. Yueheng explored Hard separately. Salesforce xLAM Function Calling remains an optional later extension with more complex structured outputs.

## 8. References

- [Bitext dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- [MASSIVE dataset](https://huggingface.co/datasets/AmazonScience/massive)
- [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) and [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it)
- [GPT-2](https://huggingface.co/docs/transformers/model_doc/gpt2)
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- TRL documentation: [SFT](https://huggingface.co/docs/trl/en/sft_trainer), [DPO](https://huggingface.co/docs/trl/en/dpo_trainer), [GRPO](https://huggingface.co/docs/trl/en/grpo_trainer), [PPO](https://huggingface.co/docs/trl/en/ppo_trainer)
- [xLAM Function Calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
