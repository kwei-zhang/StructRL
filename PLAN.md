# StructRL Implementation Plan

Updated: 2026-11-16  
Current status: Bitext has been downloaded, and the unmodified GPT-2 baseline is complete on a fixed 10% validation set (2,687 examples). Training has not started.  
Approach: first complete a small end-to-end workflow with GPT-2, then increase the data volume and add Gemma. The proportions and hyperparameters below are starting points for the pilot; use validation results to determine the final configuration.

Preparation progress: PyTorch, Transformers, and the local GPT-2 weights have been verified for loading and generation in the Python 3.12 environment. `baseline/GPT2/run_baseline.ipynb` uses seed 42 to select 2,687 examples stratified by intent and has completed the Medium zero-shot evaluation. Results are saved in `baseline/GPT2/outputs/gpt2_bitext_10pct/baseline.csv`, and `metrics.json` is marked complete. Strict JSON validity and all-constraints success are both 0%; every output reached the 64-token limit. Model and dataset revisions, environment versions, and the split manifest are saved in the output directory. All 7 existing tests and verification of every CSV record passed. The current execution environment uses CPU; LoRA training and reloading remain to be verified.

An additional baseline for the locally available Gemma 4 12B model was started through LM Studio (MLX 4-bit, reasoning disabled) and paused at the user's request after 1,176 of 2,687 examples. The remaining 1,511 examples can be resumed without regenerating saved predictions. Its notebook is `baseline/Gemma4_12B/LM_Studio_Gemma_12B.ipynb`; it reuses the exact GPT-2 validation sample and scoring rules. Progress is recorded in `baseline/Gemma4_12B/outputs/gemma4_12b_bitext_10pct/metrics.json`. This baseline does not change the proposed smaller Gemma training checkpoint below. Both model folders contain their own notebooks and results. All 13 current scorer, sampler, API-response, and checkpoint tests pass.

A Gemma 4 E4B (`google/gemma-4-E4B-it`) zero-shot baseline runner was added for Colab L4 or A100 GPUs, using Hugging Face transformers in bfloat16 with thinking disabled and greedy decoding. It rebuilds and hash-checks the same validation sample and uses the same scorer. Its notebook is `baseline/Gemma4_E4B/Colab_Gemma_E4B.ipynb`. The runner has been tested only with a stub model so far; no real E4B predictions exist yet. Unlike the 12B run, it uses unquantized weights and the transformers backend, which is the planned training stack.

A LoRA SFT pipeline for E4B was added in `train/sft/Gemma4_E4B/` with a Colab notebook. It trains on the same chat-template prompt as the baseline, supervises only the target JSON and the terminal `<turn|>` token, selects the best epoch on the first 256 validation examples, and evaluates the saved adapter with the unchanged baseline runner. LoRA (r=8, alpha=16, dropout=0.05) targets the text decoder's attention and MLP projections only. It has been verified on CPU with a scaled-down random Gemma 4 model (loss masking against the built-in loss, falling loss, adapter reload, full-evaluation path); it has not yet been run on the real model.

Update 2026-11-23: on Colab (L4), the E4B baseline scored 85.37% all correct, and 1-epoch full LoRA SFT scored 99.89% (2,684 of 2,687); results are archived in `results/gemma4_e4b/`. With no headroom left, DPO and GRPO are not run on E4B. Gemma 4 E2B (`google/gemma-4-E2B-it`, revision `4adf15748de9e1a0097b6274cee9c15836c41c37`) was added as the target for the remaining experiments. It shares E4B's chat template, tokenizer, stop tokens, and audio tower, so the same runner and trainer run it with `--model e2b`. E2B has its own Colab notebooks, `baseline/Gemma4_E2B/Colab_Gemma_E2B.ipynb` and `train/sft/Gemma4_E2B/Colab_SFT_Gemma_E2B.ipynb`, separate from the E4B ones; the E2B SFT run uses the full split for 1 epoch, like E4B. The LoRA target pattern matches 205 projections in E2B's 35 decoder layers (k/v only in the 15 non-shared layers). The E2B path has been tested on CPU with the real E2B tokenizer and a scaled-down model; no real E2B predictions exist yet.

## 1. Objectives and experiment scope

Research question: can GRPO after SFT further improve instruction following on a structured classification task? Do improvements vary with the model's starting capability and the difficulty of the output constraints? DPO serves as an offline preference learning comparator.

Input: a customer message, label definitions, and explicit JSON output requirements.  
Output: JSON that satisfies the requirements and contains the correct classification values.

| Item | Current choice |
| --- | --- |
| Main dataset | [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) |
| Optional later dataset | [Salesforce xLAM Function Calling 60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k); excluded from the first version |
| First model | `openai-community/gpt2`, 124M |
| Second model | Gemma 4 E4B (`google/gemma-4-E4B-it`, revision `4ecc2ba6`), changed from E2B on 2026-11-22 so that training matches the E4B baseline; trained in bfloat16 with LoRA on a Colab A100 or L4 |
| Third model | Gemma 4 E2B (`google/gemma-4-E2B-it`, revision `4adf1574`), added on 2026-11-23 after 1-epoch full SFT on E4B reached 99.89% all correct and left no headroom for DPO or GRPO; runs through the same Gemma 4 runner and trainer with `--model e2b` |
| Fallback model | `Qwen/Qwen2.5-0.5B-Instruct`; consider if GPT-2 cannot learn the task reliably or resources limit the second model, and document any substitution |
| Comparisons for each model | Original, SFT-LoRA, SFT → DPO, SFT → GRPO |
| Initial tools | Python, PyTorch, Transformers, Datasets, PEFT, TRL, JSON Schema validation, and Matplotlib |

Initialize DPO and GRPO independently from the same selected SFT checkpoint, with fresh optimizer states. Do not train them sequentially. Keep the LoRA configuration and set of trainable parameters consistent within each model.

Original means the selected checkpoint before any training in this project. Record whether it is pretrained or instruction-tuned; differences across models cannot be attributed solely to parameter count.

RL formulation: the state consists of the input instructions and tokens generated so far, the action is the next token, and a complete response forms an episode. Assign a terminal reward based on output format and label correctness. GRPO uses multiple responses to the same prompt to calculate relative advantages and update the model's LoRA parameters.

## 2. Bitext task design

Use `instruction` as the message and construct the reference answer from `category` and `intent`. The original `response` is a natural-language customer support reply and is not the training target for this project.

Initial illustrative example:

```text
Classify the customer message using the supplied label definitions.
Return only a JSON object with exactly these keys: category, intent.
Do not include explanations or Markdown code fences.

Message: I want to cancel my order.
```

```json
{"category":"ORDER","intent":"cancel_order"}
```

Actual prompts must also include a fixed list of allowed labels and their category mappings, so the Original model knows which values are permitted. Keep this information consistent across training stages and do not include the answer to the current example.

### Difficulty levels

| Difficulty | Output requirements | Example target for the same message |
| --- | --- | --- |
| Easy | Output only intent, without extra fields or explanations | `{"intent":"cancel_order"}` |
| Medium | Output both category and intent, with constraints on keys and values | `{"category":"ORDER","intent":"cancel_order"}` |
| Hard | Follow instructions selecting predefined nesting, outer keys, and field aliases | `{"classification":{"topic":"ORDER","action":"cancel_order"}}` |

- Hard must include multiple explicit structure variants with clear mappings in the prompt, so the model cannot simply memorize one fixed nested template.
- Prepare a few wording variants for each difficulty level, and reserve a separate set of unseen wording templates for generalization evaluation.
- Generate all targets deterministically from the original labels and template rules. Do not infer labels such as sentiment or urgency that are absent from the source data.
- These are project-defined levels of output-constraint difficulty, not difficulty labels provided by Bitext. Category and intent are related through a mapping and should not be treated as two independent semantic tasks.
- Compare difficulty levels using the same source messages. Balance difficulty levels during training and report evaluation results separately for each level.

## 3. Data splits and records

Clean, group, and split source messages before generating instruction variants. The same message, normalized duplicates, and identified near-duplicate groups must remain within the same split.

| Split | Suggested proportion | Purpose |
| --- | --- | --- |
| SFT | 50% | Supervised learning from inputs and correct JSON outputs |
| Preference prompts | 15% | Generate candidates with the SFT model, then construct DPO preference pairs |
| RL prompts | 15% | GRPO rollouts, retaining labels for reward computation |
| Validation | 10% | Hyperparameter tuning, checkpoint selection, and diagnostics |
| Test | 10% | Final evaluation after freezing the experiment configuration |

- Fix the data split seed at `42`. This is a reproducibility convention, not a claim that it produces the best results.
- Stratify by intent where possible while keeping groups within a single split. Record actual counts and class distributions rather than forcing exact proportions.
- Bitext contains templated expressions. Deduplication cannot establish the absence of semantic similarity; document the method and residual leakage risk.
- Use different source examples for preference and RL prompts, while matching prompt counts, intent distributions, templates, and difficulty proportions. Report the remaining data-subset difference as a comparison limitation.
- Retain `source_id`, `group_id`, `split`, `difficulty`, `template_id`, `prompt`, `target_json`, and the original labels for every example.
- Do not concatenate reference answers or reward metadata into model inputs. Do not use test data to construct training examples or for validation during training.
- Save the dataset revision, processing-rule version, split manifests, and file checksums. Use the same splits and semantically equivalent tasks across models.

## 4. Evaluation and rewards

### Evaluation metrics

| Metric | Definition |
| --- | --- |
| JSON validity | Whether the entire response parses as strict JSON; leading and trailing whitespace are allowed, but Markdown and extra explanations are not |
| Schema compliance | Whether the JSON keys, nesting, types, and allowed values satisfy the current instruction |
| Intent / category accuracy | Accuracy over all examples requiring that field; parsing failures, missing fields, or unreadable values count as incorrect |
| All-constraints success | Whether the format, structure, and every required field value are correct; the primary metric |
| Training cost | Training time, peak GPU memory, prompts and tokens processed, and rollout count |

Compare parsed objects, ignoring JSON key order and insignificant whitespace while preserving label case requirements. Reject duplicate keys, NaN, and other nonstandard or ambiguous outputs. Do not repair JSON, extract JSON fragments from responses, or use constrained decoding, as these can conceal the model's own formatting errors.

### Initial rule-based reward

Let `P` indicate successful strict JSON parsing, `S` indicate full schema compliance, and `A` be the fraction of required classification fields with correct values:

```text
R = 0.1 * P + 0.2 * P * S + 0.7 * P * S * A
```

- Invalid JSON: 0.
- Valid JSON with an incorrect structure: 0.1.
- Correct structure with all classification values wrong: 0.3.
- All requirements satisfied: 1.

Use this reward for GRPO and to rank DPO candidates. Adjust reward weights only during the pilot or validation phase, then freeze them before the main experiments. Continue reporting individual evaluation metrics; mean reward alone is insufficient evidence of improvement.

## 5. Implementation stages and completion criteria

### Stage 0: Environment and model feasibility

- [ ] Confirm the GPU model, available memory, training-time budget, and checkpoint storage location.
- [ ] Set up the Python environment and install and pin verified versions of PyTorch, Transformers, Datasets, PEFT, TRL, and other dependencies.
- [ ] Verify GPT-2 tokenization, generation, one LoRA training step, saving, and reloading.
- [ ] Verify Gemma's exact model ID, pretrained or instruction-tuned status, and revision. Test text training, LoRA, DPO, and GRPO interfaces separately; successful inference does not establish training compatibility.
- [ ] Use an explicit plain-text prompt/completion boundary for GPT-2. Use chat templates for other models where appropriate while keeping the task content consistent.
- [ ] Check token lengths for each model. GPT-2 prompts plus completions must fit within its context window. Adjust templates or apply consistent filtering for long examples; do not silently truncate essential instructions or answers.
- [ ] Choose dtype for the hardware. Start with short sequences, small batches, and gradient accumulation; enable quantization only when memory requires it and compatibility is verified.

Completion criteria: at least GPT-2 can be trained, saved, and reloaded, with basic memory usage and speed recorded. Document Gemma's feasibility or blockers. Use LM Studio only for optional manual exploration; conduct formal training and evaluation through Python.

### Stage 1: Prepare data and prompts

- [ ] Download Bitext and inspect missing values, duplicate messages, actual intent/category sets, and their mappings.
- [ ] Complete grouped splits and generate Easy, Medium, and Hard examples with separate wording templates.
- [ ] Check that every target JSON satisfies its schema and matches the source labels.
- [ ] Produce data statistics: split sizes, class distributions, template distributions, and token lengths.
- [ ] Select pilot subsets from the fixed training splits; do not independently resplit the test data.

Completion criteria: all five data partitions and their manifests can be reproduced. Manually inspect at least 10 examples at each difficulty level, and verify automatically that source IDs and groups do not overlap across splits.

### Stage 2: Shared evaluator and reward function

- [ ] Implement strict parsing, schema validation, field-value comparisons, and evaluation metrics.
- [ ] Implement the reward function and share the same rules between DPO data construction and GRPO.
- [ ] Add a small set of tests for key cases: correct answers, wrong categories, missing or extra fields, incorrect nesting, extra explanations, duplicate keys, nonstandard numbers, and different key order.
- [ ] Implement a shared evaluation entry point that saves raw outputs, reference answers, individual checks, and failure reasons.
- [ ] Record the Original baseline on a small validation subset and reuse that subset at later stages.

Completion criteria: known correct answers receive a reward of 1, error scores and reasons match the rules, and summaries can be produced without manually editing results.

### Stage 3: GPT-2 SFT pilot

- [ ] First check whether the model can clearly fit 32–64 training examples, verifying completion loss, EOS/padding handling, and trainable parameters.
- [ ] Run the SFT pilot on approximately 1,000 source messages with balanced difficulty levels. If a split is smaller after cleaning, use and record the actual available count.
- [ ] Use LoRA and compute SFT loss only on target response tokens, masking prompt and padding tokens.
- [ ] Starting configuration: LoRA rank 8, alpha 16, dropout 0.05, learning rate `1e-4`, and 1–3 epochs. Confirm target modules against the actual model architecture.
- [ ] Select the SFT checkpoint using validation all-constraints success, and record metrics by difficulty and representative outputs.
- [ ] Save the adapter, tokenizer, model revision, configuration, and checkpoint identifier, and verify consistent results after reloading.

Completion criteria: training and reloading work, the model produces some correct JSON, and validation results demonstrate learning. If learning is not evident, first inspect templates, loss masks, truncation, and optimization settings. Record persistent failure before considering the fallback model.

### Stage 4: GRPO pilot (primary RL approach)

- [ ] Initialize from the stage 3 SFT checkpoint, without using DPO results.
- [ ] Start with approximately 200 RL source messages and generate 4 responses per prompt for a small training run.
- [ ] Starting configuration: learning rate `5e-6`, temperature `0.8`, and `num_generations=4`. Batch size and gradient accumulation must satisfy the grouping requirements of the pinned TRL version.
- [ ] Explicitly record the GRPO loss type and KL coefficient. Start with `beta=0.01`. If using KL, the reference must represent the frozen SFT policy; verify that the PEFT path does not fall back to the original base model.
- [ ] Monitor mean reward, within-group reward standard deviation, the proportion of zero-variance groups, output length, truncation rate, and actual trainable-parameter updates.
- [ ] If every response in a group receives the same score, first check rewards and generation diversity. Prompts with only failures or only successes provide no useful within-group ranking signal.
- [ ] Compare SFT and GRPO on the fixed validation subset, checking whether formatting improves at the expense of classification.

Completion criteria: rollouts, scoring, and updates work; some groups have nonzero reward variation; and results can be reloaded and evaluated. Performance improvement is not required for workflow acceptance. Retain and analyze runs that do not improve.

### Stage 5: DPO pilot (offline preference comparator)

- [ ] Use the same frozen SFT checkpoint to generate 4 candidates per prompt in the preference split, using the same initial sampling settings as the GRPO pilot.
- [ ] Select higher-reward responses as `chosen` and lower-reward responses as `rejected`. Filter identical responses and tied scores.
- [ ] Initially retain one preference pair per prompt, recording retention rate, reward gaps, and changes in class and difficulty distributions.
- [ ] If too few valid pairs remain, increase candidate generation within the training partitions or improve SFT. Initially avoid artificially corrupted negatives or answers from an external teacher.
- [ ] Initialize DPO from the same SFT checkpoint and confirm that the reference is the frozen SFT policy.
- [ ] Starting configuration: learning rate `5e-6`, DPO `beta=0.1`, and 1 epoch. Use validation results to decide whether to adjust these settings.
- [ ] Save the DPO checkpoint and evaluation results on the same validation set. Include preference-candidate generation in total DPO cost.

Completion criteria: every pair satisfies `reward(chosen) > reward(rejected)`, training runs successfully, and a small comparison of Original, SFT, DPO, and GRPO is complete.

### Stage 6: Scale experiments and add the second model

- [ ] Determine the main training budget from pilot memory usage and runtime, prioritizing expansion of the verified GPT-2 workflow.
- [ ] Fix the data, difficulty proportions, rewards, and evaluation decoding settings, then run full-scale experiments.
- [ ] Repeat all four methods on the Gemma checkpoint that passes compatibility checks. If using the fallback model, update the experiment matrix and document the reason.
- [ ] Target three training seeds: `42`, `43`, and `44`. Keep the data split fixed; the DPO and GRPO pair for each seed must start from that seed's same SFT checkpoint.
- [ ] If the budget supports only one seed, clearly label results as preliminary and do not claim a stable advantage.
- [ ] Within each model, keep inference settings and the set of trainable parameters consistent. Record data exposure, generated tokens, update steps, and total GPU time; equal epoch counts do not imply equal compute.

Completion criteria: each included model has traceable results for all four methods, with complete configurations, checkpoints, and training costs. Consider xLAM only after completing the core Bitext experiments.

### Stage 7: Final evaluation and report

- [ ] Freeze method configurations and checkpoints using validation results before running test evaluation. Do not use test data for tuning or preference generation.
- [ ] Report primary metrics separately by model, method, and difficulty, including performance on unseen wording templates.
- [ ] Compare absolute improvements for Original → SFT, SFT → DPO, and SFT → GRPO, expressing differences between rates in percentage points.
- [ ] Report means and standard deviations across seeds. If calculating confidence intervals, resample by source message so template variants of the same message are not treated as independent examples.
- [ ] Produce method comparison tables, success-rate plots by difficulty, training reward curves, and examples of format, structure, and classification errors.
- [ ] Discuss limitations from starting-model differences, synthetic data, template similarity, and the different DPO and GRPO data subsets.
- [ ] To attribute an advantage to the RL algorithm rather than additional training or labeled data, add a continued-SFT control matched for budget and training data. Otherwise, report only the observed performance differences.

Completion criteria: the report addresses whether RL improves performance and identifies conditions where it does not. Every reported number can be traced to prediction files and experiment configurations.

## 6. Suggested minimal project structure

Create files as needed for each stage rather than building a complex framework upfront.

| Path | Purpose |
| --- | --- |
| `baseline/GPT2/` | Existing GPT-2 notebook, reusable scoring helper, and baseline results |
| `baseline/Gemma4_12B/` | LM Studio notebook, API runner, and Gemma 4 12B baseline results |
| `baseline/Gemma4_E4B/` | Colab notebook, transformers runner, and Gemma 4 E4B baseline results |
| `train/sft/Gemma4_E4B/` | Colab notebook and LoRA SFT trainer for Gemma 4 E4B and E2B |
| `baseline/Gemma4_E2B/outputs/`, `train/sft/Gemma4_E2B/outputs/` | Local, git-ignored Gemma 4 E2B baseline and SFT outputs |
| `requirements.txt` | Dependency versions verified during the pilot |
| `configs/` | Model, data, SFT, DPO, and GRPO configurations |
| `src/data.py` | Data cleaning, grouped splitting, and task construction |
| `src/modeling.py` | Shared model, tokenizer, and adapter loading |
| `src/rewards.py` | Strict JSON validation, metrics, and rewards |
| `scripts/prepare_data.py` | Generate splits and data reports |
| `scripts/train_sft.py` | SFT entry point |
| `scripts/build_preferences.py` | Generate, score, and save preference pairs |
| `scripts/train_dpo.py` | DPO entry point |
| `scripts/train_grpo.py` | GRPO entry point |
| `scripts/evaluate.py` | Shared evaluation entry point |
| `scripts/report.py` | Summaries and visualizations |
| `tests/` | Critical correctness checks, including data leakage and reward edge cases |
| `data/` | Raw data, split manifests, and processed data |
| `outputs/` | Checkpoints, configuration copies, logs, and individual predictions |
| `reports/` | Data statistics and experiment reports |

Track code, configurations, and small split manifests in Git. Exclude model weights, caches, and large generated datasets through `.gitignore`, and record recoverable storage locations.

## 7. Next steps

First complete stages 0 and 1: **Confirm training hardware → Set up the environment → Inspect Bitext → Finalize labels and prompts → Generate fixed data splits**. Then complete the evaluator before starting training.

Outstanding information: GPU resources and budget, the exact Gemma checkpoint and its compatibility, and data counts after cleaning. Do not set training completion dates or promise performance gains based on these unresolved items.

## 8. Implementation references

Use these sources to check model and training interfaces, following the pinned versions during implementation:

- [Bitext dataset documentation](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- [xLAM dataset documentation](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
- [GPT-2 documentation and context configuration](https://huggingface.co/docs/transformers/model_doc/gpt2)
- [Gemma 4 E4B model page](https://huggingface.co/google/gemma-4-E4B-it)
- [Gemma 4 E2B model page](https://huggingface.co/google/gemma-4-E2B-it)
- [Qwen2.5-0.5B-Instruct model page](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [TRL SFTTrainer: completion loss and PEFT](https://huggingface.co/docs/trl/en/sft_trainer)
- [TRL DPOTrainer: preference data and reference policy](https://huggingface.co/docs/trl/en/dpo_trainer)
- [TRL GRPOTrainer: generation groups, rule-based rewards, and KL configuration](https://huggingface.co/docs/trl/en/grpo_trainer)
