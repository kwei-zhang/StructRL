# Results for Gemma 4 E4B: zero-shot baseline and full LoRA SFT

Both runs evaluate `google/gemma-4-E4B-it` at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` in bfloat16 on a Colab NVIDIA L4. Evaluation uses the fixed 2,687-example validation split. Decoding is greedy with a 64-token budget, and outputs are scored strictly, with no JSON repair. Both runs use the same prompts, the same decoding, and the same scorer.

| Metric | Zero-shot baseline | LoRA SFT, full, 1 epoch | Delta (pp) |
| --- | --- | --- | --- |
| JSON valid | 100.00% | 100.00% | +0.00 |
| Schema compliant | 99.93% | 100.00% | +0.07 |
| Category correct | 91.70% | 99.89% | +8.19 |
| Intent correct | 87.23% | 99.89% | +12.65 |
| All correct | 85.37% (2,294) | 99.89% (2,684) | +14.51 |
| Mean reward | 0.9261 | 0.9992 | +0.0731 |
| Generation time | 385 s | 613 s | |

SFT fixed 391 of the baseline's errors and introduced one new error.

## Runs

| Folder | Run |
| --- | --- |
| [baseline/](baseline/) | Zero-shot with the chat template and `enable_thinking=False`. It has 391 wrong labels and 2 schema violations, both an intent paired with the wrong category. The most frequent confusions are `delivery_period`→`track_order` (69), errors on `delivery_options` (41), `set_up_shipping_address`→`change_shipping_address` (35), and `complaint`→`contact_customer_service` (31). |
| [sft_full_1ep/](sft_full_1ep/) | LoRA SFT on all 12,869 SFT-split examples for 1 epoch. See the training setup below. Training took 3,500 s; the final train loss was 0.0024. |
| [sft_sanity/](sft_sanity/) | A sanity check: 32 SFT examples, 30 updates, scored on those same 32 examples. All-correct rose from 84.38% to 100%. |

The SFT training setup:
- LoRA r=8, alpha=16, dropout 0.05, applied to the text decoder's attention and MLP projections.
- 17.4M trainable parameters, 0.219% of the model.
- Learning rate 1e-4 with a cosine schedule and 5% warmup.
- Effective batch 16, run as 4x4 with gradient checkpointing.
- 805 updates in total.
- Peak GPU memory was 16.0 GiB.

The 256-example validation subset used to select the epoch scored 100%. With one epoch, there was only one epoch to choose from.

The SFT model's 3 remaining errors:
- "where do I check my last purchase estimated time of arrival?": the target is `ORDER/track_order`; the model predicted `DELIVERY/delivery_period`.
- "i dont know how i can check the eta of my last delivery": the target is `ORDER/track_order`; the model predicted `DELIVERY/delivery_period`.
- "i have to find the biol #12588 how to do it": the target is `INVOICE/check_invoice`; the model predicted `ORDER/track_order`.

The first two are the baseline's most frequent confusion, in the opposite direction.

## Files

| File | Contents |
| --- | --- |
| `metrics.json`, `predictions.jsonl` | Validation metrics, and the raw output and scores for each of the 2,687 examples |
| `run_config.json` (baseline), `eval_run_config.json` (SFT) | Evaluation configuration; the SFT version also records the adapter config and the SHA-256 of the adapter files |
| `environment.json` | Package versions and GPU for each session |
| `train_run_config.json` | SFT training configuration, including the source IDs of the training examples |
| `training_history.json`, `summary.json` | Training metrics for each epoch, and the selected epoch with full-validation metrics |
| `adapter_config.json` | The PEFT config of the trained adapter, without weights |
| `notebook.ipynb` | The executed SFT Colab notebook with all printed outputs |

Notes:
- The executed SFT notebook comes from the Colab copy. Its headings still say "Pilot", and its comparison column is labeled "SFT pilot". The run itself is full mode with `epochs=1`, as recorded in `train_run_config.json`.
- The Drive folder is `gemma4_e4b_sft_full`.
- The executed baseline notebook was not archived.

Model weights are not committed, following the repository's `.gitignore`. The adapter is in the git-ignored folder `train/sft/Gemma4_E4B/outputs/gemma4_e4b_sft_full/best_adapter/`. Its hash is recorded in `sft_full_1ep/eval_run_config.json`.
