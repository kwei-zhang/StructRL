# GPT-2 SFT control, DPO and PPO on massive_dev

Written 2026-12-07 by `zishi.gpt2_rl.write_report`. All runs start from the GPT-2 LoRA SFT adapter `gpt2_sft_medium_pilot_massive_n1080` and are scored on 2,033 `massive_dev` messages with greedy decoding, at most 64 new tokens, and the strict scorer. DPO and PPO: the MASSIVE `train` pool without the 1,080 MASSIVE SFT messages (10,393 left). The SFT control trains on the gold answers of that pool; DPO and PPO use only the strict reward. One training seed (42), so the numbers are preliminary.

| Run | JSON valid | Schema | Category | Intent | All correct | Δ all correct vs SFT | Fixed / regressed | Sign test p | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFT adapter | 99.95% | 97.00% | 68.42% | 48.35% | 48.30% | — | — | — | 0.699 |
| SFT control: gpt2_sft_medium_pilot_massive_n1080_ctrl_lr0.0002_1ep | 100.00% | 99.41% | 85.98% | 73.59% | 73.59% | +25.28 | 561 / 47 | 8.9e-113 | 0.856 |
| DPO: gpt2_dpo_b0.1_lr1e-05_2ep | 99.85% | 0.79% | 55.78% | 0.79% | 0.79% | -47.52 | 1 / 967 | 7.8e-289 | 0.107 |
| PPO: gpt2_ppo_p8_g8_kl0.05_lr1e-05 | 100.00% | 99.41% | 78.21% | 62.86% | 62.81% | +14.51 | 336 / 41 | 9.9e-59 | 0.792 |

Fixed and regressed count messages whose `all_correct` changed against the SFT adapter; the sign test is two-sided on those rows. Each run folder holds `run_config.json`, the training log, the adapter, `eval/predictions.jsonl`, `eval/baseline.csv`, and `summary.json`.
