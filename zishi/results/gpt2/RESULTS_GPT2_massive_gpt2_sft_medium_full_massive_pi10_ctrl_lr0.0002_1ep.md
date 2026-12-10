# GPT-2 SFT control, DPO and PPO on massive_dev

Written 2026-12-07 by `zishi.gpt2_rl.write_report`. All runs start from the GPT-2 LoRA SFT adapter `gpt2_sft_medium_full_massive_pi10_ctrl_lr0.0002_1ep` and are scored on 2,033 `massive_dev` messages with greedy decoding, at most 64 new tokens, and the strict scorer. DPO, PPO and the SFT control: the MASSIVE `train` pool without the 594 warm-up SFT messages and messages with the same text (10,875 of 11,473 left). The SFT control trains on the gold answers of that pool; DPO and PPO use only the strict reward. One training seed (42), so the numbers are preliminary.

| Run | JSON valid | Schema | Category | Intent | All correct | Δ all correct vs SFT | Fixed / regressed | Sign test p | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFT adapter | 100.00% | 99.51% | 85.98% | 75.01% | 75.01% | — | — | — | 0.861 |
| PPO: gpt2_ppo_p8_g8_kl0.05_lr5e-05 | 100.00% | 99.70% | 86.52% | 79.34% | 79.34% | +4.33 | 157 / 69 | 4.6e-09 | 0.880 |

Fixed and regressed count messages whose `all_correct` changed against the SFT adapter; the sign test is two-sided on those rows. Each run folder holds `run_config.json`, the training log, the adapter, `eval/predictions.jsonl`, `eval/baseline.csv`, and `summary.json`.
