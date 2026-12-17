# GPT-2 SFT control, DPO and PPO on massive_dev

Written 2026-12-17 by `zishi.gpt2_rl.write_report`. All runs start from the GPT-2 LoRA SFT adapter `gpt2_sft_medium_full_massive_pi10` and are scored on 2,033 `massive_dev` messages with greedy decoding, at most 64 new tokens, and the strict scorer. DPO, PPO and the SFT control: the MASSIVE `train` pool without the 594 warm-up SFT messages and messages with the same text (10,875 of 11,473 left). The SFT control trains on the gold answers of that pool; DPO and PPO use only the strict reward. One training seed (42), so the numbers are preliminary.

| Run | JSON valid | Schema | Category | Intent | All correct | Δ all correct vs SFT | Fixed / regressed | Sign test p | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFT adapter | 99.90% | 94.59% | 62.08% | 38.22% | 37.88% | — | — | — | 0.636 |
| SFT control: gpt2_sft_medium_full_massive_pi10_ctrl_lr0.0002_1ep | 100.00% | 99.51% | 85.98% | 75.01% | 75.01% | +37.14 | 802 / 47 | 2.7e-178 | 0.861 |
| SFT control: gpt2_sft_medium_full_massive_pi10_ctrl_lr1e-05_1ep | 99.95% | 97.98% | 71.62% | 49.19% | 49.19% | +11.31 | 340 / 110 | 2.2e-28 | 0.717 |
| DPO: gpt2_dpo_b0.1_lr1e-05_2ep | 99.61% | 5.51% | 42.55% | 2.66% | 2.66% | -35.22 | 5 / 721 | 9.5e-207 | 0.136 |
| PPO: gpt2_ppo_p8_g8_kl0.05_lr1e-05 | 99.85% | 99.36% | 79.09% | 60.50% | 60.50% | +22.63 | 515 / 55 | 1.2e-94 | 0.787 |
| PPO: gpt2_ppo_p8_g8_kl0.05_lr1e-05_e1 | 99.95% | 99.02% | 75.70% | 54.94% | 54.94% | +17.07 | 401 / 54 | 1.4e-66 | 0.755 |
| PPO: gpt2_ppo_p8_g8_kl0.05_lr5e-05 | 99.90% | 99.51% | 83.28% | 68.52% | 68.52% | +30.64 | 660 / 37 | 1.4e-148 | 0.830 |
| PPO: gpt2_ppo_p8_g8_kl0.05_lr5e-05_cl1 | 99.85% | 99.36% | 83.28% | 68.67% | 68.67% | +30.79 | 671 / 45 | 3.7e-144 | 0.830 |
| PPO: gpt2_ppo_p8_g8_kl0.05_lr5e-05_clora | 100.00% | 99.70% | 84.11% | 71.52% | 71.52% | +33.64 | 725 / 41 | 9.8e-163 | 0.844 |

Fixed and regressed count messages whose `all_correct` changed against the SFT adapter; the sign test is two-sided on those rows. Each run folder holds `run_config.json`, the training log, the adapter, `eval/predictions.jsonl`, `eval/baseline.csv`, and `summary.json`.
