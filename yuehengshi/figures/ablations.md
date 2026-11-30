| Family | Run | Seeds | A | B | C | D |
|---|---|---|---|---|---|---|
| SFT control | SFT, lr 5e-5, 1 epoch (3 seeds) | 3 | 99.1 ± 0.1 | 95.3 ± 1.5 | 74.8 ± 1.5 | 45.2 ± 1.7 |
| SFT control | SFT, lr 5e-5, 2 epochs | 1 | 99.3 | 96.8 | 88.6 | 51.2 |
| SFT control | SFT, lr 1e-4, 1 epoch | 1 | 99.3 | 91.0 | 89.3 | 51.7 |
| SFT control | SFT, lr 2e-4, 1 epoch | 1 | 99.3 | 87.7 | 99.3 | 58.1 |
| DPO + NLL | DPO, on-policy pairs, round 1 | 1 | 99.3 | 99.3 | 59.8 | 55.3 |
| DPO + NLL | DPO, round 2 | 1 | 99.3 | 99.3 | 74.1 | 55.0 |
| DPO + NLL | DPO, round 3 | 1 | 99.5 | 99.5 | 87.2 | 58.6 |
| DPO + NLL | DPO, round 4 | 1 | 99.4 | 99.4 | 94.2 | 54.4 |
| GRPO | Online RFT, correct samples only (2 seeds) | 2 | 99.6 ± 0.0 | 99.5 ± 0.0 | 98.8 ± 0.0 | 75.3 ± 2.9 |
| GRPO | GRPO, binary reward (2 seeds) | 2 | 99.5 ± 0.2 | 99.5 ± 0.2 | 99.4 ± 0.1 | 68.2 ± 7.3 |
| GRPO | GRPO, shaped reward (3 seeds) | 3 | 99.5 ± 0.1 | 99.5 ± 0.1 | 99.5 ± 0.0 | 74.2 ± 4.9 |
| GRPO | PPO, learned value head (1 seed) | 1 | 99.1 | 99.1 | 99.2 | 85.5 |
