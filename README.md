# StructRL
Evaluating structured instruction following in language models by comparing LoRA-based SFT, DPO, and GRPO across model capabilities and task difficulty, with a focus on valid JSON generation and accurate field classification.

## Experiment notebooks

| Model / Stage | Notebook | Results |
| --- | --- | --- |
| GPT-2 (124M) — Original Baseline | [GPT-2 baseline notebook](baseline/GPT2/run_baseline.ipynb) | [GPT-2 baseline CSV](baseline/GPT2/outputs/gpt2_bitext_10pct/baseline.csv) |
| GPT-2 (124M) — LoRA SFT Pilot | [GPT-2 SFT notebook](sft/GPT2/run_sft.ipynb) | [GPT-2 SFT CSV](sft/GPT2/outputs/gpt2_sft_medium_pilot/baseline.csv) |
| GPT-2 (124M) — DPO Pilot | [GPT-2 DPO notebook](dpo/GPT2/run_dpo.ipynb) | Paired SFT and DPO validation metrics in the final cell |
| Gemma 4 12B (MLX 4-bit, LM Studio) | [Gemma notebook](baseline/Gemma4_12B/LM_Studio_Gemma_12B.ipynb) | [Gemma CSV](baseline/Gemma4_12B/outputs/gemma4_12b_bitext_10pct/baseline.csv) |
