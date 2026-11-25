# MASSIVE en-US

[MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) en-US is the dataset for the RL stage. After Bitext SFT, Gemma 4 E4B and E2B are near the ceiling on Bitext, so they cannot show what DPO or GRPO add. MASSIVE uses the same task as Bitext with a different label list:

- The prompt builder, chat template (thinking disabled), greedy decoding with 64 new tokens, and strict scorer are all unchanged.
- MASSIVE `scenario` (18 labels) fills the `category` key, `intent` (60 labels) fills the `intent` key, and `utt` is the message.
- Every MASSIVE intent belongs to exactly one scenario, so the label mapping has the same shape as in Bitext.

## Data

[utils/massive_utils.py](../../utils/massive_utils.py) downloads the official 1.1 tarball (about 40 MB, hash-checked) into `data/raw/massive/` and reads only `en-US`. The Hugging Face repo only has a loading script, which current `datasets` releases no longer run.

| Partition | Rows | Use |
| --- | --- | --- |
| `dev` | 2,033 | Validation: model selection and all comparisons |
| `test` | 2,974 | Final report only, after the DPO/GRPO settings are frozen |
| `train` | 11,514 | Split into the `sft`, `preference`, and `rl` pools |

- `dev` and `test` are shuffled with seed 42 and checked against [data/splits/massive_en_v1/manifest.json](../../data/splits/massive_en_v1/manifest.json).
- `train` is split by normalized message group, stratified by intent, into `sft`, `preference`, and `rl` pools in a 2:1:1 ratio (`build_pools`). The pools are used as follows:
  - `sft`: the SFT control.
  - `preference`: DPO.
  - `rl`: GRPO.
- Before the split, `build_pools` drops two kinds of train rows: rows whose message also appears in dev or test (33 rows), and message groups whose copies carry different intents. `load_pool(name)` rebuilds a pool and checks it against the manifest.
- The tracked manifest does not contain the pools yet. Regenerate it with `python -m utils.massive_utils`.

## Evaluation

Open [Colab_MASSIVE_Gemma.ipynb](Colab_MASSIVE_Gemma.ipynb) in Colab with an L4 or A100. The first code cell sets `MODEL`, `SPLIT` (keep `dev`), `SFT_RUN` (the Bitext SFT Drive folder, default `sft_full_1ep`), and `BRANCH`. The notebook runs these steps:

1. Prepares the split.
2. Runs a 32-example smoke test.
3. Evaluates the base model.
4. Evaluates the Bitext SFT adapter (`outputs/gemma4_<model>_<SFT_RUN>/best_adapter` on Drive).
5. Compares the two and breaks down the errors.

Outputs go to `MyDrive/StructRL_colab/outputs/massive/`.

To run from the project root on any CUDA machine:

```bash
python -m evaluation.massive.run_massive_eval --model e4b --split dev
```

```bash
python -m evaluation.massive.run_massive_eval --model e4b --split dev --adapter-dir train/sft/Gemma4_E4B/outputs/gemma4_e4b_sft_full/best_adapter --name sft_full_1ep
```

[run_massive_eval.py](run_massive_eval.py) reuses `utils.gemma_baseline` unchanged and resumes from `predictions.jsonl`. By default, outputs go to the git-ignored `evaluation/massive/outputs/`.

No MASSIVE results exist yet.
