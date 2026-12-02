"""Regenerate the GPT-2 Colab notebooks in this folder: python zishi/make_notebooks.py zishi/Colab_PPO_GPT2_MASSIVE.ipynb ppo massive

Arguments: output path, method (dpo or ppo), task (bitext or massive)."""
import json, sys

METHOD, TASK = sys.argv[2], sys.argv[3]
NAME = METHOD.upper()
MASSIVE = TASK == "massive"
cells = []
def md(text): cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})
def code(text): cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                              "source": text.strip("\n").splitlines(keepends=True)})

if MASSIVE:
    title = f"GPT-2 {NAME} on MASSIVE (from the Bitext SFT adapter, Colab)"
    task_text = ("The **GPT-2 Bitext LoRA SFT adapter** is trained further with "
                 f"{NAME} on **MASSIVE** (en-US: 18 scenarios as `category`, 60 intents as `intent`), exactly as the "
                 "Gemma MASSIVE runs: the same prompt format and strict scorer, the shared 11,473-message `train` pool "
                 "(no gold answers are used for training), and the 2,033 `dev` messages for evaluation. The SFT adapter "
                 "is scored on dev first; that run is the reference for the fixed / regressed comparison.")
    pool = "the MASSIVE `train` pool (11,473 messages)"
    steps = "11,473 messages give 1,434 steps"
    report = "RESULTS_GPT2_massive_<sft run>.md"
else:
    title = f"GPT-2 {NAME} on Bitext Medium (Colab)"
    task_text = (f"Starts from a **GPT-2 LoRA SFT adapter** on Bitext and trains it further with {NAME}. Every result "
                 "uses the 2,687 Bitext validation messages, greedy decoding, at most 64 new tokens, and the strict "
                 "scorer, so it sits next to the other Bitext runs in the README.")
    pool = {"dpo": "every distinct message in the `preference` split", "ppo": "the 3,871 `rl` messages"}[METHOD]
    steps = "3,871 messages give 483 steps"
    report = "RESULTS_GPT2_bitext_<sft run>.md"

method_text = {
    "dpo": f"""**DPO** (`zishi/gpt2_rl.run_dpo`): the frozen SFT adapter samples 8 answers for {pool} (temperature 1, the same sampler as PPO). Each answer is scored with the strict reward; the best and the worst distinct answers become a (chosen, rejected) pair, and messages whose answers all score the same are dropped. DPO then trains a copy of the SFT adapter against the frozen SFT adapter (`utils/dpo_utils.train_dpo`). The last epoch is kept.""",
    "ppo": f"""**PPO** (`zishi/gpt2_rl.run_ppo`): Yueheng's GPT-2 PPO (`yuehengshi/ppo_utils.py`, whose GAE, value head, and targets come from `utils/gemma_rl.py`). Each step samples 8 answers for each of 8 messages from {pool} with the current policy, scores them with the strict reward, and makes 2 clipped updates with a learned value head (the first 20 steps train only the value head). A per-token KL penalty keeps the policy near the frozen SFT adapter; {steps}. {"The checkpoint with the best dev[:256] score is kept, as in the Gemma GRPO and PPO runs." if MASSIVE else "The final checkpoint is kept."}""",
}[METHOD]

sft_text = (
    "**SFT starting point.** `SFT_MODE = \"full\"` (12,869 Bitext rows, about 99% on Bitext) matches the Gemma MASSIVE runs, which all start from the full Bitext SFT adapter; `\"pilot\"` (1,080 rows) is the weaker adapter of the GPT-2 Bitext pilots. "
    if MASSIVE else
    "**SFT starting point.** `SFT_MODE = \"pilot\"` (1,080 rows, 3 epochs: 53.4% all correct locally) leaves room to improve and is the adapter the earlier GPT-2 DPO and GRPO pilots used. `\"full\"` (12,869 rows) reaches about 99% and leaves almost nothing to fix. ")

md(f"""
# {title}

{task_text}

{method_text}

{sft_text}If `outputs/gpt2/sft/gpt2_sft_medium_<mode>/` already holds a finished GPT-2 SFT run on Drive it is reused (all GPT-2 notebooks share it); otherwise this notebook trains it first with the `train/sft/GPT2` settings (a few minutes for the pilot on a GPU, longer for the full split).

**Runtime:** any Colab GPU, including a **T4**: GPT-2 (124M) trains in float32, so bfloat16 support does not matter. Every stage resumes after a disconnect: reconnect and **Run all**; finished stages are skipped{"" if METHOD == "dpo" else ", and PPO continues from its last checkpoint (every 25 steps)"}.

**Results** stay on Drive under `MyDrive/StructRL_colab/outputs/gpt2/` and are not committed: each run folder holds `run_config.json`, the training log, the adapter, `eval/predictions.jsonl`, `eval/baseline.csv`, and `summary.json` (with fixed / regressed rows against the SFT adapter and a sign test). Step 6 writes `{report}` there, with every finished DPO and PPO run of this task from the same SFT adapter, for the project docs.

**Code:** upload the project folder to `MyDrive/StructRL_colab/StructRL` (it needs `zishi/`, `utils/`, `yuehengshi/__init__.py`, `yuehengshi/grpo_utils.py`, `yuehengshi/ppo_utils.py`, `yuehengshi/hard_task.py`, and `data/splits/`), or set `CODE_SOURCE = "github"` with a `GITHUB_TOKEN` Colab secret.
""")

md("## 1. Settings and Google Drive")
if METHOD == "dpo":
    settings = f'''# DPO (zishi/gpt2_rl.DPOConfig)
MAX_PROMPTS = None         # None: {"all 11,473 train messages" if MASSIVE else "every distinct `preference` message"}; an int: {"that prefix" if MASSIVE else "an intent-stratified subset"}
NUM_CANDIDATES = 8         # samples per message
TEMPERATURE = 1.0
BETA = 0.1
LEARNING_RATE = {"1e-5" if MASSIVE else "5e-6"}       # {"the Gemma MASSIVE DPO rate" if MASSIVE else "the best rate of the earlier GPT-2 DPO pilot; 2e-5 hurt there"}
EPOCHS = {2 if MASSIVE else 1}
BATCH_SIZE = 4             # pairs per micro-batch (MASSIVE prompts are long; 4 fits a T4)
GRAD_ACCUM = {4 if MASSIVE else 1}             # micro-batches per optimizer step{" (16 pairs per step, as the Gemma MASSIVE DPO)" if MASSIVE else ""}'''
else:
    settings = f'''# PPO (zishi/gpt2_rl.PPOConfig); the other PPO settings are Yueheng's GPT-2 / Kaiwei's Gemma defaults
MAX_PROMPTS = None         # None: {"all 11,473 train messages -> 1,434 steps" if MASSIVE else "all 3,871 `rl` messages -> 483 steps"}; an int: fewer
PROMPTS_PER_STEP = 8
GROUP_SIZE = 8             # samples per message
LEARNING_RATE = 1e-5       # policy (LoRA){"; the Gemma MASSIVE rate" if MASSIVE else "; the GPT-2 pilots found 2e-5 too high for GRPO and DPO"}
KL_COEF = {"0.05" if MASSIVE else "0.01"}            # per-token KL penalty against the SFT adapter{" (Gemma MASSIVE PPO)" if MASSIVE else " (Yueheng's GPT-2 PPO)"}
PPO_EPOCHS = 2             # clipped updates per rollout batch
CRITIC_WARMUP_STEPS = 20   # value head only at first
EVAL_EVERY = {100 if MASSIVE else 50}           # greedy eval on {"dev[:256]; the best step is kept" if MASSIVE else "val[:256] (monitoring only)"}
SAVE_EVERY = 25            # checkpoint to Drive
RUN_SMOKE_TEST = True      # 4 steps on 16 messages in their own folder before the real run'''
code(f'''
from pathlib import Path
from google.colab import drive

TASK = "{TASK}"
SFT_MODE = "{"full" if MASSIVE else "pilot"}"          # GPT-2 Bitext SFT starting point: "pilot" (1,080 rows) or "full" (12,869 rows)
CODE_SOURCE = "drive"      # "drive": MyDrive/StructRL_colab/StructRL; "github": clone BRANCH with GITHUB_TOKEN
BRANCH = "zishi_train_gpt2_massive_dpo_ppo"

{settings}

drive.mount("/content/drive")
DRIVE_ROOT = Path("/content/drive/MyDrive/StructRL_colab")
SAMPLE_DIR = DRIVE_ROOT / "samples/gpt2_bitext_10pct"   # the Bitext validation sample shared by all notebooks
MASSIVE_SAMPLES = DRIVE_ROOT / "outputs/massive/samples" # the MASSIVE dev sample shared with the Gemma notebooks
OUT_ROOT = DRIVE_ROOT / "outputs/gpt2"
SFT_DIR = OUT_ROOT / "sft" / f"gpt2_sft_medium_{{SFT_MODE}}"
REPO_DIR = Path("/content/StructRL")
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
''')

md("## 2. Get the code")
code('''
import shutil
import subprocess
from google.colab import userdata

token = None
if CODE_SOURCE == "github":
    try:
        token = userdata.get("GITHUB_TOKEN")
    except Exception:
        raise RuntimeError('CODE_SOURCE = "github" needs a GITHUB_TOKEN Colab secret')

if token:
    url = f"https://x-access-token:{token}@github.com/kwei-zhang/StructRL.git"
    if (REPO_DIR / ".git").exists():
        subprocess.run(["git", "-C", str(REPO_DIR), "fetch", "--depth", "1", url, BRANCH], check=True)
        subprocess.run(["git", "-C", str(REPO_DIR), "checkout", "-B", BRANCH, "FETCH_HEAD"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, url, str(REPO_DIR)], check=True)
        subprocess.run(["git", "-C", str(REPO_DIR), "remote", "set-url", "origin",
                        "https://github.com/kwei-zhang/StructRL.git"], check=True)
else:
    if not (DRIVE_ROOT / "StructRL" / "zishi" / "gpt2_rl.py").exists():
        raise FileNotFoundError(f"Upload the project folder to {DRIVE_ROOT / 'StructRL'} (see the note at the top)")
    shutil.copytree(DRIVE_ROOT / "StructRL", REPO_DIR, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(".venv", ".cache", "outputs", ".git"))
%cd {REPO_DIR}
!git log -1 --oneline 2>/dev/null || echo "Copied from Drive (no git history)"
''')

md("""
## 3. Install packages

GPT-2 runs in float32 on any GPU. Without a GPU everything still runs, but very slowly.
""")
code('''
!pip install -q -U "transformers>=4.51,<6" "peft>=0.14" accelerate huggingface_hub
import torch, transformers, peft
print("transformers", transformers.__version__, "| peft", peft.__version__, "| torch", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (switch the runtime to a GPU)")
''')

md(f"""
## 4. Data and the SFT adapter

Rebuilds (or verifies) the fixed Bitext validation sample and the leak-free Bitext splits from the pinned CSV, then finds or trains the GPT-2 Bitext SFT run.{" It then loads MASSIVE (the `train` pool and the `dev` split, both checked against `data/splits/massive_en_v1/manifest.json`) and scores the SFT adapter on dev once: that is the starting point and the reference for every comparison." if MASSIVE else " Its validation predictions are the reference for the fixed / regressed comparison."}
""")
code(f'''
import gc
import json
from dataclasses import replace
from zishi import gpt2_rl as g

bundle, CSV_PATH = g.load_data(SAMPLE_DIR)
sft_summary = g.ensure_sft(SFT_DIR, SFT_MODE, SAMPLE_DIR, CSV_PATH)
sft_metrics = json.loads((SFT_DIR / "metrics.json").read_text())
print(f"SFT ({{SFT_DIR.name}}) on Bitext validation: all correct {{sft_metrics['rates']['all_correct']:.2%}}")
{"task = g.massive_task(SFT_DIR, OUT_ROOT, MASSIVE_SAMPLES)" if MASSIVE else "task = g.bitext_task(bundle, SFT_DIR)"}
reference = g.ensure_reference(task, SFT_DIR)
print(f"Starting point on {{task.eval_split}} ({{len(task.eval_samples)}} messages): all correct "
      f"{{reference['rates']['all_correct']:.2%}} | schema {{reference['rates']['schema_compliant']:.2%}} | "
      f"category {{reference['rates']['category_correct']:.2%}} | intent {{reference['rates']['intent_correct']:.2%}}")

def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
free_memory()
''')

if METHOD == "dpo":
    md("""
## 5. DPO

Candidates are sampled in batches and saved after each batch, so a disconnect loses at most one batch. Pair statistics (retention, prompts dropped because all answers were identical or tied, the candidates' mean reward) print before training. Training restarts from the SFT adapter if interrupted. The adapter is then evaluated on the full evaluation set and compared row by row with the SFT adapter.
""")
    code('''
dpo_config = g.DPOConfig(max_prompts=MAX_PROMPTS, num_candidates=NUM_CANDIDATES, temperature=TEMPERATURE,
                         beta=BETA, learning_rate=LEARNING_RATE, epochs=EPOCHS, batch_size=BATCH_SIZE,
                         grad_accum_steps=GRAD_ACCUM)
DPO_DIR = g.run_dpo(dpo_config, SFT_DIR, OUT_ROOT, task)
print("Run folder:", DPO_DIR)
free_memory()
''')
else:
    md(f"""
## 5. PPO

The smoke test runs 4 steps on 16 messages in its own folder (`ppo_smoke/`) to check memory and the loop. The real run logs every 5 steps: mean reward, all-correct and schema rates of the rollouts, the share of message groups whose 8 answers differ in reward (only those carry a learning signal), KL to the SFT adapter, the clip fraction, and the critic's explained variance. Checkpoints go to Drive every `SAVE_EVERY` steps; rerunning this cell resumes from the last one. At the end the {"best" if MASSIVE else "final"} adapter is evaluated on the full evaluation set and compared row by row with the SFT adapter.
""")
    code('''
ppo_config = g.PPOConfig(max_prompts=MAX_PROMPTS, prompts_per_step=PROMPTS_PER_STEP, group_size=GROUP_SIZE,
                         learning_rate=LEARNING_RATE, kl_coef=KL_COEF, ppo_epochs=PPO_EPOCHS,
                         critic_warmup_steps=CRITIC_WARMUP_STEPS, eval_every=EVAL_EVERY, save_every=SAVE_EVERY)
if RUN_SMOKE_TEST:
    smoke = replace(ppo_config, max_prompts=16, max_steps=4, prompts_per_step=4, critic_warmup_steps=2,
                    eval_every=2, save_every=2, val_subset_size=16)
    g.run_ppo(smoke, SFT_DIR, OUT_ROOT, task, full_eval=False, method="ppo_smoke")
    free_memory()
PPO_DIR = g.run_ppo(ppo_config, SFT_DIR, OUT_ROOT, task)
print("Run folder:", PPO_DIR)
free_memory()
''')
    md("### Training curves")
    code('''
import matplotlib.pyplot as plt

log = json.loads((PPO_DIR / "train_log.json").read_text())
steps, evals = log["steps"], log["subset_evals"]
panels = [("mean_reward", "rollout reward"), ("sample_all_correct", "rollout all correct"),
          ("groups_with_signal", "groups with a reward spread"), ("kl", "KL to SFT"),
          ("explained_variance", "critic explained variance")]
fig, axes = plt.subplots(1, len(panels) + 1, figsize=(4 * (len(panels) + 1), 3))
for axis, (key, title) in zip(axes, panels):
    axis.plot([s["step"] for s in steps], [s[key] for s in steps], linewidth=1)
    axis.set_title(title); axis.set_xlabel("step")
axes[-1].plot([e["step"] for e in evals], [100 * e["all_correct"] for e in evals], marker="o")
axes[-1].set_title(f"{task.eval_split}[:256] all correct (%)"); axes[-1].set_xlabel("step")
plt.tight_layout(); plt.show()
''')

md(f"""
## 6. Results

The SFT adapter and every finished DPO and PPO run of this task from it, on the full evaluation set. The same table, with the sign test and mean reward, is written to `outputs/gpt2/{report}` (plus a `.json` copy) on Drive for the project docs.
""")
code('''
runs = g.finished_runs(OUT_ROOT, task, SFT_DIR)
g.print_table(runs)
g.write_report(runs, OUT_ROOT / f"RESULTS_GPT2_{task.name}_{SFT_DIR.name}.md", task, SFT_DIR)
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
    f.write("\n")
