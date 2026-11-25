"""Report figures and the main results table for Hard v2 (test split).

Reads summaries under yuehengshi/outputs/ and writes PNGs plus main_results.md to yuehengshi/figures/.
Runs with missing seeds are skipped, so the script can be rerun as more runs finish.

    .venv/bin/python yuehengshi/make_figures.py
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FIG = HERE / "figures"
SETS = ("A_seenkeys_seentpl", "B_seenkeys_unseentpl", "C_heldoutkeys_seentpl", "D_heldoutkeys_unseentpl")
SET_LABELS = ("A\nseen keys\nseen wording", "B\nseen keys\nunseen wording",
              "C\nheld-out keys\nseen wording", "D\nheld-out keys\nunseen wording")

# Categorical slots 1-4 of the validated default palette, fixed per method.
COLORS = {"SFT": "#2a78d6", "SFT control": "#eb6834", "DPO + NLL": "#1baf7a", "GRPO": "#eda100"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"

MODELS = {
    "GPT-2 (124M)": {
        "SFT": ["gpt2_sft_hardv2_full"],
        "SFT control": ["gpt2_sftctrl_hardv2_randomkeys_lr5e-5", "gpt2_sftctrl_hardv2_randomkeys_lr5e-5_s43",
                        "gpt2_sftctrl_hardv2_randomkeys_lr5e-5_s44"],
        "DPO + NLL": ["gpt2_dpo_hardv2_randomkeys_nll_b0.5"],
        "GRPO": ["gpt2_grpo_hardv2_randomkeys_lr5e-5", "gpt2_grpo_hardv2_randomkeys_lr5e-5_s43",
                 "gpt2_grpo_hardv2_randomkeys_lr5e-5_s44"],
    },
    "Qwen2.5-0.5B-Instruct": {
        "SFT": ["colab_qwen_hardv2/qwen0.5b_sft_hardv2_pilot"],
        "SFT control": ["colab_qwen_hardv2/qwen0.5b_sftctrl_hardv2_randomkeys_lr5e-5"],
        "DPO + NLL": ["colab_qwen_hardv2/qwen0.5b_dpo_hardv2_randomkeys_nll_b0.5"],
        "GRPO": ["colab_qwen_hardv2/qwen0.5b_grpo_hardv2_randomkeys_lr5e-5"],
    },
}
GRPO_LOGS = {"GPT-2": "gpt2_grpo_hardv2_randomkeys_lr5e-5", "Qwen": "colab_qwen_hardv2/qwen0.5b_grpo_hardv2_randomkeys_lr5e-5"}


def test_scores(run):
    path = OUT / run / "test" / "summary.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    out = []
    for s in SETS:
        m = data.get(s) or data.get("results", {}).get(s)
        out.append(100 * m.get("rates", m)["all_correct"])
    return out


def collect():
    table = {}
    for model, methods in MODELS.items():
        for method, runs in methods.items():
            scores = [x for x in (test_scores(r) for r in runs) if x]
            if not scores:
                continue
            mean = [statistics.mean(col) for col in zip(*scores)]
            sd = [statistics.stdev(col) if len(scores) > 1 else 0.0 for col in zip(*scores)]
            table[(model, method)] = (mean, sd, len(scores))
    return table


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main_figure(table):
    methods = list(COLORS)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    width = 0.19
    for ax, model in zip(axes, MODELS):
        style(ax)
        for j, method in enumerate(methods):
            if (model, method) not in table:
                continue
            mean, sd, n = table[(model, method)]
            xs = [i + (j - 1.5) * (width + 0.01) for i in range(len(SETS))]
            ax.bar(xs, mean, width, color=COLORS[method], label=method if model == "GPT-2 (124M)" else None,
                   edgecolor="white", linewidth=1)
            if n > 1:
                ax.errorbar(xs, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
            for x, v, e in zip(xs, mean, sd):
                ax.text(x, v + e + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(range(len(SETS)), SET_LABELS)
        ax.set_ylim(0, 108)
        ax.set_title(model, fontsize=10, color=INK, loc="left")
    axes[0].set_ylabel("Test all-correct (%)", color=INK, fontsize=9)
    fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.04, "SFT = start model (GPT-2: full SFT; Qwen: 1,080-row pilot). SFT control, DPO + NLL and GRPO "
             "train on the same 3,871 random-key rows at matched settings.\nError bars: sd over training seeds "
             "where there are 3 (GPT-2 SFT control and GRPO).", ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "main_results.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def grpo_curves():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    panels = (("sample_all_correct", "Samples fully correct (%)"),
              ("groups_with_signal", "Groups with reward variance (%)"))
    colors = {"GPT-2": "#2a78d6", "Qwen": "#eb6834"}
    for ax, (key, title) in zip(axes, panels):
        style(ax)
        for name, run in GRPO_LOGS.items():
            path = OUT / run / "train_log.json"
            if not path.exists():
                continue
            steps = json.loads(path.read_text())["steps"]
            xs = [s["step"] for s in steps]
            ys = [100 * s[key] for s in steps]
            k = 15  # moving average over 15 steps (each step has 8 prompts)
            smooth = [statistics.mean(ys[max(0, i - k + 1): i + 1]) for i in range(len(ys))]
            ax.plot(xs, smooth, color=colors[name], linewidth=2, label=name)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("GRPO step (lr 5e-5, seed 42)", color=INK, fontsize=8.5)
        ax.set_ylim(0, 105)
        ax.set_xlim(0, 490)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.text(0.5, -0.06, "15-step moving average. A group (8 samples of one prompt) gives a gradient only if its "
             "rewards differ.", ha="center", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(FIG / "grpo_training_signal.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def markdown(table):
    lines = ["| Model | Method | Seeds | A | B | C | D |", "|---|---|---|---|---|---|---|"]
    for (model, method), (mean, sd, n) in table.items():
        cells = [f"{m:.1f} ± {s:.1f}" if n > 1 else f"{m:.1f}" for m, s in zip(mean, sd)]
        lines.append(f"| {model} | {method} | {n} | " + " | ".join(cells) + " |")
    (FIG / "main_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    table = collect()
    main_figure(table)
    grpo_curves()
    markdown(table)
