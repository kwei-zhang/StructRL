"""Compare MASSIVE dev runs row by row, in the format of Kaiwei's RESULTS_MASSIVE_*.md tables.

Each argument is name=run_dir, where run_dir/dev/predictions.jsonl holds one scored prediction per dev
message (written by train_sft_massive.py, train_rl_massive.py and probe_massive_start.py). The first run is
the starting point: every other run gets fixed / regressed rows and a two-sided sign test against it, and
every later pair is compared too. Prints Markdown.

    .venv/bin/python yuehengshi/analyze_massive.py warmup=yuehengshi/outputs/gpt2_sft_massive_warmup10 \
        sftctrl=yuehengshi/outputs/gpt2_sftctrl_massive_warmup10 grpo=yuehengshi/outputs/gpt2_grpo_massive_warmup10
"""

from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
import sys

METRICS = ("schema_compliant", "category_correct", "intent_correct", "all_correct")


def load(run_dir):
    path = Path(run_dir) / "dev" / "predictions.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    return {row["source_id"]: row for row in rows}


def sign_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(x, y):
    """Rows y gets right and x gets wrong (fixed), and the reverse (regressed)."""
    common = x.keys() & y.keys()
    fixed = sum(y[k]["all_correct"] and not x[k]["all_correct"] for k in common)
    regressed = sum(x[k]["all_correct"] and not y[k]["all_correct"] for k in common)
    return fixed, regressed, sign_p(fixed, regressed)


def main(args):
    runs = {}
    for arg in args:
        name, _, run_dir = arg.partition("=")
        if not (Path(run_dir) / "dev" / "predictions.jsonl").exists():
            print(f"(skipping {name}: no dev predictions in {run_dir})")
            continue
        runs[name] = load(run_dir)
    if not runs:
        raise SystemExit("no runs with dev predictions")
    names = list(runs)
    start = names[0]

    print("| Run | Rows | Schema | Category | Intent | All correct | Mean reward | Wrong label | Schema violation |"
          " Invalid JSON |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in names:
        rows = list(runs[name].values())
        n = len(rows)
        rate = lambda key: 100 * sum(bool(r[key]) for r in rows) / n
        failures = Counter(r.get("failure_reason") for r in rows)
        reward = sum(r["reward"] for r in rows) / n
        print(f"| {name} | {n} | " + " | ".join(f"{rate(k):.2f}%" for k in METRICS)
              + f" | {reward:.3f} | {failures['wrong_label']} | {failures['schema_violation']} |"
              f" {failures['invalid_json']} |")

    print("\nPaired on all-correct (fixed / regressed, two-sided sign test):\n")
    print("| Comparison | Fixed | Regressed | p |")
    print("|---|---|---|---|")
    pairs = [(start, name) for name in names[1:]] + [(a, b) for a, b in combinations(names[1:], 2)]
    for a, b in pairs:
        fixed, regressed, p = paired(runs[a], runs[b])
        print(f"| {b} vs {a} | {fixed} | {regressed} | {p:.2g} |")


if __name__ == "__main__":
    main(sys.argv[1:])
