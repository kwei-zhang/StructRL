"""Hard difficulty: per-example nested output structure described in natural language.

Each example gets a deterministic structure spec (outer key, category alias, intent alias)
and a wording template. The model must read the instruction to know which keys to emit,
so a single memorized template cannot solve the task. Wording templates are split into
"seen" (training and seen-template evaluation) and "unseen" (evaluation only).
"""

import json
import random

from utils.baseline_utils import METRICS, reject_constant, unique_object

HARD_PROTOCOL_VERSION = "bitext-hard-zero-shot-v1"

OUTER_KEYS = ("classification", "result", "ticket", "prediction")
CATEGORY_ALIASES = ("topic", "department", "group", "area")
INTENT_ALIASES = ("action", "request", "label", "need")

SEEN_TEMPLATES = (
    'Return only one JSON object. It must have a single top-level key "{outer}" whose value is an '
    'object with exactly two keys: "{ck}" holding the category and "{ik}" holding the intent.',
    'Respond with JSON only. Wrap the answer in an object under the key "{outer}". Inside it, use '
    '"{ck}" for the category label and "{ik}" for the intent label. Use no other keys.',
    'Output exactly one JSON object whose only top-level field is "{outer}". That field contains the '
    'category under the name "{ck}" and the intent under the name "{ik}".',
)
UNSEEN_TEMPLATES = (
    'Format: a JSON object with one key, "{outer}", mapping to an object where the intent goes in '
    '"{ik}" and the category goes in "{ck}". Nothing else.',
    'Give your answer as strict JSON. Nest two string fields inside "{outer}": "{ck}" (the category) '
    'and "{ik}" (the intent).',
)


def assign_spec(source_id, seed=42, unseen=False):
    """Deterministic structure + template choice per source message."""
    rng = random.Random(f"hard-{seed}-{source_id}")
    spec = {
        "outer": rng.choice(OUTER_KEYS),
        "ck": rng.choice(CATEGORY_ALIASES),
        "ik": rng.choice(INTENT_ALIASES),
    }
    seen_index = rng.randrange(len(SEEN_TEMPLATES))
    unseen_index = rng.randrange(len(UNSEEN_TEMPLATES))
    spec["template"] = f"unseen{unseen_index}" if unseen else f"seen{seen_index}"
    return spec


def template_text(spec):
    kind, index = spec["template"][:-1], int(spec["template"][-1])
    templates = UNSEEN_TEMPLATES if kind == "unseen" else SEEN_TEMPLATES
    return templates[index].format(**spec)


def build_hard_prompt(message, taxonomy, spec):
    labels = "\n".join(f"{category}: {', '.join(intents)}" for category, intents in taxonomy.items())
    return (
        "Classify the customer message. "
        + template_text(spec)
        + " Both values must be strings. Use the labels below and the category corresponding to the "
        "chosen intent. Do not include explanations or Markdown.\n\n"
        f"Allowed labels (category: intents):\n{labels}\n\n"
        f"Customer message: {json.dumps(message, ensure_ascii=False)}\nAnswer:\n"
    )


def hard_target_json(category, intent, spec):
    return json.dumps({spec["outer"]: {spec["ck"]: category, spec["ik"]: intent}}, ensure_ascii=False)


def make_hard_example(source_id, group_id, instruction, category, intent, taxonomy, seed=42, unseen=False):
    spec = assign_spec(source_id, seed=seed, unseen=unseen)
    return {
        "source_id": source_id,
        "group_id": group_id,
        "instruction": instruction,
        "prompt": build_hard_prompt(instruction, taxonomy, spec),
        # `spec` rides inside target so the shared eval loop can pass it to the scorer.
        "target": {"category": category, "intent": intent, "spec": spec},
        "target_json": hard_target_json(category, intent, spec),
    }


def hard_examples_from_rows(rows, taxonomy, seed=42, unseen=False):
    return [
        make_hard_example(r["source_id"], r["group_id"], r["instruction"], r["category"], r["intent"],
                          taxonomy, seed=seed, unseen=unseen)
        for r in rows
    ]


def hard_examples_from_val(samples, taxonomy, seed=42, unseen=False):
    return [
        make_hard_example(s["source_id"], s["group_id"], s["instruction"], s["target"]["category"],
                          s["target"]["intent"], taxonomy, seed=seed, unseen=unseen)
        for s in samples
    ]


def score_hard_output(text, target, taxonomy):
    """Same metrics and reward formula as score_output, against the example's nested spec."""
    spec = target["spec"]
    scores = dict.fromkeys(METRICS, False)
    try:
        parsed = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        return {**scores, "reward": 0.0, "failure_reason": "invalid_json"}
    scores["json_valid"] = True
    inner = parsed.get(spec["outer"]) if isinstance(parsed, dict) else None
    if isinstance(inner, dict):
        categories = set(taxonomy)
        intents = {intent for values in taxonomy.values() for intent in values}
        scores["schema_compliant"] = (
            set(parsed) == {spec["outer"]}
            and set(inner) == {spec["ck"], spec["ik"]}
            and isinstance(inner[spec["ck"]], str)
            and isinstance(inner[spec["ik"]], str)
            and inner[spec["ck"]] in categories
            and inner[spec["ik"]] in intents
        )
        scores["category_correct"] = inner.get(spec["ck"]) == target["category"]
        scores["intent_correct"] = inner.get(spec["ik"]) == target["intent"]
    scores["all_correct"] = all(scores[key] for key in ("schema_compliant", "category_correct", "intent_correct"))
    accuracy = (scores["category_correct"] + scores["intent_correct"]) / 2
    reward = 0.1 + (0.2 + 0.7 * accuracy if scores["schema_compliant"] else 0.0)
    reason = None if scores["all_correct"] else ("wrong_label" if scores["schema_compliant"] else "schema_violation")
    return {**scores, "reward": round(reward, 8), "failure_reason": reason}
