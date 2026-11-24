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


# --- Hard v2 -------------------------------------------------------------------------------
# v1 flaw: every seen template names the category field first, so models learn a positional
# shortcut. v2 trains on both orders and adds held-out key names that never appear in training.
HARD_V2_PROTOCOL_VERSION = "bitext-hard-zero-shot-v2"

V2_KEYS = {
    "seen": (OUTER_KEYS, CATEGORY_ALIASES, INTENT_ALIASES),
    "heldout": (
        ("record", "output", "response", "entry"),
        ("bucket", "sector", "domain", "segment"),
        ("kind", "purpose", "task", "type"),
    ),
}
# Training-only pool for "random" keys: plain English words disjoint from both pools above (and from
# "category"/"intent"). Each example draws three distinct names, so key names are not memorizable.
_RANDOM_WORDS = """
alpha anchor answer apple arrow atlas badge basket beacon bridge brief canvas carbon cargo castle
channel chapter circle cluster column comet compass corner cosmos crystal current cycle delta detail
device dial digest draft echo element ember facet factor feature field figure filter flag focus
folder format frame garden gate glyph grade graph harbor header helix horizon index island item
journal kernel key layer ledger lens level line link list locus loop marker matrix meadow memo
metric mirror mode model module motive node note notion object orbit origin packet panel parcel
path pattern payload phase pivot point portal prism profile quill radius range rank reason region
report ribbon role root route sample scope score signal slot source spark sphere spot stamp state
status stem story stream summary symbol tag target theme thread tier title token track
trait unit value vector verdict view voice wave zone
""".split()
RANDOM_KEY_POOL = tuple(
    w for w in dict.fromkeys(_RANDOM_WORDS)
    if w not in {k for pool in (OUTER_KEYS, CATEGORY_ALIASES, INTENT_ALIASES) for k in pool}
    and w not in {"record", "output", "response", "entry", "bucket", "sector", "domain", "segment",
                  "kind", "purpose", "task", "type", "category", "intent"}
)

V2_SEEN_TEMPLATES = (
    # category first
    'Return only one JSON object. It must have a single top-level key "{outer}" whose value is an '
    'object with exactly two keys: "{ck}" holding the category and "{ik}" holding the intent.',
    # intent first
    'Return only one JSON object. It must have a single top-level key "{outer}" whose value is an '
    'object with exactly two keys: "{ik}" holding the intent and "{ck}" holding the category.',
    # category first
    'Respond with JSON only. Wrap the answer in an object under the key "{outer}". Inside it, use '
    '"{ck}" for the category label and "{ik}" for the intent label. Use no other keys.',
    # intent first
    'Output exactly one JSON object whose only top-level field is "{outer}". That field contains the '
    'intent under the name "{ik}" and the category under the name "{ck}".',
)
V2_UNSEEN_TEMPLATES = (
    # intent first
    'Format: a JSON object with one key, "{outer}", mapping to an object where the intent goes in '
    '"{ik}" and the category goes in "{ck}". Nothing else.',
    # category first
    'Give your answer as strict JSON. Nest two string fields inside "{outer}": "{ck}" (the category) '
    'and "{ik}" (the intent).',
)
# Training-only wordings for RL/SFT-control prompts (`templates="mixed"`). Never used in evaluation and
# written to avoid the phrasing of V2_UNSEEN_TEMPLATES, so B/D still measure transfer to new wordings.
V2_RL_TEMPLATES = (
    # category first
    'Reply with a single JSON object. Its one top-level key is "{outer}"; under it, put the category in '
    '"{ck}" and the intent in "{ik}".',
    # intent first
    'Answer in JSON. Use exactly one outer key, "{outer}". Its value holds two entries: the intent as '
    '"{ik}" and the category as "{ck}".',
    # category first
    'Write the result as a JSON object keyed by "{outer}". The inner object has the category at "{ck}" '
    'and the intent at "{ik}", and no other entries.',
    # intent first
    'Produce only JSON: an object containing "{outer}", which itself contains "{ik}" for the intent and '
    '"{ck}" for the category.',
    # category first
    'The output is one JSON object. Top level: "{outer}". Second level: "{ck}" = the category, '
    '"{ik}" = the intent.',
    # intent first
    'Use this JSON layout and no other text: the key "{outer}" wraps an object; store the intent under '
    '"{ik}" and the category under "{ck}".',
)
# Evaluation conditions for v2: (key pool, template pool).
V2_EVAL_SETS = {
    "A_seenkeys_seentpl": ("seen", False),
    "B_seenkeys_unseentpl": ("seen", True),
    "C_heldoutkeys_seentpl": ("heldout", False),
    "D_heldoutkeys_unseentpl": ("heldout", True),
}


def protocol_version(version):
    return HARD_V2_PROTOCOL_VERSION if version == "v2" else HARD_PROTOCOL_VERSION


def assign_spec(source_id, seed=42, unseen=False, version="v1", keys="seen", templates="seen"):
    """Deterministic structure + template choice per source message."""
    if version == "v1":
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
    rng = random.Random(f"hardv2-{seed}-{source_id}")
    if keys == "random":
        rng = random.Random(f"hardv2-random-{seed}-{source_id}")
        outer, ck, ik = rng.sample(RANDOM_KEY_POOL, 3)
        spec = {"outer": outer, "ck": ck, "ik": ik}
    else:
        outers, cks, iks = V2_KEYS[keys]
        spec = {"outer": rng.choice(outers), "ck": rng.choice(cks), "ik": rng.choice(iks)}
    seen_index = rng.randrange(len(V2_SEEN_TEMPLATES))
    unseen_index = rng.randrange(len(V2_UNSEEN_TEMPLATES))
    spec["template"] = f"unseen{unseen_index}" if unseen else f"seen{seen_index}"
    if templates == "mixed" and not unseen:
        # Separate stream, so key names match the templates="seen" spec of the same message.
        pick = random.Random(f"hardv2-tpl-{seed}-{source_id}").randrange(
            len(V2_SEEN_TEMPLATES) + len(V2_RL_TEMPLATES))
        n_seen = len(V2_SEEN_TEMPLATES)
        spec["template"] = f"seen{pick}" if pick < n_seen else f"rl{pick - n_seen}"
    spec["version"] = "v2"
    spec["keys"] = keys
    return spec


def template_text(spec):
    kind, index = spec["template"][:-1], int(spec["template"][-1])
    if spec.get("version") == "v2":
        templates = {"unseen": V2_UNSEEN_TEMPLATES, "rl": V2_RL_TEMPLATES}.get(kind, V2_SEEN_TEMPLATES)
    else:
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


def make_hard_example(source_id, group_id, instruction, category, intent, taxonomy, seed=42, unseen=False,
                      version="v1", keys="seen", templates="seen"):
    spec = assign_spec(source_id, seed=seed, unseen=unseen, version=version, keys=keys, templates=templates)
    return {
        "source_id": source_id,
        "group_id": group_id,
        "instruction": instruction,
        "prompt": build_hard_prompt(instruction, taxonomy, spec),
        # `spec` rides inside target so the shared eval loop can pass it to the scorer.
        "target": {"category": category, "intent": intent, "spec": spec},
        "target_json": hard_target_json(category, intent, spec),
    }


def hard_examples_from_rows(rows, taxonomy, seed=42, unseen=False, version="v1", keys="seen", templates="seen"):
    return [
        make_hard_example(r["source_id"], r["group_id"], r["instruction"], r["category"], r["intent"],
                          taxonomy, seed=seed, unseen=unseen, version=version, keys=keys, templates=templates)
        for r in rows
    ]


def hard_examples_from_val(samples, taxonomy, seed=42, unseen=False, version="v1", keys="seen"):
    return [
        make_hard_example(s["source_id"], s["group_id"], s["instruction"], s["target"]["category"],
                          s["target"]["intent"], taxonomy, seed=seed, unseen=unseen, version=version, keys=keys)
        for s in samples
    ]


def eval_sets(val_samples, taxonomy, seed=42, version="v1"):
    """Named evaluation sets on the same validation messages."""
    if version == "v1":
        return {
            "val_seen": hard_examples_from_val(val_samples, taxonomy, seed=seed),
            "val_unseen": hard_examples_from_val(val_samples, taxonomy, seed=seed, unseen=True),
        }
    return {
        name: hard_examples_from_val(val_samples, taxonomy, seed=seed, unseen=unseen, version="v2", keys=keys)
        for name, (keys, unseen) in V2_EVAL_SETS.items()
    }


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
