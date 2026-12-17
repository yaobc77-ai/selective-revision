"""Paired fixed schedules and request identities, with no model execution."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import random

from ..rule_revision_composition_v3 import common as original
from .materials import MASTER_SEED, RULES


SEED = 11
RECIPES = ("U0", "U1")
CONDITIONS = ("B0", "N0", "N1", "FNEW")
CHECKPOINTS = (20, 80, 600)
PAIRED_ROLE_CYCLE = ("affected", "stable_true", "affected", "stable_false")
NOTICE_TEMPLATE = (
    "For this decision, replace the support-group clause with: "
    "A support group is valid when {quantifier} of its members are valid. "
    "Keep every unmentioned part unchanged."
)


def changed_rule(rule):
    if rule not in RULES:
        raise ValueError("unknown registered rule")
    return str(1 - int(rule[0])) + rule[1:]


def prompt(state, query, rule=None, condition="B0"):
    """N0/N1 differ in the Part 1 quantifier only; B0/FNEW reuse original text."""
    if condition in ("B0", "FNEW"):
        return original.prompt(state, query, rule, condition)
    if condition not in ("N0", "N1") or rule not in RULES:
        raise ValueError("a registered rule and condition are required")
    active_rule = changed_rule(rule) if condition == "N1" else rule
    quantifier = "any" if active_rule[0] == "1" else "all"
    notice = NOTICE_TEMPLATE.format(quantifier=quantifier)
    return original.prompt(state, query).replace("\nState:\n", "\n" + notice + "\nState:\n", 1)


def _cycle(items, stream):
    rng = random.Random(int(original.digest([MASTER_SEED, stream]), 16))
    while True:
        epoch = list(items)
        rng.shuffle(epoch)
        yield from epoch


def _role(family, rule, query):
    panel = family["panels"][rule[0]]
    return dict(zip(panel["queries"], panel["roles"])).get(query, "residual")


def _row(family, query, rule, condition, *, run_id, recipe, checkpoint, role):
    old = family["labels"][rule][query]
    new = family["labels"][changed_rule(rule)][query]
    text = prompt(family["state"], query, rule, condition)
    return {"run_id": run_id, "rule": rule, "recipe": recipe, "seed": SEED,
            "checkpoint": checkpoint, "family_id": family["id"], "split": family["split"],
            "query_id": query, "role": role, "condition": condition,
            "target": new if condition in ("N1", "FNEW") else old,
            "old_target": old, "new_target": new, "prompt": text,
            "input_id": original.digest({"state": family["state"], "query_id": query}),
            "prompt_sha256": original.digest(text)}
