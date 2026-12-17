"""Bounded CPU material preparation for a small paired weight-update study."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

from ..rule_revision_composition_v3 import materials as original


MASTER_SEED = 20261204
RULES = tuple(original.RULES)
SIZES = {"train": 64, "dev": 8, "test": 16}
MAX_ATTEMPTS_PER_FAMILY = 4096
MAX_METADATA_BYTES = 16 * 1024 * 1024
SAMPLING_DESIGN = "fixed_independent_streams_with_historical_fingerprint_exclusion_v1"
def _validate_family(family):
    state = family["state"]
    original.validate_state(state)
    fingerprint = original.structure_fingerprint(state)
    if fingerprint != family["structure_fingerprint"]:
        raise ValueError("family fingerprint does not match its support DAG")
    if set(family["panels"]) != {"0", "1"}:
        raise ValueError("both edit directions must have registered panels")
    if family["panels"]["0"]["queries"][:3] != family["panels"]["1"]["queries"][:3]:
        raise ValueError("paired affected/true/false queries must be shared by both edit directions")
    for rule in RULES:
        values = original.execute(state, rule)
        independent = original.independent_execute(state, rule)
        if values != independent or family["labels"][rule] != {query: values[query] for query in state["queries"]}:
            raise ValueError("dual-oracle label disagreement")
        panel = family["panels"][rule[0]]
        if (panel["roles"] != list(original.ROLES) or len(panel["queries"]) != 4
                or len(set(panel["queries"])) != 4 or not set(panel["queries"]) <= set(state["queries"])):
            raise ValueError("missing registered panel roles")
        changed = str(1 - int(rule[0])) + rule[1:]
        before, after = family["labels"][rule], family["labels"][changed]
        affected, positive, negative, _ = panel["queries"]
        if before[affected] == after[affected] or (before[positive], after[positive]) != (1, 1) or (before[negative], after[negative]) != (0, 0):
            raise ValueError("affected or stable role has an invalid label relation")
        residual = panel["queries"][3]
        residual_pair = tuple(family["labels"][changed[0] + across + "00"][residual] for across in ("0", "1"))
        if residual_pair != (1, 0):
            raise ValueError("residual query must distinguish the unmentioned aggregation rule")
    summary = original.structure_summary(state)
    if not 2 <= summary["max_depth"] <= 4 or summary["facts"] + summary["results"] > 25:
        raise ValueError("family exceeds inherited support-graph bounds")
    if any(depth < 2 for depth in summary["query_depths"].values()):
        raise ValueError("formal query lacks a composed support route")
