"""Offline label encodings and a matched, full coverage-dose experiment.

This module never loads a model, trains, submits work, or writes artifacts.
The new dose curve uses 512 new training structures in EVERY arm. Each arm
has the same 2,400 presentations, families, order, and per-slot Boolean gold.
Only a nested subset of 512 matched N1 control queries becomes a boundary
query. Its dose-zero schedule is a new control, not historical U1.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import random
import re

from ..rule_revision_composition_v3 import common, materials as generator
from ..weight_update_small_v1 import data as original_data, materials as original_materials


DOSES = (0, 64, 128, 256, 512)
STEPS = 600
BATCH_SIZE = 4
PRESENTATIONS = STEPS * BATCH_SIZE
TRAIN_FAMILIES = 512
MAX_ATTEMPTS = 4096
SAMPLING_DESIGN = "robustness-expansion-v1-new512-oracle-only"
ANSWER_SUFFIX = "Your final answer must be exactly false or true.\nAnswer:"


class SamplingExhausted(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__("fixed training-root stream exhausted; no partial material or seed substitution")


def generate_training_roots(excluded_families, *, count=TRAIN_FAMILIES, seed=20261205,
                            extra_excluded_fingerprints=(), max_attempts=MAX_ATTEMPTS):
    """Create independent structural training roots through bounded oracle sampling.

    The caller must supply EVERY existing split and any further historical
    fingerprint registry. No held-out family is converted into training data.
    """
    if (type(count) is not int or not 1 <= count <= TRAIN_FAMILIES or type(seed) is not int
            or type(max_attempts) is not int or not 1 <= max_attempts <= MAX_ATTEMPTS):
        raise ValueError("positive count and bounded per-root attempts required")
    excluded = set(extra_excluded_fingerprints)
    if any(not isinstance(x, str) or not re.fullmatch(r"[0-9a-f]{64}", x) for x in excluded):
        raise ValueError("invalid historical structure fingerprint")
    source_count = 0
    for family in excluded_families:
        actual = generator.structure_fingerprint(family["state"])
        if family.get("structure_fingerprint", actual) != actual:
            raise ValueError("excluded-family structure fingerprint differs")
        excluded.add(actual)
        source_count += 1
    if not source_count and not excluded:
        raise ValueError("an explicit existing-data exclusion registry is required")
    original_excluded = set(excluded)
    families, receipts = [], []
    for index in range(count):
        identity = f"robustness-train-{index:04d}"
        stream = common.digest([SAMPLING_DESIGN, seed, index])
        rng = random.Random(int(stream, 16))
        receipt = {"family_id": identity, "sampling_seed": stream, "attempts": 0,
                   "semantic_rejections": 0, "structure_rejections": 0, "accepted": False}
        for _ in range(max_attempts):
            receipt["attempts"] += 1
            candidate = generator._candidate_family(rng)
            if candidate is None:
                receipt["semantic_rejections"] += 1
                continue
            state, panels = candidate
            fingerprint = generator.structure_fingerprint(state)
            if fingerprint in excluded:
                receipt["structure_rejections"] += 1
                continue
            values = {rule: generator.execute(state, rule) for rule in generator.RULES}
            family = {"id": identity, "split": "train", "state": state, "panels": panels,
                      "labels": {rule: {q: values[rule][q] for q in state["queries"]} for rule in generator.RULES},
                      "structure_fingerprint": fingerprint, "structure": generator.structure_summary(state),
                      "sampling_seed": stream,
                      "source": {"kind": "new_structural_training_root", "sampling_design": SAMPLING_DESIGN,
                                 "master_seed": seed, "split_index": index}}
            original_materials._validate_family(family)
            families.append(family)
            excluded.add(fingerprint)
            receipt["accepted"] = True
            break
        receipts.append(receipt)
        if not receipt["accepted"]:
            raise SamplingExhausted({"status": "exhausted", "failed_slot": receipt,
                                     "completed_roots": len(families), "slot_receipts": receipts,
                                     "automatic_seed_changes": 0, "max_attempts_per_root": max_attempts})
    return {"schema": "robustness-new-training-roots-v1", "families": families,
            "rules": list(generator.RULES),
            "generation": {"status": "prepared_offline", "sampling_design": SAMPLING_DESIGN,
                           "master_seed": seed, "roots": count, "distinct_structures": len(families),
                           "excluded_source_families": source_count,
                           "excluded_structure_count": len(original_excluded),
                           "exclusion_registry_sha256": common.digest(sorted(original_excluded)),
                           "new_overlap_with_supplied_registry": 0,
                           "max_attempts_per_root": max_attempts, "slot_receipts": receipts,
                           "automatic_seed_changes": 0, "model_based_selection": False,
                           "dual_oracle_validated": True, "model_calls": 0, "parameter_updates": 0,
                           "exclusion_scope": "caller-supplied existing families and historical fingerprint registry",
                           "fingerprint_scope": "inherited typed-DAG colour-refinement fingerprint; conservative collision rejection"}}


def _families(families):
    if isinstance(families, dict):
        families = families["families"]
    result = {family["id"]: family for family in families}
    if len(result) != len(families) or any(f["split"] != "train" for f in result.values()):
        raise ValueError("unique training-family identities required")
    if len({f["structure_fingerprint"] for f in result.values()}) != len(result):
        raise ValueError("renamed copies do not constitute new structural roots")
    for family in result.values():
        original_materials._validate_family(family)
    return result


def _boundary_and_control(family, rule):
    panel = family["panels"][rule[0]]
    role_query = dict(zip(panel["roles"], panel["queries"]))
    residual = role_query["residual"]
    changed = original_data.changed_rule(rule)
    wrong = str(1 - int(rule[0])) + str(1 - int(rule[1])) + rule[2:]
    labels = family["labels"]
    relation = (labels[rule][residual], labels[changed][residual])
    if labels[changed][residual] == labels[wrong][residual]:
        raise ValueError("registered residual does not distinguish update scope")
    eligible = [(role, role_query[role]) for role in ("stable_false", "stable_true", "affected")
                if (labels[rule][role_query[role]], labels[changed][role_query[role]]) == relation
                and labels[changed][role_query[role]] == labels[wrong][role_query[role]]]
    if not eligible:
        raise ValueError("no same-family nonboundary control with the same old/new gold")
    role, control = eligible[0]
    return residual, control, role
