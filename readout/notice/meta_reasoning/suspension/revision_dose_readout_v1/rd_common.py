"""Shared constants and small helpers of the dose x readout diagnostic (author: Claude, 2026-11-11).

Nothing here loads a model.  The prompt text, the rule clauses and the I/O helpers are imported from the frozen
v3 composition experiment (read only; its files are bound by hash in the plan), so that every prompt of this
run is produced by exactly the code that produced the v3 prompts.
"""
from __future__ import annotations

import importlib
from pathlib import Path

NAME = 'revision_dose_readout_v1'
PROTOCOL = 'revision-dose-readout-v1'
HERE = Path(__file__).resolve().parent
V3_NAME = 'rule_revision_composition_v3'
V3_MODULE = 'meta_reasoning.suspension.' + V3_NAME

RULES = ['0000', '0100', '1000', '1100']
TRAJECTORY_RULES = ['0000', '1100']          # opposite edit directions and opposite across-group clauses
TRAJECTORY_SEEDS = [23, 37]
CHECKPOINTS = [20, 40, 60, 80, 120, 160, 240, 320, 440, 600]
ADAPTER_R0_CONDITIONS = ['B0', 'C', 'E0', 'E1', 'FNEW']
BASE_R0_CONDITIONS = ['FOLD', 'FNEW', 'E0', 'E1']
ADAPTER_GEN_CONDITIONS = ['B0', 'E0', 'E1', 'FNEW']
BASE_GEN_CONDITIONS = ['FOLD', 'FNEW', 'E0', 'E1']
ALL_CONDITIONS = ['B0', 'C', 'E0', 'E1', 'FNEW', 'FOLD']
MAX_NEW_TOKENS = 3072
GENERATION_BATCH = 8
GATE = dict(accuracy_min=0.80, class_accuracy_min=0.75)   # the B0 part of the v3 calibration gate


def v3(name):
    return importlib.import_module(V3_MODULE + '.' + name)


def sibling(rule):
    """The rule whose within-group clause is flipped (the target of the edit)."""
    return str(1 - int(rule[0])) + rule[1:]


def target_rule(rule, condition):
    return sibling(rule) if condition in ('L', 'E1', 'FNEW') else rule


def render(state, query, rule, condition):
    """v3 prompt text; FOLD is the complete OLD procedure in exactly the FNEW wording."""
    prompt = v3('common').prompt
    if condition == 'FOLD':
        return prompt(state, query, sibling(rule), 'FNEW')
    return prompt(state, query, rule, condition)


def run_tag(rule, seed):
    return f'rule{rule}_seed{seed}'


def gate_pass(rows):
    """rows: iterable of (target, prediction) for the B0 condition of one model state."""
    rows = list(rows)
    if not rows:
        return dict(n=0, accuracy=None, classes={}, passed=False)
    accuracy = sum(t == p for t, p in rows) / len(rows)
    classes = {}
    for label in (0, 1):
        sub = [(t, p) for t, p in rows if t == label]
        classes[str(label)] = (sum(t == p for t, p in sub) / len(sub)) if sub else None
    passed = (accuracy >= GATE['accuracy_min']
              and all(v is not None and v >= GATE['class_accuracy_min'] for v in classes.values()))
    return dict(n=len(rows), accuracy=accuracy, classes=classes, passed=passed)
