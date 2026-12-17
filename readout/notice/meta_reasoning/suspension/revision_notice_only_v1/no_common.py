"""Shared constants and helpers of the notice-only diagnostic (author: Claude, 2026-11-12).

Nothing here loads a model.  The prompt text comes from the frozen v3 composition experiment and the model
backend from the frozen dose x readout diagnostic.  Both are imported unchanged and bound by hash in the plan,
so every prompt of this run is produced by exactly the code that produced the v3 prompts.
"""
from __future__ import annotations

import importlib
from pathlib import Path

NAME = 'revision_notice_only_v1'
PROTOCOL = 'revision-notice-only-v1'
HERE = Path(__file__).resolve().parent
V3_NAME = 'rule_revision_composition_v3'
RD_NAME = 'revision_dose_readout_v1'
PACKAGE = 'meta_reasoning.suspension.'

RULES = ['0000', '0100', '1000', '1100']
SEED_ORDER = [23, 37, 11]                       # the two seeds whose retrained copies were read last round come first
RULE_ORDER = ['1100', '1000', '0100', '0000']   # the direction with single-item evidence first
GROUPS = {'any': ['0000', '0100'], 'all': ['1100', '1000']}   # by the clause the real edit states
PILOT_FAMILIES = ['calibration-001', 'calibration-011']        # not used by the main job
MAX_NEW_TOKENS = 3072
GENERATION_BATCH = 10
FALLBACK_BATCH = 5
SHORT_ANSWER_TOKENS = 16
# README 4.1: an adapter is "readable" in the pilot if fewer than half of its answers are shorter than 16
# tokens, at least 90% are well-formed, at least 80% are correct and each answer class is at least half correct.
PILOT_READABLE = dict(short_share_below=0.5, valid_min=0.90, accuracy_min=0.80, class_accuracy_min=0.5)
GROUP_MIN_READABLE = 2                          # per rule, for a group to go on to the main job
P0_MIN_READABLE = 8
# README 4.1, "参照站不住": an adapter that thinks and answers validly but gives the other across-group clause's
# answer on at least 3 of its 4 discriminating items; named if at least 4 of the 6 adapters trained with
# "all of its support groups" (the clause a text-only reader would not fill in) do so.
B_ALL_RULES = ['1100', '0100']
B_REPLACED_MIN_ITEMS = 3
REFERENCE_FAILS_MIN_ADAPTERS = 4


def v3(name):
    return importlib.import_module(PACKAGE + V3_NAME + '.' + name)


def flip_a(rule):
    """The rule whose within-group clause is flipped (what a real edit produces)."""
    return str(1 - int(rule[0])) + rule[1:]


def flip_b(rule):
    """The rule with the other across-group clause (never mentioned in any prompt of this run)."""
    return rule[0] + str(1 - int(rule[1])) + rule[2:]


def own_quantifier(rule):
    return 'any' if rule[0] == '1' else 'all'


def run_tag(rule, seed):
    return f'rule{rule}_seed{seed}'


def notice_prompt(state, query, stated):
    """v3's notice-only prompt (its condition L) whose update line states the within-group clause `stated`.

    v3 writes the clause of the rule whose first bit is flipped, and the text does not depend on the other
    bits, so the prompt is requested for the rule with the opposite first bit.
    """
    if stated not in ('any', 'all'):
        raise ValueError('the stated clause is "any" or "all"')
    return v3('common').prompt(state, query, ('0' if stated == 'any' else '1') + '000', 'L')


def noop_prompt(state, query, rule):
    """The update that restates the adapter's own within-group clause: same wrapper, nothing should change."""
    return notice_prompt(state, query, own_quantifier(rule))


def plain_prompt(state, query):
    """v3's training prompt (its condition B0): no notice, no clause."""
    return v3('common').prompt(state, query)
