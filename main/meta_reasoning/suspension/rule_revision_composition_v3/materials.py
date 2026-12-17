"""Offline materials for local revision of a rule learned only from labels.

Each family is a distinct support-DAG topology, not a relabelled truth table.
The four target rules see exactly the same state/query pool.  Role selection
uses two deterministic oracles and never model predictions.  Scope/version
are fixed and every revocation matches both attributes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path


SCHEMA = "rule-revision-composition-materials-v1"
SEED = 20261111
RULES = ("0000", "0100", "1000", "1100")
ROLES = ("affected", "stable_true", "stable_false", "residual")
DEFAULT_SIZES = {"train": 64, "calibration": 16, "evaluation": 128}
SAMPLING_DESIGN = "independent_hash_strata_v1"
STRATUM_COUNT = 208
STRATUM_HASH = "sha256(utf8(structure_fingerprint)) interpreted as unsigned big-endian integer modulo 208"
SEED_DERIVATION = "sha256(canonical_json([sampling_design, master_seed, split, split_index]))"
MAX_ATTEMPTS_PER_STRATUM = 200000


class SamplingExhausted(RuntimeError):
    """Fatal bounded rejection-sampling failure, with a caller-saveable receipt."""

    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(f"stratum {receipt['failed_slot']['stratum_id']} exhausted; no replacement or seed change permitted")


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def stratum_for(fingerprint):
    return int(hashlib.sha256(fingerprint.encode("utf-8")).hexdigest(), 16) % STRATUM_COUNT


def sampling_seed(master_seed, split, split_index):
    """Hexadecimal encoding avoids loss of precision in JSON/JavaScript readers."""
    return digest([SAMPLING_DESIGN, master_seed, split, split_index])


def sampling_slots(master_seed, sizes):
    if set(sizes) != set(DEFAULT_SIZES) or any(type(n) is not int or n < 1 for n in sizes.values()):
        raise ValueError("sizes must give positive train/calibration/evaluation family counts")
    if sum(sizes.values()) > STRATUM_COUNT:
        raise ValueError("requested family count exceeds fixed 208 disjoint strata")
    slots = []
    for split in DEFAULT_SIZES:
        for index in range(sizes[split]):
            slots.append(dict(id=f"{split}-{index:03d}", split=split, stratum_id=len(slots),
                              sampling_seed=sampling_seed(master_seed, split, index)))
    return slots


def sampling_metadata(master_seed, sizes):
    slots = sampling_slots(master_seed, sizes)
    assigned = {split: [slot["stratum_id"] for slot in slots if slot["split"] == split] for split in sizes}
    return dict(sampling_design=SAMPLING_DESIGN, stratum_count=STRATUM_COUNT, stratum_hash=STRATUM_HASH,
                seed_derivation=SEED_DERIVATION, rng="Python random.Random, one independent SHA256-derived seed per slot",
                max_attempts_per_stratum=MAX_ATTEMPTS_PER_STRATUM, strata_by_split=assigned,
                unused_strata=list(range(len(slots), STRATUM_COUNT)),
                evaluation_target=dict(estimand="equal_weight_mean_over_prespecified_evaluation_strata",
                                       stratum_ids=assigned["evaluation"],
                                       weight_per_stratum=1 / len(assigned["evaluation"]),
                                       not_unstratified_proposal_population=True))


def validate_state(state):
    """Reject ambiguous, invalid, or out-of-scope input before either oracle."""
    if set(state) != {"facts", "events", "results", "queries"}:
        raise ValueError("state must contain only facts, events, results, queries")
    facts, results = state["facts"], state["results"]
    if not facts or not results or not state["queries"]:
        raise ValueError("empty facts, results, or query pool")
    ids = [x["id"] for x in facts + results]
    if any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("duplicate or invalid node ID")
    known, fact_ids = set(ids), {f["id"] for f in facts}
    if len(set(state["queries"])) != len(state["queries"]) or not set(state["queries"]) <= known:
        raise ValueError("duplicate or dangling query")
    for fact in facts:
        if set(fact) != {"id", "active", "scope", "version"}:
            raise ValueError("unexpected fact field")
        if type(fact["active"]) is not bool or fact["scope"] != "s0" or fact["version"] != 0:
            raise ValueError("invalid fact value or nonneutral scope/version")
    for event in state["events"]:
        if set(event) != {"target", "scope", "version"}:
            raise ValueError("unexpected event field")
        if event["target"] not in fact_ids or event["scope"] != "s0" or event["version"] != 0:
            raise ValueError("dangling event or scope/version mismatch")
    if len({e["target"] for e in state["events"]}) != len(state["events"]):
        raise ValueError("duplicate revocation")
    dependencies = {}
    for result in results:
        if set(result) != {"id", "groups"} or not result["groups"]:
            raise ValueError("empty support groups or unexpected result field")
        for group in result["groups"]:
            if not group or len(set(group)) != len(group) or not set(group) <= known:
                raise ValueError("empty, duplicate-member, or dangling support group")
        dependencies[result["id"]] = {x for group in result["groups"] for x in group}
    ready = set(fact_ids)
    while dependencies:
        batch = [key for key, deps in dependencies.items() if deps <= ready]
        if not batch:
            raise ValueError("cyclic support graph")
        ready.update(batch)
        for key in batch:
            del dependencies[key]


def execute(state, rule):
    """Iterative Boolean oracle, matching the four neutral RW1 rules."""
    validate_state(state)
    if rule not in RULES:
        raise ValueError("rule outside the registered four-rule family")
    revoked = {e["target"] for e in state["events"]}
    values = {f["id"]: int(f["active"] and f["id"] not in revoked) for f in state["facts"]}
    pending = list(state["results"])
    within, across = rule[0] == "1", rule[1] == "1"
    while pending:
        batch = [r for r in pending if all(x in values for group in r["groups"] for x in group)]
        for result in batch:
            groups = [(any if within else all)(values[x] for x in group) for group in result["groups"]]
            values[result["id"]] = int((all if across else any)(groups))
            pending.remove(result)
    return values


def independent_execute(state, rule):
    """Recursive integer-threshold oracle; no Boolean-oracle helper is used."""
    validate_state(state)
    if rule not in RULES:
        raise ValueError("rule outside the registered four-rule family")
    facts = {f["id"]: f for f in state["facts"]}
    results = {r["id"]: r for r in state["results"]}
    cache = {}

    def visit(node):
        if node not in cache:
            if node in facts:
                fact = facts[node]
                valid = int(fact["active"])
                for event in state["events"]:
                    if (event["target"], event["scope"], event["version"]) == (node, fact["scope"], fact["version"]):
                        valid = 0
                cache[node] = valid
            else:
                group_results = []
                for group in results[node]["groups"]:
                    threshold = 1 if rule[0] == "1" else len(group)
                    group_results.append(int(sum(visit(member) for member in group) >= threshold))
                threshold = len(group_results) if rule[1] == "1" else 1
                cache[node] = int(sum(group_results) >= threshold)
        return cache[node]

    return {node: visit(node) for node in list(facts) + list(results)}


def structure_fingerprint(state):
    """Name/order/value-invariant typed support-graph colour refinement.

    Facts, results, and support-group vertices have separate colours.  Active
    flags, revocations, query selection, and all rule/role metadata are excluded:
    changing those alone can never create a new family.  An isomorphic support
    graph necessarily has the same fingerprint; collisions conservatively
    reject a candidate rather than admitting leakage.
    """
    validate_state(state)
    kinds, predecessors, successors = {}, {}, {}

    def node(key, kind):
        kinds[key] = kind
        predecessors[key], successors[key] = [], []

    def edge(left, right):
        successors[left].append(right)
        predecessors[right].append(left)

    for fact in state["facts"]:
        node(("node", fact["id"]), "fact")
    for result in state["results"]:
        node(("node", result["id"]), "result")
    for result in state["results"]:
        for index, members in enumerate(result["groups"]):
            key = ("group", result["id"], index)
            node(key, "group")
            edge(key, ("node", result["id"]))
            for member in members:
                edge(("node", member), key)
    colours = kinds
    for _ in range(12):
        colours = {key: digest([colours[key], sorted(colours[x] for x in predecessors[key]),
                               sorted(colours[x] for x in successors[key])]) for key in kinds}
    return digest(sorted(colours.values()))


def structure_summary(state):
    results = {r["id"]: r for r in state["results"]}
    depth = {f["id"]: 0 for f in state["facts"]}

    def visit(node):
        if node not in depth:
            depth[node] = 1 + max(visit(member) for group in results[node]["groups"] for member in group)
        return depth[node]

    for node in results:
        visit(node)
    edges = [member for r in state["results"] for group in r["groups"] for member in group]
    return dict(facts=len(state["facts"]), results=len(results), groups=sum(len(r["groups"]) for r in results.values()),
                edges=len(edges), max_depth=max(depth.values()),
                query_depths={q: depth[q] for q in state["queries"]},
                shared_support_nodes=sum(count > 1 for count in Counter(edges).values()),
                redundant_groups=sum(len(r["groups"]) - len({tuple(sorted(g)) for g in r["groups"]}) for r in results.values()))


def _signature(groups, signatures):
    return tuple(int((all if rule[1] == "1" else any)(
        (any if rule[0] == "1" else all)(signatures[node][ri] for node in group)
        for group in groups)) for ri, rule in enumerate(RULES))


def _groups(rng, available):
    groups = [rng.sample(available, rng.randint(1, min(3, len(available)))) for _ in range(rng.randint(1, 3))]
    if len(groups) > 1 and rng.random() < 0.18:
        groups[-1] = list(groups[0])  # redundant support is intentional and represented explicitly
    return groups


def _candidate_family(rng):
    facts, results, events = [], [], []
    signatures, depths = {}, {}
    for truth in (0, 1):
        for _ in range(rng.randint(3, 5)):
            node = f"f{len(facts)}"
            revoked = not truth and rng.random() < 0.45
            facts.append(dict(id=node, active=bool(truth or revoked), scope="s0", version=0))
            if revoked:
                events.append(dict(target=node, scope="s0", version=0))
            signatures[node], depths[node] = (truth,) * 4, 0

    def add(groups):
        node = f"r{len(results)}"
        results.append(dict(id=node, groups=groups))
        signatures[node] = _signature(groups, signatures)
        depths[node] = 1 + max(depths[x] for group in groups for x in group)
        return node

    # At least one non-leaf route exists for both truth values.  Remaining
    # intermediates use random DAG connections, fan-in and redundant supports.
    for truth in (0, 1):
        available = [node for node, value in signatures.items() if value == (truth,) * 4]
        add(_groups(rng, available))
    for _ in range(rng.randint(1, 3)):
        available = [node for node in signatures if depths[node] < 3]
        add(_groups(rng, available))

    targets = [(0, 0, 1, 1), (1, 1, 1, 1), (0, 0, 0, 0)]
    # Some residual probes also change under A; some are A-invariant.  They
    # are always a separate role and never counted as stable preservation.
    targets.extend([rng.choice([(0, 0, 1, 0), (1, 0, 1, 0)]),
                    rng.choice([(1, 0, 1, 1), (1, 0, 1, 0)])])
    queries = []
    for target in targets:
        available = [node for node in signatures if depths[node] < 4]
        if len(set(target)) == 1:
            available = [node for node in available if signatures[node] == target]
        for _ in range(256):
            groups = _groups(rng, available)
            if max(depths[x] for group in groups for x in group) < 1:
                continue
            if _signature(groups, signatures) == target:
                queries.append(add(groups))
                break
        else:
            return None

    # All retained topology must participate in at least one query.  Unused
    # padding may not turn a repeated question into a supposedly new family.
    by_id = {r["id"]: r for r in results}
    used, pending = set(), list(queries)
    while pending:
        node = pending.pop()
        if node in used:
            continue
        used.add(node)
        if node in by_id:
            pending.extend(x for group in by_id[node]["groups"] for x in group)
    state = dict(facts=[f for f in facts if f["id"] in used],
                 results=[r for r in results if r["id"] in used],
                 events=[e for e in events if e["target"] in used], queries=list(queries))

    ids = [x["id"] for x in state["facts"] + state["results"]]
    mapping = dict(zip(ids, [f"n{x}" for x in rng.sample(range(100, 10000), len(ids))]))
    for fact in state["facts"]:
        fact["id"] = mapping[fact["id"]]
    for event in state["events"]:
        event["target"] = mapping[event["target"]]
    for result in state["results"]:
        result["id"] = mapping[result["id"]]
        result["groups"] = [[mapping[x] for x in group] for group in result["groups"]]
        for group in result["groups"]:
            rng.shuffle(group)
        rng.shuffle(result["groups"])
    named_queries = [mapping[x] for x in queries]
    state["queries"] = list(named_queries)
    for part in ("facts", "events", "results", "queries"):
        rng.shuffle(state[part])
    panels = {"0": dict(queries=named_queries[:3] + [named_queries[3]], roles=list(ROLES)),
              "1": dict(queries=named_queries[:3] + [named_queries[4]], roles=list(ROLES))}
    return state, panels
