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


def validate_materials(data):
    """Full leakage, integrity, oracle, role and boundary audit; raises on error."""
    if data.get("schema") != SCHEMA or data.get("rules") != list(RULES):
        raise ValueError("wrong material schema or rule family")
    sizes = data["sizes"]
    expected_slots = {slot["id"]: slot for slot in sampling_slots(data["seed"], sizes)}
    expected_sampling = sampling_metadata(data["seed"], sizes)
    generation = data["generation"]
    if any(generation.get(key) != value for key, value in expected_sampling.items()):
        raise ValueError("sampling design, fixed strata, seed derivation, or estimand mismatch")
    if generation.get("exhaustion_failures") != []:
        raise ValueError("a complete material set may not hide an exhausted stratum")
    attempts_by_slot = generation.get("attempts_by_slot")
    if not isinstance(attempts_by_slot, dict) or set(attempts_by_slot) != set(expected_slots):
        raise ValueError("missing or extra slot attempt receipt")
    seen_ids, seen_structures, seen_inputs = set(), set(), set()
    seen_strata, seen_seeds, total_attempts = set(), set(), Counter()
    counts, positives, node_counts, max_depths, residual_types = Counter(), {}, [], Counter(), Counter()
    oracle_comparisons = 0
    for family in data["families"]:
        split, state = family["split"], family["state"]
        if split not in sizes or family["id"] in seen_ids:
            raise ValueError("invalid split or duplicate family ID")
        slot = expected_slots.get(family["id"])
        if slot is None or any(family.get(key) != value for key, value in slot.items()):
            raise ValueError("family stratum/independent stream identity mismatch")
        stratum, stream_seed = family["stratum_id"], family["sampling_seed"]
        if stratum in seen_strata or stream_seed in seen_seeds:
            raise ValueError("reused stratum or sampling RNG stream")
        seen_strata.add(stratum)
        seen_seeds.add(stream_seed)
        receipt = attempts_by_slot[family["id"]]
        if not isinstance(receipt, dict) or set(receipt) != {"attempts", "semantic_rejections", "bucket_rejections", "accepted"}:
            raise ValueError("malformed slot attempt receipt")
        if (any(type(receipt[key]) is not int or receipt[key] < 0 for key in ("attempts", "semantic_rejections", "bucket_rejections"))
                or not 1 <= receipt["attempts"] <= MAX_ATTEMPTS_PER_STRATUM
                or receipt["accepted"] is not True
                or receipt["attempts"] != receipt["semantic_rejections"] + receipt["bucket_rejections"] + 1):
            raise ValueError("slot attempt accounting mismatch")
        total_attempts[split] += receipt["attempts"]
        seen_ids.add(family["id"])
        fingerprint = structure_fingerprint(state)
        if fingerprint != family["structure_fingerprint"] or fingerprint in seen_structures:
            raise ValueError("structure fingerprint mismatch or duplicate topology/family leakage")
        if stratum_for(fingerprint) != stratum:
            raise ValueError("accepted topology does not belong to its fixed hash stratum")
        seen_structures.add(fingerprint)
        if digest(state) in seen_inputs:
            raise ValueError("duplicate state")
        seen_inputs.add(digest(state))
        summary = structure_summary(state)
        if summary != family["structure"]:
            raise ValueError("structure summary mismatch")
        if not 2 <= summary["max_depth"] <= 4 or len(state["facts"]) + len(state["results"]) > 25:
            raise ValueError("outside registered graph depth/node boundary")
        if any(depth < 2 for depth in summary["query_depths"].values()):
            raise ValueError("a formal query has no composed support path")
        node_counts.append(summary["facts"] + summary["results"])
        max_depths[summary["max_depth"]] += 1
        if set(family["labels"]) != set(RULES):
            raise ValueError("missing or extra label rule")
        for rule in RULES:
            expected = execute(state, rule)
            independent = independent_execute(state, rule)
            if expected != independent:
                raise ValueError("independent oracle disagreement")
            oracle_comparisons += len(expected)
            labels = family["labels"][rule]
            if set(labels) != set(state["queries"]):
                raise ValueError("rule-specific or incomplete query pool")
            if any(type(value) is not int or value not in (0, 1) or value != expected[q] for q, value in labels.items()):
                raise ValueError("corrupt/nonbinary label")
            positives.setdefault(split, Counter())[rule] += sum(labels.values())
        if set(family["panels"]) != {"0", "1"}:
            raise ValueError("missing edit direction")
        for within, panel in family["panels"].items():
            if panel["roles"] != list(ROLES) or len(panel["queries"]) != 4 or len(set(panel["queries"])) != 4:
                raise ValueError("malformed four-query panel")
            if not set(panel["queries"]) <= set(state["queries"]):
                raise ValueError("panel query absent from common pool")
            target = str(1 - int(within))
            for across in ("0", "1"):
                before = family["labels"][within + across + "00"]
                after = family["labels"][target + across + "00"]
                affected, true, false, _ = panel["queries"]
                if before[affected] == after[affected]:
                    raise ValueError("affected query does not change for both across settings")
                if (before[true], after[true]) != (1, 1) or (before[false], after[false]) != (0, 0):
                    raise ValueError("stable query does not preserve the stated truth")
            residual = panel["queries"][3]
            if tuple(family["labels"][target + across + "00"][residual] for across in ("0", "1")) != (1, 0):
                raise ValueError("residual query does not distinguish hidden across")
            signature = "".join(str(family["labels"][rule][residual]) for rule in RULES)
            residual_types[within + ":" + signature] += 1
        if set(state["queries"]) != {q for panel in family["panels"].values() for q in panel["queries"]}:
            raise ValueError("query pool contains an undocumented extra query")
        # Every stored node is an ancestor of a queried node.
        results = {r["id"]: r for r in state["results"]}
        reached, pending = set(), list(state["queries"])
        while pending:
            node = pending.pop()
            if node not in reached:
                reached.add(node)
                if node in results:
                    pending.extend(x for group in results[node]["groups"] for x in group)
        if reached != {x["id"] for x in state["facts"] + state["results"]}:
            raise ValueError("unused topology padding")
        counts[split] += 1
    if dict(counts) != sizes:
        raise ValueError("family counts do not match registered sizes")
    if generation.get("attempts") != dict(total_attempts):
        raise ValueError("split totals disagree with individual slot receipts")
    query_counts = {split: sum(len(f["state"]["queries"]) for f in data["families"] if f["split"] == split) for split in sizes}
    return dict(families=dict(counts), unique_structure_fingerprints=len(seen_structures), queries=query_counts,
                panels={split: count * 2 for split, count in counts.items()},
                oracle_node_comparisons=oracle_comparisons,
                positive_labels={split: dict(counter) for split, counter in positives.items()},
                node_range=[min(node_counts), max(node_counts)],
                max_depth_counts={str(depth): count for depth, count in sorted(max_depths.items())},
                residual_signature_counts=dict(sorted(residual_types.items())),
                cross_split_structure_overlap=0, rule_input_exposure_identical=True,
                sampling_design=SAMPLING_DESIGN, unique_strata=len(seen_strata), independent_stream_count=len(seen_seeds),
                strata_by_split=expected_sampling["strata_by_split"],
                evaluation_target=expected_sampling["evaluation_target"],
                attempts_by_slot=attempts_by_slot, exhaustion_failures=[],
                real_model_calls=0, research_training_steps=0)


def make(seed=SEED, sizes=None):
    sizes = dict(DEFAULT_SIZES if sizes is None else sizes)
    slots = sampling_slots(seed, sizes)
    families, attempts, slot_receipts = [], Counter(), {}
    for slot in slots:
        # This RNG is never shared with another slot.  Neither prior accepted
        # graphs nor another slot's number of rejections influence this stream.
        rng = random.Random(int(slot["sampling_seed"], 16))
        receipt = dict(attempts=0, semantic_rejections=0, bucket_rejections=0, accepted=False)
        slot_receipts[slot["id"]] = receipt
        for _ in range(MAX_ATTEMPTS_PER_STRATUM):
            attempts[slot["split"]] += 1
            receipt["attempts"] += 1
            candidate = _candidate_family(rng)
            if candidate is None:
                receipt["semantic_rejections"] += 1
                continue
            state, panels = candidate
            fingerprint = structure_fingerprint(state)
            if stratum_for(fingerprint) != slot["stratum_id"]:
                receipt["bucket_rejections"] += 1
                continue
            values = {rule: execute(state, rule) for rule in RULES}
            family = dict(slot, structure_fingerprint=fingerprint, state=state, panels=panels,
                          labels={rule: {q: values[rule][q] for q in state["queries"]} for rule in RULES},
                          structure=structure_summary(state))
            families.append(family)
            receipt["accepted"] = True
            break
        else:
            raise SamplingExhausted(dict(sampling_design=SAMPLING_DESIGN, seed=seed, sizes=sizes,
                                         failed_slot=slot, completed_family_count=len(families),
                                         attempts_by_slot=slot_receipts, exhaustion_failures=[slot],
                                         max_attempts_per_stratum=MAX_ATTEMPTS_PER_STRATUM,
                                         action="abort_without_replacement_seed_change_or_partial_output"))
    data = dict(schema=SCHEMA, seed=seed, rules=list(RULES), sizes=sizes, families=families,
                generation=dict(sampling_metadata(seed, sizes), attempts=dict(attempts), attempts_by_slot=slot_receipts,
                                exhaustion_failures=[], maximum_nodes=25, maximum_depth=4,
                                role_selection="oracle_only", input_exposure="same_state_query_pool_for_all_rules",
                                fingerprint_excludes=["names", "order", "active_flags", "events", "queries", "rules", "roles"]))
    data["audit"] = validate_materials(data)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("materials.json"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train", type=int, default=DEFAULT_SIZES["train"])
    parser.add_argument("--calibration", type=int, default=DEFAULT_SIZES["calibration"])
    parser.add_argument("--evaluation", type=int, default=DEFAULT_SIZES["evaluation"])
    args = parser.parse_args()
    try:
        data = make(args.seed, {key: getattr(args, key) for key in DEFAULT_SIZES})
    except SamplingExhausted as error:
        # Do not overwrite a previous material artifact or silently save an
        # incomplete batch.  Structured stderr is the failure receipt for the
        # invoking run log; library callers also receive error.receipt.
        print(json.dumps(error.receipt, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(2) from error
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    compact_audit = {key: value for key, value in data["audit"].items()
                     if key not in {"attempts_by_slot", "strata_by_split", "evaluation_target"}}
    print(json.dumps(dict(sha256=digest(data), audit=compact_audit,
                         sampling_attempts=data["generation"]["attempts"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
