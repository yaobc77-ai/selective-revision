"""Deterministic, model-free contents of the ACL scope protocol v2.

Run with --out NEW_DIRECTORY --seeds JSON. A block contains both old histories.
Only prompt is ever supplied to the model. IDs and graphs are for offline audit.
"""
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path
import random

from .prompts import render


HISTORIES = ("0100", "1000")
CORE = ("X", "Y", "K", "Z")
ROLES = CORE + ("T", "F0")
LOCAL = ("N1I", "N1O")
OLD = ("B0", "N0I", "N0O")
CONDITIONS = OLD + LOCAL + ("FP", "FQ", "R")
TRANSFORMS = ("rename", "facts", "groups", "prune")
LAYERS = {"4x4": 8, "4x3": 16, "3x5": 16, "nested": 8}
EXPECTED = {"stage1": 640, "U_train": 1760, "D_train": 1760, "pre": 1248,
            "U_eval": 3904, "D_eval": 3904, "base": 128}
# Counts of true members per group, in X, Y, K, Z order.
CONFIG = {
    "4x4": {
        "7": ((0, 4, 1, 2), (1, 1, 2, 3), (4, 1, 1, 1), (0, 2, 2, 3)),
        "8a": ((0, 4, 1, 3), (1, 2, 2, 3), (4, 1, 1, 2), (0, 2, 3, 3)),
        "8b": ((0, 4, 2, 2), (1, 1, 3, 3), (4, 1, 1, 2), (0, 2, 3, 3)),
        "9": ((4, 0, 3, 2), (3, 3, 2, 1), (4, 2, 2, 1), (0, 3, 3, 3)),
    },
    "4x3": {"6": ((3, 0, 2, 1), (2, 2, 1, 1), (3, 1, 1, 1), (0, 2, 2, 2))},
    "3x5": {"7": ((0, 5, 2), (1, 2, 4), (5, 1, 1), (0, 3, 4)),
            "8": ((5, 0, 3), (4, 3, 1), (5, 2, 1), (0, 4, 4))},
}
NESTED = {"X": "XX", "Y": "YY", "K": "YX", "Z": "XY"}


def rng(seed, *parts):
    raw = json.dumps([str(seed), *parts], ensure_ascii=True, separators=(",", ":"))
    return random.Random(int.from_bytes(hashlib.sha256(raw.encode()).digest(), "big"))


def shuffled(r, seq):
    seq = list(seq)
    r.shuffle(seq)
    return seq


def permuted(r, seq):
    result = shuffled(r, seq)
    while len(seq) > 1 and list(seq) == result:
        r.shuffle(result)
    return result


def choose_ids(r, letter, n, exclude=()):
    return r.sample([letter + str(i) for i in range(10, 100)
                     if letter + str(i) not in exclude], n)


def algorithm(history, condition):
    if condition in OLD + ("R",):
        return "ALL" if history == "0100" else "ANY"
    if condition in ("FP", "FQ"):
        return condition[-1]
    if condition not in LOCAL:
        raise ValueError(condition)
    return "P" if (history == "0100") == (condition == "N1I") else "Q"


def solve(state, query, algo):
    """Forward graph evaluation; audit uses an independent implementation."""
    revokes = {(e["target"], e["scope"], e["version"]) for e in state["events"]}
    values = {f["id"]: bool(f["active"]) and
              (f["id"], f["scope"], f["version"]) not in revokes for f in state["facts"]}
    inside, outside = {"ALL": (all, all), "ANY": (any, any),
                       "P": (any, all), "Q": (all, any)}[algo]
    for res in state["results"]:
        groups = res["groups"]
        if not groups or not all(groups):
            raise ValueError("empty support")
        values[res["id"]] = outside([inside([values[j] for j in group]) for group in groups])
    return int(values[query])


def assign_groups(r, yes, no, counts, width):
    positive = iter(shuffled(r, yes))
    negative = iter(shuffled(r, no))
    groups = [shuffled(r, [next(positive) for _ in range(n)] +
                          [next(negative) for _ in range(width - n)]) for n in counts]
    if list(positive) or list(negative):
        raise ValueError("not all members used")
    return shuffled(r, groups)


def balance(seed, key, serial):
    """Cross declaration position and ID rank in each group of 16 worlds."""
    r = rng(seed, "names", key, serial // 16)
    role_cycle = shuffled(r, CORE)
    declarations = shuffled(r, range(4))
    ranks = shuffled(r, range(4))
    i, j = shuffled(r, list(itertools.product(range(4), repeat=2)))[serial % 16]
    return ({role: declarations[(k + i) % 4] for k, role in enumerate(role_cycle)},
            {role: ranks[(k + j) % 4] for k, role in enumerate(role_cycle)})


class World:
    """All variants and queries related to one graph stay together."""
    def __init__(self, seed, family, layer, profile, *, balance_key=None, serial=0,
                 scene=0, wording=0):
        self.seed, self.family = seed, family
        self.layer, self.profile = layer, profile
        self.scene, self.wording = scene, wording
        graph = rng(seed, "structure", family)
        names = rng(seed, "names", family)
        if layer == "nested":
            n, true_count = 10, 5
        elif layer == "uneven":
            n, true_count = 3, 2 if profile == "W1" else 1
        else:
            self.counts = dict(zip(CORE, CONFIG[layer][profile]))
            self.width = int(layer[-1])
            n, true_count = int(layer[0]) * self.width, sum(self.counts["X"])
        leaves = choose_ids(names, "f", n)
        self.leaves = leaves
        self.records = {name: ("s" + str(names.randrange(10, 100)), names.randrange(10, 100))
                        for name in leaves}
        self.positive = graph.sample(leaves, true_count)
        self.negative = [x for x in leaves if x not in self.positive]
        graph.shuffle(self.negative)
        result_names = choose_ids(names, "r", 4)
        self.aux = {}
        if layer == "nested":
            self._nested(graph, result_names)
        elif layer == "uneven":
            self._uneven(graph, result_names)
        else:
            if balance_key is None:
                order, rank = (dict(zip(CORE, shuffled(names, range(4)))) for _ in range(2))
            else:
                order, rank = balance(seed, balance_key, serial)
            self.queries = {role: sorted(result_names)[rank[role]] for role in CORE}
            self.results = [None] * 4
            for role in CORE:
                self.results[order[role]] = dict(id=self.queries[role], groups=assign_groups(
                    graph, self.positive, self.negative, self.counts[role], self.width))
            self.queries["T"] = self.queries["F0"] = graph.choice(result_names)
        self.cache = {}

    def _uneven(self, graph, names):
        # The named probe is [1][10] (W1) or [0][01] (W2). Distractors
        # are other complete partitions of the same three facts.
        query = graph.choice(names)
        self.queries = {self.profile: query}
        fixed = (self.positive if self.profile == "W1" else self.negative)[0]
        self.results = []
        for name in names:
            single = fixed if name == query else graph.choice(self.leaves)
            rest = shuffled(graph, [x for x in self.leaves if x != single])
            self.results.append(dict(id=name, groups=shuffled(graph, [[single], rest])))

    def _nested(self, graph, names):
        a, b, root, decoy = names
        self.queries = dict.fromkeys(ROLES, root)
        self.child_ids = {"A": a, "B": b}
        self.child_leaves = {}
        self.children = {}
        for j, c in enumerate("AB"):
            yes = self.positive[j * 2:j * 2 + 2]
            no = self.negative[j * 2:j * 2 + 2]
            self.child_leaves[c] = yes + no
            for mode, counts in (("X", (0, 2)), ("Y", (1, 1))):
                self.children[c + mode] = dict(id=self.child_ids[c],
                                               groups=assign_groups(graph, yes, no, counts, 2))
        groups = shuffled(graph, [shuffled(graph, [a, self.negative[-1]]),
                                  shuffled(graph, [b, self.positive[-1]])])
        self.top = dict(id=root, groups=groups)
        decoy_sources = graph.sample(self.leaves, 4)
        self.decoy = dict(id=decoy, groups=[decoy_sources[:2], decoy_sources[2:]])
        self.declaration = shuffled(graph, ["A", "B"]) + ["root"]
        self.declaration.insert(graph.randrange(4), "other")

    def _facts(self, mode):
        truth = set(self.positive)
        if mode == "T":
            truth = set(self.leaves)
        elif mode == "F0":
            truth = set()
        elif mode in ("00", "01", "10", "11"):
            for symbol, value in zip("AB", mode):
                if value == "1":
                    truth.update(self.child_leaves[symbol])
                else:
                    truth.difference_update(self.child_leaves[symbol])
        facts, events = [], []
        for name in self.leaves:
            scope, version = self.records[name]
            r = rng(self.seed, "events", self.family, name, name in truth)
            has_event = bool(r.getrandbits(1))
            active = name in truth or has_event
            facts.append(dict(id=name, active=active, scope=scope, version=version))
            if has_event:
                e_scope, e_version = scope, version
                if name in truth:
                    if r.getrandbits(1):
                        e_scope = "s" + str(10 + (int(scope[1:]) - 10 + r.randint(1, 89)) % 90)
                    else:
                        e_version = 10 + (version - 10 + r.randint(1, 89)) % 90
                events.append(dict(target=name, scope=e_scope, version=e_version))
        return facts, shuffled(rng(self.seed, "event-order", self.family), events)

    def state_for(self, role):
        if role in self.cache:
            return self.cache[role]
        if self.layer == "nested":
            modes = NESTED.get(role, "XX")
            query = self.queries["X"]
            if role in self.children:
                query = self.child_ids[role[0]]
                modes = role[1] + "X" if role[0] == "A" else "X" + role[1]
            nodes = {"A": self.children["A" + modes[0]], "B": self.children["B" + modes[1]],
                     "root": self.top, "other": self.decoy}
            results = [nodes[k] for k in self.declaration]
        else:
            results, query = self.results, self.queries[role]
        facts, events = self._facts(role)
        item = dict(facts=facts, events=events, results=results), query
        self.cache[role] = item
        return item


def transform(seed, family, state, query, variant):
    r = rng(seed, "transform", family, variant)
    facts, events, results = state["facts"], state["events"], state["results"]
    if variant == "rename":
        names = {}
        for letter, items in (("f", facts), ("r", results)):
            ids = [x["id"] for x in items]
            names.update(zip(ids, choose_ids(r, letter, len(ids), ids)))
        facts = [dict(f, id=names[f["id"]]) for f in facts]
        events = [dict(e, target=names[e["target"]]) for e in events]
        results = [dict(id=names[x["id"]], groups=[[names[m] for m in g] for g in x["groups"]])
                   for x in results]
        query = names[query]
    elif variant == "facts":
        facts = permuted(r, facts)
    elif variant == "groups":
        results = [dict(node, groups=permuted(r, node["groups"])) for node in results]
    elif variant == "prune":
        needed = {query}
        for node in reversed(results):
            if node["id"] in needed:
                needed.update(itertools.chain.from_iterable(node["groups"]))
        results = [node for node in results if node["id"] in needed]
        facts = [f for f in facts if f["id"] in needed]
        events = [e for e in events if e["target"] in needed]
    else:
        raise ValueError("unknown semantics-preserving variant")
    return dict(facts=facts, events=events, results=results), query


def row(world, history, panel, role, condition, variant=""):
    state, query = world.state_for(role)
    if panel == "transform":
        state, query = transform(world.seed, world.family, state, query, variant)
    algo = algorithm(history, condition)
    prompt = render(state, query, history, condition, panel, variant, world.scene, world.wording)
    return dict(history=history, family=world.family, layer=world.layer, profile=world.profile,
                panel=panel, role=role, condition=condition, variant=variant, query=query,
                state=state, algo=algo, scene=world.scene, wording=world.wording,
                target=solve(state, query, algo), prompt=prompt)


def common_rows(seed, block, history, panel):
    # Structural roles are indexed independently of treatment and presentation order.
    old = ({"B0": 20, "N0I": 10, "N0O": 10} if panel == "stage1"
           else {"B0": 6, "N0I": 3, "N0O": 3, "R": 2})
    old_mix = ["T"] * 8 + ["F0"] * 2 + list(CORE) + ["W1", "W2"]
    design = {cond: old_mix * repeats for cond, repeats in old.items()}
    if panel == "common":
        for cond in LOCAL:
            design[cond] = ["K"] * 48 + ["Z"] * 48 + ["T"] * 16 + ["F0"] * 16
        for cond in ("FP", "FQ"):
            design[cond] = ["X"] * 48 + ["Y"] * 48 + ["K"] * 16 + ["Z"] * 16
    rows = []
    for condition, roles in design.items():
        serial = collections.Counter()
        for index, original_role in enumerate(roles):
            role = original_role
            if condition in old and history == "1000":
                role = {"T": "F0", "F0": "T"}.get(role, role)
            fam = f"{block}-{panel}-{condition}-{index:03d}"
            if role.startswith("W"):
                world = World(seed, fam, "uneven", role)
            else:
                k = serial[original_role]
                profiles = shuffled(rng(seed, "common-profiles", panel, condition, original_role),
                                    CONFIG["4x4"].keys())
                world = World(seed, fam, "4x4", profiles[k % 4],
                              balance_key=(panel, condition, original_role), serial=k)
                serial[original_role] += 1
            rows.append(row(world, history, panel, role, condition))
    return shuffled(rng(seed, "position", panel), rows)


def swap_pair(seed, block, history, profile, serial):
    world = World(seed, f"{block}-swap-{profile}-{serial:02d}", "4x4", profile,
                  balance_key=("swap", profile), serial=serial)
    # One 32-unit stratum is fully balanced over first algorithm and four slot offsets.
    r = rng(seed, "slot-cross", profile)
    first_order, offset = shuffled(r, [(j % 2, (j // 2) % 4) for j in range(32)])[serial]
    batches = []
    for algo in ("PQ" if first_order == 0 else "QP"):
        local = next(c for c in LOCAL if algorithm(history, c) == algo)
        other = ("Y", "X") if algo == "P" else ("X", "Y")
        slots = [(local, "K", other[0]), (local, "Z", other[1]),
                 ("F" + algo, other[0], "K"), ("F" + algo, other[1], "Z")]
        cycle = shuffled(rng(seed, "position", profile, algo, "cycle"), range(4))
        order = cycle[offset:] + cycle[:offset]
        pair = [(row(world, history, "swap", a, cond), row(world, history, "swap", b, cond))
                for cond, a, b in (slots[i] for i in order)]
        for u, d in pair:
            if (u["algo"], u["target"]) != (d["algo"], d["target"]):
                raise ValueError("mismatched per-position answer or algorithm")
        batches.append(pair)
    return batches


def train_stages(seed, block, history):
    first = common_rows(seed, block, history, "stage1")
    common = common_rows(seed, block, history, "common")
    units = shuffled(rng(seed, "position", "swaps"),
                     list(itertools.product(CONFIG["4x4"], range(32))))
    tail = {"U": [], "D": []}
    # Eight equal 55-step bins, each with 16 pairs of adjacent swap steps
    # and 23 common steps. Both histories use the same semantic timetable.
    for k in range(8):
        common_units = [None] * 23
        order = shuffled(rng(seed, "position", "bin", k), common_units + units[k * 16:(k + 1) * 16])
        for unit in order:
            if unit is None:
                batch = common[:4]
                common = common[4:]
                for branch in tail:
                    tail[branch].extend(batch)
            else:
                for paired_step in swap_pair(seed, block, history, *unit):
                    for u, d in paired_step:
                        tail["U"].append(u)
                        tail["D"].append(d)
    if common:
        raise ValueError("unconsumed shared rows")
    result = {"stage1": first, "U_train": tail["U"], "D_train": tail["D"]}
    for name, rows in result.items():
        offset = 0 if name == "stage1" else 160
        result[name] = [dict(x, step=offset + i // 4 + 1, slot=i % 4 + 1)
                        for i, x in enumerate(rows)]
    return result


def test_worlds(seed, block):
    for layer, count in LAYERS.items():
        profiles = list(CONFIG[layer]) if layer != "nested" else ["nested"]
        profiles = shuffled(rng(seed, "test-profiles", layer), profiles * (count // len(profiles)))
        policies = shuffled(rng(seed, "templates", layer),
                            list(itertools.product(range(4), range(2))) * (count // 8))
        transforms = shuffled(rng(seed, "variant", layer), list(TRANSFORMS) * (count // 4))
        explicit = rng(seed, "explicit", layer).sample(range(count), 2)
        for i in range(count):
            scene, wording = policies[i]
            world = World(seed, f"{block}-test-{layer}-{i:02d}", layer, profiles[i],
                          scene=scene, wording=wording)
            yield world, transforms[i], i in explicit


def evaluation(seed, block, history):
    pre, final, base = [], [], []
    for world, change, explicit in test_worlds(seed, block):
        for condition, role in itertools.product(CONDITIONS, ROLES):
            item = row(world, history, "main", role, condition)
            final.append(item)
            if condition in OLD or (condition in LOCAL and role in CORE):
                pre.append(item)
        for condition, role in itertools.product(LOCAL, CORE):
            for order in ("IO", "OI"):
                final.append(row(world, history, "policy", role, condition, order))
            final.append(row(world, history, "transform", role, condition, change))
            if explicit:
                for language in ("symbolic", "policy"):
                    item = row(world, history, "explicit", role, condition, language)
                    final.append(item)
                    base.append(item)
        if world.layer == "nested":
            for condition, role in itertools.product(LOCAL, ("AX", "AY", "BX", "BY", "00", "01", "10", "11")):
                final.append(row(world, history, "nested", role, condition))
    return pre, final, base


def fit_rows(seed, train):
    selected = []
    for profile in CONFIG["4x4"]:
        pool = [row for row in train if row["panel"] == "swap" and row["profile"] == profile]
        families = rng(seed, "fit", profile).sample(sorted({row["family"] for row in pool}), 4)
        selected.extend(row for row in pool if row["family"] in families)
    for condition in LOCAL + ("FP", "FQ"):
        for target in (0, 1):
            pool = [row for row in train if row["panel"] == "common" and
                    row["condition"] == condition and row["target"] == target]
            selected.extend(rng(seed, "fit", condition, target).sample(pool, 8))
    return [dict(x, panel="fit", variant=x["panel"], source_id=x["id"]) for x in selected]


def tag(rows, block, history, name):
    if len(rows) != EXPECTED[name]:
        raise ValueError(f"{name} has {len(rows)} rows")
    return [dict(x, id=f"{block}-{history}-{name}-{i:04d}", block=block)
            for i, x in enumerate(rows)]


def build(seed, block, history):
    files = {name: tag(rows, block, history, name)
             for name, rows in train_stages(seed, block, history).items()}
    pre, final, base = evaluation(seed, block, history)
    files["pre"] = tag(shuffled(rng(seed, "eval-order", "pre"), pre), block, history, "pre")
    files["base"] = tag(shuffled(rng(seed, "eval-order", "base"), base), block, history, "base")
    for branch in ("U", "D"):
        fit = fit_rows(seed, files[branch + "_train"])
        name = branch + "_eval"
        files[name] = tag(shuffled(rng(seed, "eval-order", "final"), final + fit), block, history, name)
    return files


def write_history(seed, block, history, out):
    directory = out / block / history
    directory.mkdir(parents=True, exist_ok=False)
    info = {}
    for name, rows in build(seed, block, history).items():
        path = directory / (name + ".jsonl")
        digest = hashlib.sha256()
        with path.open("xb") as fh:
            for item in rows:
                data = (json.dumps(item, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
                digest.update(data)
                fh.write(data)
        info[path.relative_to(out).as_posix()] = dict(rows=len(rows), sha256=digest.hexdigest())
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", nargs="+", default=[f"{n:02}" for n in range(1, 9)])
    args = parser.parse_args()
    seeds = json.loads(args.seeds.read_text(encoding="utf-8-sig"))
    if len(set(args.blocks)) != len(args.blocks) or any(
            b not in {f"{n:02}" for n in range(1, 9)} or type(seeds[b]) is not int for b in args.blocks):
        raise ValueError("invalid block IDs or seeds")
    if len(set(seeds[b] for b in args.blocks)) != len(args.blocks):
        raise ValueError("repeated block seed")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError("target must be a new or empty directory")
    files = {}
    for block, history in itertools.product(args.blocks, HISTORIES):
        files.update(write_history(seeds[block], block, history, args.out))
        print(f"{block}/{history} complete", flush=True)
    info = dict(version="acl_scope_v2", blocks=args.blocks, files=files,
                seeds_sha256=hashlib.sha256(args.seeds.read_bytes()).hexdigest())
    with (args.out / "materials_manifest.json").open("x", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
