"""Independent checks for the two studies reported on pp. 5-6 of R15.

Use without arguments to verify the portable files. With the optional path
to acl_scope_v2_20261212/data, also compare every retained graph fingerprint,
target and question directly with all 32 input files. No model is loaded.
"""
from pathlib import Path
import csv, json, hashlib, sys
from collections import Counter, defaultdict
from itertools import product

HERE = Path(__file__).resolve().parent
E = HERE.parent / "evidence"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def export_inputs(directory):
    for block, rule, branch in product(range(1, 9), ("0100", "1000"), ("U", "D")):
        source = directory / f"{block:02}" / rule / f"{branch}_eval.jsonl"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        with source.open(encoding="utf8") as handle:
            for r in map(json.loads, handle):
                if r["panel"] != "main" or r["layer"] not in ("4x3", "3x5"):
                    continue
                if r["role"] not in ("X", "Y") or r["condition"] not in ("N1I", "N1O"):
                    continue
                state = json.dumps(r["state"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                yield [f"{block:02}", rule, branch, r["family"], r["layer"], r["role"],
                       r["query"], r["condition"], str(r["target"]),
                       hashlib.sha256(state.encode()).hexdigest(), digest]


def scope():
    inputs = table(HERE / "r15_two_notices.csv")
    if len(sys.argv) > 1:
        assert sorted(export_inputs(Path(sys.argv[1]))) == sorted(list(r.values()) for r in inputs)
    graphs, queries, slots = {}, {}, set()
    for row in inputs:
        k, old, branch, g, size, role, q, condition, target, state, source = row.values()
        key = (k, old, branch, g, role, condition)
        assert key not in slots
        slots.add(key)
        assert graphs.setdefault((k, g), (size, state)) == (size, state)
        assert queries.setdefault((k, g, role), q) == q
        assert role in ("X", "Y") and condition in ("N1I", "N1O")
        assert old in ("1000", "0100") and branch in ("D", "U")
        within_is_true = (old == "1000") == (role == "X")
        assert int(target) == (within_is_true == (condition == "N1I"))
    assert len(slots) == 8 * 32 * 2 * 2 * 2 * 2
    assert Counter((k, v[0]) for (k, _), v in graphs.items()) == {
        (f"{k:02}", size): 16 for k in range(1, 9) for size in ("4x3", "3x5")}
    assert len(queries) == 512
    pairs = defaultdict(dict)
    for r in table(E / "two_notice_training_probes.csv"):
        if r["arm"] == "D" and r["kind"] == "swap" and r["condition"] in ("N1I", "N1O"):
            key = tuple(r[k] for k in ("block", "history", "family", "query"))
            assert r["condition"] not in pairs[key]
            pairs[key][r["condition"]] = r["target"], r["pred"]
    assert Counter(k[:2] for k in pairs) == {
        (f"{i:02}", rule): 32 for i in range(1,9) for rule in ("0100","1000")}
    assert all({v[0] for v in pair.values()} == {"0","1"} for pair in pairs.values())
    assert sum(len({v[1] for v in pair.values()}) == 1 for pair in pairs.values()) == 439
    assert sum(t == p for pair in pairs.values() for t,p in pair.values()) == 503
    print("PASS Table 7: 256 common test graphs, complementary questions, 16 x 32 training pairs.")


def readout():
    plan = json.loads((E / "readout_record.json").read_text(encoding="utf8"))
    predictions = {(r["run_id"], r["stage"], r["family_id"], r["query_id"]):r
                   for r in table(E / "generations.csv") if r["stage"] in ("stage1","stage2")}
    reg, cnt = set(), Counter()
    for seed_plan in plan["plan"]:
        seed = str(seed_plan["seed"])
        for side, rule in (("key","ANY/ALL"), ("partner","ANY/ANY")):
            run = seed_plan[side+"_tag"]
            if plan["stage1"][run] != "passed":
                assert seed == "23"
                continue
            assert seed in ("11", "37")
            for u in seed_plan["units"]:
                _, _, g, q = u[side+"_real"].split(":")
                assert u[side+"_real"].split(":")[2:] == u["key_real"].split(":")[2:]
                old, new = [predictions[run,stage,g,q] for stage in ("stage1","stage2")]
                assert old["status"] == "ok" and old["prediction"] == old["target"] == "1"
                assert int(new["target"]) == (rule == "ANY/ANY")
                reg.add((rule,seed,g,q))
                cnt[rule,seed,"all"] += 1
                cnt[rule,seed,"valid"] += new["status"] == "ok"
                cnt[rule,seed,"correct"] += new["status"] == "ok" and new["prediction"] == new["target"]
    assert len(reg)==80
    assert [[cnt[r,s,p] for p in ("all","valid","correct")] for r in ("ANY/ALL","ANY/ANY")
            for s in ("11","37")] == [[20,19,15],[20,10,10],[20,20,18],[20,20,20]]
    raw = table(E / "table8_same_questions.csv")
    selected = [r for r in raw if r["both_right_on_restatement"] == "1"]
    assert len(raw)==310 and len(selected)==301
    for rule, kind, n, shared, right in (("ANY/ALL","should-change",44,36,28),
                                       ("ANY/ANY","boundary",44,40,42),
                                       ("ANY/ANY","should-change",16,0,3)):
        subset = [r for r in selected if r["old_rule"] == rule and r["kind"] == kind]
        assert len(subset)==n
        assert sum((rule,r["seed"],r["family_id"],r["query_id"]) in reg for r in subset) == shared
        assert sum(r["thinking_first"]==r["right_after_update"] for r in subset) == right
    print("PASS Table 8: validity by seed, 25/40 and 38/40, 36 + 8 and 40 + 4, 3/16.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    scope()
    readout()
