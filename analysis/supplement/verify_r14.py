"""Read-only checks of the examples and counts used in R14, using archived answers."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT / "supplement"
EVIDENCE = ROOT / "evidence"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def endpoint(archive, mode, arm, rule, seed):
    name = f"symbolic_{rule}_{mode}_{arm}_seed{seed}"
    graphs = defaultdict(dict)
    totals = Counter()
    with archive.open(f"eval/{name}.jsonl") as stream:
        for line in stream:
            row = json.loads(line)
            if row["panel"] != "main":
                continue
            slot = row["condition"], row["role"]
            graph = row["family_id"]
            assert slot not in graphs[graph]
            p = row["parsed"]
            correct = int(p["status"] == "complete" and p["prediction"] == row["target"])
            graphs[graph][slot] = correct
            totals[slot] += correct
    assert len(graphs) == 64 and len(totals) == 16
    assert all(set(g) == set(totals) for g in graphs.values())
    local = {key: (x["N1", "affected"], x["N1", "residual"]) for key, x in graphs.items()}
    both = {key for key, pair in local.items() if all(pair)}
    complete = {key for key, g in graphs.items() if all(g.values())}
    return local, totals, both, complete


def main():
    if not __debug__:
        raise RuntimeError("Leave assertions enabled.")
    counts = Counter()
    results = {}
    examples = {}
    with zipfile.ZipFile(EVIDENCE / "main_study.zip") as archive:
        for pair in csv_rows(SUPP / "r13_pair_effects.csv"):
            key = pair["pair"]
            rule, mode, seed = key.split("_")
            for arm in ["noB", "B"]:
                local, scores, both, complete = endpoint(archive, mode, arm, rule, seed)
                results[key, arm] = local
                correct = [scores["N1", "affected"], scores["N1", "residual"], len(both), len(complete)]
                assert correct == [int(pair[x+"_"+arm]) for x in ("should_change", "boundary", "local_joint", "all16_joint")]
                counts[arm, "pass"] += min(scores.values()) >= 61
                counts[arm, "pass-local"] += min(correct[:2]) >= 61
                if arm == "B" and rule == "0100" and seed == "42":
                    assert len(both) == 60 and len(complete) == 59
                    examples[mode] = scores, both, complete
            for graph, (ca, ba) in results[key, "noB"].items():
                cb, bb = results[key, "B"][graph]
                counts["preserved"] += ca and cb and not ba and bb
                counts["trade"] += ca and not cb and not ba and bb
                counts["lost"] += ca and not cb
                counts["gained"] += cb and not ca
            if int(pair["should_change_delta_n"]) < 0:
                counts["declines"] += 1
                assert int(pair["local_joint_delta_n"]) > 0
        assert len(results) == 24
        assert [counts[arm, key] for arm in ("noB", "B") for key in ("pass-local", "pass")] == [0, 0, 7, 4]
        assert [counts[k] for k in ("preserved", "trade", "lost", "gained", "declines")] == [562, 48, 62, 9, 6]
        first, second = examples["direct"], examples["cot"]
        assert min(first[0].values()) == first[0]["N1", "affected"] == 61
        assert {k:v for k,v in second[0].items() if v < 61} == {("N1", "residual"):60, ("FNEW", "residual"):59}
        assert [len(first[i] & second[i]) for i in [1, 2]] == [56, 55]
        print("PASS 24 paired models, 64 shared graphs, 16 conditions and post hoc seed-42 illustration")
        extras = csv_rows(SUPP / "r14_answer_first.csv")
        assert len(extras) == 6
        for r in extras:
            _, s, _, _ = endpoint(archive, "ans_first", "B", r["rule_id"], r["seed"])
            values = [s["N1", "residual"], s["N1", "affected"], min(s.values())]
            assert values == [int(r[name]) for name in ["boundary_correct", "change_correct", "weakest_condition"]]
            counts["boundary-only"] += values[0] >= 61 > values[1]
            counts["all"] += values[2] >= 61
        assert (counts["boundary-only"], counts["all"]) == (3, 1)
        print("PASS six unpaired answer-first adapters")
    matched = csv_rows(SUPP / "matched_384.csv")
    assert len(matched) == 384
    assert Counter((x["paired_models"],x["same_model"]) for x in matched) == {("1","1"):171, ("0","1"):43, ("1","0"):10, ("0","0"):160}
    selected = [x for x in matched if x["paired_models"] == "1"]
    assert not any(x["seed"] == "44" and x["old_rule"] == "ANY/ANY" for x in selected)
    sample, = [x for x in matched if x["seed"] == "42" and x["old_rule"] == "ALL/ALL"
               and x["graph_id"] == "ordered-confirm-002" and x["query_id"] == "n9509"]
    assert sample["gold_groups"] == "b10" and sample["gold_final"] == "0"
    assert sample["paired_models"] == sample["same_model"] == "1"
    assert [sample[x+"_final"] for x in ["noB_N1","noB_FNEW","B_N1"]] == ["1", "0", "0"]
    print("PASS separate filters, original group-label example and constant-response exclusion")


if __name__ == "__main__":
    main()
