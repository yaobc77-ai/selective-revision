"""Offline checks of the R16 additions. Python 3.10+, standard library only.

With no arguments, check archived B(44) responses and the portable per-branch
training counts against the earlier file manifest. Supply the original V2 data
directory to recompute every training target and count from the 32 branch files.
The shared first 160 steps precede the two branches and are outside these counts.
"""
from collections import Counter
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
FIELDS = ("block", "rule", "branch", "local_slots", "local_distinguishing",
          "full_slots", "full_distinguishing", "other_slots", "sha256_of_full_file")
KEYS = tuple(product((f"{i:02}" for i in range(1, 9)), ("0100", "1000"), ("U", "D")))


def check_boundary():
    seen = set()
    n_labels = 0
    with ZipFile(HERE.parent / "evidence" / "main_study.zip") as archive:
        with archive.open("eval/symbolic_1000_cot_B_seed44.jsonl") as source:
            for row in map(json.loads, source):
                if (row["panel"], row["condition"], row["role"]) != ("main", "N1", "residual"):
                    continue
                assert row["family_id"] not in seen
                seen.add(row["family_id"])
                gold, parsed = row["reference_group_truths"], row["parsed"]
                assert row["target"] == 1 and any(gold)
                assert parsed["status"] == "complete" and parsed["prediction"] == 0
                assert parsed["group_predictions"] == [0] * len(gold)
                expected = "".join(f"| G{i+1}:\nfalse\n" for i in range(len(gold)))
                assert row["response"] == expected + "| Final:\nfalse\n|"
                n_labels += len(gold)
    assert seen == {f"ordered-confirm-{i:03}" for i in range(64)} and n_labels == 166
    print("PASS ANY/ANY B(44): 64 valid local boundary responses, 166 false labels, 0/64 exact vectors.")


def training_counts(folder, block, rule, branch):
    """A slot distinguishes the updates iff the two mixed rules disagree."""
    raw = (folder / block / rule / f"{branch}_train.jsonl").read_bytes()
    counts = Counter()
    old = "ALL" if rule == "0100" else "ANY"
    within, across = ("P", "Q") if rule == "0100" else ("Q", "P")
    algos = {"N1I": within, "N1O": across, "FP": "P", "FQ": "Q",
             "B0": old, "N0I": old, "N0O": old, "R": old}
    for i, row in enumerate(map(json.loads, raw.splitlines())):
        assert (row["block"], row["history"]) == (block, rule)
        assert (row["step"], row["slot"]) == (161 + i // 4, 1 + i % 4)
        state = row["state"]
        revoked = {(e["target"], e["scope"], e["version"]) for e in state["events"]}
        facts = {f["id"]: f["active"] and (f["id"], f["scope"], f["version"]) not in revoked
                 for f in state["facts"]}
        groups = next(v["groups"] for v in state["results"] if v["id"] == row["query"])
        bits = [[facts[member] for member in group] for group in groups]
        answers = {"P": all(map(any, bits)), "Q": any(map(all, bits)),
                   "ALL": all(map(all, bits)), "ANY": any(map(any, bits))}
        condition = row["condition"]
        assert row["algo"] == algos[condition] and row["target"] == answers[row["algo"]]
        kind = {"N1I": "local", "N1O": "local", "FP": "full", "FQ": "full"}.get(condition, "other")
        counts[kind] += 1
        counts[kind + "_diff"] += answers["P"] != answers["Q"]
    return [block, rule, branch, str(counts["local"]), str(counts["local_diff"]),
            str(counts["full"]), str(counts["full_diff"]), str(counts["other"]), sha256(raw).hexdigest()]


def check_counts(folder=None):
    with (HERE / "r14_training_slots.csv").open(encoding="utf-8-sig", newline="") as source:
        manifest = {(r["block"], r["rule"], r["branch"]): r for r in csv.DictReader(source)}
    with (HERE / "r16_training_counts.csv").open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        assert tuple(next(reader)) == FIELDS
        rows = list(reader)
    assert set(manifest) == set(KEYS) and [tuple(r[:3]) for r in rows] == list(KEYS)
    for row in rows:
        key = tuple(row[:3])
        prior = manifest[key]
        assert row[-1] == prior["sha256_of_full_file"] and row[3] == prior["local_slots"]
        assert int(row[4]) == 2 * int(prior["questions_requiring_opposite_answers"])
        local, full = (0, 704) if key[2] == "U" else (512, 192)
        assert list(map(int, row[3:8])) == [768, local, 768, full, 224], key
        if folder is not None:
            assert training_counts(folder, *key) == row, key
    print("PASS 32 branch summaries and prior hashes. Distinguishing slots per branch (U, D):")
    print("     local (0, 512) of 768, full (704, 192) of 768. Other prompts: 224 slots.")
    if folder is not None:
        print("PASS Recomputed targets and counts from all 56,320 branch training rows.")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        raise SystemExit("Run with assertions enabled: python -B verify_r16.py [V2_DATA_DIRECTORY]")
    check_boundary()
    check_counts(Path(sys.argv[1]) if len(sys.argv) == 2 else None)
