"""Rebuild the two post hoc boundary comparisons from archived responses.

Python 3.10+, standard library only. Run with no arguments to check all counts
and all three CSVs without writing files. --export rebuilds just those CSVs.

Each row identifies one groups-first noB adapter and one held-out graph. The
two flags define distinct, overlapping subsets of the same 384 rows:
  paired_models: noB N1 and B N1 both wrote every group label correctly.
  same_model: noB N1 and noB FNEW both wrote every group label correctly.
N1 is a local notice. FNEW supplies both clauses. Invalid answers have no
scorable prediction and cannot pass the corresponding group-label check.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
HISTORY = EVIDENCE / "matched_history.csv"
RULES = {"0100": "ALL/ALL", "1000": "ANY/ANY"}
SEEDS = (42, 43, 44)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def bits(group):
    # Preserve order and leading zeroes when opened in a spreadsheet.
    return "b" + "".join(str(value) for value in group)


def render(groups, answer):
    parts = [f"| G{i}:\n{str(bool(v)).lower()}\n" for i, v in enumerate(groups, 1)]
    return "".join(parts) + f"| Final:\n{str(bool(answer)).lower()}\n|"


def read_run(archive, run, condition):
    data = {}
    with archive.open(f"eval/{run}.jsonl") as src:
        for line in src:
            q = json.loads(line)
            if (q["panel"], q["condition"], q["role"]) != ("main", condition, "residual"):
                continue
            graph, query = q["family_id"], q["query_id"]
            require(graph not in data, (run, graph, "duplicate boundary query"))
            require(q["id"] == f"eval:{run}:main:{condition}:{graph}:{query}:residual", q["id"])
            data[graph] = q
    require(set(data) == {f"ordered-confirm-{i:03d}" for i in range(64)}, run)
    return data


def check_prompt(q, prompts):
    key = q["prompt_sha256"]
    prompt = prompts[key]
    raw = json.dumps(prompt, ensure_ascii=False).encode("utf-8")
    require(hashlib.sha256(raw).hexdigest() == key, q["id"])
    return prompt.splitlines()


def observe(q):
    """Check every accepted parse against the original generated string."""
    parsed = q["parsed"]
    if parsed["status"] == "format_error":
        return "format_error", "", "", 0, 0
    require(parsed["status"] == "complete", q["id"])
    g, y = parsed["group_predictions"], parsed["prediction"]
    require(len(g) == len(q["reference_group_truths"]), q["id"])
    require(all(v in (0, 1) for v in [*g, y]), q["id"])
    require(q["response"] == render(g, y), q["id"])
    return "complete", bits(g), y, int(g == q["reference_group_truths"]), int(y == q["target"])


def align(archive, prompts, history, seed):
    run = f"symbolic_{history}_cot_noB_seed{seed}"
    other = f"symbolic_{history}_cot_B_seed{seed}"
    local = read_run(archive, run, "N1")
    full = read_run(archive, run, "FNEW")
    paired = read_run(archive, other, "N1")
    for graph, q in sorted(local.items()):
        w, b = full[graph], paired[graph]
        for key in ("query_id", "target", "reference_group_truths", "structured_target"):
            require(q[key] == w[key] == b[key], (q["id"], key))
        gold, groups = q["target"], q["reference_group_truths"]
        require(q["structured_target"] == render(groups, gold), q["id"])
        aggregate = all if history == "0100" else any
        require(int(aggregate(groups)) == gold, q["id"])
        require(q["prompt_sha256"] == b["prompt_sha256"], q["id"])
        left, right = check_prompt(q, prompts), check_prompt(w, prompts)
        diffs = [(x, y) for x, y in zip(left, right, strict=True) if x != y]
        require(len(diffs) == 1 and diffs[0][0].startswith("For this decision, replace")
                and diffs[0][1].startswith("For this decision, use this complete procedure"), q["id"])
        row = dict(noB_run=run, B_run=other, old_rule=RULES[history], seed=seed,
                   graph_id=graph, query_id=q["query_id"], gold_groups=bits(groups), gold_final=gold)
        for label, rec in (("noB_N1", q), ("noB_FNEW", w), ("B_N1", b)):
            row[label + "_id"] = rec["id"]
            for field, value in zip(("status", "groups", "final", "groups_ok", "final_ok"),
                                    observe(rec), strict=True):
                row[label + "_" + field] = value
        row["paired_models"] = row["noB_N1_groups_ok"] * row["B_N1_groups_ok"]
        row["same_model"] = row["noB_N1_groups_ok"] * row["noB_FNEW_groups_ok"]
        yield row


def summarize(rows, subset):
    second = "B_N1_final_ok" if subset == "paired_models" else "noB_FNEW_final_ok"
    counts = Counter((r["noB_N1_final_ok"], r[second]) for r in rows if r[subset])
    return dict(n=len(rows), both_g_correct=sum(counts.values()), both_y_correct=counts[1, 1],
                before_y_error=counts[0, 0] + counts[0, 1], after_y_error=counts[0, 0] + counts[1, 0],
                wrong_to_right=counts[0, 1], right_to_wrong=counts[1, 0])


def verify_history(rows, legacy):
    comparison_rows = []
    for subset, key, partner in (("paired_models", "noB→B", "B_run"),
                                 ("same_model", "N1→FNEW", "noB_run")):
        prior = legacy.pop((rows[0]["noB_run"], key))
        stats = summarize(rows, subset)
        require(prior["paired_run"] == rows[0][partner], prior)
        require(stats == {name: int(prior[name]) for name in stats}, (stats, prior))
        comparison_rows.append(dict(noB_run=rows[0]["noB_run"], old_rule=rows[0]["old_rule"],
                                    seed=rows[0]["seed"], subset=subset, **stats))
    return comparison_rows


def check_csv(name, rows, export):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = HERE / name
    if export:
        path.write_bytes(buf.getvalue().encode("utf-8-sig"))
    with path.open(encoding="utf-8-sig", newline="") as src:
        require(list(csv.reader(src)) == list(csv.reader(io.StringIO(buf.getvalue()))), path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="write and verify the local CSVs")
    args = parser.parse_args()
    with HISTORY.open(encoding="utf-8-sig", newline="") as src:
        prior = list(csv.DictReader(src))
    legacy = {(r["run_id"], r["comparison"]): r for r in prior}
    require(len(legacy) == len(prior) == 12, HISTORY)
    rows, summary = [], []
    with ZipFile(EVIDENCE / "main_study.zip") as archive:
        prompts = json.loads(archive.read("prompts.json"))
        for h, s in itertools.product(RULES, SEEDS):
            batch = list(align(archive, prompts, h, s))
            rows.extend(batch)
            summary.extend(verify_history(batch, legacy))
    require(not legacy and len(rows) == 384, "incomplete cross-check")
    for subset, expected in (("paired_models", (384, 181, 6, 175, 0, 175, 0)),
                             ("same_model", (384, 214, 8, 206, 50, 156, 0))):
        stats = summarize(rows, subset)
        require(tuple(stats.values()) == expected, (subset, stats))
        n = stats["both_g_correct"]
        print(f"{subset}: {n - stats['before_y_error']}/{n} to {n - stats['after_y_error']}/{n}")
        print(f"  wrong to right {stats['wrong_to_right']}, right to wrong {stats['right_to_wrong']}, "
              f"both right {stats['both_y_correct']}, both wrong {stats['after_y_error'] - stats['right_to_wrong']}")
    intersection = sum(r["paired_models"] and r["same_model"] for r in rows)
    require(intersection == 171, intersection)
    invalid = [sum(r[k + "_status"] == "format_error" for r in rows)
               for k in ("noB_N1", "noB_FNEW", "B_N1")]
    require(invalid == [1, 0, 1], invalid)
    require(all(not (r["same_model"] or r["paired_models"]) for r in rows
                if "format_error" in r.values()), "invalid response on retained row")
    print(f"Overlap {intersection}/384. Format errors in noB N1, noB FNEW, B N1: {invalid}.")
    # Table 6 compares N1 and FNEW on the full panel and its nested subset.
    # The 181-case B vs noB comparison uses the same N1 examples but a different filter.
    table = []
    for label, subset, expected in (
        ("all", rows, (384, 16, 255, 240, 1, 15, 128)),
        ("both_group_vectors_correct", [r for r in rows if r["same_model"]], (214, 8, 164, 156, 0, 8, 50)),
        ("remaining", [r for r in rows if not r["same_model"]], (170, 8, 91, 84, 1, 7, 78))):
        c = Counter((r["noB_N1_final_ok"], r["noB_FNEW_final_ok"]) for r in subset)
        combo = (len(subset), c[1, 1]+c[1, 0], c[1, 1]+c[0, 1], c[0, 1], c[1, 0], c[1, 1], c[0, 0])
        require(combo == expected, (label, combo))
        result = dict(zip(("n", "local_right", "full_right", "wrong_to_right", "right_to_wrong",
                           "both_right", "both_wrong"), combo, strict=True))
        table.append(dict(subset=label, **result))
        print(f"{label}: {combo[1]}/{combo[0]} under N1, {combo[2]}/{combo[0]} under FNEW")
    for key in set(table[0]) - {"subset"}:
        require(table[0][key] == table[1][key] + table[2][key], key)
    check_csv("table6_posthoc.csv", table, args.export)
    check_csv("matched_384.csv", rows, args.export)
    check_csv("matched_by_model.csv", summary, args.export)
    print("All three files agree with the archived responses and the per-model reference counts.")


if __name__ == "__main__":
    main()
