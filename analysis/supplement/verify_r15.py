"""Read-only R15 checks. Run with Python 3.10+ and assertions enabled.

The main study uses the archived evaluation records directly. The two follow-up
checks use the archived endpoint counts and the reader's validation summary.
"""
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile


DATA = Path(__file__).resolve().parents[1] / "evidence"
ARMS = ("noB", "B")
PROMPTS = ("B0", "N0", "N1", "FNEW")
ROLES = ("affected", "residual", "stable_true", "stable_false")
NEW_RULE = {"0100": "1100", "1000": "0000"}
INVERT_ACROSS = {"0100": "0000", "1000": "1100"}


def prediction(row):
    answer = row["parsed"]
    assert answer["status"] in ("complete", "format_error")
    if answer["status"] != "complete":
        return None  # Invalid replies stay in every relevant denominator.
    assert answer["prediction"] in (0, 1)
    return answer["prediction"]


def check_main(archive):
    with archive.open("graphs/confirmation.jsonl") as stream:
        graphs = {g["id"]: g["labels"] for g in map(json.loads, stream)}
    assert len(graphs) == 64
    question_ids, paired_inputs = {}, {}
    scores = {arm: Counter() for arm in ARMS}
    exceptions = Counter()
    examples = {}
    for rule, fmt, seed, arm in product(NEW_RULE, ("direct", "cot"), (42, 43, 44), ARMS):
        name = f"eval/symbolic_{rule}_{fmt}_{arm}_seed{seed}.jsonl"
        with archive.open(name) as stream:
            rows = list(map(json.loads, stream))
        if (rule, fmt, seed, arm) in (("1000", "direct", 43, "B"), ("1000", "cot", 44, "B")):
            examples[seed] = rows
        correct = {g: {} for g in graphs}
        for row in rows:
            if row["panel"] != "main":
                continue
            g, q = row["family_id"], row["query_id"]
            c, role = row["condition"], row["role"]
            assert c in PROMPTS and role in ROLES and (c, role) not in correct[g]
            # Each role uses the same question across prompts, arms, formats and seeds.
            assert question_ids.setdefault((rule, g, role), q) == q
            key = (rule, fmt, seed, g, c, role)
            assert paired_inputs.setdefault(key, row["prompt_sha256"]) == row["prompt_sha256"]
            old, new = graphs[g][rule][q], graphs[g][NEW_RULE[rule]][q]
            assert (old, new) == (row["old_target"], row["new_target"])
            assert (old != new) == (role == "affected")
            target = old if c in ("B0", "N0") else new
            assert target == row["target"]
            correct[g][c, role] = prediction(row) == target
            if arm == "B" and c == "N0" and graphs[g][INVERT_ACROSS[rule]][q] != target:
                assert role == "residual" and correct[g][c, role]
                exceptions[rule, g, q] += 1

        for outcomes in correct.values():
            assert len(outcomes) == 16
            change, boundary = (outcomes["N1", role] for role in ROLES[:2])
            local = change and boundary
            four = local and all(outcomes["B0", role] for role in ROLES[:2])
            six = four and all(outcomes["N0", role] for role in ROLES[:2])
            scores[arm].update(n=1, change=change, boundary=boundary,
                               local=local, four=four, six=six)

    assert len(paired_inputs) == 12 * 64 * 16
    assert [scores[a]["n"] for a in ARMS] == [768, 768]
    for metric, expected in (("change", (757, 704)), ("boundary", (65, 677)),
                             ("local", (63, 619)), ("four", (62, 616)), ("six", (62, 616))):
        assert tuple(scores[a][metric] for a in ARMS) == expected
    print("PASS 24,576 main responses. Per 768 model-graph cases (noB, B):")
    print("     N1 (63, 619), B0 + N1 (62, 616), B0 + N0 + N1 (62, 616).")

    # Bound the two-question intersection separately in each arm, without
    # assuming independence or using observed overlap. This is not a CI.
    n, b = scores["noB"], scores["B"]
    lower_b = max(0, b["change"] + b["boundary"] - b["n"])
    upper_no_b = min(n["change"], n["boundary"])
    assert (lower_b, upper_no_b) == (613, 65)
    assert (lower_b - upper_no_b, b["local"] - n["local"]) == (548, 556)
    print("PASS Local joint difference: marginal lower bound 548/768, observed 556/768.")
    assert len(exceptions) == 61 and set(exceptions.values()) == {6}
    assert Counter(rule for rule, _, _ in exceptions) == {"0100": 35, "1000": 26}
    assert sum(exceptions.values()) == 366
    print("PASS Restatement shortcut: 61 graph-rule questions, 366/366 correct for B.")
    return examples


def candidates(bits):
    # From ANY/ANY, change neither, within only, across only, or both.
    a, b, c, d = map(int, bits)
    return (a | b | c | d, (a & b) | (c & d), (a | b) & (c | d), a & b & c & d)


def check_examples(examples):
    probes = ("1100", "1010", "0000", "1111", "0010", "0001")
    assert tuple(map(candidates, probes)) == (
        (1, 1, 0, 0), (1, 0, 1, 0), (0, 0, 0, 0),
        (1, 1, 1, 1), (1, 0, 0, 0), (1, 0, 0, 0))
    for seed, expected, match, mismatch in (
            (43, (1, 1, 0, 1, 0, 1), 0, "0010"),
            (44, (0, 0, 0, 0, 0, 0), 3, "1111")):
        local = {}
        for row in examples[seed]:
            if row["panel"] == "truth_table" and row["condition"] == "N1":
                bits = row["family_id"].removeprefix("truth")
                assert bits not in local and row["target"] == candidates(bits)[1]
                local[bits] = prediction(row)
        assert set(local) == {f"{i:04b}" for i in range(16)}
        assert tuple(local[q] for q in probes) == expected
        assert {q for q in local if local[q] != candidates(q)[match]} == {mismatch}
    print("PASS ANY/ANY local examples: seed 43 differs from neither at 0010;")
    print("     seed 44 differs from both at 1111.")

    # Keep the small truth table separate from the 64 held-out graphs.
    counts = Counter((r["panel"], r["condition"], prediction(r)) for r in examples[44])
    expected = {"main": ((256, 0), (256, 0), (0, 256), (207, 49)),
                "truth_table": ((16, 0), (16, 0), (0, 16), (0, 16))}
    assert sum(counts.values()) == 4 * (256 + 16)
    for panel, cells in expected.items():
        for c, (yes, no) in zip(PROMPTS, cells, strict=True):
            assert (counts[panel, c, 1], counts[panel, c, 0]) == (yes, no)
    print("PASS Seed 44 full rule: main 207 true, 49 false; small 0 true, 16 false.")


def check_followups():
    with (DATA / "two_notice_constants.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({row["run"] for row in rows}) == 32
    for total, field, flag, expected in (
            (512, "subset_true_512", "subset_constant", 13),
            (1536, "main_true_1536", "main_constant", 8)):
        constant = 0
        for row in rows:
            true = int(row[field])
            assert 0 <= true <= total
            assert int(row[flag]) == (true in (0, total))
            constant += true in (0, total)
        assert constant == expected
    print("PASS Constant responses: 13/32 on 512 items, 8/32 on 1,536 items.")

    with (DATA / "steps.json").open(encoding="utf-8") as stream:
        validation = json.load(stream)["validation"]
    assert validation["texts"] == 24 and validation["strata"] == {"base": 8, "noop": 8, "real": 8}
    s = validation["by_kind"]["intermediate_result"]
    assert (s["agree"], s["conflict"], s["program_only"], s["reader_only"]) == (62, 0, 1, 22)
    shared = s["agree"] + s["conflict"]
    assert s["program_claims"] == shared + s["program_only"] == 63
    assert s["reader_claims"] == shared + s["reader_only"] == 84
    print("PASS Intermediate judgments: 62/63 agreed, 22/84 reader judgments missed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions by running without -O.")
    with ZipFile(DATA / "main_study.zip") as archive:
        check_examples(check_main(archive))
    check_followups()
