"""Regenerate Section 5 counts from the recorded decisions or a fresh run."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from meta_reasoning.suspension.acl_scope_v2 import analysis as locked
from meta_reasoning.suspension.acl_scope_v2.offline import read, rows, require, sha

HERE = Path(__file__).resolve().parent


def unpack(data, target):
    # Only the ordered direct-parser outputs were retained here. Invalid strings
    # all receive the same score, so replay represents each as an empty string.
    hashes = read(HERE / "input_hashes.json")
    decisions = read(HERE / "decisions.json")
    require(len(decisions) == 64, "missing evaluation files")
    for rel, chars in decisions.items():
        source = data / rel
        require(sha(source) == hashes[rel]["gold"], "rebuild the exact source data: " + rel)
        output = target / rel
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf8") as f:
            for r, code in zip(rows(source), chars, strict=True):
                answer = {"0": "false", "1": "true", "?": ""}[code]
                f.write(json.dumps(dict(id=r["id"], prompt_sha256=locked.sha(r["prompt"]),
                                        text=answer, prediction=locked.direct(answer))) + "\n")


def report(data, results, out):
    summary = locked.analyze(data, results, out)
    require(summary["complete"], summary["issue"])
    counts = Counter()
    same = correct = total = 0
    constants = Counter()
    for block in locked.BLOCKS:
        for history in locked.HISTORIES:
            for arm in ("U", "D"):
                records, check = locked.read_file(data, results, block, history, arm + "_eval")
                require(check["status"] == "complete", check)
                held = [r for r in records if r.panel == "main" and r.layer in locked.HELD]
                require(len(held) == 1536, "held-out panel mismatch")
                subset = [r for r in held if r.role in locked.FOUR and r.condition in locked.NEW + locked.FULL]
                require(len(subset) == 512, "four-role subset mismatch")
                for panel in (subset, held):
                    constants[len(panel)] += len({r.pred for r in panel}) == 1 and panel[0].pred is not None
                for kind, names in (("local", locked.NEW), ("full", locked.FULL)):
                    groups = defaultdict(list)
                    for r in held:
                        if r.role in locked.XY and r.condition in names:
                            groups[r.family].append(r)
                    require(len(groups) == 32 and all(len(x) == 4 for x in groups.values()), "incomplete graph")
                    counts[arm, kind, history] += sum(locked.success(x) for x in groups.values())
                    counts[arm, kind, "answers"] += sum(r.ok for x in groups.values() for r in x)
                if arm == "D":
                    fit = defaultdict(list)
                    for r in records:
                        if r.panel == "fit" and r.variant == "swap" and r.condition in locked.NEW:
                            fit[r.family, r.role].append(r)
                    require(len(fit) == 32 and all(len(p) == 2 and {r.target for r in p} == {0, 1}
                                                    for p in fit.values()), "training-pair mismatch")
                    same += sum(p[0].pred == p[1].pred for p in fit.values())
                    correct += sum(r.ok for p in fit.values() for r in p)
                    total += len(fit)
    print("History 0100 = ALL/ALL, history 1000 = ANY/ANY")
    for kind in ("local", "full"):
        for arm in ("U", "D"):
            a, b = (counts[arm, kind, h] for h in locked.HISTORIES)
            print(kind, arm, f"graphs {a}/256, {b}/256, pooled {a+b}/512,",
                  f"individual answers {counts[arm,kind,'answers']}/2048")
    print("First registered gate:", summary["gates"][0])
    print(f"D training check: {same}/{total} same response, {correct}/{total*2} correct answers")
    print("Constant responses by panel size:", dict(constants))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--results", type=Path, help="Optional original worker prediction directory")
    args = ap.parse_args()
    if args.results:
        report(args.data, args.results, args.out)
    else:
        with TemporaryDirectory(dir=args.out.resolve().parent) as tmp:
            unpack(args.data, Path(tmp))
            report(args.data, Path(tmp), args.out)

