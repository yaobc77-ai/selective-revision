"""Check the two-notice training examples against the local V2 data (optional)."""
import csv
import hashlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(folder):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["block","rule","branch","local_slots","swap_slots","swap_graphs","questions_with_two_notices","questions_requiring_opposite_answers","sha256_of_full_file"])
    for block in range(1,9):
        for rule in ("0100", "1000"):
            src = folder / f"{block:02}" / rule
            position = None
            for arm in ["U","D"]:
                data = (src / f"{arm}_train.jsonl").read_bytes()
                records = [json.loads(line) for line in data.splitlines()]
                slot = [[r[k] for k in ("slot","step","history","family","state","algo","condition","target")] for r in records]
                if position is not None:
                    assert position == slot
                position = slot
                local = [r for r in records if r["condition"] in {"N1I","N1O"}]
                swap = [r for r in local if r["panel"]=="swap"]
                assert len(local)==768 and len(swap)==512
                graphs = {r["family"] for r in swap}
                groups = defaultdict(dict)
                for r in swap:
                    groups[r["family"],r["query"]][r["condition"]] = r["target"]
                assert len(graphs)==128 and len(groups)==256
                assert all(len(g)==2 for g in groups.values())
                diff = sum(g["N1I"] != g["N1O"] for g in groups.values())
                assert diff == (256 if arm=="D" else 0)
                writer.writerow([f"{block:02}",rule,arm,len(local),len(swap),len(graphs),len(groups),diff,hashlib.sha256(data).hexdigest()])
    return out.getvalue()


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("Supply the original V2 data directory as an argument and leave assertions enabled.")
    report = summarize(Path(sys.argv[1]))
    assert report == Path(__file__).with_name("r14_training_slots.csv").read_text(encoding="utf-8")
    print("PASS all 16 U/D pairs, fixed slots, local update exposure, training file hashes")
