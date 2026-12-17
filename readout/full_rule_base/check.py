"""Check the archived full-rule scores, or parse a complete local generation file."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from deployment.answer_parser import parse_answer
from deployment.runtime_common import read, validate_cases

HERE = Path(__file__).resolve().parent


def read_rows(source):
    if source is None:
        with (HERE / "full_base.csv").open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)
    else:
        with source.open(encoding="utf8") as stream:
            for row in map(json.loads, stream):
                answer = parse_answer(row["text"], row["mode"], row["finish_reason"])
                if answer != row["parsed"]:
                    raise ValueError("stored parse differs from direct parse")
                yield dict(row, strict_prediction=answer["strict_prediction"])


def verify(source=None):
    prompts = validate_cases(read(HERE / "materials/requests.json"))
    targets = {r["id"]: r for r in prompts}
    pending = {(key, mode) for key in targets for mode in ("R0", "R2")}
    correct = Counter()
    for r in read_rows(source):
        k, mode = r["id"], r["mode"]
        pending.remove((k, mode))
        req = targets[k]
        if (int(r["target"]), int(r["seed"]), r["prompt_sha256"]) != (
                req["target"], req["generation_seed"], req["prompt_sha256"]):
            raise ValueError("prompt, seed or label differs for " + k)
        pred = r["strict_prediction"]
        if pred in ("", None):
            continue  # All 256 requests remain in each denominator.
        if r["finish_reason"] != "stop" or str(pred) not in ("0", "1"):
            raise ValueError("invalid strict prediction for " + k)
        correct[mode] += int(pred) == req["target"]
    if pending:
        raise ValueError(f"Missing {len(pending)} rows. The panel is incomplete.")
    for mode in ("R0", "R2"):
        print(f"{mode}: {correct[mode]}/256 ({correct[mode]/256:.1%})")
    if source is None and correct != {"R0": 97, "R2": 254}:
        raise ValueError("archived results differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation", nargs="?", type=Path)
    verify(parser.parse_args().generation)
