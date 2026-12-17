"""Portable training-only entry point for the old-rule adapters in Section 6."""
import argparse
from pathlib import Path
import random

from meta_reasoning.suspension.rule_revision_composition_v3 import materials
from meta_reasoning.suspension.rule_revision_composition_v3.backend import Backend, TokenizerOnly
from meta_reasoning.suspension.rule_revision_composition_v3.common import (
    RULES, SEEDS, digest, prompt, read, run_id, sha, write,
)


def prepare(data, config):
    """Rebuild the training slice of the original build_plan.py and check it."""
    if digest(data) != config["materials_sha256"]:
        raise ValueError("Unexpected materials. Use the generator's defaults.")
    materials.validate_materials(data)
    training = []
    for family in data["families"]:
        if family["split"] == "train":
            for q in family["state"]["queries"]:
                training.append(dict(id=f"train:{family['id']}:{q}", family_id=family["id"],
                                     query_id=q, prompt=prompt(family["state"], q),
                                     labels={r: family["labels"][r][q] for r in RULES}))
    if len(training) != 320 or digest(training) != config["training_sha256"]:
        raise ValueError("Training prompt/target mismatch")
    schedules = {}
    for seed in SEEDS:
        rng = random.Random(seed + 2026111000)
        order = []
        while len(order) < 600 * 4:
            epoch = list(range(len(training)))
            rng.shuffle(epoch)
            order.extend(epoch)
        schedules[str(seed)] = [order[i:i + 4] for i in range(0, 600 * 4, 4)]
    if digest(schedules) != config["schedules_sha256"]:
        raise ValueError("Training schedule mismatch")
    return training, schedules


def preflight(config, training):
    from huggingface_hub import snapshot_download
    cfg = config["backend_config"]["model"]
    root = Path(snapshot_download(cfg["model_id"], revision=cfg["revision"], local_files_only=True))
    for row in config["cache"]:
        path = root / row["file"]
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError("Pinned cache mismatch for " + row["file"])
    tok = TokenizerOnly.from_config(config["backend_config"])
    if [len(tok.encode(r["prompt"])) for r in training] != config["training_lengths"]:
        raise ValueError("Training tokenizer differs")


def train(config, training, schedules, out):
    """Reproduce the update loop from v3 run.py, without unrelated evaluation."""
    if out.exists():
        raise FileExistsError(out)
    preflight(config, training)
    out.mkdir(parents=True)
    backend = Backend.from_config(config["backend_config"])
    receipt = {"adapters": {}, "steps": 0}
    settings = config["train"]
    try:
        for seed in SEEDS:
            same_start = None
            for rule in RULES:
                tag = run_id(rule, seed)
                backend.reset_adapter(seed)
                initial = backend.fingerprint()
                if same_start is not None and initial != same_start:
                    raise RuntimeError("Initialization differs across rules")
                same_start = initial
                encoded = [backend.encode(r["prompt"], "R0") for r in training]
                for step, indices in enumerate(schedules[str(seed)], 1):
                    examples = [
                        (encoded[i], backend.word_id("true" if training[i]["labels"][rule] else "false"))
                        for i in indices
                    ]
                    if receipt["steps"] >= config["caps"]["optimizer_steps"]:
                        raise RuntimeError("Step cap exceeded")
                    lr = settings["learning_rate"] * min(1, step / settings["warmup_steps"])
                    backend.train_batch(examples, lr)
                    receipt["steps"] += 1
                if not backend.frozen_unchanged():
                    raise RuntimeError("Frozen model changed")
                info = backend.save_adapter(out / "adapters" / tag)
                del info["path"]  # File names in the receipt are relative to adapters/.
                info["initial_fingerprint"] = initial
                info["matches_archived_weights"] = (
                    info["fingerprint"] == config["original_weight_fingerprints"][tag]
                )
                receipt["adapters"][tag] = info
                if sum(x["bytes"] for x in receipt["adapters"].values()) > config["caps"]["storage_bytes"]:
                    raise RuntimeError("Storage cap exceeded")
                write(out / "receipt.json", receipt)
                print(tag, "saved", info["file"], flush=True)
    finally:
        backend.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materials", type=Path, help="Use an existing materials.json instead of rebuilding.")
    parser.add_argument("--out", type=Path, help="Train all 12 adapters in a new directory. Omit for CPU verification.")
    args = parser.parse_args()
    config = read(Path(__file__).with_name("config.json"))
    data = read(args.materials) if args.materials else materials.make()
    training, schedules = prepare(data, config)
    print("Verified 320 examples and all 3 schedules against the original training plan.")
    if args.out:
        train(config, training, schedules, args.out)


if __name__ == "__main__":
    main()

