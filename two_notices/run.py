"""Create a fresh blinded packet or run one matched pair in an existing allocation."""
import argparse
import json
import os
from pathlib import Path
import shutil
from meta_reasoning.suspension.acl_scope_v2 import offline, worker
from meta_reasoning.suspension.acl_scope_v2.offline import read, rows, sha, write, require

HERE = Path(__file__).resolve().parent


def prepare(data, audit, root):
    checks = read(audit)
    require(checks["passed"] and checks["full_matrix"] and checks["rows"] == 213504,
            "need a successful full data audit")
    root.mkdir(exist_ok=False, parents=True)
    for name in ("backend.json", "protocol.json"):
        shutil.copyfile(HERE / name, root / name)
    for rel, hashes in read(HERE / "input_hashes.json").items():
        source = data / rel
        require(sha(source) == checks["files"][rel]["sha256"] == hashes["gold"], rel)
        target = root / "data" / rel
        target.parent.mkdir(exist_ok=True, parents=True)
        train = source.stem == "stage1" or source.stem.endswith("_train")
        keys = ("id", "prompt", "target", "panel") if train else ("id", "prompt")
        with target.open("x", encoding="utf8", newline="\n") as f:
            for row in rows(source):
                f.write(json.dumps({k:row[k] for k in keys}, separators=(",", ":"), ensure_ascii=False)+"\n")
        require(sha(target) == hashes["runtime"], "runtime projection mismatch: " + rel)
    write(root / "manifest.json", {f.relative_to(root).as_posix():sha(f)
                                  for f in root.rglob("*") if f.is_file()})
    manifest = sha(root / "manifest.json")
    for pair in offline.pairs():
        worker.run(root, pair, manifest, check_only=True)
    offline.check(root / "data", read(root / "backend.json"), root / "hf",
                  actual=True, reference=HERE / "local_tokens")
    write(root / "hf/bound.json", {"manifest": manifest})


def allocated_pair(root, pair):
    # No scheduler submission or emulation. The installed worker checks the
    # job, project, owner, resource request, actual device and wall time.
    require(pair in offline.pairs(), "unknown pair")
    job = os.environ.get("JOB_ID", "")
    require(job.isdigit() and os.environ.get("SCC_PROJECT"), "active authorized Grid Engine allocation required")
    manifest = sha(root / "manifest.json")
    require(read(root / "hf/bound.json")["manifest"] == manifest, "token check does not match packet")
    folder = root / "attempts" / pair.replace("/", "_")
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "attempt.json", dict(status="submitted", job_id=job, manifest_sha256=manifest))
    worker.run(root, pair, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    prep = cmds.add_parser("prepare")
    prep.add_argument("data", type=Path)
    prep.add_argument("audit", type=Path)
    prep.add_argument("packet", type=Path)
    job = cmds.add_parser("pair")
    job.add_argument("packet", type=Path)
    job.add_argument("pair", choices=offline.pairs())
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, args.audit, args.packet.resolve())
    else:
        allocated_pair(args.packet.resolve(), args.pair)
