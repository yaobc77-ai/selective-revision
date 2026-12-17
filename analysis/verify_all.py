"""Recompute the report's numerical checks without training or model inference."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CHECKS = (
    "evidence/verify.py",
    "supplement/verify_matched.py",
    "supplement/verify_r12.py",
    "supplement/verify_r13.py",
    "supplement/verify_r14.py",
    "supplement/verify_r15.py",
    "supplement/verify_r15_secondary.py",
    "supplement/verify_r16_main.py",
    "supplement/verify_r16.py",
)
OPTIONAL = (
    "supplement/check_training_slots.py",
    "supplement/verify_r15_secondary.py",
    "supplement/verify_r16.py",
)


def check(script, *args):
    print("\n---", script, "---", flush=True)
    subprocess.run(
        [sys.executable, "-X", "utf8", "-B", HERE / script, *args],
        cwd=HERE, check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--two-notice-data", type=Path,
                        help="Optional directory containing 01/0100/U_train.jsonl etc.")
    args = parser.parse_args()
    if sys.version_info < (3, 10) or not __debug__:
        parser.error("Use Python 3.10 or later, with assertions enabled.")
    for script in CHECKS:
        check(script)
    if args.two_notice_data:
        data = args.two_notice_data.resolve(strict=True)
        for script in OPTIONAL:
            check(script, data)
    print(f"\nPASS: {len(CHECKS)} portable checks. "
          + ("Three optional file comparisons passed." if args.two_notice_data
             else "Optional comparisons with original two-notice files skipped."))


if __name__ == "__main__":
    main()
