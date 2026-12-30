"""Check every public test vector without reusing test coins for ordinary proofs."""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmark import arities, arms, workloads


def check(which, out, small):
    binary = "cone" if small else "cone-v6"
    reference = {}
    for line in (
        Path("q36-v8.sha256" if small else "q36-v6.sha256").read_text().splitlines()
    ):
        digest, name = line.split()
        reference[name] = digest
    for k in arities:
        for work in workloads:
            prefix = out / f"{k}-{work}"
            if which == "npu":
                env = dict(
                    os.environ,
                    DEPTH="16384",
                    COL_B="1",
                    OPENBLAS_NUM_THREADS="1",
                    NPU_RUNTIME="hrx",
                )
                subprocess.run(
                    [sys.executable, "-u", "npu_prove.py", "kat", str(k), work, prefix],
                    check=True,
                    env=env,
                )
            else:
                subprocess.run(
                    [f"./{binary}-{which}{k}", "kat", work, "both", "0", prefix],
                    check=True,
                )
                subprocess.run(
                    [f"./{binary}-verify{k}", "verify-kat", work, "both", "0", prefix],
                    check=True,
                )
            for arm in arms:
                path = Path(f"{prefix}.{arm}.proof")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != reference.pop(path.name):
                    raise ValueError(f"{which} mismatch {path.name} {digest}")
                print("PASS", which, path.name, digest, flush=True)
    if reference:
        raise ValueError("untested vectors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["gpu", "host", "npu"])
    parser.add_argument("--out", type=Path, help="retain files in a new directory")
    parser.add_argument("--v6", action="store_true")
    args = parser.parse_args()
    if args.v6 and args.engine == "npu":
        parser.error("the NPU runner uses the current compact binary")
    small = not args.v6
    if args.out is None:
        with tempfile.TemporaryDirectory(dir="build") as tmp:
            check(args.engine, Path(tmp), small)
    else:
        args.out.mkdir(parents=True)
        check(args.engine, args.out, small)
