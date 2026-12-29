"""Check every public test vector without reusing test coins for ordinary proofs."""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmark import arities, arms, workloads


def check(which, out):
    reference = {}
    for line in Path("compact.sha256").read_text().splitlines():
        digest, name = line.split()
        reference[name] = digest
    for k in arities:
        for work in workloads:
            prefix = out / f"{k}-{work}"
            if which == "npu":
                env = dict(
                    os.environ, DEPTH="16384", COL_B="1", OPENBLAS_NUM_THREADS="1", NPU_RUNTIME="hrx"
                )
                subprocess.run(
                    [sys.executable, "-u", "npu_prove.py", "kat", str(k), work, prefix],
                    check=True,
                    env=env,
                )
            else:
                subprocess.run([f"./cone-{which}{k}", "kat", work, "both", "0", prefix], check=True)
                subprocess.run([f"./cone-verify{k}", "verify-kat", work, "both", "0", prefix], check=True)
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
    args = parser.parse_args()
    if args.out is None:
        with tempfile.TemporaryDirectory(dir="build") as tmp:
            check(args.engine, Path(tmp))
    else:
        args.out.mkdir(parents=True)
        check(args.engine, args.out)
