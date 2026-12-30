"""Measure fresh single-thread native verifiers on the public Spark and Q4TEXT files."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess


def measure(case, command):
    samples = []
    for trial in range(-2, 11):
        text = subprocess.check_output(command, text=True)
        match = re.search(r"^ACCEPT .*?cpu_wall_ms=([0-9.]+)$", text, re.MULTILINE)
        if match is None:
            raise RuntimeError(f"{case} did not return an acceptance time")
        if trial >= 0:
            samples.append(float(match[1]))
    print(json.dumps(dict(case=case, trials=len(samples), median_ms=statistics.median(samples),
                          min_ms=min(samples), max_ms=max(samples), samples_ms=samples)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spark", type=Path, help="accepted-proof directory")
    parser.add_argument("--qwen", type=Path, help="Q4TEXT fixture directory")
    args = parser.parse_args()
    if not (args.spark or args.qwen):
        parser.error("supply --spark, --qwen or both")
    os.environ.update(RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      VECLIB_MAXIMUM_THREADS="1")
    release = Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release"
    if args.spark:
        for name in ["61-4", "8-1"]:
            measure(name, [release / "examples/spark_verify", args.spark / "model",
                           args.spark / f"{name}.req", args.spark / f"{name}.bin"])
    if args.qwen:
        measure("Q4TEXT", [release / "sglang_tpu_prove", "verify-qwen4",
                           args.qwen / "qwen4_35b.model", args.qwen / "qwen4_35b_64tok.req",
                           args.qwen / "qwen4_35b_64tok.bin"])
