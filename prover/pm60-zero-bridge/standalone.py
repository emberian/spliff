#!/usr/bin/env python3
"""Run the single-threaded C verifier in fresh processes on saved receipts."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("directories", nargs="+", type=Path)
parser.add_argument("--verifier", default="./verifier")
args = parser.parse_args()

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["device", "circuit", "instances", "k", "trial", "bytes", "standalone_ms"])
for directory in args.directories:
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise ValueError("no case CSVs")
    for case in files:
        with case.open() as f:
            for row in csv.DictReader(f):
                stem = case.parent / (case.stem + "-" + row["trial"])
                proof = stem.with_suffix(".proof")
                if proof.stat().st_size != int(row["bytes"]):
                    raise ValueError(f"length mismatch in {proof}")
                value = float(subprocess.check_output([args.verifier, stem.with_suffix(".pin"), proof]))
                writer.writerow([row[name] for name in ("device","circuit","instances","k","trial","bytes")]+[value])
