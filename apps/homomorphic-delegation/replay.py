#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import sys

os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path("../../prover/apple-metal").resolve()))
from check_batch import check_batch

parser = argparse.ArgumentParser()
parser.add_argument("--tamper", action="store_true")
parser.add_argument("--controls", action="store_true")
modes = ["seed", "tape", "delta", "stream"]
parser.add_argument("mode", nargs="?", choices=modes)
parser.add_argument("work", nargs="?", choices=["sha", "simon"])
args = parser.parse_args()
for circuit in [args.work] if args.work else ["simon", "sha"]:
    check_batch(["./suite", args.mode or "all", circuit, "{}"], [""] if args.mode else modes,
                controls=args.controls, tamper=args.tamper)
