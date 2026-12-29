#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import sys

os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path("../receipts").resolve()))
from check import check

parser = argparse.ArgumentParser()
parser.add_argument("--tamper", action="store_true")
parser.add_argument("--controls", action="store_true")
parser.add_argument("mode", nargs="?", choices=["seed", "tape", "delta", "stream"])
parser.add_argument("work", nargs="?", choices=["sha", "simon"])
args = parser.parse_args()
for circuit in [args.work] if args.work else ["simon", "sha"]:
    for mode in [args.mode] if args.mode else ["seed", "tape", "delta", "stream"]:
        check(["./suite", mode, circuit, "{}"], args.tamper, args.controls)
