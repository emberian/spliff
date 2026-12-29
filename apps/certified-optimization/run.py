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
workloads = ["auction", "flow", "ilp"]
parser.add_argument("work", nargs="?", choices=workloads)
args = parser.parse_args()
check_batch(["./bench", args.work or "all", "{}"], [""] if args.work else workloads,
            controls=args.controls, tamper=args.tamper)
