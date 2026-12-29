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
parser.add_argument("work", nargs="?", choices=["auction", "flow", "ilp"])
args = parser.parse_args()
for name in [args.work] if args.work else ["auction", "flow", "ilp"]:
    check(["./bench", name, "{}"], args.tamper, args.controls)
