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
profile = parser.add_mutually_exclusive_group()
profile.add_argument("--wide", action="store_true")
profile.add_argument("--both", action="store_true")
args = parser.parse_args()
command = ["./prove", "{}"]
if args.wide or args.both:
    command.append("both" if args.both else "wide")
check_batch(command, ["small", "wide"] if args.both else [""],
            controls=args.controls, tamper=args.tamper)
