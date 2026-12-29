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
parser.add_argument("--wide", action="store_true")
args = parser.parse_args()
check(["./prove", "{}"] + (["wide"] if args.wide else []), args.tamper, args.controls)
