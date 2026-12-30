#!/usr/bin/env python3
"""Copy just the source and four descriptors into a fresh, out-of-tree build."""
import argparse
from pathlib import Path
from shutil import copy2

here = Path(__file__).resolve().parent
root = here.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
dest = parser.parse_args().directory.resolve()
if dest == root or root in dest.parents:
    parser.error("choose a directory outside the checkout")
dest.mkdir(parents=True, exist_ok=False)

def copy(path):
    target = dest / path.relative_to(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    copy2(path, target)

for path in here.iterdir():
    if path.name == "Makefile" or path.suffix in (".c", ".cpp", ".cu", ".glsl", ".h", ".hpp", ".mjs", ".py"):
        copy(path)
for path in (here / "freestanding").glob("*.h"):
    copy(path)
for path in (root / "third_party/blake3").iterdir():
    if path.name == "LICENSE_CC0" or path.suffix in (".h", ".c", ".S"):
        copy(path)
copy(here.parent / "blake3-x86.mk")
for name in ("sha256", "blake3", "simon128", "rv64im"):
    copy(here.parent / "cones" / (name + ".cone"))
print(dest / here.relative_to(root))
