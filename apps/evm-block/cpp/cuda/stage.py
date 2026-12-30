"""Collect the CUDA translation unit and its shared Ampere tiles."""
from pathlib import Path
import shutil
import sys

here = Path(__file__).resolve().parent
root = here.parents[3]
amp = root / "prover/cuda-tensorcore/ampere"
dst = Path(sys.argv[1])
dst.mkdir(parents=True, exist_ok=True)
definitions = (amp / "kernels.cu").read_text().split('#include "projection.cuh"')
if len(definitions) != 2:
    raise ValueError("expected shared field definitions")
(dst / "field.cuh").write_text(definitions[0])
for name in ["leaf.cuh", "binary_tiles.cuh", "shared_b4.cuh"]:
    shutil.copy(amp / name, dst)
# Osaka uses native 256-bit rings, as does the slot prover.
shutil.copy(root / "apps/solana-slot/cuda/b4_tile.cuh", dst)
for name in ["osaka.cu", "bench.cpp", "build.cmd", "run.ps1"]:
    shutil.copy(here / name, dst)
