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

# Reuse the vendored BLAKE3 compression rounds for the one-block CDT XOF.
# Each device thread evaluates one output counter, with the same message,
# flags and order as blake3_hasher_finalize_seek.
blake = root / "third_party/blake3"
impl = (blake / "blake3_impl.h").read_text()
portable = (blake / "blake3_portable.c").read_text()
constants = impl[impl.index("static const uint32_t IV"):impl.index("/* Find index")]
rounds = portable[portable.index("INLINE uint32_t rotr32"):portable.index("INLINE void compress_pre")]
(dst / "xof.cuh").write_text(constants.replace("static const", "__device__ __constant__ const") +
                             rounds.replace("INLINE ", "FN "))
shutil.copy(here / "image.cuh", dst)
