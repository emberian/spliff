import sys
sys.path[:] = [p for p in sys.path if p not in ("", ".")]
# Private child of Xdna2. Only control bytes cross the pipes.
import mmap
import os

ack = os.dup(1)
os.dup2(2, 1)  # Compiler/runtime diagnostics must never look like completions.

import numpy as np
from aie import iron
try:
    from iron.operators.gemm import GEMM, Precision
except ModuleNotFoundError as error:
    if error.name not in ("iron", "iron.operators", "iron.operators.gemm"):
        raise
    from aie.iron.operators.gemm import GEMM, Precision

n, depth = map(int, sys.argv[2:])
size = n * depth
pitch = 2 * size + np.dtype(np.int32).itemsize * n * n
with open(sys.argv[1], "r+b", buffering=0) as f:
    if os.fstat(f.fileno()).st_size != 2 * pitch:
        raise RuntimeError("XDNA tile layout mismatch")
    shared = mmap.mmap(f.fileno(), 2 * pitch)


def views(base):
    a = np.ndarray((n, depth), np.int8, shared, base)
    b = np.ndarray((n, depth), np.int8, shared, base + size)
    c = np.ndarray((n, n), np.int32, shared, base + 2 * size)
    return a, b, c


slots = [views(0), views(pitch)]
gemm = GEMM(M=n, K=depth, N=n, tile_m=32, tile_k=64, tile_n=32,
            num_aie_columns=8, b_col_maj=True, input_dtype=np.int8,
            output_dtype=np.int32, precision=Precision.HIGHEST)
gemm.compile()
x = iron.zeros((n, depth), dtype=np.int8, device="npu")
y = iron.zeros((n, depth), dtype=np.int8, device="npu")
z = iron.zeros((n, n), dtype=np.int32, device="npu")
if "hrx" not in str(type(z)).lower():
    raise RuntimeError("expected HRX NPU tensors")
# Exercise both signs, cancellation, and the column-major B view before
# accepting any witness data. The next submission overwrites both inputs.
with x.overwrite() as dst:
    dst.fill(0)
    dst[0, :] = -1
    dst[1, ::2] = 1
    dst[1, 1::2] = -1
with y.overwrite() as dst:
    dst.fill(0)
    dst[2, :] = 1
    dst[3, ::2] = 1
gemm(x, y, z)
expected = np.zeros((n, n), dtype=np.int32)
expected[0, 2:4] = (-depth, -depth // 2)
expected[1, 3] = depth // 2
if not np.array_equal(z.numpy().reshape(n, n), expected):
    raise RuntimeError("XDNA signed dot product mismatch")
os.write(ack, b"R")
while token := os.read(0, 1):
    if token == b"S":
        # Both tile results have been consumed before this command.
        for slot in slots:
            for view in slot:
                view.fill(0)
        for tensor in (x, y, z):
            with tensor.overwrite() as dst:
                dst.fill(0)
        os.write(ack, token)
        continue
    a, b, c = slots[token[0]]
    with x.overwrite() as dst:
        np.copyto(dst, a)
    with y.overwrite() as dst:
        np.copyto(dst, b)
    gemm(x, y, z)
    np.copyto(c, z.numpy().reshape(n, n))
    os.write(ack, token)
