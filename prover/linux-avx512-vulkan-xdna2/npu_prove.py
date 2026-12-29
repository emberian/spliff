"""Use the full-array XDNA image inside a Linux B4 prover.

An inherited socketpair moves the packed trace and the reduced Gram. No
filesystem IPC, network socket or detached worker is needed.
"""

import hashlib
import os
import socket
import subprocess
import sys
import time

import numpy as np
from aie import iron
from iron.operators.gemm import GEMM, Precision

if not __debug__:
    raise SystemExit("run Python without -O to enable checks")
compact = len(sys.argv) == 5 and sys.argv[1] == "kat"
if not compact and (
    len(sys.argv) != 2
    or not (sys.argv[1] == "build" or (sys.argv[1].isdigit() and 0 <= int(sys.argv[1]) <= 99))
):
    raise SystemExit("usage: npu_prove.py build|TRIALS|kat ARITY WORK PREFIX")
column_major = os.environ.get("COL_B") == "1"
D, N = int(os.environ.get("DEPTH", "4096")), 256
op = GEMM(
    M=N,
    K=D,
    N=N,
    tile_m=32,
    tile_k=64,
    tile_n=32,
    num_aie_columns=8,
    b_col_maj=column_major,
    input_dtype=np.int8,
    output_dtype=np.int32,
    precision=Precision.HIGHEST,
)
art = op.compile()
print("NPU image", art.image, hashlib.sha256(art.image.read_bytes()).hexdigest())
print(op)
if sys.argv[1] == "build":
    sys.exit(0)
x = iron.zeros((N, D), dtype=np.int8, device="npu")
y = iron.zeros((N, D) if column_major else (D, N), dtype=np.int8, device="npu")
z = iron.zeros((N, N), dtype=np.int32, device="npu")
print("backend", type(z))
assert "hrx" in str(type(z)).lower()


def panel(left, right):
    total = np.zeros((N, N), dtype=np.int32)
    dispatch = 0
    begin = time.perf_counter_ns()
    for i in range(0, left.shape[1], D // 8):
        a = np.unpackbits(left[:, i : i + D // 8], axis=1, bitorder="little")
        b = a if right is left else np.unpackbits(right[:, i : i + D // 8], axis=1, bitorder="little")
        with x.overwrite() as dst:
            np.copyto(dst, a, casting="unsafe")
        with y.overwrite() as dst:
            np.copyto(dst, b if column_major else b.T, casting="unsafe")
        t = time.perf_counter_ns()
        op(x, y, z)
        total += z.numpy().reshape(N, N)
        dispatch += time.perf_counter_ns() - t
    elapsed = time.perf_counter_ns() - begin
    return total, dispatch, elapsed


def gram(packed):
    assert packed.shape[0] % N == 0 and packed.shape[1] % (D // 8) == 0
    total = np.empty((packed.shape[0], packed.shape[0]), dtype=np.int32)
    dispatch = elapsed = panels = 0
    for i in range(0, len(packed), N):
        a = packed[i : i + N]
        for j in range(i, len(packed), N):
            block, dt, et = panel(a, a if i == j else packed[j : j + N])
            total[i : i + N, j : j + N] = block
            if i != j:
                total[j : j + N, i : i + N] = block.T
            dispatch += dt
            elapsed += et
            panels += packed.shape[1] * 8 // D
    assert np.array_equal(total, total.T)
    assert np.array_equal(total.diagonal(), np.bitwise_count(packed).sum(axis=1))
    print(
        f"GRAM_NPU,{work},{panels},{dispatch / 1e6:.4f},{elapsed / 1e6:.4f},"
        + hashlib.sha256(total.tobytes()).hexdigest()
    )
    return total


if compact:
    k, work, prefix = int(sys.argv[2]), sys.argv[3], sys.argv[4]
    assert k in (256, 1024)
    height = {
        "sha16": 27136 * 16384,
        "sha64": 27136 * 65536,
        "simon": 17408 * 65536,
        "blake3": 18688 * 65536,
    }[work] // k
    stride = (height + 65535) // 65536 * 8192
    host, child = socket.socketpair()
    fd = child.fileno()
    args = [f"./cone-host{k}", "npu-kat", work, "both", "0", prefix]
    with subprocess.Popen(args, pass_fds=(fd,), env=dict(os.environ, GRAM_FD=str(fd))) as proc:
        child.close()
        with host:
            for cols in (k, 256):
                buf = np.empty((cols, k * stride // cols), dtype=np.uint8)
                view = memoryview(buf).cast("B")
                while view:
                    n = host.recv_into(view)
                    if not n:
                        raise RuntimeError("premature EOF")
                    view = view[n:]
                host.sendall(gram(buf).tobytes())
    if proc.returncode:
        raise RuntimeError(proc.returncode)
    subprocess.run([f"./cone-verify{k}", "verify-kat", work, "both", "0", prefix], check=True)
    sys.exit(0)

trials = int(sys.argv[1])
for work, m in [("sha", 1769472), ("simon", 2228224)]:
    host, child = socket.socketpair()
    args = ["./cone-vk", "npu", work, str(trials)]
    fd = child.fileno()
    proof = work + ".proof"
    if os.path.lexists(proof):
        raise FileExistsError(proof)
    try:
        with subprocess.Popen(args, pass_fds=(fd,), env=dict(os.environ, GRAM_FD=str(fd))) as proc:
            child.close()
            with host:
                for _ in range(trials + 1):
                    buf = np.empty((N, m // 8), dtype=np.uint8)
                    view = memoryview(buf).cast("B")
                    while view:
                        n = host.recv_into(view)
                        if not n:
                            raise RuntimeError("premature EOF")
                        view = view[n:]
                    host.sendall(gram(buf).tobytes())
        if proc.returncode:
            raise RuntimeError(proc.returncode)
        with open("raw-v2.sha256") as f:
            lines = [line for line in f if "  " + work + "." in line]
        assert len(lines) == 2
        subprocess.run(["sha256sum", "-c", "-"], input="".join(lines), text=True, check=True)
        subprocess.run(["./cone-vk", "verify", work, "0"], check=True)
    finally:
        if os.path.isfile(proof):
            print("cleanup", proof, os.stat(proof).st_size, "bytes")
            os.remove(proof)
