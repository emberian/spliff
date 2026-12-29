"""Throughput of the INT8 stage-1 kernels on the default JAX device.

    python -B bench/kernel_bench.py OUT.json [--rings N] [--columns K] [--words W]

Each kernel runs on random packed bit planes at a prover-like size, is checked
against the integer reference on a sample, and is timed warm (compile excluded,
host-to-device transfer included). `int8_mac_per_s` counts scalar multiply-adds
of the dense product the kernel performs.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from sgl_jax_prove import stage1_kernels as k1  # noqa: E402


def timed(fn, repeats):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[len(times) // 2]


def square_gemm(n, repeats):
    """Reference point: dense [n, n] @ [n, n] int8 -> int32, operands already on the device."""
    rng = np.random.default_rng(1)
    a = jnp.asarray(rng.integers(-128, 128, (1, n, n), dtype=np.int8))
    b = jnp.asarray(rng.integers(-128, 128, (1, n, n), dtype=np.int8))
    fn = jax.jit(k1.int8_matmul)
    got = np.asarray(fn(a, b))[0]
    rows = rng.integers(0, n, 8)
    want = np.asarray(a, np.int64)[0][rows] @ np.asarray(b, np.int64)[0]
    assert np.array_equal(got[rows], want), "square gemm"
    ms = timed(lambda: fn(a, b).block_until_ready(), repeats)
    return {"n": n, "ms": ms, "int8_mac_per_s": n**3 / (ms / 1e3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--rings", type=int, default=8192, help="live rings in the commitment run")
    ap.add_argument("--key-rings", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--columns", type=int, default=128, help="Bin1 columns")
    ap.add_argument("--words", type=int, default=1 << 15, help="32-bit words per column")
    ap.add_argument("--gram-tile", type=int, default=1 << 15)
    ap.add_argument("--bin1-tile", type=int, default=1 << 12)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    rng = np.random.default_rng(20261229)
    device = jax.devices()[0]
    result = {
        "device": str(device),
        "platform": device.platform,
        "device_kind": getattr(device, "device_kind", ""),
        "jax": jax.__version__,
        "square_gemm": [square_gemm(n, args.repeats) for n in (1024, 4096)],
    }

    key_host = rng.integers(-128, 128, (args.key_rings, k1.CHANNELS, k1.D), dtype=np.int8)
    key = jnp.asarray(key_host)
    pairs = np.stack(
        [rng.integers(0, 128, args.rings), rng.integers(0, args.key_rings, args.rings)], axis=1
    ).astype(np.uint32)
    packed = rng.integers(0, 2**32, (args.rings, 8), dtype=np.uint32)
    got = k1.commit(key, pairs, packed, 128, args.batch)
    sample = slice(0, 64)
    sub = k1.commit(key, pairs[sample], packed[sample], 128, args.batch)
    assert np.array_equal(sub, k1.reference_commit(key_host, pairs[sample], packed[sample], 128)), "commit"
    assert got.shape == (128, k1.RANK, k1.LIMBS, k1.D)
    ms = timed(lambda: k1.commit(key, pairs, packed, 128, args.batch), args.repeats)
    result["commit"] = {
        "live_rings": args.rings,
        "batch": args.batch,
        "ms": ms,
        "rings_per_s": args.rings / (ms / 1e3),
        "int8_mac_per_s": args.rings * k1.CHANNELS * k1.D * k1.D / (ms / 1e3),
    }

    bits = rng.integers(0, 2**32, (64, args.words), dtype=np.uint32)
    got = k1.gram(bits, args.gram_tile)
    assert np.array_equal(got[:4], k1.reference_gram(bits)[:4]), "gram"
    ms = timed(lambda: k1.gram(bits, args.gram_tile), args.repeats)
    result["gram"] = {
        "bits_per_column": args.words * 32,
        "tile_words": args.gram_tile,
        "ms": ms,
        "int8_mac_per_s": 64 * 64 * args.words * 32 / (ms / 1e3),
    }

    bits = rng.integers(0, 2**32, (args.columns, args.words), dtype=np.uint32)
    proj = rng.integers(0, 2**32, (256, args.words, 2), dtype=np.uint32)
    got = k1.bin1(bits, proj, args.bin1_tile)
    small = slice(0, 2048)
    assert np.array_equal(
        k1.bin1(bits[:, small], proj[:, small], args.bin1_tile), k1.reference_bin1(bits[:, small], proj[:, small])
    ), "bin1"
    ms = timed(lambda: k1.bin1(bits, proj, args.bin1_tile), args.repeats)
    result["bin1"] = {
        "columns": args.columns,
        "bits_per_column": args.words * 32,
        "tile_words": args.bin1_tile,
        "ms": ms,
        "int8_mac_per_s": args.columns * 256 * args.words * 32 / (ms / 1e3),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
