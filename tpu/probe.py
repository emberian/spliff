"""Small self-contained hardware and cross-ABI benchmark for a TPU runtime."""
import argparse
from pathlib import Path
from statistics import median
from struct import pack
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from mxu_srel_engine import Engine, pack_planes, products


def fixture():
    # A single constrained AND, two input hints. Rust decodes and validates it.
    def words(*v):
        return pack("<" + "I" * len(v), *v)

    name = words(3) + b"and"
    rel = b"SREL\x01\0\0\0" + name + words(1) + name + words(5, 0, 2, 0, 1)
    rel += pack("<HIbBII", 1, 4, 1, 1, 2, 3)
    rel += words(3) + b"\x00" + words(2, 0) + b"\x00" + words(3, 1)
    return rel + b"\x01" + words(4, 2, 3) + words(0, 0) + b"\x00"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", type=Path, default=Path("libspliff_ffi.so"))
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    print("JAX", jax.__version__, [(d.platform, d.device_kind) for d in jax.devices()], flush=True)
    tpu = jax.default_backend() == "tpu"
    if not tpu and not args.allow_cpu:
        raise RuntimeError("no TPU in runtime")
    rng = np.random.default_rng(991)
    m, k = 4096, 256
    w = rng.integers(0, 2, (m, k), dtype=np.int8)
    j = rng.integers(-1, 2, (128, m), dtype=np.int8)
    alpha = rng.integers(-127, 128, (k, 1), dtype=np.int8)
    v = np.arange(m).reshape(-1, 2)
    nv = w[::2] & w[1::2]
    operands = tuple(map(jnp.asarray, (w, v, j, alpha)))
    reference = (nv.T.astype(np.int32) @ nv, j.astype(np.int32) @ w,
                 w.astype(np.int32) @ alpha)
    for pallas in ([False, True] if tpu else [False]):
        try:
            actual = products(*operands, pallas=pallas)
            for x, y in zip(actual, reference):
                np.testing.assert_array_equal(x, y)
            times = []
            for _ in range(11):
                start = perf_counter()
                jax.block_until_ready(products(*operands, pallas=pallas))
                times.append(1e3 * (perf_counter() - start))
            print(f"pallas={pallas} M={m} K={k} Gram+Bin1+fold median_ms={median(times):.4f}", flush=True)
        except Exception as exc:
            if not pallas or isinstance(exc, AssertionError):
                raise
            print("Pallas unavailable", str(exc)[:500], flush=True)
    engine = Engine(args.lib, fixture())
    inputs = rng.integers(0, 2, (2, 8385), dtype=np.int8)
    statement = b"and-panel"
    _, gram, y, alpha, z = engine.global_fold(statement, inputs[:, :139], check_cpu=True)
    assert gram.size == 8256 and y.shape == (128, 256)
    assert alpha.shape == (128, 18) and z.shape == (10, 18)
    print("Shared-column CPU state parity OK", flush=True)
    wire = engine.prove_b4(statement, inputs[:, :139])
    assert wire[73] in (6, 7) and engine.verify(statement, wire)
    assert not engine.verify(statement + b"!", wire)
    print("Standalone B4 receipt bytes", len(wire), flush=True)
    reference = engine.fold(statement, inputs, check_cpu=True)
    planes = pack_planes(jnp.asarray(inputs))
    packed = engine.fold(statement, planes, rows=inputs.shape[1], check_cpu=True)
    for got, want in zip(packed, reference):
        np.testing.assert_array_equal(got, want)
    print("Packed and unpacked two-panel CPU state parity OK", flush=True)
    wire = engine.prove(statement, inputs[:, :32], check_cpu=True)
    assert len(wire)<40000 and wire.startswith(b"SPLF60")
    assert not engine.verify(statement + b"!", wire)
    assert not engine.verify(statement, wire[:-1] + bytes([wire[-1] ^ 1]))
    print("CPU state parity OK, verified SPLF60 bytes", len(wire), flush=True)


if __name__ == "__main__":
    main()
