"""Exactness of the INT8 stage-1 kernels against NumPy on small random inputs.

    python -B tests/test_stage1_kernels.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax.numpy as jnp  # noqa: E402

from sgl_jax_prove import stage1_kernels as k1  # noqa: E402


def main():
    rng = np.random.default_rng(20261229)

    rings, columns, live = 12, 5, 70
    key = rng.integers(-128, 128, (rings, k1.CHANNELS, k1.D), dtype=np.int8)
    pairs = np.stack([rng.integers(0, columns, live), rng.integers(0, rings, live)], axis=1).astype(np.uint32)
    packed = rng.integers(0, 2**32, (live, 8), dtype=np.uint32)
    packed[::7] = 0xFFFFFFFF
    packed[3] = 0
    packed[5] = np.array([1, 0, 0, 0, 0, 0, 0, 1 << 31], np.uint32)
    got = k1.commit(jnp.asarray(key), pairs, packed, columns, batch=32)
    want = k1.reference_commit(key, pairs, packed, columns)
    assert np.array_equal(got, want), "commit"
    # Extreme limbs: every key entry -128 and every bit set stays exact.
    key[:] = -128
    got = k1.commit(jnp.asarray(key), pairs, packed, columns, batch=64)
    assert np.array_equal(got, k1.reference_commit(key, pairs, packed, columns)), "commit bound"

    # Negacyclic signs must be exact at both ends of the digit range.
    # The result exceeds INT32 even though every dot product fits.
    digits = rng.integers(-127, 128, (live, 3, k1.D), dtype=np.int8)
    digits[:10] = -127
    digits[10] = 127
    got = k1.outer(jnp.asarray(key), pairs, digits, columns, batch=13)
    values = np.einsum("ijk,j->ik", digits, np.array([1, 255, 65025], np.int64))
    ref = np.zeros_like(got)
    for (col, ring), poly in zip(pairs, values):
        for dst, limb in zip(ref[col].reshape(-1, k1.D), key[ring]):
            full = np.convolve(limb.astype(np.int64), poly)
            dst += full[:k1.D]
            dst[:-1] -= full[k1.D:]
    assert np.max(np.abs(ref)) > 2**31
    assert np.array_equal(got, ref), "signed outer"
    assert not k1.commit(key, pairs[:0], packed[:0], columns, 32).any()

    words = 37
    bits = rng.integers(0, 2**32, (64, words), dtype=np.uint32)
    bits[:, 10:20] = 0
    assert np.array_equal(k1.gram(bits, tile=8), k1.reference_gram(bits)), "gram"

    k = 128
    bits = rng.integers(0, 2**32, (k, words), dtype=np.uint32)
    bits[:, :5] = 0
    proj = rng.integers(0, 2**32, (256, words, 2), dtype=np.uint32)
    assert np.array_equal(k1.bin1(bits, proj, tile=16), k1.reference_bin1(bits, proj)), "bin1"
    for columns in (1, 7, 32):
        data = rng.integers(0, 2**32, (columns, 19, 8), dtype=np.uint32)
        data[:, 0] = 0
        data[:, 1] = 0xffffffff
        shifts = np.stack([rng.choice(256, 48, replace=False) for _ in range(columns)])
        signs = rng.choice([-1, 1], shifts.shape)
        terms = (shifts + 256 * signs).astype(np.int32)
        got = k1.fold(data, terms, tile=8)
        ref = np.zeros((19, 256), np.int64)
        for row, offsets, factors in zip(k1.reference_bits(data), shifts, signs):
            for shift, sign in zip(offsets, factors):
                rotated = np.roll(row, shift, axis=1)
                rotated[:, :shift] *= -1
                ref += sign * rotated
        assert np.array_equal(got, ref), "signed fold"
    print("PASS stage-1 kernels: commit, outer, gram, bin1, fold equal the integer references")


if __name__ == "__main__":
    main()
