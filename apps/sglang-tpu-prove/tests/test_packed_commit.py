"""Check the optional CUDA path against exact Python integer arithmetic."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

P = (1 << 61) - 49663


def twiddles():
    w = next(w for i in range(2, 512) if pow(w := pow(i, (P-1)//512, P), 256, P) == P-1)
    return np.array([pow(w, int(f"{i:08b}"[::-1], 2), P) for i in range(256)], np.uint64)


def transform(bits, tw):
    coeffs = (bits.astype(object) if bits.dtype == np.int16 else
              np.unpackbits(bits.view(np.uint8), axis=-1, bitorder="little").astype(object))
    for k in range(8):
        width = 128 >> k
        pairs = coeffs.reshape(*bits.shape[:2], -1, 2, width)
        a = pairs[..., 0, :].copy()
        b = pairs[..., 1, :] * tw[1 << k:2 << k, None].astype(object)
        pairs[..., 0, :] = (a + b) % P
        pairs[..., 1, :] = (a - b) % P
    return coeffs


def reference(bits, key, tw):
    coeffs = transform(bits, tw)
    return ((coeffs[:, :, None] * key.astype(object)).sum(1) % P).astype(np.uint64)


class Packed(unittest.TestCase):
    def test_split_column_fold(self):
        try:
            from sgl_jax_prove.packed_commit import ColumnFold
        except ModuleNotFoundError as error:
            if error.name != "cupy":
                raise
            self.skipTest("requires CuPy and a CUDA device")
        rng = np.random.default_rng(183)
        bits = rng.integers(0, 1 << 32, (7, 19, 8), dtype=np.uint32)
        bits[0] = 0
        bits[1] = 0xffffffff
        freq = rng.integers(0, P, (7, 256), dtype=np.uint64)
        freq[0, :3] = [0, 1, P - 1]
        tw = twiddles()
        op = ColumnFold(19, tw)
        op.update(bits[:3], freq[:3])
        op.update(bits[3:], freq[3:])
        expected = ((transform(bits, tw) * freq[:, None].astype(object)).sum(0) % P).astype(np.uint64)
        self.assertEqual(op.finish(), expected.tobytes())

    def test_dense_and_sparse_columns(self):
        try:
            from sgl_jax_prove.packed_commit import PackedCommit
        except ModuleNotFoundError as error:
            if error.name != "cupy":
                raise
            self.skipTest("requires CuPy and a CUDA device")
        rng = np.random.default_rng(305)
        key = rng.integers(0, P, (128, 7, 256), dtype=np.uint64)
        key[:, 0, :3] = [0, 1, P - 1]
        tw = twiddles()
        op = PackedCommit(key, tw)
        bits = rng.integers(0, 1 << 32, (5, 128, 8), dtype=np.uint32)
        bits[0] = 0
        bits[1] = 0xffffffff
        bits[2, :, :] = 0
        bits[2, -1, -1] = 1 << 31
        np.testing.assert_array_equal(op(bits), reference(bits, key, tw))
        np.testing.assert_array_equal(op(bits[-1:]), reference(bits[-1:], key, tw))
        digits = rng.integers(-32768, 32768, (3, 128, 256), dtype=np.int16)
        digits[0] = 0
        digits[1, 0, :4] = [-32768, 32767, 1, -1]
        np.testing.assert_array_equal(op(digits), reference(digits, key, tw))


if __name__ == "__main__":
    unittest.main()
