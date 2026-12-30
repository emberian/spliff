import unittest

import jax
import jax.numpy as jnp
import numpy as np

from mxu_srel_engine import (
    PSI, PRIMES, _binary_ntt, _images, commit, cone_program, gram_upper,
    prepare_key, products, trace, trace_program, unpack, vmem_dot,
)


class MxuTest(unittest.TestCase):
    def test_products(self):
        rng = np.random.default_rng(11)
        w = rng.integers(0, 2, (269, 139), dtype=np.int8)
        packed = np.packbits(np.pad(w, ((0, 0), (0, 21))), axis=1, bitorder="little").view("<u4")
        np.testing.assert_array_equal(unpack(jnp.asarray(packed), 139), w)
        j = rng.integers(-1, 2, (17, 269), dtype=np.int8)
        alpha = rng.integers(-128, 128, (139, 1), dtype=np.int8)
        v = w[1::2].astype(np.int32)
        actual = products(w, np.repeat(np.arange(1, 269, 2)[:, None], 2, axis=1), j, alpha)
        expected = (v.T @ v, j.astype(np.int32) @ w, w.astype(np.int32) @ alpha)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(vmem_dot(jnp.asarray(j), jnp.asarray(w), interpret=True), expected[1])

    def test_cone(self):
        desc = np.array([[1, 1], [2, 3], [0x40000002, 3], [0x80000000, 2]], np.uint32)
        terms = np.array([0x01000001, 0xff000002], np.uint32)
        cone = cone_program(desc, terms)
        w = np.array([[0, 0, 0], [1, 1, 1], [1, 0, 1], [0, 0, 1]], np.int8)
        v, ok = cone(jnp.asarray(w))
        self.assertTrue(ok)
        want = np.array([[1, 1, 1], [0, 0, 1], [1, 0, 0], [0, 1, 0]], np.int32)
        np.testing.assert_array_equal(v, want)
        np.testing.assert_array_equal(gram_upper(v), want.T @ want)
        w[1, 0] = 0
        self.assertFalse(cone(jnp.asarray(w))[1])

    def test_trace(self):
        inputs = np.unpackbits(np.arange(128, dtype=np.uint8)[:, None], axis=1,
                               bitorder="little").T[:7].astype(np.int8)
        code = np.zeros((12, 10), np.int32)
        code[:7, 1] = np.arange(2, 9)
        code[:7, 2] = np.arange(7)
        code[7:11, :5] = [[1, 9, 2, 3, 0], [2, 10, 2, 3, 0],
                          [3, 11, 2, 0, 0], [4, 12, 2, 3, 4]]
        code[11] = [5, 13, 2, 3, 4, 5, 6, 7, 8, 14]
        out = trace(code, jnp.asarray(inputs), 15)
        x, y = inputs[:2]
        n = inputs.sum(axis=0)
        np.testing.assert_array_equal(out[9:], [x & y, x ^ y, 1-x, inputs[:3].sum(axis=0) >= 2,
                                                (n >> 1) & 1, n >> 2])

    def test_packed_trace_reuses_temporaries(self):
        rng = np.random.default_rng(3)
        inputs = rng.integers(0, 2**32, (7, 5), dtype=np.uint32)
        code = np.zeros((7 + 40 + 5, 10), np.int32)
        code[:7, 1] = np.arange(2, 9)
        code[:7, 2] = np.arange(7)
        # The first level is wider than the others. Both SkipAdd destinations
        # are read and overwritten, including a read in the overwriting gate.
        code[7:47, 0] = 2
        code[7:47, 1] = np.arange(9, 49)
        code[7:47, 2:4] = (2, 3)
        code[47] = [5, 9, 9, 3, 4, 5, 6, 7, 8, 10]
        code[48:, :4] = [[1, 49, 9, 10], [3, 10, 4, 0],
                         [2, 9, 10, 5], [2, 50, 49, 9]]
        render = jax.jit(trace_program(code, 51))
        x, y, z, d, e, f, g = inputs
        words = np.stack([x ^ y, y, z, d, e, f, g])
        counts = np.unpackbits(words.view(np.uint8), axis=1).sum(axis=0)
        both = np.packbits((counts >= 6).astype(np.uint8)).view(np.uint32)
        out = np.asarray(render(inputs))
        np.testing.assert_array_equal(out[9:11], [~z ^ d, ~z])
        np.testing.assert_array_equal(out[11:49], np.tile(x ^ y, (38, 1)))
        np.testing.assert_array_equal(out[49:], [both, both ^ ~z ^ d])
        np.testing.assert_array_equal(trace(code[:7], jnp.asarray(inputs), 9)[2:], inputs)

    def test_binary_ntt_and_column_images(self):
        rng = np.random.default_rng(9)
        w = rng.integers(0, 2, (517, 47), dtype=np.int8)
        w[:, 0], w[:, 1] = 0, 1
        w[:, 2] = 0
        w[255, 2] = 1
        key = rng.integers(0, PRIMES, (3, 8, 256, 2), dtype=np.uint32)
        images = np.asarray(_images(jnp.asarray(w), prepare_key(key)))
        rings = np.pad(w.T, ((0, 0), (0, 251))).reshape(-1, 256)
        for q, p in enumerate(PRIMES):
            roots = np.array([pow(PSI[q], 2*i+1, p) for i in range(256)], np.int64)
            vals = np.zeros((len(rings), 256), np.int64)
            for c in rings.T[::-1]:
                vals = (vals * roots + c[:, None]) % p
            np.testing.assert_array_equal(_binary_ntt(jnp.asarray(rings), q), vals)
            terms = vals.reshape(w.shape[1], 3, 1, 256) * key[..., q] % p
            np.testing.assert_array_equal(images[..., q], terms.sum(axis=1) % p)

    def test_commit(self):
        rng = np.random.default_rng(5)
        z = rng.integers(-2032, 2033, 517, dtype=np.int32)
        z[:10] = [-2**31, 2**31-1] + [v for p in PRIMES for v in (-p-1, -p, -p+1, p)]
        key = rng.integers(0, PRIMES, (3, 8, 256, 2), dtype=np.uint32)
        cm = np.asarray(commit(jnp.asarray(z), prepare_key(key)))
        for q, p in enumerate(PRIMES):
            expected = np.zeros((8, 256), np.int64)
            roots = np.array([pow(PSI[q], 2*i+1, p) for i in range(256)], np.int64)
            for r, block in enumerate(np.pad(z, (0, 251)).reshape(-1, 256)):
                vals = np.zeros(256, np.int64)
                for c in block[::-1]:
                    vals = (vals * roots + c) % p
                expected = (expected + vals * key[r, :, :, q]) % p
            np.testing.assert_array_equal(cm[..., q], expected)


if __name__ == "__main__":
    unittest.main()
