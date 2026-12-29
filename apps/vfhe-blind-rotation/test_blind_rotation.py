"""Cross-check the compiled gadget and public linear form independently of proving."""
import unittest
from unittest.mock import patch

import numpy as np

import blind_rotation as br
from blind_rotation import mx


class RotationTest(unittest.TestCase):
    def test_external_product(self):
        rng = np.random.default_rng(19)
        for n in (1024, 2048):
            a = rng.integers(br.Q, size=(8, 2, n))
            b = rng.integers(-8, 8, size=(8, 1, n))
            got = br.product(a, b, contract=True)
            for component in range(2):
                raw = sum(np.convolve(x, y) for x, y in zip(a[:, component], b[:, 0]))
                np.testing.assert_array_equal(got[component], raw[:n] - np.r_[raw[n:], 0])

    def test_adjoint(self):
        rng = np.random.default_rng(1)
        keys = rng.integers(br.Q, size=(4, 32))
        r = mx.a_s(rng.integers(mx.P, size=3))
        powers = [mx.ONE]
        for _ in range(32):
            powers.append(mx.s_mul(powers[-1], r))
        powers = np.asarray(powers, np.uint64)
        want = mx.ring_adj_f(keys, powers[:-1])
        np.testing.assert_array_equal(br.adjoint_product(keys, powers), want)
        with patch.object(mx, "cpu", None):
            np.testing.assert_array_equal(br.adjoint_product(keys, powers), want)

    def test_circuit(self):
        start, mask, keys = br.fixture(1024, 12)
        output, w, rows = br.execute(start, mask, keys)
        # The test knows the fixture secrets. The standalone verifier does not.
        rng = np.random.default_rng(12)
        sk = rng.integers(2, size=1024)
        controls = rng.integers(2, size=br.K)
        def phase(x):
            return (x[1] - br.product(x[0], sk) + br.Q//2) % br.Q - br.Q//2
        idx = np.arange(1024) - br.switches(mask, 1024) @ controls
        expected = phase(start)[idx % 1024] * (1 - 2*((idx//1024) & 1))
        np.testing.assert_array_equal(np.sign(phase(output)), np.sign(expected))
        job = br.Rotation(br.serialize(start, mask, keys, output))
        raw = br.witness_bytes(w)
        a, b = br.load_witness(raw, job)
        np.testing.assert_array_equal(a, w)
        np.testing.assert_array_equal(b, rows)
        w[7, 0, 55, 113] ^= 1
        with self.assertRaises(mx.Reject):
            br.load_witness(br.witness_bytes(w), job)
        w[7, 0, 55, 113] ^= 1

        # Check the *actual* batched claim against decoded witness values.
        # Use a fixed Boolean row point to isolate the application residual.
        row = [mx.ZERO]*mx.log2i(job.n0)
        col = mx.eq_table([mx.ZERO]*6)

        def residual():
            _, bias, linear = job.prepare(mx.Tape(), row, col)(None)
            values = w.reshape(-1, br.WIDTH).astype(np.int64) @ linear.basis.T
            lhs = mx.int_dot_f(values.ravel(), linear.weights.reshape(-1, 3))
            return mx.s_sub(mx.a_s(lhs), bias)

        self.assertEqual(residual(), mx.ZERO)
        w[31, 1, 23, 22] ^= 1
        self.assertNotEqual(residual(), mx.ZERO)
        w[31, 1, 23, 22] ^= 1
        job.keys[15, 0, 1, 12] ^= 1
        self.assertNotEqual(residual(), mx.ZERO)
        job.keys[15, 0, 1, 12] ^= 1
        job.output[0, -1] ^= 1
        self.assertNotEqual(residual(), mx.ZERO)

    def test_public_framing(self):
        start, mask, keys = br.fixture(1024, 1)
        data = br.serialize(start, mask, keys, start)
        for bad in (data[:-1], data+b"x", data[:12]+b"\xff"*4+data[16:]):
            with self.assertRaises(mx.Reject):
                br.parse(bad)


if __name__ == "__main__":
    unittest.main()
