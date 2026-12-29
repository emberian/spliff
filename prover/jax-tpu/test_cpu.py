"""Compatibility of CPU kernels with the NumPy reference and the v1 wire."""
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

import tpu_mxu_prover as mx


class HostTest(unittest.TestCase):
    def test_balanced_pack(self):
        x = np.array([-(mx.P//2), -65537, -32768, -129, -128, -1, 0, 127, 128,
                      32767, 65535, (1 << 60)-1], np.int64)
        rest, reference = x.copy(), []
        for _ in range(8):
            d = (rest+128) % 256 - 128
            reference.append(d)
            rest = (rest-d) >> 8
        ref = np.stack(reference, axis=-1)
        for count in range(1, 9):
            np.testing.assert_array_equal(mx.limbs_of(x, count), ref[:, :count])
        np.testing.assert_array_equal(mx.digits_of(mx.fp_from_int(x), 4, 16),
                                      ref[:, 0::2]+256*ref[:, 1::2])
        self.assertEqual(mx.norm_sq(np.full(8192, 1 << 28, np.int64)), 8192 << 56)

    def test_record_order(self):
        rng = np.random.default_rng(123)
        for name in ("sha", "blake3", "simon"):
            t = mx.circuit_tape(name)
            words = rng.integers(1 << 32, size=(256//t.width, t.width, 3), dtype=np.uint32)
            b = mx.planes_to_bits(words)
            want = np.packbits(np.stack([b[i, j] for i, j in t.record], 1), axis=1, bitorder="little")
            np.testing.assert_array_equal(mx.records_from_planes(t, words), want)

    @unittest.skipUnless(mx.cpu and mx.cpu.tables, "build fixed tables with make")
    def test_fixed_setup(self):
        # Compare the linked verifier data with the circuit compiler and
        # independent hashlib key expansion, for all distinct shapes.
        seen = set()
        for work in mx.WORKLOADS:
            for k in (256, 1024):
                cfg, keys = mx.verifier_setup(work, k, "spliff", ())
                live = mx.circuit_tape(cfg.circ)
                if cfg.circ not in seen:
                    live.compile_pullback()
                    np.testing.assert_array_equal(cfg.tape.edges, live.edges)
                    for x, y in zip(cfg.tape.wires, live.wires, strict=True):
                        np.testing.assert_array_equal(x, y)
                    seen.add(cfg.circ)
                tag = f"{cfg.h}/{cfg.h1}/{cfg.heights}".encode()
                if tag not in seen:
                    with patch.object(mx, "cpu", None):
                        for label, a in zip((b"block/", b"record/", b"projection/",
                                             b"tail0/", b"tail1/", b"tail2/"),
                                            (keys.a0, keys.a1, keys.a1y, *keys.tail), strict=True):
                            np.testing.assert_array_equal(a.ravel(), mx.xof_fp(label+tag, a.size))
                    seen.add(tag)

    @unittest.skipUnless(mx.cpu, "build CPU contractions with make")
    def test_reference(self):
        rng = np.random.default_rng(33)
        seed = hashlib.sha256(b"projection").digest()
        point = [mx.a_s(x) for x in rng.integers(mx.P, size=(18, 3), dtype=np.uint64)]
        wj = mx.eq_table(point[:8])
        stream = mx.cpu.pool.submit(mx.cpu.xof, b"spliff/jax-mxu/bin1\0" + seed, 64*1024)
        projection = mx.cpu.project(stream, point[8:], wj)
        key = mx.make_key(b"compat", 512)
        x = rng.integers(-(1 << 28), 1 << 28, size=512)
        image = mx.host_image(key, x)
        with patch.object(mx, "cpu", None):
            want = mx.small_dot_f(mx.bin1_matrix(seed, 1024), mx.eq_table(point[8:]))
            self.assertEqual(projection, mx.a_s(mx.f_dot(want, wj)))
            np.testing.assert_array_equal(image, mx.host_image(key, x))
            np.testing.assert_array_equal(key.ravel(), mx.xof_fp(b"compat", key.size))


if __name__ == "__main__":
    unittest.main()
