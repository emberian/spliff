"""Run real device kernels on two different tiles including a padded tail."""
import unittest

import jax
import numpy as np

from accel_bench import build_3pass_kernels, tile_blocks
from local_verify import verify_gram_fold_proof


class TiledTest(unittest.TestCase):
    def test_projection_and_live_outputs(self):
        key = jax.random.PRNGKey(2026)
        j1 = tile_blocks(key, 11, 2, 256, 256, 0, 2) - tile_blocks(key, 12, 2, 256, 256, 0, 2)
        self.assertFalse(np.array_equal(j1[0], j1[1]))
        rng = np.random.default_rng(5)
        j2 = rng.integers(-1, 2, (256, 512), dtype=np.int8)
        a = rng.integers(-127, 128, (2, 1536, 256), dtype=np.int8)
        alpha = rng.integers(-127, 128, (256, 32), dtype=np.int8)
        w = rng.integers(0, 2, (512, 256), dtype=np.uint8)
        w[480:] = 0
        packed = np.packbits(w, axis=1, bitorder="little").view("<u4").reshape(2, 256, 8)
        _, commit, project, fold = build_3pass_kernels(512, 512, 256, 256)
        c = np.asarray(commit(packed, a))
        y, g = map(np.asarray, project(packed, packed, j1, j2))
        z = np.asarray(fold(packed, alpha)).reshape(512, 18)
        u = np.asarray(j1, dtype=np.int64) @ w.reshape(2, 256, 256)
        np.testing.assert_array_equal(y, j2 @ u.reshape(512, 256))

        def verify(blocks=j1, folded=z, gram=g):
            return verify_gram_fold_proof(c, (blocks, j2), y, gram, alpha[:, :18], folded,
                                          lambda rows, _: rows, 480, 220, A_mat=a, instance_rows=240)

        self.assertEqual(verify(), (True, "OK"))
        self.assertTrue(verify(blocks=j1[::-1])[1].startswith("V5 failed"))
        self.assertTrue(verify(blocks=j1[0])[1].startswith("V5 failed"))
        bad = z.copy()
        bad[0, 0] += 1
        self.assertTrue(verify(folded=bad)[1].startswith("V4 failed"))
        bad = z.copy()
        bad[-1, -1] = 1
        self.assertTrue(verify(folded=bad)[1].startswith("V3 failed"))
        bad = g.copy()
        bad[0, 1] += 1
        bad[1, 0] += 1
        self.assertTrue(verify(gram=bad)[1].startswith("V7 failed"))


if __name__ == "__main__":
    unittest.main()
