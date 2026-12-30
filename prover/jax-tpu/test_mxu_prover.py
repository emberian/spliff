"""Checks for tpu_mxu_prover.py.

Field arithmetic, PM60 slots, CDT boundaries, Libra masks, the three circuit
tapes against the bit-sliced generators and reference vectors, and small end-to-end
proofs of both arms with corruption rejection. Needs `jax`; runs on the CPU backend.
"""
import hashlib
import unittest

import numpy as np

import tpu_mxu_prover as mx


class FieldTest(unittest.TestCase):
    def test_field(self):
        rng = np.random.default_rng(1)
        rnd = lambda *sh: rng.integers(0, mx.P, size=sh + (3,), dtype=np.uint64)
        a, b = rnd(50), rnd(50)
        for i in range(50):
            assert mx.a_s(mx.f_mul(a, b)[i]) == mx.s_mul(mx.a_s(a[i]), mx.a_s(b[i]))
            assert mx.s_mul(mx.a_s(a[i]), mx.s_inv(mx.a_s(a[i]))) == mx.ONE
        tot = mx.ZERO
        for i in range(50):
            tot = mx.s_add(tot, mx.s_mul(mx.a_s(a[i]), mx.a_s(b[i])))
        assert mx.a_s(mx.f_dot(a, b)) == tot
        # mx.int_dot_f with large and negative integers, long axis
        m = rng.integers(-(1 << 58), 1 << 58, size=(3, 5000))
        v = rnd(5000)
        got = mx.int_dot_f(m, v)
        for r in range(3):
            for c in range(3):
                assert int(got[r, c]) == sum(int(m[r, i]) * int(v[i, c]) for i in range(5000)) % mx.P
        # eq / mx.mle
        pt = [mx.a_s(x) for x in rnd(6)]
        t = rnd(64)
        assert mx.mle(t, pt) == mx.a_s(mx.f_dot(mx.eq_table(pt), t))
        assert mx.eq_scalar(pt, pt[::-1]) == mx.mle(mx.eq_table(pt), pt[::-1])
        assert mx.a_s(mx.eq_table(pt)[37]) == mx.eq_bits(pt, 37)
        # digits and limbs
        x = rng.integers(0, mx.P, size=(40,), dtype=np.uint64)
        for bits, cnt in ((16, 4), (8, 8)):
            dg = mx.digits_of(x, cnt, bits).astype(object)
            assert all(sum(int(dg[i, k]) << (bits * k) for k in range(cnt)) % mx.P == int(x[i]) for i in range(40))
        lim = mx.f_limbs(a)
        assert lim.shape == (3, 8, 50) and lim.dtype == np.int8
        back = sum(lim[:, k, :].astype(object) * (256 ** k) for k in range(8))
        assert all(int(back[c, i]) % mx.P == int(a[i, c]) for i in range(50) for c in range(3))
        # ring helpers against a schoolbook product
        c = rng.integers(-8, 9, size=(3, mx.D))
        e = rnd(3, mx.D)
        got = mx.ring_mul_f(c, e)
        ref = [[0, 0, 0] for _ in range(mx.D)]
        for j in range(3):
            for i in range(mx.D):
                for k in range(mx.D):
                    sg = 1 if i + k < mx.D else -1
                    for q in range(3):
                        ref[(i + k) % mx.D][q] = (ref[(i + k) % mx.D][q] + sg * int(c[j, i]) * int(e[j, k, q])) % mx.P
        assert [mx.a_s(g) for g in got] == [tuple(r) for r in ref]
        v = rnd(mx.D)
        adj = mx.ring_adj_f(c, v)
        lhs = mx.a_s(mx.f_dot(got, v))
        rhs = mx.a_s(mx.f_sum(mx.f_sum(mx.f_mul(adj, e), 0), 0))
        assert lhs == rhs


class PM60Test(unittest.TestCase):
    def test_eight_slots(self):
        self.assertEqual((mx.P, mx.D, mx.IMG), (2**60-399, 64, 1280))
        self.assertEqual(next(i for i in range(1, 129) if pow(mx.P, i, 128) == 1), 8)
        roots = [pow(mx.ZETA16, i, mx.P) for i in range(1, 16, 2)]
        self.assertEqual(len(set(roots)), 8)
        rng = np.random.default_rng(8)
        a = rng.integers(-127, 128, (1, 64))
        b = rng.integers(mx.P, size=(1, 64), dtype=np.uint64)
        y = mx.ring_mul_f(a, mx.f_lift(b))[:, 0]
        for root in roots:
            def slot(v):
                return [sum(int(x)*root**i for i, x in enumerate(v[j::8])) % mx.P for j in range(8)]
            x, z = slot(a[0]), slot(b[0])
            product = [0]*8
            for j in range(8):
                for k in range(8):
                    product[(j+k)%8] += x[j]*z[k]*(root if j+k >= 8 else 1)
            self.assertEqual(slot(y), [v % mx.P for v in product])

    def test_projection_and_fold_panels(self):
        # A partial last rank panel and two distinct heights.
        rng = np.random.default_rng(32)
        key = mx.make_key(b"test-tiles", 4352)
        data = rng.integers(-128, 128, (3, 4352), dtype=np.int8)
        result = mx.images(key, data)
        for i in range(3):
            np.testing.assert_array_equal(result[i], mx.host_image(key, data[i]))
        wp = rng.integers(2**32, size=(2, 8192, 2), dtype=np.uint32)
        a = rng.integers(-127, 128, (64, 19), dtype=np.int8)
        j = mx.bin1_matrix(bytes(32), 8192)
        x = mx.planes_to_bits(wp).astype(np.int32)
        np.testing.assert_array_equal(mx.k_bin1(mx.jnp.asarray(wp), mx.jnp.asarray(j)), j @ x)
        np.testing.assert_array_equal(mx.k_fold(mx.jnp.asarray(wp), mx.jnp.asarray(a)), x @ a)
        np.testing.assert_array_equal(mx.k_gram(mx.jnp.asarray(wp)),
                                      x.reshape(-1, 64).T @ x.reshape(-1, 64))

    def test_cdt_integer_boundaries(self):
        from bisect import bisect_right
        for sigma in (7, 1024):
            law = mx.get_cdt(sigma)
            self.assertEqual(law.cut[-1], 1 << 256)
            self.assertEqual(sorted(law.cut), law.cut)
            coins = [0, 2**256-1]
            for idx in (0, 1, sigma, 6*sigma, 16*sigma):
                coins.extend((law.cut[idx]-1, law.cut[idx]))
            raw = b"".join(x.to_bytes(32, "little") for x in coins)
            values = law.draw(len(coins), lambda n: raw if n == len(raw) else bytes(n))
            np.testing.assert_array_equal(values, [bisect_right(law.cut, c) for c in coins])
        zeros = np.zeros(128, np.int64)
        self.assertTrue(mx.accept(zeros, zeros, bytes))
        self.assertFalse(mx.accept(zeros, zeros, lambda n: b'\xff'*n))
        self.assertFalse(mx.accept(zeros, zeros+(1 << 31), bytes))

    def test_linear_and_cubic_masks(self):
        # Fix masked messages and compare the running carry with a direct
        # evaluation of the committed separable masks, including the pads.
        rng = np.random.default_rng(9)
        cfg = mx.Cfg("simon", "spliff", 32, 32, hb=12)
        pk = mx.Keys(cfg)
        tape = mx.Tape()
        bank = mx.Libra(tape, cfg, pk, rng.bytes)
        claims = [mx.ZERO]*2
        for _ in range(cfg.rounds):
            bank.step(claims, [[mx.ZERO]*2, [mx.ZERO]*3])
        self.assertNotEqual(claims[0], mx.ZERO)
        self.assertEqual(bank.open()[0], claims)
        vt = mx.Tape(bytes(tape.buf))
        bank = mx.Libra(vt, cfg, pk, None)
        replay = [mx.ZERO]*2
        for _ in range(cfg.rounds):
            bank.step(replay, None)
        self.assertEqual(bank.open()[0], replay)
        vt.end()

    def test_endpoint_pads(self):
        rng = np.random.default_rng(84)
        e = mx.eq_table([mx.a_s(r) for r in rng.integers(mx.P, size=(5, 3))])
        q, s, l, r = mx.eval_weights(e, mx.s_int(2), mx.s_int(3))
        x = rng.integers(0, 2, (len(e), mx.D))
        a = mx.int_dot_f(x.T, e)
        masks = mx.random_fields(rng.bytes, (2, mx.D))
        rings = np.concatenate([x, mx.ring_digits(masks).reshape(-1, mx.D)])
        got = mx.int_dot_f(rings.T, q.swapaxes(0, 1)).swapaxes(0, 1)
        np.testing.assert_array_equal(got[0], mx.f_add(mx.times(a, s), mx.times(masks[0], l)))
        np.testing.assert_array_equal(got[1], mx.f_add(mx.times(a, s), mx.times(masks[1], r)))


class VerifierEquationsTest(unittest.TestCase):
    """Evaluate the CPU verifier's polynomial on the cube with known columns."""
    def test_residuals(self):
        class Identity:
            m0 = n0 = 1024
            def prepare(self, tape, row, orig):
                return mx.eq_table(row), mx.ZERO, None

        c = mx.Cfg("identity", "spliff", 32, instances=32, hb=10, relation=Identity())
        tape = mx.Tape()
        alpha = mx.draw_alpha(tape, c.k, c.t)
        seed = bytes(32)
        eq = mx.Equations(tape, c, None, seed, alpha)
        j = mx.bin1_matrix(seed, c.h)
        def residual(wire=1, cone=1, gram=1, change=""):
            w = np.zeros((c.k, c.h), np.int64)
            w[0, 0] = wire
            v = w.copy()
            v[0, 0] = cone
            g = np.zeros((c.k, c.k), np.int64)
            g[0, 0] = gram
            if change == "skew":
                g[0, 1] = 1
            if change == "offdiag":
                g[0, 1] = g[1, 0] = 1
            y = w @ j.T
            if change == "projection":
                y[1, 1] += 1
            sy = mx.no_wrap_slack(c.ybound, (y*y).sum(1))
            sz = mx.no_wrap_slack(c.zbound, ((w.T @ alpha)**2).sum(0))
            if change == "Y slack":
                sy[1] ^= 1
            if change == "Z slack":
                sz[1] ^= 1
            x = dict(W=w, V=v, Y=mx.y_digits(c, y),
                     G=mx.flat_columns(mx.bit_planes(g, c.gbits), c.sizes["G"], c.h),
                     S=mx.flat_columns(np.r_[sy, sz], c.sizes["S"], c.h))
            acc = mx.ZERO
            for row in range(c.r):
                at = {k: mx.f_int(z.reshape(-1, c.r, mx.D)[:, row]) for k, z in x.items()}
                e = mx.f_int(np.arange(c.r) == row)
                value = eq.products(left=at, right=at, e=e).value()
                acc = mx.s_add(acc, value)
            return mx.s_sub(acc, eq.target)

        self.assertEqual(residual(), mx.ZERO)
        for change in ("Y slack", "Z slack", "projection", "skew", "offdiag"):
            self.assertNotEqual(residual(change=change), mx.ZERO, change)
        self.assertNotEqual(residual(wire=0), mx.ZERO)  # affine tie
        # V7 is exactly true for V=(2,0,...) and G00=4. The V6 term
        # alone contributes (2-4)*alpha[0] dot l, independent of bitness.
        self.assertEqual(residual(2, 2, 4), mx.s_mul(mx.s_int(-2), mx.a_s(eq.v6[0])))

    def test_fold_includes_blinds(self):
        rng = np.random.default_rng(72)
        key = mx.make_key(b"blind-fold", 128+mx.IMG)
        x = rng.integers(-16, 17, size=(3, 128+2*mx.IMG))
        alpha = np.array([127, -112, 9])
        def image(a):
            return mx.fp_add(mx.host_image(key, a[:-mx.IMG]), mx.fp_from_int(a[-mx.IMG:]))
        folded = mx.int_dot_f(alpha, mx.f_lift(np.stack([image(row) for row in x])))[:, 0]
        np.testing.assert_array_equal(folded, image(alpha @ x))
        x[1, -1] += 1
        self.assertFalse(np.array_equal(folded, image(alpha @ x)))


class CircuitTest(unittest.TestCase):
    def test_tapes_match_generators_and_vectors(self):
        import accel_bench as ab
        from local_verify import ref_blake3_compress
        rng = np.random.default_rng(3)
        g = 1
        rnd = lambda *sh: rng.integers(0, mx.P, size=sh + (3,), dtype=np.uint64)

        def check(tape, w, v, pubw, outw, name):
            wb = mx.planes_to_bits(np.asarray(w)).astype(np.int64)          # [m0, 32]
            vb = mx.planes_to_bits(np.asarray(v)).astype(np.int64)
            pb = (mx.planes_to_bits(np.asarray(pubw)).astype(np.int64).reshape(-1, 32) if pubw is not None
                  else np.zeros((0, 32), dtype=np.int64))
            assert wb.shape[0] == tape.m0 and vb.shape[0] == tape.n0, (name, wb.shape, tape.m0, vb.shape, tape.n0)
            val = tape.forward(wb, pb, np.ones(32, dtype=np.int64))
            cone = np.concatenate([val[x] for x in tape.cone])
            assert np.array_equal(cone, vb), name + " cone rows"
            ob = mx.planes_to_bits(np.asarray(outw)).astype(np.int64).reshape(len(tape.out), tape.width, 32)
            for i, o in enumerate(tape.out):
                assert np.array_equal(val[o], ob[i]), name + " outputs"
            for word, bits in tape.ties:
                if bits is not None:
                    assert np.array_equal(val[word], np.broadcast_to(bits[:, None], val[word].shape)), name + " const tie"
            cw, tw = rnd(tape.n0), rnd(len(tape.ties) * tape.width)
            uw, kc, up = tape.adjoint(cw, tw)
            tie = np.concatenate([val[word] for word, _ in tape.ties])
            for inst in (0, 17):
                lhs = mx.s_add(mx.a_s(mx.f_sum(mx.f_mul(cw, mx.f_int(cone[:, inst])))), mx.a_s(mx.f_sum(mx.f_mul(tw, mx.f_int(tie[:, inst])))))
                rhs = mx.s_add(mx.a_s(mx.f_sum(mx.f_mul(uw, mx.f_int(wb[:, inst])))), kc)
                if pb.shape[0]:
                    rhs = mx.s_add(rhs, mx.a_s(mx.f_sum(mx.f_mul(up, mx.f_int(pb[:, inst])))))
                assert lhs == rhs, name + " adjoint"

        # SHA-256
        t = mx.sha256_tape()
        msg = mx.jax.random.bits(mx.jax.random.PRNGKey(1), (8, 32, g), dtype=mx.jnp.uint32)
        st = mx.planes_const(mx.SHA_IV, 32, g)
        blk = mx.jnp.concatenate([msg, mx.planes_const(mx.SHA_PAD, 32, g)])
        w, v, out = ab.jax_sha256_cone_batch(st, blk)
        check(t, w, v, None, out, "sha256")
        rec = mx.records_from_planes(t, np.asarray(out))
        mb = mx.planes_to_bits(np.asarray(msg))                             # [8, 32, 32]
        for inst in (0, 31):
            words = [sum(int(mb[i, j, inst]) << j for j in range(32)) for i in range(8)]
            assert hashlib.sha256(b"".join(x.to_bytes(4, "big") for x in words)).digest() == rec[inst].tobytes()
        # BLAKE3
        t = mx.blake3_tape()
        m = mx.jax.random.bits(mx.jax.random.PRNGKey(2), (16, 32, g), dtype=mx.jnp.uint32)
        w, v, out = ab.jax_blake3_cone_batch(mx.planes_const(mx.SHA_IV, 32, g), m, mx.jnp.uint32(mx.BLAKE3_FLAGS), mx.jnp.uint32(64))
        check(t, w, v, None, out, "blake3")
        rec = mx.records_from_planes(t, np.asarray(out))
        mb = mx.planes_to_bits(np.asarray(m))
        words = [sum(int(mb[i, j, 5]) << j for j in range(32)) for i in range(16)]
        ref = ref_blake3_compress(np.array(mx.SHA_IV, dtype=np.uint32), np.array(words, dtype=np.uint32), 0, 64, mx.BLAKE3_FLAGS)
        assert b"".join(int(x).to_bytes(4, "little") for x in ref[:8]) == rec[5].tobytes()
        # SIMON-128/128
        t = mx.simon_tape()
        gen = mx.make_simon_trace()
        ins = np.asarray(mx.jax.random.bits(mx.jax.random.PRNGKey(3), (4, 64, g), dtype=mx.jnp.uint32)).copy()
        kat = [0x0706050403020100, 0x0f0e0d0c0b0a0908, 0x6373656420737265, 0x6c6c657661727420]
        for i, val in enumerate(kat):                                     # instance 0 carries the test vector
            for j in range(64):
                ins[i, j, 0] = (ins[i, j, 0] & ~np.uint32(1)) | np.uint32((val >> j) & 1)
        w, v, out = gen(*[mx.jnp.asarray(x) for x in ins])
        check(t, w, v, ins[2:], out, "simon")
        ob = mx.planes_to_bits(np.asarray(out))
        ct = [sum(int(ob[i, j, 0]) << j for j in range(64)) for i in range(2)]
        assert ct == [0x49681b1e1e54fe3f, 0x65aa832af84e0bbc], [hex(x) for x in ct]
        rec = mx.records_from_planes(t, np.concatenate([ins[2:], np.asarray(out)]))
        assert rec[0].tobytes() == b"".join(x.to_bytes(8, "little") for x in kat[2:] + ct)


class ProofTest(unittest.TestCase):
    """Small K and block height, full PM60 rank and response checks."""

    def run_case(self, work, arm, k, instances):
        cfg = mx.Cfg(work, arm, k, instances, hb=12)
        keys = mx.Keys(cfg, device=True)
        proof, records, _, _ = mx.prove(cfg, keys, mx.Prover(cfg, keys), mx.jax.random.PRNGKey(5))
        public = records.tobytes()
        self.assertEqual(cfg.proof_bytes, len(proof))
        self.assertEqual(cfg.t, 19 if arm == "spliff" else 0)
        if work == "simon":
            second, same, _, _ = mx.prove(cfg, keys, mx.Prover(cfg, keys), mx.jax.random.PRNGKey(5))
            self.assertEqual(public, same.tobytes())
            self.assertNotEqual(second[:mx.IMG*8], proof[:mx.IMG*8])
            self.assertTrue(mx.verify(cfg, keys, public, second))
        vkeys = mx.Keys(cfg)
        self.assertTrue(mx.verify(cfg, vkeys, public, proof))
        rng = np.random.default_rng(11)
        for bit in [0, 8 * len(proof) - 1] + rng.integers(0, 8 * len(proof), size=12).tolist():
            bad = bytearray(proof)
            bad[bit // 8] ^= 1 << (bit % 8)
            with self.assertRaises(mx.Reject, msg=f"bit {bit}"):
                mx.verify(cfg, vkeys, public, bytes(bad))
        bad = bytearray(public)
        bad[100] ^= 2
        with self.assertRaises(mx.Reject):
            mx.verify(cfg, vkeys, bytes(bad), proof)
        for other in (proof[:-1], proof + b"\0", mx.P.to_bytes(8, "little")+proof[8:],
                      proof[:-8]+(1 << 63).to_bytes(8, "little")):
            with self.assertRaises(mx.Reject):
                mx.verify(cfg, vkeys, public, other)
        other = mx.Cfg(work, "fastbool" if arm == "spliff" else "spliff", k, instances, hb=12)
        with self.assertRaises(mx.Reject):
            mx.verify(other, mx.Keys(other), public, proof)

    def test_sha256_spliff(self):
        self.run_case("sha16", "spliff", 32, 64)

    def test_sha256_fastbool(self):
        self.run_case("sha16", "fastbool", 32, 64)

    def test_simon_spliff(self):
        self.run_case("simon", "spliff", 32, 32)

    def test_blake3_fastbool(self):
        self.run_case("blake3", "fastbool", 32, 32)


if __name__ == "__main__":
    unittest.main()
