"""Checks for tpu_mxu_prover.py.

Field arithmetic, weight tables against their closed-form extensions, the three circuit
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


class WeightTest(unittest.TestCase):
    def test_tables_match_extensions_and_layer_sumcheck(self):
        rng = np.random.default_rng(2)
        rnd = lambda *sh: rng.integers(0, mx.P, size=sh + (3,), dtype=np.uint64)
        pts = lambda n: [mx.a_s(x) for x in rnd(n)]
        key = rng.integers(0, mx.P, size=(mx.RK, 8, mx.D), dtype=np.uint64)
        ws = [
            mx.WOuter([mx.WVec(rnd(4)), mx.WEq(pts(3)), mx.WVec(rnd(8))]),
            mx.WRing(rng.integers(-8, 9, size=(5, mx.D)), rnd(mx.RK, mx.D)),
            mx.WRing(rng.integers(-9000, 9000, size=(3, mx.D)), rnd(1, mx.D), 4),
            mx.WKey(key, rnd(mx.RK, mx.D)),
        ]
        ws.append(mx.WSum([(pts(1)[0], ws[0]), (pts(1)[0], mx.WVec(rnd(1 << ws[0].bits)))]))
        for w in ws:
            pt = pts(w.bits)
            assert w.mle(pt) == mx.mle(w.table(), pt), type(w).__name__
        # mx.WKey table against the image map
        w = rnd(mx.RK, mx.D)
        x = rng.integers(-30000, 30000, size=(8, mx.D))
        img = np.stack([mx.ring_mul_f(x, mx.f_lift(key[r]))[:, 0] for r in range(mx.RK)])       # [mx.RK, mx.D]
        lhs = mx.a_s(mx.f_sum(mx.f_sum(mx.f_scale(w, img), 0), 0))
        rhs = mx.a_s(mx.f_sum(mx.f_mul(mx.WKey(key, w).table(), mx.f_int(x.reshape(-1))), 0))
        assert lhs == rhs
        # layer mx.sumcheck with digit and Gram segments at mixed alignments
        tape = mx.Tape()
        g = rng.integers(0, 5000, size=(8, 8))
        g = g + g.T
        terms = [(pts(1)[0], rnd(8), rnd(8)), (pts(1)[0], rnd(8), rnd(8))]
        xs = [rng.integers(-32000, 32000, size=64), rng.integers(-32000, 32000, size=16),
              rng.integers(-100, 100, size=4)]
        bases = [rnd(16), rnd(4), rnd(1)]
        digs = [mx.dig_vec(4, 16), mx.coord_dig_vec(1, 16), mx.dig_vec(4, 8)]
        offs = [0, 256, 272]
        gseg = mx.GramSeg(128, g, terms)
        segs = [mx.DigitSeg(o, x, dg, b) for o, x, dg, b in zip(offs, xs, digs, bases)] + [gseg]
        flat = np.zeros(512, dtype=np.int64)
        qt = np.zeros((512, 3), dtype=np.uint64)
        for o, x, dg, b in zip(offs, xs, digs, bases):
            flat[o:o + x.size] = x
            qt[o:o + x.size] = mx.WOuter([mx.WVec(dg), mx.WVec(b)]).table()
        flat[128:256] = gseg.table()
        for c, fi, fj in terms:
            t = mx.WOuter([mx.WVec(fj), mx.WVec(fi), mx.WVec(mx.dig_vec(2, 16))]).table()
            qt[128:256] = mx.f_add(qt[128:256], mx.f_mul(t, mx.s_arr(c)[None, :]))
        claim = mx.a_s(mx.f_dot(mx.f_int(flat), qt))
        point, final_claim, final = mx.sumcheck(tape, b"t", 9, claim, segs)
        assert final[0] == mx.mle(mx.f_int(flat), point) and final[1] == mx.mle(qt, point)
        assert mx.gram_weight_mle(terms, point[:7], 3) == mx.mle(qt[128:256], point[:7])
        vt = mx.Tape(bytes(tape.buf))
        p2, c2, _ = mx.sumcheck(vt, b"t", 9, claim, None)
        assert p2 == point and c2 == final_claim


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
    """Small parameters: K = 32 columns, blocks of 4,096 rows, short tail layers."""

    @classmethod
    def setUpClass(cls):
        mx.choose_field_device(lambda line: None)       # compiled field tables, checked against NumPy

    @classmethod
    def tearDownClass(cls):
        mx.FIELD["dev"] = mx.FIELD["cpu"] = None

    def run_case(self, work, arm, k, instances):
        cfg = mx.Cfg(work, arm, k, instances, hb=12, heights=(4096, 1024, 512), limit=10 ** 7)
        keys = mx.Keys(cfg, device=True)
        proof, records, _, _ = mx.prove(cfg, keys, mx.Prover(cfg, keys), mx.jax.random.PRNGKey(5))
        public = records.tobytes()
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
        for other in (proof[:-1], proof + b"\0"):
            with self.assertRaises(mx.Reject):
                mx.verify(cfg, vkeys, public, other)
        other = mx.Cfg(work, "fastbool" if arm == "spliff" else "spliff", k, instances, hb=12,
                       heights=(4096, 1024, 512), limit=10 ** 7)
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
