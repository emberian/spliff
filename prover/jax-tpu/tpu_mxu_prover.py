#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
End-to-end succinct SPLIFF / FastBool prover for TPU-class hardware, with a standalone
CPU verifier.

Every O(witness) step is an int8 x int8 -> int32 `lax.dot_general` (the TPU MXU path):
the shared-block commitment, the Bin1 projection, the K x K Gram, the INT8 fold and the
contractions that feed the outer argument. Bit-sliced trace generation and limb
recombination are elementwise (VPU) work. Fiat-Shamir, the reverse pass through the
gates, weight tables and the Gaussian opening run on the host. Sumcheck tables over the
cubic extension are compiled kernels on the host CPU, or on the accelerator when they
are long and it reproduces NumPy bit for bit; the verifier uses NumPy with optional compiled CPU contractions.

Pipeline (prover and verifier walk the same `protocol` function):
  trace -> block images of W -> [challenge J] -> Y = J W, Gram G -> [challenge alpha]
  -> Z = W alpha, V' = V alpha -> quadratic leaf sumcheck over F_p^3 -> reverse pass
  through the gates -> first opening -> two balanced-digit hops -> Gaussian terminal.
The FastBool arm has no alpha and no committed Gram: it runs the cone sum as a
sumcheck over the K columns and then the rows, and opens W with K field weights.

Scope, stated once:
  * The commitment is the native-field image used by the compact GPU provers: four
    degree-32 negacyclic polynomials over p = 2^61 - 1 per 65,536-row block, one key for
    every block, evaluated as a schoolbook multi-limb INT8 GEMM against the
    rotation-expanded key (no Karatsuba). The dual-CRT B4 transform is not in the proof.
  * The proof is not zero-knowledge. Sumcheck messages and committed evaluations carry
    no Libra masks; only the terminal opening is Gaussian-masked, by a sampler whose
    table is built in double precision.
  * The verifier checks field identities, the terminal norm bounds and the transcript.
    It never regenerates a trace. It does not establish hidden digit ranges, integer
    lifts, the Bin1 norm bound or witness bitness on its own, and the parameters carry
    no security estimate. Research prototype; use test data.
  * The wire is specific to this file. It is not the compact v4 wire.
"""

import hashlib
import math
import os
import struct
import subprocess
import sys
import time

import numpy as np
from functools import lru_cache
from mxu_cpu import cpu

P = (1 << 61) - 1          # Mersenne prime of the native image and the sumcheck field
NONCUBE = 5                # F = F_p[X] / (X^3 - 5)
D = 32                     # ring degree: R = Z[X] / (X^32 + 1)
RK = 4                     # image rank: four ring elements, 128 coefficients
IMG = RK * D
CH_MAX = 8                 # ring challenge coefficients are uniform in [-8, 8]


# ---------------------------------------------------------------------------
# F_p and F_p^3 arithmetic on uint64 arrays. `xp` is numpy or jax.numpy.
# An F element is a trailing axis of three canonical residues.
# ---------------------------------------------------------------------------
def fp_red(x, xp=np):
    """Reduce any uint64 value to [0, p)."""
    s = (x & P) + (x >> 61)
    return xp.where(s >= P, s - P, s)


def fp_add(a, b, xp=np):
    s = a + b
    return xp.where(s >= P, s - P, s)


def fp_sub(a, b, xp=np):
    s = a + (P - b)
    return xp.where(s >= P, s - P, s)


def fp_mul(a, b, xp=np):
    """a * b mod p for canonical residues, using only 64-bit products."""
    m31 = (1 << 31) - 1
    a0, a1 = a & m31, a >> 31
    b0, b1 = b & m31, b >> 31
    p00 = a0 * b0                              # < 2^62
    mid = a0 * b1 + a1 * b0                    # < 2^62
    p11 = a1 * b1                              # < 2^60
    s = (p00 & P) + (p00 >> 61) + (p11 << 1) + ((mid & ((1 << 30) - 1)) << 31) + (mid >> 30)
    s = (s & P) + (s >> 61)
    return xp.where(s >= P, s - P, s)


def fp_pow2(x, e, xp=np):
    """x * 2^e mod p for a canonical residue; a rotation of 61 bits."""
    e %= 61
    if e == 0:
        return x
    return ((x << e) & P) | (x >> (61 - e))


def fp_from_int(x, xp=np):
    """Signed integers with |x| < p to canonical residues."""
    x = x.astype(xp.int64)
    return xp.where(x < 0, x + P, x).astype(xp.uint64)


def fp_centered(x, xp=np):
    """Canonical residues to the centered lift in (-p/2, p/2]."""
    x = x.astype(xp.int64)
    return xp.where(x > P // 2, x - P, x)


def f_add(a, b, xp=np):
    return fp_add(a, b, xp)


def f_sub(a, b, xp=np):
    return fp_sub(a, b, xp)


def f_neg(a, xp=np):
    return xp.where(a == 0, a, P - a)


# Prover-side placement of extension-field work. "dev" holds long sumcheck tables, "cpu"
# is the host XLA device used for large products; both stay None for the verifier.
FIELD = {"dev": None, "cpu": None, "min": 1 << 15, "tiny": 64, "mul_min": 1 << 12}


def f_mul(a, b, xp=np):
    if xp is np and FIELD["cpu"] is not None:
        n = 1
        for d in np.broadcast_shapes(a.shape, b.shape):
            n *= d
        if n >= 3 * FIELD["mul_min"]:
            dev = FIELD["cpu"]
            return np.asarray(_f_mul_j(jax.device_put(a, dev), jax.device_put(b, dev)))
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    m = lambda u, v: fp_mul(u, v, xp)
    t0 = fp_red(m(a1, b2) + m(a2, b1), xp)
    c0 = fp_red(m(a0, b0) + NONCUBE * t0, xp)
    c1 = fp_red(m(a0, b1) + m(a1, b0) + NONCUBE * m(a2, b2), xp)
    c2 = fp_red(m(a0, b2) + m(a1, b1) + m(a2, b0), xp)
    return xp.stack([c0, c1, c2], axis=-1)


def f_scale(a, s, xp=np):
    """F times a base-field residue array broadcast against the leading axes."""
    return xp.stack([fp_mul(a[..., i], s, xp) for i in range(3)], axis=-1)


def f_sum(a, axis=0, xp=np):
    """Sum of F elements along one leading axis (up to 2^31 terms)."""
    lo = xp.sum(a & 0xFFFFFFFF, axis=axis, dtype=xp.uint64)
    hi = xp.sum(a >> 32, axis=axis, dtype=xp.uint64)
    return fp_add(fp_red(lo, xp), fp_pow2(fp_red(hi, xp), 32, xp), xp)


def f_dot(a, b, xp=np):
    if xp is np and cpu and a.ndim == 2 and a.shape == b.shape and a.shape[1] == 3:
        out = np.empty(3, np.uint64)
        cpu.lib.dot(len(a), np.ascontiguousarray(a), np.ascontiguousarray(b), out)
        return out
    return f_sum(f_mul(a, b, xp), 0, xp)


ZERO = (0, 0, 0)
ONE = (1, 0, 0)


def s_add(a, b):
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P, (a[2] + b[2]) % P)


def s_sub(a, b):
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P, (a[2] - b[2]) % P)


def s_mul(a, b):
    a0, a1, a2 = a
    b0, b1, b2 = b
    return ((a0 * b0 + NONCUBE * (a1 * b2 + a2 * b1)) % P,
            (a0 * b1 + a1 * b0 + NONCUBE * a2 * b2) % P,
            (a0 * b2 + a1 * b1 + a2 * b0) % P)


def s_int(n):
    return (n % P, 0, 0)


def s_inv(a):
    a0, a1, a2 = a
    x = (a0 * a0 - NONCUBE * a1 * a2) % P
    y = (NONCUBE * a2 * a2 - a0 * a1) % P
    z = (a1 * a1 - a0 * a2) % P
    n = (a0 * x + NONCUBE * (a2 * y + a1 * z)) % P
    if n == 0:
        raise ZeroDivisionError("zero field element")
    ni = pow(n, P - 2, P)
    return (x * ni % P, y * ni % P, z * ni % P)


def s_arr(a):
    return np.array(a, dtype=np.uint64)


def a_s(a):
    a = np.asarray(a)
    return (int(a[0]), int(a[1]), int(a[2]))


def f_const(a, shape=()):
    return np.broadcast_to(s_arr(a), tuple(shape) + (3,)).copy()


def f_lift(v):
    """Base-field residues to F."""
    out = np.zeros(v.shape + (3,), dtype=np.uint64)
    out[..., 0] = v
    return out


def f_int(x):
    """Signed integers to F."""
    return f_lift(fp_from_int(np.asarray(x)))


def eq_table(point):
    """[2^n, 3] table of eq(point, i); bit k of i pairs with point[k]."""
    if cpu and len(point) <= 24:
        return cpu.eq(point)
    if len(point) <= 6:
        t = [ONE]
        for r in point:
            hi = [s_mul(v, r) for v in t]
            t = [s_sub(v, h) for v, h in zip(t, hi)] + hi
        return np.array(t, dtype=np.uint64)
    if FIELD["cpu"] is not None:
        pts = np.array(point, dtype=np.uint64).reshape(len(point), 3)
        return np.asarray(_eq_j(jax.device_put(pts, FIELD["cpu"])))
    t = f_const(ONE, (1,))
    for r in point:
        hi = f_mul(t, s_arr(r)[None, :])
        t = np.concatenate([f_sub(t, hi), hi], axis=0)
    return t


def eq_scalar(a, b):
    """eq of two points of equal length."""
    acc = ONE
    for x, y in zip(a, b):
        xy = s_mul(x, y)
        acc = s_mul(acc, s_add(s_sub(s_sub(ONE, x), y), s_add(xy, xy)))
    return acc


def eq_bits(point, index):
    """eq(point, index) for an integer index."""
    acc = ONE
    for k, r in enumerate(point):
        acc = s_mul(acc, r if (index >> k) & 1 else s_sub(ONE, r))
    return acc


def mle(vec, point):
    """Multilinear extension of an F table at a point, by successive folds."""
    v = vec
    if cpu and v.shape == (1 << len(point), 3):
        if len(v) == 1:
            return a_s(v[0])
        return cpu.scalar("mle_eval", len(point), np.ascontiguousarray(v), np.asarray(point, np.uint64))
    if v.shape[0] <= 64:
        t = [a_s(x) for x in v]
        for r in point:
            t = [s_add(t[j], s_mul(r, s_sub(t[j + 1], t[j]))) for j in range(0, len(t), 2)]
        assert len(t) == 1
        return t[0]
    for r in point:
        lo, hi = v[0::2], v[1::2]
        v = f_add(lo, f_mul(f_sub(hi, lo), s_arr(r)[None, :]))
    assert v.shape[0] == 1
    return a_s(v[0])


def int_dot_f(m, v):
    """Integer array [..., n] times F values [n, ..., 3] over the shared axis, exactly.

    The CPU helper uses 128-bit partials. NumPy splits both operands into 21-bit limbs so
    that every partial sum stays below 2^53 in float64 BLAS.
    """
    m = np.asarray(m, dtype=np.int64)
    n = m.shape[-1]
    if cpu and n and v.ndim >= 2 and v.shape[0] == n and v.shape[-1] == 3:
        out = np.empty(m.shape[:-1] + v.shape[1:], dtype=np.uint64)
        cpu.lib.idot(m.size // n, n, v.size // (3 * n), np.ascontiguousarray(m),
                     np.ascontiguousarray(v), out)
        return out
    if n > 2047:
        out = None
        for s in range(0, n, 2047):
            part = int_dot_f(m[..., s:s + 2047], v[s:s + 2047])
            out = part if out is None else fp_add(out, part)
        return out
    tail = v.shape[1:]
    v2 = v.reshape(n, -1)
    out = np.zeros(m.shape[:-1] + (v2.shape[1],), dtype=np.uint64)
    limbs = [((v2 >> np.uint64(21 * j)) & np.uint64((1 << 21) - 1)).astype(np.float64) for j in range(3)]
    rest, k = m, 0
    while True:
        chunk = ((rest + (1 << 20)) & ((1 << 21) - 1)) - (1 << 20)
        rest = (rest - chunk) >> 21
        cf = chunk.astype(np.float64)
        for j in range(3):
            part = fp_from_int(np.rint(cf @ limbs[j]).astype(np.int64))
            out = fp_add(out, fp_pow2(part, 21 * (j + k)))
        k += 1
        if not rest.any():
            return out.reshape(m.shape[:-1] + tail)


def to_bytes(a):
    return np.ascontiguousarray(a, dtype="<u8").tobytes()


def digits_of(v, count, bits, xp=np):
    """Balanced radix-2^bits digits of centered residues: int32 [..., count].

    Every digit is built from balanced base-256 limbs, so a 16-bit digit always splits
    into two int8 limbs.
    """
    c = fp_centered(v, xp)
    if xp is np:
        lim = limbs_of(c, count * bits // 8).astype(np.int32)
        return lim if bits == 8 else lim[..., 0::2] + 256 * lim[..., 1::2]
    limbs = []
    for _ in range(count * bits // 8):
        d = ((c + 128) & 255) - 128
        c = (c - d) >> 8
        limbs.append(d)
    lim = xp.stack(limbs, axis=-1)
    if bits == 8:
        return lim.astype(xp.int32)
    return (lim[..., 0::2] + 256 * lim[..., 1::2]).astype(xp.int32)


def limbs_of(x, n, xp=np):
    """Balanced base-256 limbs of signed integers; int8 [..., n]. Needs |x| < 2^(8n-2)."""
    if xp is np and 1 <= n <= 8:
        # Adding half the radix in every byte propagates all carries in a
        # single integer add. Flipping the sign bits centers the result.
        u = np.asarray(x, dtype=np.int64).view(np.uint64)
        b = np.ascontiguousarray(np.add(u, np.uint64(0x8080808080808080)), dtype="<u8")
        return (b.view(np.uint8).reshape(u.shape + (8,))[..., :n] ^ 128).view(np.int8)
    x = x.astype(xp.int64)
    out = []
    for _ in range(n - 1):
        d = ((x + 128) & 255) - 128
        x = (x - d) >> 8
        out.append(d)
    out.append(x)
    return xp.stack(out, axis=-1).astype(xp.int8)


def f_limbs(v):
    """F vector [n, 3] to balanced int8 limbs [3, 8, n]."""
    return np.ascontiguousarray(np.moveaxis(limbs_of(fp_centered(v), 8), [0, 1, 2], [2, 0, 1]))


def recombine(parts, xp=np):
    """parts[s] holds the int64 sum of all limb products of weight 256^s; returns residues."""
    acc = None
    for s, t in enumerate(parts):
        term = fp_pow2(fp_from_int(t, xp), 8 * s, xp)
        acc = term if acc is None else fp_add(acc, term, xp)
    return acc


# ---------------------------------------------------------------------------
# Transcript and wire. The prover appends, the verifier reads fixed lengths; both
# absorb every byte before the next challenge is drawn.
# ---------------------------------------------------------------------------
class Reject(Exception):
    pass


def require(cond, what):
    if not cond:
        raise Reject(what)


class Tape:
    LIMIT = 95000

    def __init__(self, proof=None, limit=None):
        self.limit = self.LIMIT if limit is None else limit
        self.prove = proof is None
        self.buf = bytearray() if self.prove else bytes(proof)
        self.pos = 0
        self.h = hashlib.blake2b(b"spliff/jax-mxu/v1\0", digest_size=32)
        self.count = 0

    def absorb(self, tag, data):
        self.h.update(struct.pack("<H", len(tag)) + tag + struct.pack("<Q", len(data)))
        self.h.update(data)

    def msg(self, tag, data=None, n=None):
        """One wire message of fixed length."""
        if self.prove:
            data = bytes(data)
            self.buf += data
        else:
            require(self.pos + n <= len(self.buf), "truncated wire")
            data = self.buf[self.pos:self.pos + n]
        self.pos += len(data)
        self.absorb(tag, data)
        return data

    def field(self, tag, x=None):
        raw = self.msg(tag, None if x is None else struct.pack("<3Q", *x), 24)
        v = struct.unpack("<3Q", raw)
        require(all(c < P for c in v), "noncanonical field element")
        return v

    def fields(self, tag, arr=None, n=None):
        """An [n, 3] array of field elements."""
        raw = self.msg(tag, None if arr is None else to_bytes(arr), None if n is None else 24 * n)
        v = np.frombuffer(raw, dtype="<u8").reshape(-1, 3).astype(np.uint64)
        require(bool((v < P).all()), "noncanonical field element")
        return v

    def xof(self, tag, nbytes):
        seed = self.h.digest()
        self.count += 1
        self.h.update(b"\1challenge" + tag)
        return hashlib.shake_256(seed + tag).digest(nbytes)

    def chal(self, tag, n=1):
        """n field challenges as an [n, 3] array."""
        raw = np.frombuffer(self.xof(tag, 24 * n), dtype="<u8") & np.uint64(P)
        raw = np.where(raw == P, np.uint64(0), raw).astype(np.uint64)
        return raw.reshape(n, 3)

    def chal1(self, tag):
        x, y, z = struct.unpack("<3Q", self.xof(tag, 24))
        return ((x & P) % P, (y & P) % P, (z & P) % P)

    def end(self):
        require(self.pos == len(self.buf), "trailing bytes")
        require(len(self.buf) < self.limit, "proof size")


def xof_fp(label, n):
    tag = b"spliff/jax-mxu/key\0" + label
    raw = np.frombuffer(cpu.xof(tag, 8 * n) if cpu else hashlib.shake_256(tag).digest(8 * n), dtype="<u8")
    raw = raw & np.uint64(P)
    return np.where(raw == P, np.uint64(0), raw).astype(np.uint64)


def ring_challenges(raw, n):
    """n ring elements with coefficients uniform in [-CH_MAX, CH_MAX] from XOF bytes."""
    b = np.frombuffer(raw, dtype=np.uint8)
    b = b[b < 255][: n * D]
    require(b.size == n * D, "challenge stream")
    return (b.astype(np.int64) % (2 * CH_MAX + 1) - CH_MAX).reshape(n, D)


def draw_ring(tape, tag, n):
    return ring_challenges(tape.xof(tag, 2 * n * D + 64), n)


def ring_matrix(c):
    """Negacyclic multiplication matrices: out[k'] = sum_k M[..., k, k'] x[k]."""
    k = np.arange(D)
    diff = k[None, :] - k[:, None]                       # k' - k
    sign = np.where(diff < 0, -1, 1)
    return c[..., diff % D] * sign


def ring_mul_f(c, e):
    """Integer ring elements [n, D] times F-coefficient ring elements [n, D, 3], summed."""
    m = ring_matrix(c)                                    # [n, D(k), D(k')]
    n = m.shape[0]
    flat = np.moveaxis(m, 2, 0).reshape(D, n * D)         # [k', (j, k)]
    return int_dot_f(flat, e.reshape(n * D, 3))


def ring_adj_f(c, v):
    """Weights on x for sum_k' v[k'] (c * x)[k']: out[n, k] = sum_k' M[n, k, k'] v[k']."""
    return int_dot_f(ring_matrix(c), v)


# ---------------------------------------------------------------------------
# Circuits as word-level affine programs. Every word is an integer affine
# combination of earlier words, so the verifier pulls a row weight back to the
# committed bits with one reverse pass and never evaluates a gate forward.
# ---------------------------------------------------------------------------
class LinTape:
    def __init__(self, width):
        self.width = width
        self.ops = []          # None for inputs, else (terms, const) with terms = [(src, perm, scale)]
        self.wit = []          # committed words, in commitment order
        self.pub = []          # public input words
        self.cone = []         # words whose bits are cone rows, in row order
        self.ties = []         # (word, const bits) or (word, None) for a public output word
        self.out = []          # public output words

    def _new(self, op):
        self.ops.append(op)
        return len(self.ops) - 1

    def witness(self):
        w = self._new(None)
        self.wit.append(w)
        return w

    def public(self):
        w = self._new(None)
        self.pub.append(w)
        return w

    def ident(self):
        return np.arange(self.width)

    def rotr(self, r):
        return (np.arange(self.width) + r) % self.width

    def rotl(self, r):
        return (np.arange(self.width) - r) % self.width

    def shr(self, r):
        p = np.arange(self.width) + r
        return np.where(p < self.width, p, -1)

    def shl(self, r):
        return np.arange(self.width) - r      # negative entries read as zero

    def lin(self, terms, const=None):
        w = self.width
        norm = []
        for src, perm, scale in terms:
            perm = self.ident() if perm is None else np.asarray(perm)
            scale = np.broadcast_to(np.asarray(scale, dtype=np.int64), (w,)).copy()
            norm.append((src, np.where(perm < 0, -1, perm), scale))
        c = np.zeros(w, dtype=np.int64) if const is None else np.asarray(const, dtype=np.int64)
        return self._new((norm, c))

    def bits(self, value):
        return np.array([(int(value) >> j) & 1 for j in range(self.width)], dtype=np.int64)

    @property
    def m0(self):
        return len(self.wit) * self.width

    @property
    def n0(self):
        return len(self.cone) * self.width

    def forward(self, wit, pub, ones):
        """Integer evaluation: wit [m0, t], pub [len(pub) * width, t], ones [t]."""
        w = self.width
        val = [None] * len(self.ops)
        for i, word in enumerate(self.wit):
            val[word] = wit[i * w:(i + 1) * w].astype(np.int64)
        for i, word in enumerate(self.pub):
            val[word] = pub[i * w:(i + 1) * w].astype(np.int64)
        for word, op in enumerate(self.ops):
            if op is None:
                continue
            terms, const = op
            acc = const[:, None] * ones[None, :].astype(np.int64)
            for src, perm, scale in terms:
                x = np.where((perm >= 0)[:, None], val[src][np.maximum(perm, 0)], 0)
                acc = acc + scale[:, None] * x
            val[word] = acc
        return val

    def compile_pullback(self):
        # One topological edge array per circuit, shared across all lanes and proofs.
        w = self.width
        ix = 1 + np.arange(w, dtype=np.int32)
        edges = []
        for word, op in reversed(list(enumerate(self.ops))):
            if op is None:
                continue
            terms, const = op
            dest = word * w + ix
            if const.any():
                edges.append(np.stack((dest, ix * 0, const), axis=1))
            for src, perm, scale in terms:
                edges.append(np.stack((dest, src * w + 1 + perm, scale * (perm >= 0)), axis=1))
        edges = np.concatenate(edges).astype(np.int32)
        self.edges = np.ascontiguousarray(edges[edges[:, 2] != 0])
        self.wires = [np.asarray(words, np.intp) for words in
                      (self.cone, [word for word, _ in self.ties], self.wit, self.pub)]

    def adjoint(self, cone_w, tie_w):
        """Pull weights on cone rows [n0, 3] and tie bits [len(ties) * width, 3] back.

        Returns (weights on witness bits [m0, 3], constant coefficient, weights on
        public input bits [len(pub) * width, 3]).
        """
        w = self.width
        if cpu:
            if not hasattr(self, "edges"):
                self.compile_pullback()
            buf = np.zeros((1 + len(self.ops) * w, 3), np.uint64)
            adj = buf[1:].reshape(-1, w, 3)
            cone, ties, wit, pub = self.wires
            adj[cone] = cone_w.reshape(-1, w, 3)
            adj[ties] = fp_add(adj[ties], tie_w.reshape(-1, w, 3))
            cpu.lib.pull(len(self.edges), self.edges, buf)
            return adj[wit].reshape(-1, 3), a_s(buf[0]), adj[pub].reshape(-1, 3)
        adj = np.zeros((len(self.ops), w, 3), dtype=np.uint64)
        for i, word in enumerate(self.cone):
            adj[word] = fp_add(adj[word], cone_w[i * w:(i + 1) * w])
        for i, (word, _) in enumerate(self.ties):
            adj[word] = fp_add(adj[word], tie_w[i * w:(i + 1) * w])
        const = np.zeros(3, dtype=np.uint64)
        for word in range(len(self.ops) - 1, -1, -1):
            op = self.ops[word]
            if op is None:
                continue
            terms, cbits = op
            a = adj[word]
            if cbits.any():
                const = fp_add(const, f_sum(f_scale(a, fp_from_int(cbits))))
            for src, perm, scale in terms:
                keep = perm >= 0
                s0 = int(scale[0])
                if (scale == s0).all() and s0 in (1, -1, 2, -2, 4, -4):
                    t = a
                    for _ in range(abs(s0).bit_length() - 1):
                        t = fp_add(t, t)
                    if s0 < 0:
                        t = f_neg(t)
                else:
                    t = f_scale(a, fp_from_int(scale))
                adj[src][perm[keep]] = fp_add(adj[src][perm[keep]], t[keep])
        wit = np.concatenate([adj[x] for x in self.wit], axis=0)
        pub = (np.concatenate([adj[x] for x in self.pub], axis=0) if self.pub
               else np.zeros((0, 3), dtype=np.uint64))
        return wit, a_s(const), pub


SHA_IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
SHA_K = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]
SHA_PAD = [0x80000000, 0, 0, 0, 0, 0, 0, 256]      # block words 8..15 for a 256-bit message
BLAKE3_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
BLAKE3_FLAGS = 11                                    # CHUNK_START | CHUNK_END | ROOT
SIMON_Z2 = "10101111011100000011010010011000101000010001111110010110110011"
SIMON_ROUNDS = 68


def sha256_tape():
    """Same word order as the bit-sliced generator: 864 committed words, 976 cone words."""
    t = LinTape(32)

    def inp():
        w = t.witness()
        t.cone.append(w)
        return w

    def xor3(terms):
        maj = t.witness()
        u = t.lin(terms + [(maj, None, -2)])
        t.cone.append(u)
        return u, maj

    def add2(x, y):
        c = t.witness()
        s = t.lin([(x, None, 1), (y, None, 1), (c, t.shl(1), 1), (c, None, -2)])
        t.cone.append(s)
        return s

    def addn(ops, k=None):
        c1, c2 = t.witness(), t.witness()
        terms = [(o, None, 1) for o in ops] + [(c1, t.shl(1), 1), (c2, t.shl(2), 1), (c1, None, -2), (c2, None, -4)]
        s = t.lin(terms, None if k is None else t.bits(k))
        t.cone += [c1, c2, s]
        return s

    st = [inp() for _ in range(8)]
    w = [inp() for _ in range(16)]
    for i in range(16, 64):
        s0, _ = xor3([(w[i - 15], t.rotr(7), 1), (w[i - 15], t.rotr(18), 1), (w[i - 15], t.shr(3), 1)])
        s1, _ = xor3([(w[i - 2], t.rotr(17), 1), (w[i - 2], t.rotr(19), 1), (w[i - 2], t.shr(10), 1)])
        w.append(addn([w[i - 16], s0, w[i - 7], s1]))
    a, b, c, d, e, f, g, h = st
    for i in range(64):
        big1, _ = xor3([(e, t.rotr(6), 1), (e, t.rotr(11), 1), (e, t.rotr(25), 1)])
        ef, neg = t.witness(), t.witness()
        t.cone.append(t.lin([(e, None, 1), (f, None, 1), (ef, None, -2)]))
        t.cone.append(t.lin([(e, None, -1), (g, None, 1), (neg, None, -2)], t.bits(0xFFFFFFFF)))
        ch = t.lin([(ef, None, 1), (neg, None, 1)])
        t1 = addn([h, big1, ch, w[i]], SHA_K[i])
        big0, _ = xor3([(a, t.rotr(2), 1), (a, t.rotr(13), 1), (a, t.rotr(22), 1)])
        _, maj = xor3([(a, None, 1), (b, None, 1), (c, None, 1)])
        e_new = add2(d, t1)
        t2 = add2(big0, maj)
        a_new = add2(t1, t2)
        h, g, f, e, d, c, b, a = g, f, e, e_new, c, b, a, a_new
    for i, cur in enumerate([a, b, c, d, e, f, g, h]):
        t.out.append(add2(st[i], cur))
    t.ties = ([(st[i], t.bits(SHA_IV[i])) for i in range(8)]
              + [(w[8 + i], t.bits(SHA_PAD[i])) for i in range(8)]
              + [(o, None) for o in t.out])
    # record byte y, bit x of a big-endian digest word
    t.record = [(y // 4, 8 * (3 - y % 4) + x) for y in range(32) for x in range(8)]
    t.inputs = []
    return t


def blake3_tape():
    t = LinTape(32)

    def inp():
        w = t.witness()
        t.cone.append(w)
        return w

    def add2(x, y):
        c = t.witness()
        terms = [(c, t.shl(1), 1), (c, None, -2)]
        const = np.zeros(32, dtype=np.int64)
        for o in (x, y):
            if isinstance(o, tuple):
                const = const + o[1]
            else:
                terms.append((o, None, 1))
        s = t.lin(terms, const)
        t.cone.append(s)
        return s

    def xor_rot(x, y, r):
        z = t.witness()
        terms = [(z, None, -2)]
        const = np.zeros(32, dtype=np.int64)
        for o in (x, y):
            if isinstance(o, tuple):
                const = const + o[1]
            else:
                terms.append((o, None, 1))
        u = t.lin(terms, const)
        t.cone.append(u)
        return t.lin([(u, t.rotr(r), 1)]) if r else u

    cv = [inp() for _ in range(8)]
    m = [inp() for _ in range(16)]
    s = list(cv) + [("c", t.bits(v)) for v in SHA_IV[:4] + [0, 0, 64, BLAKE3_FLAGS]]

    def g(a, b, c, d, mx, my):
        s[a] = add2(add2(s[a], s[b]), mx)
        s[d] = xor_rot(s[d], s[a], 16)
        s[c] = add2(s[c], s[d])
        s[b] = xor_rot(s[b], s[c], 12)
        s[a] = add2(add2(s[a], s[b]), my)
        s[d] = xor_rot(s[d], s[a], 8)
        s[c] = add2(s[c], s[d])
        s[b] = xor_rot(s[b], s[c], 7)

    for r in range(7):
        g(0, 4, 8, 12, m[0], m[1])
        g(1, 5, 9, 13, m[2], m[3])
        g(2, 6, 10, 14, m[4], m[5])
        g(3, 7, 11, 15, m[6], m[7])
        g(0, 5, 10, 15, m[8], m[9])
        g(1, 6, 11, 12, m[10], m[11])
        g(2, 7, 8, 13, m[12], m[13])
        g(3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[BLAKE3_PERM[i]] for i in range(16)]
    for i in range(8):
        t.out.append(xor_rot(s[i], s[i + 8], 0))
    t.ties = [(cv[i], t.bits(SHA_IV[i])) for i in range(8)] + [(o, None) for o in t.out]
    t.record = [(y // 4, 8 * (y % 4) + x) for y in range(32) for x in range(8)]
    t.inputs = []
    return t


def simon_round_constants():
    c = (1 << 64) - 4
    return [c ^ int(SIMON_Z2[i % 62]) for i in range(SIMON_ROUNDS - 2)]


def simon_tape():
    """SIMON-128/128 with the key schedule in the circuit: 272 committed 64-bit words."""
    t = LinTape(64)
    k = []
    for _ in range(2):
        w = t.witness()
        t.cone.append(w)
        k.append(w)
    x, y = t.public(), t.public()
    rc = simon_round_constants()
    for i in range(SIMON_ROUNDS):
        a, lo, hi = t.witness(), t.witness(), t.witness()
        t.cone.append(t.lin([(x, t.rotl(1), 1), (x, t.rotl(8), 1), (a, None, -2)]))
        t.cone.append(lo)
        nx = t.lin([(y, None, 1), (a, None, 1), (x, t.rotl(2), 1), (k[i], None, 1), (lo, None, -2), (hi, None, -4)])
        t.cone.append(nx)
        x, y = nx, x
        if i < SIMON_ROUNDS - 2:
            maj = t.witness()
            u = t.lin([(k[i], None, 1), (k[i + 1], t.rotr(3), 1), (k[i + 1], t.rotr(4), 1), (maj, None, -2)])
            t.cone.append(u)
            bits = t.bits(rc[i])
            k.append(t.lin([(u, None, 1 - 2 * bits)], bits))
    t.out = [x, y]
    t.ties = [(o, None) for o in t.out]
    # 32-byte record: plaintext x, y then ciphertext x, y, each a little-endian 64-bit word
    t.record = [(y_ // 8, 8 * (y_ % 8) + x_) for y_ in range(32) for x_ in range(8)]
    t.inputs = [0, 1]
    return t


# ---------------------------------------------------------------------------
# Device kernels. Every contraction is int8 x int8 -> int32 dot_general; the
# int32 partials are recombined modulo p with 64-bit adds and shifts only.
# ---------------------------------------------------------------------------
try:
    if sys.argv[1:2] == ["verify"] or os.environ.get("MXU_SETUP") == "1":
        raise ImportError
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import lax
except ImportError:                                   # the verifier needs none of this
    jax = jnp = lax = None


_ALIGN = []


def gemm_align():
    """cuBLASLt serves int8 GEMMs only with every dimension a multiple of 32; a TPU takes any shape."""
    if not _ALIGN:
        _ALIGN.append(32 if jax.devices()[0].platform == "gpu" else 1)
    return _ALIGN[0]


def dev_gemm(a, b):
    """int8 [m, k] times int8 [k, n] -> int32 [m, n]."""
    al = gemm_align()
    m, k = a.shape
    n = b.shape[1]
    pm, pk, pn = (-m) % al, (-k) % al, (-n) % al
    if pm or pk:
        a = jnp.pad(a, ((0, pm), (0, pk)))
    if pk or pn:
        b = jnp.pad(b, ((0, pk), (0, pn)))
    out = lax.dot_general(a, b, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)
    return out[:m, :n] if pm or pn else out


def dev_unpack(w):
    """[n, K/32] uint32 -> [n, K] int8 in {0, 1}."""
    sh = jnp.arange(32, dtype=jnp.uint32)
    return ((w[:, :, None] >> sh) & jnp.uint32(1)).astype(jnp.int8).reshape(w.shape[0], -1)


def dev_matvec(a, x):
    """Balanced limbs a [nla, R, n] (n <= 65536) times x [n, C, nlx] -> residues [R, C]."""
    nla, r, n = a.shape
    _, c, nlx = x.shape
    p = dev_gemm(a.reshape(nla * r, n), x.reshape(n, c * nlx)).reshape(nla, r, c, nlx).astype(jnp.int64)
    parts = []
    for s in range(nla + nlx - 1):
        parts.append(sum(p[la, :, :, s - la] for la in range(nla) if 0 <= s - la < nlx))
    return recombine(parts, jnp)


def dev_ringfold(x, crot):
    """x [n, 32 J, nlx] limbs times rotation limbs crot [nlc, 32 J, 32] -> int64 [n, 32]."""
    n, m, nlx = x.shape
    nlc = crot.shape[0]
    xl = jnp.transpose(x, (2, 0, 1)).reshape(nlx * n, m)
    acc = jnp.zeros((n, D), dtype=jnp.int64)
    for lc in range(nlc):
        p = dev_gemm(xl, crot[lc]).reshape(nlx, n, D).astype(jnp.int64)
        for lx in range(nlx):
            acc = acc + (p[lx] << (8 * (lx + lc)))
    return acc


def kjit(fn=None, static=()):
    """jax.jit when JAX is present; the identity otherwise."""
    if jax is None:
        return fn if fn is not None else (lambda f: f)
    if fn is None:
        return lambda f: jax.jit(f, static_argnames=static)
    return jax.jit(fn)


@kjit
def k_commit(wp, a):
    """Shared-block native image of every packed block: [Bp, H, K/32] -> residues [Bp, 128, K]."""
    return lax.map(lambda w: dev_matvec(a, dev_unpack(w)[:, :, None]), wp)


@kjit
def k_bin1(wp, j):
    """Bin1 projection of every block: j int8 [256, H] in {-1, 0, 1} -> int32 [Bp, 256, K]."""
    return lax.map(lambda w: dev_gemm(j, dev_unpack(w)), wp)


@kjit
def k_gram(vp):
    """K x K Gram of the packed cone rows, accumulated tile by tile."""
    def body(acc, v):
        b = dev_unpack(v)
        return acc + dev_gemm(b.T, b).astype(jnp.int64), None
    k = vp.shape[-1] * 32
    acc, _ = lax.scan(body, jnp.zeros((k, k), dtype=jnp.int64), vp)
    return acc


@kjit
def k_fold(wp, alpha):
    """INT8 fold of every tile: bits [.., n, K] times alpha [K, T] -> int32 [.., n, T]."""
    return lax.map(lambda w: dev_gemm(dev_unpack(w), alpha), wp)


@kjit(static=("nlx",))
def k_matvec_cols(a, x, nlx):
    """Image of integer columns x [n, C] under key limbs a [8, R, n]."""
    return dev_matvec(a, limbs_of(x, nlx, jnp))


def k_block_limbs(xb, nlx):
    """One block as int8 limbs [H, J, nlx]: packed bits when nlx == 0, else int32 values."""
    if nlx == 0:
        return dev_unpack(xb)[:, :, None]
    return limbs_of(xb, nlx, jnp)


def make_engine(lanes, nlx):
    """Contractions of the opened table X[block, row, column] against F vectors."""
    @jax.jit
    def gate_contract(xs, f):
        # f [Bp, 8, 3, H/lanes] over the gates of each block -> residues [3, lanes * J]
        def body(acc, pair):
            xb, fb = pair
            x = k_block_limbs(xb, nlx)
            h, j, nl = x.shape
            return fp_add(acc, dev_matvec(fb, x.reshape(h // lanes, lanes * j, nl)), jnp), None
        j = xs.shape[-1] * (32 if nlx == 0 else 1)
        acc, _ = lax.scan(body, jnp.zeros((3, lanes * j), dtype=jnp.uint64), (xs, f))
        return acc

    @jax.jit
    def lane_col_contract(xs, g):
        # g [8, 3, lanes * J] over (lane, column) -> residues [Bp, 3, H/lanes] over gates
        def one(xb):
            x = k_block_limbs(xb, nlx)
            h, j, nl = x.shape
            return dev_matvec(g, jnp.transpose(x.reshape(h // lanes, lanes * j, nl), (1, 0, 2)))
        return lax.map(one, xs)

    @jax.jit
    def ring_evals(xs, e):
        # e [Bp, 8, 3, H/32] over the ring rows of each block -> residues [3, 32 * J]
        def body(acc, pair):
            xb, eb = pair
            x = k_block_limbs(xb, nlx)
            h, j, nl = x.shape
            return fp_add(acc, dev_matvec(eb, x.reshape(h // D, D * j, nl)), jnp), None
        j = xs.shape[-1] * (32 if nlx == 0 else 1)
        acc, _ = lax.scan(body, jnp.zeros((3, D * j), dtype=jnp.uint64), (xs, e))
        return acc

    @jax.jit
    def ring_fold(xs, crot):
        # crot [1, 32 J, 32] int8 -> int64 [Bp, H]
        def one(xb):
            x = k_block_limbs(xb, nlx)
            h, j, nl = x.shape
            return dev_ringfold(x.reshape(h // D, D * j, nl), crot).reshape(h)
        return lax.map(one, xs)

    @jax.jit
    def col_block_contract(xs, g):
        # g [Bp, 8, 3, J] over (block, column) -> residues [3, H] over the rows of a block
        def body(acc, pair):
            xb, gb = pair
            x = k_block_limbs(xb, nlx)
            return fp_add(acc, dev_matvec(gb, jnp.transpose(x, (1, 0, 2))), jnp), None
        acc, _ = lax.scan(body, jnp.zeros((3, xs.shape[1]), dtype=jnp.uint64), (xs, g))
        return acc

    @jax.jit
    def row_contract(xs, f):
        # f [8, 3, H] over the rows of a block -> residues [Bp, 3, J]
        return lax.map(lambda xb: dev_matvec(f, k_block_limbs(xb, nlx)), xs)

    return gate_contract, lane_col_contract, ring_evals, ring_fold, col_block_contract, row_contract


@kjit(static=("nlx",))
def k_ringfold_ints(x, crot, nlx):
    """x int [n, 32 J] with |x| < 2^(8 nlx - 2) times crot limbs [nlc, 32 J, 32]."""
    return dev_ringfold(limbs_of(x, nlx, jnp), crot)


@kjit(static=("nl",))
def k_cross_gram(v, nl):
    """Gram of v int32 [tiles, rows, C] over rows as exact int64 [C, C], plus column sums."""
    def body(acc, t):
        x = limbs_of(t, nl, jnp)
        r, c, _ = x.shape
        g = dev_gemm(jnp.transpose(x, (1, 2, 0)).reshape(c * nl, r), x.reshape(r, c * nl))
        g = g.reshape(c, nl, c, nl).astype(jnp.int64)
        tot = jnp.zeros((c, c), dtype=jnp.int64)
        for la in range(nl):
            for lb in range(nl):
                tot = tot + (g[:, la, :, lb] << (8 * (la + lb)))
        return (acc[0] + tot, acc[1] + jnp.sum(t.astype(jnp.int64), axis=0)), None
    c = v.shape[-1]
    (g, s), _ = lax.scan(body, (jnp.zeros((c, c), dtype=jnp.int64), jnp.zeros((c,), dtype=jnp.int64)), v)
    return g, s


@kjit(static=("nl",))
def k_rows_dot(v, f, nl):
    """v int32 [tiles, rows, C] times f limbs [8, R, C] -> residues [tiles, R, rows]."""
    return lax.map(lambda t: dev_matvec(f, jnp.transpose(limbs_of(t, nl, jnp), (1, 0, 2))), v)


@kjit
def k_bits_dot(vp, f):
    """Packed rows [tiles, rows, K/32] times f limbs [8, R, K] -> residues [tiles, R, rows]."""
    return lax.map(lambda t: dev_matvec(f, dev_unpack(t).T[:, :, None]), vp)


# ---------------------------------------------------------------------------
# Bit-sliced trace generation: 32 instances per uint32 word.
# ---------------------------------------------------------------------------
def planes_const(words, width, g):
    """Constant words as bit planes [len(words), width, g]."""
    bits = np.array([[0xFFFFFFFF if (int(w) >> j) & 1 else 0 for j in range(width)] for w in words],
                    dtype=np.uint32)
    return jnp.broadcast_to(jnp.asarray(bits)[:, :, None], (len(words), width, g))


def make_simon_trace():
    rc = np.array([[0xFFFFFFFF if (c >> j) & 1 else 0 for j in range(64)]
                   for c in simon_round_constants() + [0, 0]], dtype=np.uint32)

    @jax.jit
    def gen(k0, k1, x, y):
        def body(carry, rcb):
            x, y, ka, kb = carry
            s1, s8, s2 = jnp.roll(x, 1, 0), jnp.roll(x, 8, 0), jnp.roll(x, 2, 0)
            a = s1 & s8
            t1, c1 = y ^ a, y & a
            t2, c2 = s2 ^ ka, s2 & ka
            nx, c3 = t1 ^ t2, t1 & t2
            lo, hi = c1 ^ c2 ^ c3, c1 & c2
            r3, r4 = jnp.roll(kb, -3, 0), jnp.roll(kb, -4, 0)
            maj = (ka & r3) | (ka & r4) | (r3 & r4)
            u = ka ^ r3 ^ r4
            kn = u ^ rcb[:, None]
            return (nx, x, kb, kn), (jnp.stack([a, lo, hi, maj]), jnp.stack([s1 ^ s8, lo, nx, u]))
        (xf, yf, _, _), (wr, vr) = lax.scan(body, (x, y, k0, k1), jnp.asarray(rc))
        g = x.shape[1]
        n = SIMON_ROUNDS - 2
        w = jnp.concatenate([jnp.stack([k0, k1]), wr[:n].reshape(4 * n, 64, g), wr[n:, :3].reshape(6, 64, g)])
        v = jnp.concatenate([jnp.stack([k0, k1]), vr[:n].reshape(4 * n, 64, g), vr[n:, :3].reshape(6, 64, g)])
        return w.reshape(-1, g), v.reshape(-1, g), jnp.stack([xf, yf])
    return gen


def bin1_matrix(seed, h):
    """The shared Bin1 projection: 256 rows in {-1, 0, 1}, the difference of two bit planes."""
    raw = np.frombuffer(hashlib.shake_256(b"spliff/jax-mxu/bin1\0" + seed).digest(2 * 256 * h // 8), dtype=np.uint8)
    planes = np.unpackbits(raw, bitorder="little").reshape(2, 256, h).view(np.int8)
    return planes[0] - planes[1]


def small_dot_f(m, v):
    """int8 matrix [r, n] times an F vector [n, 3], in float64 chunks that stay exact."""
    limbs = [((v >> np.uint64(21 * j)) & np.uint64((1 << 21) - 1)).astype(np.float64) for j in range(3)]
    acc = [np.zeros((m.shape[0], 3), dtype=np.int64) for _ in range(3)]
    for s in range(0, m.shape[1], 8192):
        cf = m[:, s:s + 8192].astype(np.float64)
        for j in range(3):
            acc[j] += np.rint(cf @ limbs[j][s:s + 8192]).astype(np.int64)
    out = fp_from_int(acc[0])
    for j in (1, 2):
        out = fp_add(out, fp_pow2(fp_from_int(acc[j]), 21 * j))
    return out


def planes_to_bits(planes):
    """Host: bit planes [..., G] uint32 -> bits [..., 32 G] uint8; instance = 32 g + bit."""
    p = np.ascontiguousarray(planes, dtype="<u4")
    return np.unpackbits(p.view(np.uint8).reshape(p.shape + (4,)), axis=-1, bitorder="little").reshape(
        p.shape[:-1] + (p.shape[-1] * 32,))


def records_from_planes(tape, words):
    """Host: record words as planes [n_words, width, G] -> 32-byte records [instances, 32]."""
    bits = planes_to_bits(np.asarray(words))                       # [n_words, width, instances]
    word, bit = np.asarray(tape.record).T
    return np.ascontiguousarray(np.packbits(bits[word, bit], axis=0, bitorder="little").T)


# ---------------------------------------------------------------------------
# Public linear weights. The prover materialises a table; the verifier evaluates
# the multilinear extension of the same table in closed form.
# ---------------------------------------------------------------------------
def log2i(n):
    assert n > 0 and n & (n - 1) == 0, n
    return n.bit_length() - 1


def pow2ceil(n):
    return 1 << max(0, (n - 1).bit_length())


class WVec:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.uint64)
        self.bits = log2i(self.arr.shape[0])

    def table(self):
        return self.arr

    def mle(self, pt):
        return mle(self.arr, pt)


class WEq:
    """eq(point, .) as a weight; its extension at another point is a closed form."""
    def __init__(self, point):
        self.point = list(point)
        self.bits = len(self.point)

    def table(self):
        return eq_table(self.point)

    def mle(self, pt):
        return eq_scalar(self.point, pt)


class WOuter:
    """Tensor product; parts[0] indexes the lowest bits."""
    def __init__(self, parts):
        self.parts = parts
        self.bits = sum(p.bits for p in parts)

    def table(self):
        t = self.parts[0].table()
        for p in self.parts[1:]:
            t = f_mul(p.table()[:, None, :], t[None, :, :]).reshape(-1, 3)
        return t

    def mle(self, pt):
        acc, o = ONE, 0
        for p in self.parts:
            acc = s_mul(acc, p.mle(pt[o:o + p.bits]))
            o += p.bits
        return acc


class WSum:
    def __init__(self, terms):
        self.terms = [(c, w) for c, w in terms]
        self.bits = self.terms[0][1].bits
        assert all(w.bits == self.bits for _, w in self.terms)

    def table(self):
        acc = None
        for c, w in self.terms:
            t = f_mul(w.table(), s_arr(c)[None, :])
            acc = t if acc is None else f_add(acc, t)
        return acc

    def mle(self, pt):
        acc = ZERO
        for c, w in self.terms:
            acc = s_add(acc, s_mul(c, w.mle(pt)))
        return acc


class WRing:
    """Weights on x[j, r, k] for sum_{r, k'} v[r, k'] (c_j * x_{j, r})[k'].

    c: integer ring elements [n, D]; v: [R, D, 3]. Index = (j * R + r) * D + k.
    """
    def __init__(self, c, v, n_pad=None):
        self.c = np.asarray(c, dtype=np.int64)
        self.v = np.asarray(v, dtype=np.uint64).reshape(-1, D, 3)
        self.n = self.c.shape[0]
        self.n_pad = pow2ceil(self.n) if n_pad is None else n_pad
        self.r = self.v.shape[0]
        self.bits = 5 + log2i(self.r) + log2i(self.n_pad)

    def table(self):
        t = np.zeros((self.n_pad, self.r, D, 3), dtype=np.uint64)
        t[:self.n] = int_dot_f(ring_matrix(self.c), self.v.swapaxes(0, 1)).swapaxes(1, 2)
        return t.reshape(-1, 3)

    def mle(self, pt):
        lr = log2i(self.r)
        if cpu and D == 32 and len(pt) == self.bits and self.n_pad >= self.n:
            return cpu.scalar("ring", self.n, lr, self.bits-5-lr, np.ascontiguousarray(self.c.T),
                              np.asarray(pt, np.uint64), np.ascontiguousarray(self.v))
        ek, er = eq_table(pt[:5]), eq_table(pt[5:5 + lr])
        ej = eq_table(pt[5 + lr:])[:self.n]
        cbar = int_dot_f(self.c.T, ej)                                   # [D, 3]
        k = np.arange(D)
        diff = k[None, :] - k[:, None]                                   # k' - k
        m = cbar[diff % D]
        m = np.where((diff < 0)[:, :, None], f_neg(m), m)                # [k, k', 3]
        t = f_sum(f_mul(m, ek[:, None, :]), 0)                           # [k', 3]
        acc = ZERO
        for r in range(self.r):
            acc = s_add(acc, s_mul(a_s(er[r]), a_s(f_dot(t, self.v[r]))))
        return acc


class WKey:
    """Weights on x[pos, k] for sum_{r, k'} w[r, k'] (A x)[r, k']: the key transpose."""
    def __init__(self, key, w, limbs=None):
        self.key = key                                                   # residues [RK, npos, D]
        self.w = np.asarray(w, dtype=np.uint64).reshape(RK, D, 3)
        self.bits = 5 + log2i(key.shape[1])
        self.limbs = limbs                                               # device key limbs (prover)

    def table(self):
        if self.limbs is not None:
            wl = np.ascontiguousarray(np.transpose(f_limbs(self.w.reshape(IMG, 3)), (1, 0, 2)))
            return np.asarray(_key_table_j(jnp.asarray(wl), self.limbs)).T
        kk = np.arange(D)
        idx = (kk[:, None] + kk[None, :])                                # [i, kappa] -> kappa + i
        acc = None
        cen = fp_centered(self.key)
        for r in range(RK):
            wm = self.w[r][idx % D]
            wm = np.where((idx >= D)[:, :, None], f_neg(wm), wm)         # [i, kappa, 3]
            t = int_dot_f(cen[r], wm)                                    # [npos, kappa, 3]
            acc = t if acc is None else f_add(acc, t)
        return acc.reshape(-1, 3)

    def mle(self, pt):
        if cpu and len(pt) == self.bits and self.key.shape == (4, 1 << (self.bits-5), 32):
            return cpu.scalar("key_eval", self.bits-5, self.key, np.asarray(pt, np.uint64), self.w)
        ek, ep = eq_table(pt[:5]), eq_table(pt[5:])
        acc = ZERO
        kk = np.arange(D)
        diff = kk[None, :] - kk[:, None]                                 # [kappa, k] -> k - kappa
        cen = fp_centered(self.key)
        for r in range(RK):
            abar = int_dot_f(cen[r].T, ep)                               # [D, 3]
            m = abar[diff % D]
            m = np.where((diff < 0)[:, :, None], f_neg(m), m)            # [kappa, k, 3]
            t = f_sum(f_mul(m, ek[:, None, :]), 0)                       # [k, 3]
            acc = s_add(acc, a_s(f_dot(t, self.w[r])))
        return acc


def dig_vec(count, bits):
    """Digit weights 2^(bits * d) as F elements."""
    return f_lift(np.array([pow(2, bits * d, P) for d in range(count)], dtype=np.uint64))


def coord_dig_vec(count, bits):
    """Weights X^coord * 2^(bits * d) for the digits of an F element; index = coord * count + d."""
    t = np.zeros((4, count, 3), dtype=np.uint64)
    for c in range(3):
        t[c, :, c] = [pow(2, bits * d, P) for d in range(count)]
    return t.reshape(-1, 3)


def f_digits(v, count, bits):
    """Digits of F elements [n, 3] laid out as [n, 4 coords, count]; the fourth coord is zero."""
    out = np.zeros((v.shape[0], 4, count), dtype=np.int32)
    out[:, :3, :] = digits_of(v, count, bits)
    return out.reshape(-1)


# ---------------------------------------------------------------------------
# Sumcheck over a committed layer. Each segment owns an aligned sub-cube.
# ---------------------------------------------------------------------------
def _pair_msg(x, q, xp):
    x0, x1, q0, q1 = x[0::2], x[1::2], q[0::2], q[1::2]
    return (f_sum(f_mul(x0, q0, xp), 0, xp),
            f_sum(f_mul(f_sub(x1, x0, xp), f_sub(q1, q0, xp), xp), 0, xp))


def _pair_bind(x, q, r, xp):
    x0, x1, q0, q1 = x[0::2], x[1::2], q[0::2], q[1::2]
    return (f_add(x0, f_mul(f_sub(x1, x0, xp), r[None, :], xp), xp),
            f_add(q0, f_mul(f_sub(q1, q0, xp), r[None, :], xp), xp))


def _pair_step(x, q, r):
    """Bind one variable and form the next round's message in the same kernel."""
    x, q = _pair_bind(x, q, r, jnp)
    a, l = _pair_msg(x, q, jnp)
    return x, q, a, l


def _eq_build(point):
    t = jnp.zeros((1, 3), dtype=jnp.uint64).at[0, 0].set(1)
    for k in range(point.shape[0]):
        hi = f_mul(t, point[k][None, :], jnp)
        t = jnp.concatenate([f_sub(t, hi, jnp), hi], axis=0)
    return t


_f_mul_j = kjit(lambda a, b: f_mul(a, b, jnp))
_eq_j = kjit(_eq_build)
_pair_msg_j = kjit(lambda x, q: _pair_msg(x, q, jnp))
_pair_step_j = kjit(_pair_step)
_key_table_j = kjit(lambda wl, kl: dev_matvec(wl, jnp.transpose(kl, (1, 2, 0))))
# digits [rest, nd] as residues against F vectors: sum over rest, and sum over digits
_digit_contract_j = kjit(lambda xf, base: f_sum(fp_mul(xf[:, :, None], base[:, None, :], jnp), 0, jnp))
_digit_expand_j = kjit(lambda xf, e: f_sum(fp_mul(xf[:, :, None], e[None, :, :], jnp), 1, jnp))


def field_target(n):
    """Where a table of n entries lives: Python integers, the accelerator, the host XLA device, or NumPy."""
    if n <= FIELD["tiny"]:
        return "py"
    if FIELD["dev"] is not None and n >= FIELD["min"]:
        return FIELD["dev"]
    return FIELD["cpu"]


class PairTable:
    """Tables of a product sumcheck.

    Short tables are lists of Python integers, long ones are compiled kernels on a JAX
    device when one has been enabled, and NumPy covers the rest.
    """
    def __init__(self, x, q):
        self.x, self.q, self.next, self.dev = x, q, None, None
        self.place()

    def place(self):
        dev = field_target(len(self.x))
        if dev == "py":
            if self.dev != "py":
                self.x = [a_s(v) for v in np.asarray(self.x)]
                self.q = [a_s(v) for v in np.asarray(self.q)]
        elif dev is None:
            self.x, self.q = np.asarray(self.x), np.asarray(self.q)
        else:
            self.x, self.q = jax.device_put(self.x, dev), jax.device_put(self.q, dev)
        self.dev = dev

    def msg(self):
        if self.dev == "py":
            at0, lead = ZERO, ZERO
            for j in range(0, len(self.x), 2):
                x0, q0 = self.x[j], self.q[j]
                at0 = s_add(at0, s_mul(x0, q0))
                lead = s_add(lead, s_mul(s_sub(self.x[j + 1], x0), s_sub(self.q[j + 1], q0)))
            return at0, lead
        if self.next is None:
            self.next = _pair_msg(self.x, self.q, np) if self.dev is None else _pair_msg_j(self.x, self.q)
        return a_s(np.asarray(self.next[0])), a_s(np.asarray(self.next[1]))

    def bind(self, r):
        self.next = None
        if self.dev == "py":
            x, q = self.x, self.q
            self.x = [s_add(x[j], s_mul(r, s_sub(x[j + 1], x[j]))) for j in range(0, len(x), 2)]
            self.q = [s_add(q[j], s_mul(r, s_sub(q[j + 1], q[j]))) for j in range(0, len(q), 2)]
            return
        if self.dev is None:
            self.x, self.q = _pair_bind(self.x, self.q, s_arr(r), np)
        else:
            self.x, self.q, a, l = _pair_step_j(self.x, self.q, s_arr(r))
            self.next = (a, l)
        if field_target(len(self.x)) is not self.dev:
            self.next = None
            self.place()

    def q0(self):
        return s_arr(self.q[0]) if self.dev == "py" else np.asarray(self.q[0])

    def final(self):
        if self.dev == "py":
            return self.x[0], self.q[0]
        return a_s(np.asarray(self.x[0])), a_s(np.asarray(self.q[0]))


def choose_field_device(log=print):
    """Enable compiled field kernels where they reproduce NumPy bit for bit.

    The host XLA device takes mid-size tables. The accelerator takes the long ones only
    if it is also exact and faster than the host on a 2^17-entry table.
    """
    rng = np.random.default_rng(0)
    n = 1 << 17
    x = rng.integers(0, P, size=(n, 3), dtype=np.uint64)
    q = rng.integers(0, P, size=(n, 3), dtype=np.uint64)
    r = a_s(rng.integers(0, P, size=3, dtype=np.uint64))

    def run():
        t = PairTable(x, q)
        t0 = time.perf_counter()
        out = []
        for _ in range(3):
            out.append(t.msg())
            t.bind(r)
        return out, time.perf_counter() - t0

    FIELD["dev"] = FIELD["cpu"] = None
    ref, t_np = run()
    times = {}
    for name, dev in (("host", jax.devices("cpu")[0]), ("accelerator", jax.devices()[0])):
        if name == "accelerator" and dev.platform == "cpu":
            continue
        FIELD["dev"], FIELD["cpu"] = None, None
        FIELD["cpu" if name == "host" else "dev"] = dev
        try:
            run()
            got, t = run()
        except Exception as exc:                      # an unsupported 64-bit op on this backend
            log(f"field kernels on {name} {dev}: unavailable ({type(exc).__name__})")
            continue
        ok = got == ref
        log(f"field kernels on {name} {dev}: {t * 1e3:.1f} ms vs NumPy {t_np * 1e3:.1f} ms, exact={ok}")
        if ok:
            times[name] = (t, dev)
    FIELD["cpu"] = times["host"][1] if "host" in times else None
    FIELD["dev"] = None
    if "accelerator" in times and ("host" not in times or times["accelerator"][0] < times["host"][0]):
        FIELD["dev"] = times["accelerator"][1]
    return f"mid-size on {FIELD['cpu']}, long on {FIELD['dev'] or FIELD['cpu']}"


class DigitSeg:
    """Integer digits x[rest, nd] against weights dig[d] * base[rest]; digit bits come first."""
    def __init__(self, offset, x, dig, base):
        self.offset = offset
        self.xi = np.asarray(x).reshape(base.shape[0], dig.shape[0])
        self.base = base
        self.nd_bits = log2i(dig.shape[0])
        self.bits = self.nd_bits + log2i(base.shape[0])
        self.done = 0
        self.point = []
        self.xf = None
        if FIELD["cpu"] is not None and base.shape[0] >= 256:
            self.xf = jax.device_put(fp_from_int(self.xi), FIELD["cpu"])
        if self.nd_bits == 0:
            self.tab = PairTable(f_int(self.xi[:, 0]), f_mul(base, dig[0][None, :]))
        elif self.bits == self.nd_bits:
            self.tab = PairTable(f_int(self.xi[0]), f_mul(dig, base[0][None, :]))
        elif self.xf is not None:
            self.tab = PairTable(_digit_contract_j(self.xf, jax.device_put(base, FIELD["cpu"])), dig.copy())
        else:
            self.tab = PairTable(int_dot_f(self.xi.T, base), dig.copy())

    def msg(self):
        return self.tab.msg()

    def bind(self, r):
        self.tab.bind(r)
        self.done += 1
        self.point.append(r)
        if self.done == self.nd_bits and self.bits > self.nd_bits:
            scale = self.tab.q0()
            eqd = eq_table(self.point)
            if self.xf is not None:
                x = _digit_expand_j(self.xf, jax.device_put(eqd, FIELD["cpu"]))
            else:
                x = int_dot_f(self.xi, eqd)
            self.tab = PairTable(x, f_mul(self.base, scale[None, :]))

    def final(self):
        return self.tab.final()


class GramSeg:
    """Gram digits g[d, i, j] against sum_t coef_t fi_t[i] fj_t[j] 65536^d; j bits first."""
    def __init__(self, offset, g, terms):
        k = g.shape[0]
        self.offset, self.k = offset, k
        self.lk = log2i(k)
        self.bits = 2 * self.lk + 1
        self.dg = np.moveaxis(digits_of(fp_from_int(g), 2, 16), -1, 0).astype(np.int64)   # [2, i, j]
        self.g = self.dg[0] + 65536 * self.dg[1]
        self.terms = terms
        self.tabs = [PairTable(int_dot_f(self.g.T, fi), f_mul(fj, s_arr(c)[None, :])) for c, fi, fj in terms]
        self.point = []

    def table(self):
        return self.dg.reshape(-1)

    def msg(self):
        at0, lead = ZERO, ZERO
        for t in self.tabs:
            a, l = t.msg()
            at0, lead = s_add(at0, a), s_add(lead, l)
        return at0, lead

    def bind(self, r):
        for t in self.tabs:
            t.bind(r)
        self.point.append(r)
        n = len(self.point)
        if n == self.lk:
            ej = eq_table(self.point)
            q = None
            for (c, fi, fj), t in zip(self.terms, self.tabs):
                part = f_mul(fi, t.q0()[None, :])
                q = part if q is None else f_add(q, part)
            self.ej = ej
            self.tabs = [PairTable(int_dot_f(self.g, ej), q)]
        elif n == 2 * self.lk:
            ei = eq_table(self.point[self.lk:])
            x = np.stack([f_dot(int_dot_f(self.dg[d], self.ej), ei) for d in range(2)])
            q = f_mul(dig_vec(2, 16), self.tabs[0].q0()[None, :])
            self.tabs = [PairTable(x, q)]

    def final(self):
        return self.tabs[0].final()


def gram_weight_mle(terms, pt, lk):
    """Extension of the GramSeg weight at a point (j bits, i bits, digit bit)."""
    acc = ZERO
    for c, fi, fj in terms:
        acc = s_add(acc, s_mul(c, s_mul(mle(fj, pt[:lk]), mle(fi, pt[lk:2 * lk]))))
    td = pt[2 * lk]
    return s_mul(acc, s_add(s_sub(ONE, td), s_mul(s_int(65536), td)))


def sumcheck(tape, tag, nbits, claim, segs):
    """Product sumcheck over nbits variables. Returns (point, final claim, final pair)."""
    point, done = [], {}
    for i in range(nbits):
        at0 = lead = None
        if tape.prove:
            for s in segs:
                if s.bits == i:
                    done[s.offset >> i] = s.final()
            at0, lead = ZERO, ZERO
            for s in segs:
                if s.bits > i:
                    a, l = s.msg()
                    at0, lead = s_add(at0, a), s_add(lead, l)
            pairs = {}
            for e in sorted({k & ~1 for k in done}):
                x0, q0 = done.get(e, (ZERO, ZERO))
                x1, q1 = done.get(e | 1, (ZERO, ZERO))
                pairs[e] = (x0, q0, s_sub(x1, x0), s_sub(q1, q0))
                at0 = s_add(at0, s_mul(x0, q0))
                lead = s_add(lead, s_mul(pairs[e][2], pairs[e][3]))
        at0 = tape.field(tag, at0)
        lead = tape.field(tag, lead)
        r = tape.chal1(tag)
        at1 = s_sub(claim, at0)
        claim = s_add(at0, s_mul(r, s_add(s_sub(at1, at0), s_mul(s_sub(r, ONE), lead))))
        point.append(r)
        if tape.prove:
            for s in segs:
                if s.bits > i:
                    s.bind(r)
            done = {e >> 1: (s_add(x0, s_mul(r, dx)), s_add(q0, s_mul(r, dq)))
                    for e, (x0, q0, dx, dq) in pairs.items()}
    final = None
    if tape.prove:
        for s in segs:
            if s.bits == nbits:
                done[0] = s.final()
        final = done.get(0, (ZERO, ZERO))
        assert s_mul(*final) == claim, "sumcheck terminal"
    return point, claim, final


# ---------------------------------------------------------------------------
# Keys, the static layout of the committed layers, and the tail cascade.
# ---------------------------------------------------------------------------
@lru_cache(maxsize=32)
def make_key(label, height):
    """Shared ring key: residues [RK, height / D, D]."""
    if cpu and label.decode("ascii", "replace") in cpu.tables:
        key = cpu.array(label.decode("ascii"))
        require(key.shape == (RK, height // D, D), "verification key dimensions")
        return key
    key = xof_fp(label, RK * height).reshape(RK, height // D, D)
    key.setflags(write=False)
    return key


def key_limbs(key):
    """Rotation-expanded balanced limbs [8, 128, height] for the MXU image map."""
    kk = np.arange(D)
    diff = kk[:, None] - kk[None, :]                         # [k, kappa] -> k - kappa
    rot = fp_centered(key)[:, :, diff % D]                   # [RK, npos, k, kappa]
    rot = np.where(diff < 0, -rot, rot)
    rot = np.transpose(rot, (0, 2, 1, 3)).reshape(IMG, -1)   # [(r, k), (pos, kappa)]
    return np.ascontiguousarray(np.moveaxis(limbs_of(rot, 8), -1, 0))


def host_image(key, x):
    """Image of one integer column on the host: residues [IMG]."""
    xr = np.asarray(x, dtype=np.int64).reshape(-1, D)
    if cpu and key.shape == (4, len(xr), 32) and xr.min() >= -(2**31) and xr.max() < 2**31:
        out = np.empty(IMG, np.uint64)
        cpu.lib.image(len(xr), key, np.ascontiguousarray(xr), out)
        return out
    return np.concatenate([ring_mul_f(xr, f_lift(key[r]))[:, 0] for r in range(RK)])


def planes_needed(bound, bits):
    return pow2ceil(-(-(int(bound).bit_length() + 2) // bits))


def int_digits(z, count, bits):
    """Balanced digits of signed integers: int32 [..., count]."""
    lim = limbs_of(np.asarray(z), count * bits // 8).astype(np.int32)
    return lim if bits == 8 else lim[..., 0::2] + 256 * lim[..., 1::2]


DIG_MAX = {16: 32896, 8: 128}


class Plan:
    """Where every segment of every committed layer sits, fixed by the parameters alone."""
    def __init__(self, heights, bits):
        self.h, self.bits, self.n = list(heights), list(bits), len(heights)
        self.groups = [[] for _ in heights]
        self.meta = [dict() for _ in heights]

    def nd(self, layer):
        return 64 // self.bits[layer]

    def add(self, layer, gname, segs):
        """segs: [(name, size, kind, digits)] with kind in dig / cd / gram."""
        self.groups[layer].append((gname, [(s, size) for s, size, _, _ in segs]))
        for s, size, kind, nd in segs:
            self.meta[layer][s] = (kind, nd)

    def finish(self):
        self.seg = [dict() for _ in self.h]
        self.cols = [dict() for _ in self.h]
        self.ncols, self.nbits, self.nz = [], [], []
        for l in range(self.n):
            h = self.h[l]
            every = [(s, size) for _, segs in self.groups[l] for s, size in segs]
            off = 0
            for s, size in sorted([x for x in every if x[1] >= h], key=lambda x: -x[1]):
                self.seg[l][s] = (off, size)
                off += size
            for _, segs in self.groups[l]:
                small = sorted([x for x in segs if x[1] < h], key=lambda x: -x[1])
                if small:
                    off = -(-off // h) * h
                    for s, size in small:
                        self.seg[l][s] = (off, size)
                        off += size
            ncols = -(-off // h)
            for gname, segs in self.groups[l]:
                cols = set()
                for s, _ in segs:
                    o, size = self.seg[l][s]
                    cols.update(range(o // h, (o + size - 1) // h + 1))
                self.cols[l][gname] = sorted(cols)
            self.ncols.append(ncols)
            self.nbits.append(log2i(pow2ceil(ncols) * h))
            if l + 1 < self.n:
                nd, b = self.nd(l + 1), self.bits[l + 1]
                for gname, _ in list(self.groups[l]):
                    n = pow2ceil(len(self.cols[l][gname]))
                    self.add(l + 1, f"I{l}.{gname}", [(f"I{l}.{gname}", n * IMG * nd, "dig", nd)])
                nz = planes_needed(DIG_MAX[self.bits[l]] * D * CH_MAX * ncols, b)
                self.nz.append(nz)
                self.add(l + 1, f"EV{l}", [(f"EV{l}", pow2ceil(ncols) * D * 4 * nd, "cd", nd)])
                self.add(l + 1, f"ZH{l}", [(f"ZH{l}", h * nz, "dig", nz)])
        return self

    def dig(self, layer, name):
        kind, nd = self.meta[layer][name]
        b = self.bits[layer]
        return coord_dig_vec(nd, b) if kind == "cd" else dig_vec(nd, b)


class GaussCDT:
    """Cumulative table of the discrete Gaussian of width 16384, 64-bit thresholds.

    Thresholds come from double-precision weights, so the sampler's statistical quality
    is bounded by float64. It is a prototype sampler with no constant-time property.
    """
    S0, TAIL = 16384, 14

    def __init__(self):
        m = np.arange(self.S0 * self.TAIL + 1, dtype=np.float64)
        w = np.exp(-m * m / (2.0 * self.S0 * self.S0))
        w[1:] *= 2.0
        c = np.cumsum(w)
        self.cut = np.minimum(c / c[-1] * 18446744073709551616.0, 18446744073709549568.0).astype(np.uint64)

    def draw(self, n, rnd):
        u = np.frombuffer(rnd(8 * n), dtype="<u8")
        mag = np.searchsorted(self.cut, u, side="right").astype(np.int64)
        sign = np.frombuffer(rnd(n), dtype=np.uint8) & 1
        return np.where(sign == 1, -mag, mag)


GAUSS_SHIFT = 10                                    # y = 2^10 a + b with a, b of width 16384
GAUSS_VAR = GaussCDT.S0 ** 2 * ((1 << (2 * GAUSS_SHIFT)) + 1)


def norm_sq(v):
    # Sum 32 squares at a time. Even the largest permitted terminal
    # response fits in a signed 64-bit partial sum.
    if v.min() >= -(1 << 28) and v.max() <= 1 << 28:
        return sum(map(int, np.sum(v.reshape(-1, 32)**2, axis=1)))
    return int((v.astype(object)**2).sum())


class Tail:
    """The committed layers after the first opening: binds, hops and the terminal."""
    def __init__(self, tape, plan, keys, commit=None, rnd=None, limbs=None, image=None):
        self.tape, self.plan, self.keys = tape, plan, keys
        self.commit, self.rnd, self.image = commit, rnd, image
        self.limbs = limbs if limbs is not None else [None] * len(keys)
        self.flat = [np.zeros(1 << nb, dtype=np.int32) for nb in plan.nbits] if tape.prove else None
        self.images = np.empty((plan.ncols[-1], IMG), np.uint64)
        self.gram = None
        self.tries = 0
        self.clock = {}

    def bind(self, l, gname, data=None):
        """Commit the columns of one group; image digits go to the next layer, the last to the wire."""
        plan, tape, h = self.plan, self.tape, self.plan.h[l]
        cols = plan.cols[l][gname]
        img = None
        if tape.prove:
            for name, arr in data.items():
                off, size = plan.seg[l][name]
                arr = np.asarray(arr).reshape(-1)
                assert arr.size == size, (name, arr.size, size)
                self.flat[l][off:off + size] = arr
            x = self.flat[l].reshape(-1, h)[cols]
            img = self.commit(l, x)                                      # residues [len(cols), IMG]
        if l == plan.n - 1:
            raw = tape.msg(b"img", None if img is None else to_bytes(img), 8 * IMG * len(cols))
            img = np.frombuffer(raw, dtype="<u8").reshape(len(cols), IMG).astype(np.uint64)
            require(bool((img < P).all()), "noncanonical image")
            self.images[cols] = img
            return
        name = f"I{l}.{gname}"
        d = None
        if tape.prove:
            nd = plan.nd(l + 1)
            dg = np.zeros((pow2ceil(len(cols)), IMG, nd), dtype=np.int32)
            dg[:len(cols)] = digits_of(img, nd, plan.bits[l + 1])
            d = {name: dg}
        self.bind(l + 1, name, d)

    def open_layer(self, l, claims, target, tag):
        """Sumcheck the batched linear claim on layer l down to one evaluation."""
        plan, tape = self.plan, self.tape
        segs = None
        if tape.prove:
            segs = []
            for name, terms in claims.items():
                off, size = plan.seg[l][name]
                if plan.meta[l][name][0] == "gram":
                    segs.append(GramSeg(off, self.gram, terms))
                else:
                    segs.append(DigitSeg(off, self.flat[l][off:off + size], plan.dig(l, name), WSum(terms).table()))
        point, claim, final = sumcheck(tape, tag, plan.nbits[l], target, segs)
        vpt = tape.field(tag + b".v", final[0] if tape.prove else None)
        q = ZERO
        for name, terms in claims.items():
            off, size = plan.seg[l][name]
            sb = log2i(size)
            if plan.meta[l][name][0] == "gram":
                val = gram_weight_mle(terms, point[:sb], (sb - 1) // 2)
            else:
                dig = plan.dig(l, name)
                nb = log2i(dig.shape[0])
                val = s_mul(mle(dig, point[:nb]), WSum(terms).mle(point[nb:sb]))
            q = s_add(q, s_mul(eq_bits(point[sb:], off >> sb), val))
        if tape.prove:
            assert q == final[1], "weight extension"
        require(claim == s_mul(vpt, q), "layer evaluation")
        return point, vpt

    def col_evals(self, l, point):
        """Per-column ring evaluations of layer l at the ring-row part of the point."""
        h, ncols = self.plan.h[l], self.plan.ncols[l]
        lt = log2i(h // D)
        et = eq_table(point[5:5 + lt])
        ev = None
        if self.tape.prove:
            x = self.flat[l].reshape(-1, h // D, D)[:ncols]
            ev = int_dot_f(np.transpose(x, (0, 2, 1)), et)               # [ncols, D, 3]
        return et, ev

    def hop(self, l, claims, target):
        """Fold all columns of layer l into one; return the claims this leaves on layer l + 1."""
        plan, tape = self.plan, self.tape
        h, ncols, nxt = plan.h[l], plan.ncols[l], l + 1
        tag = b"hop%d" % l
        t0 = time.perf_counter()
        point, vpt = self.open_layer(l, claims, target, tag)
        lt = log2i(h // D)
        pk, pj = point[:5], point[5 + lt:]
        ncp = pow2ceil(ncols)
        et, ev = self.col_evals(l, point)
        nd, b = plan.nd(nxt), plan.bits[nxt]
        d = None
        if tape.prove:
            full = np.zeros((ncp * D, 3), dtype=np.uint64)
            full[:ncols * D] = ev.reshape(-1, 3)
            d = {f"EV{l}": f_digits(full, nd, b)}
        self.bind(nxt, f"EV{l}", d)
        c = draw_ring(tape, tag + b".c", ncols)
        if tape.prove:
            x = self.flat[l].reshape(-1, h // D, D)[:ncols]
            xf = np.transpose(x, (1, 0, 2)).reshape(h // D, ncols * D).astype(np.float64)
            z = np.rint(xf @ ring_matrix(c).reshape(ncols * D, D).astype(np.float64)).astype(np.int64)
            d = {f"ZH{l}": int_digits(z.reshape(-1), plan.nz[l], b)}
        self.bind(nxt, f"ZH{l}", d)
        w = tape.chal(tag + b".w", IMG).reshape(RK, D, 3)
        y = tape.chal(tag + b".y", D)
        mu = [a_s(m) for m in tape.chal(tag + b".mu", 2)]
        out = {}
        add_claim(out, f"EV{l}", ONE, WOuter([WEq(pk), WEq(pj)]))
        add_claim(out, f"EV{l}", s_sub(ZERO, mu[0]), WRing(c, y[None], ncp))
        add_claim(out, f"ZH{l}", mu[0], WOuter([WVec(y), WVec(et)]))
        add_claim(out, f"ZH{l}", mu[1], WKey(self.keys[l], w, self.limbs[l]))
        for gname, cols in plan.cols[l].items():
            add_claim(out, f"I{l}.{gname}", s_sub(ZERO, mu[1]), WRing(c[cols], w))
        self.clock[tag.decode()] = time.perf_counter() - t0
        return out, vpt

    def finish(self, claims, target, cdt):
        """Terminal layer: open every column with one Gaussian-masked response."""
        plan, tape = self.plan, self.tape
        l = plan.n - 1
        h, ncols, key = plan.h[l], plan.ncols[l], self.keys[l]
        t0 = time.perf_counter()
        point, vpt = self.open_layer(l, claims, target, b"term")
        lt = log2i(h // D)
        pk, pj = point[:5], point[5 + lt:]
        et, ev = self.col_evals(l, point)
        ev = tape.fields(b"term.ev", None if ev is None else ev.reshape(-1, 3), ncols * D).reshape(ncols, D, 3)
        ek, ej = eq_table(pk), eq_table(pj)[:ncols]
        got = a_s(f_dot(f_sum(f_mul(ev, ek[None, :, :]), 1), ej))
        require(got == vpt, "terminal evaluations")
        u = self.images.reshape(ncols, RK, D)
        base = tape.h.copy()
        base.update(struct.pack("<QQ", GAUSS_VAR, h))

        def nonce_seed(img, evy):
            hh = base.copy()
            hh.update(to_bytes(img) + to_bytes(evy))
            return hh.digest()

        def challenges(seed):
            return ring_challenges(hashlib.shake_256(b"spliff/jax-mxu/terminal\0" + seed).digest(2 * ncols * D + 64), ncols)

        def ring_eval(v):
            return int_dot_f(np.asarray(v, dtype=np.int64).reshape(h // D, D).T, et)        # [D, 3]

        seed = z = None
        if tape.prove:
            x = self.flat[l].reshape(-1, h)[:ncols].reshape(ncols, h // D, D)
            xf = np.transpose(x, (1, 0, 2)).reshape(h // D, ncols * D).astype(np.float64)
            while True:
                self.tries += 1
                require(self.tries <= 256, "Gaussian retry limit")
                y = (cdt.draw(h, self.rnd) << GAUSS_SHIFT) + cdt.draw(h, self.rnd)
                img = self.image(y) if self.image is not None else host_image(key, y)
                seed = nonce_seed(img, ring_eval(y))
                c = challenges(seed)
                shift = np.rint(xf @ ring_matrix(c).reshape(ncols * D, D).astype(np.float64)).astype(np.int64).reshape(-1)
                norm = norm_sq(shift)
                if 144 * norm > GAUSS_VAR:
                    continue
                z = y + shift
                delta = norm_sq(z) - norm_sq(y)
                expo = 2 * GAUSS_VAR + delta
                coin = int.from_bytes(self.rnd(8), "little") / 18446744073709551616.0
                if expo <= 0 or coin < math.exp(-expo / (2.0 * GAUSS_VAR)):
                    break
        seed = tape.msg(b"term.seed", seed, 32)
        raw = tape.msg(b"term.z", None if z is None else np.asarray(z, dtype="<i4").tobytes(), 4 * h)
        tape.end()
        z = np.frombuffer(raw, dtype="<i4").astype(np.int64)
        require(int(np.abs(z).max()) ** 2 <= 196 * GAUSS_VAR, "response bound")
        require(3 * norm_sq(z) <= 4 * GAUSS_VAR * h, "response norm")
        c = challenges(seed)
        img = host_image(key, z).reshape(RK, D)
        # One batched ring contraction for all image ranks and the evaluation.
        data = np.concatenate((f_lift(u.swapaxes(1, 2)), ev[:, :, None]), axis=2)
        rot = ring_matrix(c).reshape(-1, D).T
        folded = int_dot_f(rot, data.reshape(-1, RK + 1, 3))
        img = fp_sub(img, folded[:, :RK, 0].T)
        evy = f_sub(ring_eval(z), folded[:, RK])
        require(nonce_seed(img.reshape(-1), evy) == seed, "terminal response")
        self.clock["term"] = time.perf_counter() - t0


def add_claim(claims, name, coef, weight):
    claims.setdefault(name, []).append((coef, weight))


# ---------------------------------------------------------------------------
# Parameters of one statement.
# ---------------------------------------------------------------------------
FOLD_COLUMNS = {32: 6, 64: 8, 256: 18, 1024: 19}
WORKLOADS = {"sha16": ("sha", 16384), "sha64": ("sha", 65536), "simon": ("simon", 65536),
             "blake3": ("blake3", 65536)}
TAPES = {}


def circuit_tape(circ):
    if circ not in TAPES:
        TAPES[circ] = {"sha": sha256_tape, "blake3": blake3_tape, "simon": simon_tape}[circ]()
    return TAPES[circ]


class Cfg:
    def __init__(self, work, arm, k, instances=None, hb=16, heights=(65536, 16384, 8192), limit=None, relation=None, program=None):
        self.work, self.arm, self.k, self.limit = work, arm, k, limit
        self.relation = relation
        if relation is None:
            self.circ, n = WORKLOADS[work]
        else:
            require(arm == "fastbool" and instances == k, "relation requires direct column opening")
            self.circ, n = work, k
        self.instances = n if instances is None else instances
        self.fast = arm == "fastbool"
        require(arm in ("spliff", "fastbool"), "arm")
        self.lanes = self.instances // k
        require(self.lanes >= 1 and self.lanes * k == self.instances and self.lanes & (self.lanes - 1) == 0,
                "instances per column")
        self.tape = program or relation or circuit_tape(self.circ)
        self.hb, self.h = hb, 1 << hb
        require(self.h % self.lanes == 0 and self.h >= 1024, "block height")
        self.b = -(-self.tape.m0 * self.lanes // self.h)
        self.bp = pow2ceil(self.b)
        self.nb = log2i(self.bp)
        self.r = hb + self.nb                               # row bits of one column
        self.ll = log2i(self.lanes)
        self.gn = self.bp * self.h // self.lanes            # gate slots per column
        self.nrows = self.tape.n0 * self.lanes
        self.nleaf = (self.nrows - 1).bit_length()
        self.t = FOLD_COLUMNS[k]
        self.j = k if self.fast else self.t
        self.jp = pow2ceil(self.j)
        self.h1 = self.bp * RK * 4 * D                      # one image-digit record per column
        self.h1y = self.bp * 256                            # one projection record per column
        require(self.h1 <= 65536, "record height")
        self.heights = tuple(heights)
        p = Plan(self.heights, (16, 16, 8))
        p.add(0, "W", [("OD", k * IMG * 4, "dig", 4)])
        p.add(0, "Y", [("OY", k * IMG * 4, "dig", 4)] + ([] if self.fast else [("G", 2 * k * k, "gram", 2)]))
        p.add(0, "E", [("E", self.jp * D * 16, "cd", 4)])
        p.add(0, "Z0", [("RZ", self.bp * IMG * 4, "dig", 4), ("EZ", self.bp * D * 16, "cd", 4)])
        p.add(0, "ED", [("ED", self.jp * D * 16, "cd", 4), ("EY", self.jp * D * 16, "cd", 4)])
        p.add(0, "ZZ", [("ZD", self.h1 * 4, "dig", 4), ("ZY", self.h1y * 4, "dig", 4), ("Z1", self.h * 4, "dig", 4)])
        self.plan = p.finish()

    def describe(self):
        return (f"spliff-jax-mxu/1 work={self.work} arm={self.arm} K={self.k} n={self.instances} "
                f"H={self.h} heights={self.heights} T={self.t} p={P} g={NONCUBE} D={D} rank={RK} "
                f"ch={CH_MAX} var={GAUSS_VAR}")


class Keys:
    def __init__(self, cfg, device=False):
        tag = f"{cfg.h}/{cfg.h1}/{cfg.heights}".encode()
        self.a0 = make_key(b"block/" + tag, cfg.h)
        self.a1 = make_key(b"record/" + tag, cfg.h1)
        self.a1y = make_key(b"projection/" + tag, cfg.h1y)
        self.tail = [make_key(b"tail%d/" % i + tag, h) for i, h in enumerate(cfg.heights)]
        if device:
            self.d0 = jnp.asarray(key_limbs(self.a0))
            self.d1 = jnp.asarray(key_limbs(self.a1))
            self.d1y = jnp.asarray(key_limbs(self.a1y))
            self.dtail = [jnp.asarray(key_limbs(a)) for a in self.tail]


def draw_alpha(tape, k, t):
    out = np.zeros(0, dtype=np.int64)
    while out.size < k * t:
        b = np.frombuffer(tape.xof(b"alpha", 2 * k * t), dtype=np.uint8)
        out = np.concatenate([out, b[b < 255].astype(np.int64) - 127])
    return out[:k * t].reshape(k, t)


def f_small(a, n):
    return f_scale(a, np.uint64(n % P))


INV2, INV6 = s_int(pow(2, P - 2, P)), s_int(pow(6, P - 2, P))


def lagrange4(g, r):
    """Value at r of the cubic through (0, g[0]) .. (3, g[3])."""
    i2, i6 = INV2, INV6
    r1, r2, r3 = s_sub(r, ONE), s_sub(r, s_int(2)), s_sub(r, s_int(3))
    l0 = s_sub(ZERO, s_mul(s_mul(s_mul(r1, r2), r3), i6))
    l1 = s_mul(s_mul(s_mul(r, r2), r3), i2)
    l2 = s_sub(ZERO, s_mul(s_mul(s_mul(r, r1), r3), i2))
    l3 = s_mul(s_mul(s_mul(r, r1), r2), i6)
    acc = ZERO
    for c, v in zip((l0, l1, l2, l3), g):
        acc = s_add(acc, s_mul(c, v))
    return acc


def diag_sumcheck(tape, k, claim, g, aa):
    """Cubic sumcheck for sum_c aa[c] G[c, c]; ends with a claim on G at (point, point)."""
    lk = log2i(k)
    point, av = [], aa
    for step in range(lk):
        ev = [None, None, None]
        if tape.prove:
            e = eq_table(point)
            n2, nblk = 1 << step, k >> (step + 1)
            idx = np.arange(nblk)
            gb = g.reshape(nblk, 2, n2, nblk, 2, n2)[idx, :, :, idx, :, :]
            m = f_sum(f_mul(int_dot_f(gb, e), e[None, None, :, None, :]), 2)       # [nblk, 2, 2, 3]
            a0, a1 = av[0::2], av[1::2]
            m00, m11, mx = m[:, 0, 0], m[:, 1, 1], f_add(m[:, 0, 1], m[:, 1, 0])
            t2 = f_add(f_sub(m00, f_small(mx, 2)), f_small(m11, 4))
            t3 = f_add(f_sub(f_small(m00, 4), f_small(mx, 6)), f_small(m11, 9))
            ev = [a_s(f_dot(m00, a0)),
                  a_s(f_dot(t2, f_sub(f_small(a1, 2), a0))),
                  a_s(f_dot(t3, f_sub(f_small(a1, 3), f_small(a0, 2))))]
        g0 = tape.field(b"diag", ev[0])
        g2 = tape.field(b"diag", ev[1])
        g3 = tape.field(b"diag", ev[2])
        r = tape.chal1(b"diag")
        claim = lagrange4((g0, s_sub(claim, g0), g2, g3), r)
        point.append(r)
        if tape.prove:
            av = f_add(a0, f_mul(f_sub(a1, a0), s_arr(r)[None, :]))
    v = None
    if tape.prove:
        e = eq_table(point)
        v = a_s(f_dot(int_dot_f(g, e), e))
    v = tape.field(b"diag.v", v)
    require(claim == s_mul(v, mle(aa, point)), "Gram diagonal")
    return point, v


def round_step(tape, tag, claim, msg):
    """One quadratic sumcheck round on the wire; returns (challenge, next claim)."""
    at0 = tape.field(tag, None if msg is None else msg[0])
    lead = tape.field(tag, None if msg is None else msg[1])
    r = tape.chal1(tag)
    at1 = s_sub(claim, at0)
    return r, s_add(at0, s_mul(r, s_add(s_sub(at1, at0), s_mul(s_sub(r, ONE), lead))))


def block_forms(m, e, step):
    """sum over aligned blocks of E^T M[block] E split by the bit being bound: [2, 2, 3]."""
    n = m.shape[0]
    n2, nblk = 1 << step, n >> (step + 1)
    idx = np.arange(nblk)
    if m.dtype == np.uint64:
        blk = f_sum(m.reshape(nblk, 2 * n2, nblk, 2 * n2, 3)[idx, :, idx, :, :], 0).reshape(2, n2, 2, n2, 3)
        t = f_sum(f_mul(blk, e[None, None, None, :, :]), 3)
    else:
        blk = m.reshape(nblk, 2 * n2, nblk, 2 * n2)[idx, :, idx, :].sum(0).reshape(2, n2, 2, n2)
        t = int_dot_f(blk, e)
    return f_sum(f_mul(t, e[None, :, None, :]), 1)


def block_sums(v, e, step):
    """sum over aligned blocks of E . v[block] split by the bit being bound: [2, 3]."""
    n2 = 1 << step
    if v.dtype == np.uint64:
        return f_sum(f_mul(f_sum(v.reshape(-1, 2, n2, 3), 0), e[None, :, :]), 1)
    return int_dot_f(v.reshape(-1, 2, n2).sum(0), e)


def quad_msg(b, lin, gamma):
    """Round message for sum x (y - gamma) from block forms b[2, 2] and linear parts lin[2]."""
    at0 = s_sub(a_s(b[0, 0]), s_mul(gamma, a_s(lin[0])))
    lead = s_sub(s_add(a_s(b[1, 1]), a_s(b[0, 0])), s_add(a_s(b[0, 1]), a_s(b[1, 0])))
    return at0, lead


# ---------------------------------------------------------------------------
# Prover-side device state.
# ---------------------------------------------------------------------------
LEAF_K0 = 6                # leaf rounds answered from one cross-Gram before any table is built


def _fits(bound, n):
    return bound <= 127 * (256 ** n - 1) // 255


def limbs_for(bound):
    n = 1
    while not _fits(bound, n):
        n += 1
    return n


dev_matvec_j = kjit(lambda a, j: dev_matvec(a, j[:, :, None]))


KERNELS = {}


def cached(key, make):
    """Compiled kernels are shared between provers of the same shape."""
    if key not in KERNELS:
        KERNELS[key] = make()
    return KERNELS[key]


def per_block(f, bp):
    """F vector over (block, slot) to per-block limbs [bp, 8, 3, slots]."""
    lim = f_limbs(f)
    return np.ascontiguousarray(np.transpose(lim.reshape(3, 8, bp, -1), (2, 1, 0, 3)))


def flat_limbs(f):
    """F vector to limbs [8, 3, n]."""
    return np.ascontiguousarray(np.transpose(f_limbs(f), (1, 0, 2)))


class Prover:
    def __init__(self, cfg, keys):
        self.cfg, self.keys = cfg, keys
        if cfg.relation is None:
            self.trace_fn = cached(("trace", cfg.work, cfg.k, cfg.instances, cfg.hb), lambda: make_trace(cfg))
        nlx = 0 if cfg.fast else limbs_for(127 * cfg.k)
        self.eng = cached(("engine", cfg.lanes, nlx), lambda: make_engine(cfg.lanes, nlx))
        self.clock = {}

    def lap(self, name, t0, *sync):
        for s in sync:
            jax.block_until_ready(s)
        self.clock[name] = self.clock.get(name, 0.0) + time.perf_counter() - t0
        return time.perf_counter()

    def trace(self, key):
        self.wp, self.vp, words = self.trace_fn(key)
        return records_from_planes(self.cfg.tape, np.asarray(words))

    def commit_tail(self, l, x):
        nlx = 2 if self.cfg.plan.bits[l] == 16 else 1
        return np.asarray(k_matvec_cols(self.keys.dtail[l], jnp.asarray(x.T), nlx)).T

    def nonce_image(self, y):
        """Image of the terminal Gaussian nonce (28-bit entries) under the last tail key."""
        return np.asarray(k_matvec_cols(self.keys.dtail[-1], jnp.asarray(y)[:, None], 4))[:, 0]

    def commit(self):
        c = self.cfg
        u = k_commit(self.wp, self.keys.d0)                                  # [bp, IMG, k]
        dg = digits_of(u, 4, 16, jnp).reshape(c.bp, RK, D, c.k, 4)
        self.rd = jnp.transpose(dg, (3, 0, 1, 4, 2)).reshape(c.k, c.h1)      # [k, (b, r, dd), kappa]
        od = np.asarray(k_matvec_cols(self.keys.d1, self.rd.T, 2)).T         # [k, IMG]
        return digits_of(od, 4, 16)

    def bin1(self, seed):
        """Project every block, keep Y as one record per column and commit those records."""
        c = self.cfg
        self.jm = jnp.asarray(bin1_matrix(seed, c.h))
        y = k_bin1(self.wp, self.jm)                                         # [bp, 256, k]
        ok = jnp.all(jnp.sum(y.astype(jnp.int64) ** 2, axis=1) <= 1296 * c.h)
        self.ry = jnp.transpose(y, (2, 0, 1)).reshape(c.k, c.h1y)
        oy = np.asarray(k_matvec_cols(self.keys.d1y, self.ry.T, 2)).T        # [k, IMG]
        require(bool(ok), "projection norm")
        return digits_of(oy, 4, 16)

    def proj_weights(self, wj):
        """s = J^T wj over the rows of a block: [h, 3]."""
        return np.asarray(dev_matvec_j(jnp.asarray(flat_limbs(wj)), self.jm)).T

    def col_block_contract(self, g):
        out = self.eng[4](self.xs(), jnp.asarray(per_block(g.reshape(-1, 3), self.cfg.bp)))
        return np.asarray(out).T

    def row_contract(self, f):
        out = self.eng[5](self.xs(), jnp.asarray(flat_limbs(f)))
        return np.transpose(np.asarray(out), (0, 2, 1))                      # [bp, j, 3]

    def gram(self):
        return np.asarray(k_gram(self.vp))

    def fold(self, alpha):
        c = self.cfg
        ad = jnp.asarray(alpha.astype(np.int8))
        self.zb = k_fold(self.wp, ad)                                        # [bp, h, t]
        self.vf = k_fold(self.vp, ad).reshape(1 << c.nleaf, c.t)
        return self.zb, self.vf

    def xs(self):
        return self.wp if self.cfg.fast else self.zb

    def gate_contract(self, f):
        c = self.cfg
        out = self.eng[0](self.xs(), jnp.asarray(per_block(f, c.bp)))
        return np.transpose(np.asarray(out).reshape(3, c.lanes, c.j), (1, 2, 0))

    def lane_col_contract(self, g):
        out = self.eng[1](self.xs(), jnp.asarray(flat_limbs(g)))
        return np.transpose(np.asarray(out), (0, 2, 1)).reshape(-1, 3)

    def ring_evals(self, et, eb):
        c = self.cfg
        e = f_mul(eb[:, None, :], et[None, :, :]).reshape(-1, 3)             # (block, ring row)
        out = self.eng[2](self.xs(), jnp.asarray(per_block(e, c.bp)))
        return np.transpose(np.asarray(out).reshape(3, D, c.j), (2, 1, 0))   # [j, kappa, 3]

    def fold0(self, ch, et):
        """z0 = sum_j ch_j * X_j for every block; its block images and ring evaluations."""
        c = self.cfg
        crot = np.transpose(ring_matrix(ch), (1, 0, 2)).reshape(1, D * c.j, D).astype(np.int8)
        self.z0 = self.eng[3](self.xs(), jnp.asarray(crot))                  # int64 [bp, h]
        uz = np.asarray(k_matvec_cols(self.keys.d0, self.z0.T, 4)).T         # [bp, IMG]
        zv = jnp.transpose(self.z0.reshape(c.bp, c.h // D, D), (1, 0, 2)).reshape(c.h // D, c.bp * D)
        ez = np.asarray(k_matvec_cols(jnp.asarray(flat_limbs(et)), zv, 4)).T  # [(b, kappa), 3]
        return digits_of(uz, 4, 16), ez

    def rec_evals(self, rec, qpos, alpha):
        """Ring evaluations sum_pos qpos[pos] record_j[pos, .] of every (folded) record."""
        c = self.cfg
        npos = rec.shape[1] // D
        x = jnp.transpose(rec.reshape(c.k, npos, D), (1, 0, 2)).reshape(npos, c.k * D)
        p = np.asarray(k_matvec_cols(jnp.asarray(flat_limbs(qpos)), x, 2)).T.reshape(c.k, D, 3)
        return p if alpha is None else int_dot_f(alpha.T, p)

    def fold1(self, ceff, cb):
        """Folded records sum_c ceff_c * record_c for both families, and z1 = sum_b cb_b * z0_b."""
        c = self.cfg
        nlc = limbs_for(int(np.abs(ceff).max()))
        crot = np.transpose(ring_matrix(ceff), (1, 0, 2)).reshape(D * c.k, D)
        crot = jnp.asarray(np.moveaxis(limbs_of(crot, nlc), -1, 0))
        zs = []
        for rec in (self.rd, self.ry):
            npos = rec.shape[1] // D
            x = jnp.transpose(rec.reshape(c.k, npos, D), (1, 2, 0)).reshape(npos, D * c.k)
            zs.append(np.asarray(k_ringfold_ints(x, crot, 2)).reshape(-1))
        cbp = np.zeros((c.bp, D), dtype=np.int64)
        cbp[:c.b] = cb
        crot = np.transpose(ring_matrix(cbp), (1, 0, 2)).reshape(1, D * c.bp, D).astype(np.int8)
        x = jnp.transpose(self.z0.reshape(c.bp, c.h // D, D), (1, 2, 0)).reshape(c.h // D, D * c.bp)
        z1 = np.asarray(k_ringfold_ints(x, jnp.asarray(crot), 4)).reshape(-1)
        return zs[0], zs[1], z1


def make_trace(cfg):
    """Device trace: private planes from a PRNG key -> packed witness, packed cone rows, record words."""
    import accel_bench as ab
    c = cfg
    g = c.instances // 32
    kw = c.k // 32
    simon = make_simon_trace() if c.circ == "simon" else None
    tile = min(c.h, 1 << c.nleaf)

    @jax.jit
    def run(key):
        if c.circ == "sha":
            msg = jax.random.bits(key, (8, 32, g), dtype=jnp.uint32)
            w, v, out = ab.jax_sha256_cone_batch(planes_const(SHA_IV, 32, g),
                                                 jnp.concatenate([msg, planes_const(SHA_PAD, 32, g)]))
            words = out
        elif c.circ == "blake3":
            msg = jax.random.bits(key, (16, 32, g), dtype=jnp.uint32)
            w, v, out = ab.jax_blake3_cone_batch(planes_const(SHA_IV, 32, g), msg,
                                                 jnp.uint32(BLAKE3_FLAGS), jnp.uint32(64))
            words = out
        else:
            ins = jax.random.bits(key, (4, 64, g), dtype=jnp.uint32)
            w, v, out = simon(ins[0], ins[1], ins[2], ins[3])
            words = jnp.concatenate([ins[2:], out])
        wp = w.reshape(c.tape.m0 * c.lanes, kw)
        wp = jnp.pad(wp, ((0, c.bp * c.h - wp.shape[0]), (0, 0))).reshape(c.bp, c.h, kw)
        vp = v.reshape(c.nrows, kw)
        vp = jnp.pad(vp, ((0, (1 << c.nleaf) - c.nrows), (0, 0))).reshape(-1, tile, kw)
        return wp, vp, words
    return run


class JointOpening:
    """Sum two weight functions on the same committed table and open it once."""
    def __init__(self, base, extra):
        self.base, self.extra = base, extra
        self.bits, self.offset, self.claim_y = base.bits, base.offset, base.claim_y

    def msg(self):
        a, l = self.base.msg()
        b, m = self.extra.msg()
        return s_add(a, b), s_add(l, m)

    def bind(self, r):
        self.base.bind(r)
        self.extra.bind(r)

    def final(self):
        x, q = self.base.final()
        y, t = self.extra.final()
        require(x == y, "joint opening point")
        return x, s_add(q, t)


class OpenSeg:
    """The first opening of the table X[column j, row].

    Claim: sum_j colw[j] (<uw (x) el, X_j> + sum_b blk[b] <sp, X_{j, b}>), where sp already
    carries the batching scalar. The gate term binds lane bits then gate bits, the
    projection term binds the rows of a block then the block bits; both end in the
    same column phase.
    """
    def __init__(self, cfg, pv, uw, el, colw, sp, blk):
        self.c, self.pv, self.uw, self.colw, self.blk = cfg, pv, uw, colw, blk
        self.offset, self.bits = 0, cfg.r + log2i(cfg.jp)
        self.point = []
        g = pv.gate_contract(uw)                                              # [lanes, j, 3]
        self.t1 = PairTable(f_sum(f_mul(g, colw[None, :cfg.j, :]), 1), el.copy())
        gb = f_mul(blk[:, None, :], colw[None, :cfg.j, :])                    # [bp, j, 3]
        x2 = pv.col_block_contract(gb)
        self.claim_y = a_s(f_dot(x2, sp))
        self.t2 = PairTable(x2, sp)
        self.advance()

    def advance(self):
        c, n = self.c, len(self.point)
        if n == c.ll:
            scale = self.t1.q0()
            eql = eq_table(self.point[:c.ll])
            joint = f_mul(eql[:, None, :], self.colw[None, :c.j, :]).reshape(-1, 3)
            self.t1 = PairTable(self.pv.lane_col_contract(joint), f_mul(self.uw, scale[None, :]))
        if n == c.hb:
            scale = self.t2.q0()
            rc = self.pv.row_contract(eq_table(self.point[:c.hb]))            # [bp, j, 3]
            x = f_sum(f_mul(rc, self.colw[None, :c.j, :]), 1)
            self.t2 = PairTable(x, f_mul(self.blk, scale[None, :]))
        if n == c.r:
            scale = fp_add(self.t1.q0(), self.t2.q0())
            g = self.pv.gate_contract(eq_table(self.point[c.ll:c.r]))
            x = np.zeros((c.jp, 3), dtype=np.uint64)
            x[:c.j] = f_sum(f_mul(g, eq_table(self.point[:c.ll])[:, None, :]), 0)
            self.t1, self.t2 = PairTable(x, f_mul(self.colw, scale[None, :])), None

    def msg(self):
        a, l = self.t1.msg()
        if self.t2 is not None:
            a2, l2 = self.t2.msg()
            a, l = s_add(a, a2), s_add(l, l2)
        return a, l

    def bind(self, r):
        self.t1.bind(r)
        if self.t2 is not None:
            self.t2.bind(r)
        self.point.append(r)
        self.advance()

    def final(self):
        return self.t1.final()


def leaf_spliff(tape, cfg, pv, a, d, gamma, target):
    """Quadratic sumcheck for sum_i (a . V'_i)(d . V'_i - gamma) over the folded cone rows."""
    c, n = cfg, cfg.nleaf
    k0 = max(0, min(LEAF_K0, n - 10))
    s = 1 << k0
    point, claim, tab = [], target, None
    if tape.prove:
        nl = limbs_for(127 * c.k)
        rows = 1 << (n - k0)
        tile = min(rows, 65536)
        vr = pv.vf.reshape(rows // tile, tile, s * c.t)
        gm, cs = k_cross_gram(vr, nl)
        gm = np.asarray(gm).reshape(s, c.t, s, c.t)
        ad = f_sum(f_mul(int_dot_f(gm, d), a[None, :, None, :]), 1)           # [s, s, 3]
        al = int_dot_f(np.asarray(cs).reshape(s, c.t), a)                     # [s, 3]
    for i in range(n):
        msg = None
        if tape.prove:
            if i < k0:
                e = eq_table(point)
                msg = quad_msg(block_forms(ad, e, i), block_sums(al, e, i), gamma)
            else:
                if tab is None:
                    e = eq_table(point)
                    f = np.concatenate([flat_limbs(f_mul(e[:, None, :], v[None, :, :]).reshape(-1, 3))
                                        for v in (a, d)], axis=1)
                    res = k_rows_dot(vr, jnp.asarray(f), nl)                  # [tiles, 6, tile]
                    res = jnp.transpose(res, (0, 2, 1)).reshape(rows, 6)
                    y = f_sub(res[:, 3:], jnp.asarray(s_arr(gamma))[None, :], jnp)
                    tab = PairTable(res[:, :3], y)
                msg = tab.msg()
        r, claim = round_step(tape, b"leaf", claim, msg)
        point.append(r)
        if tape.prove and tab is not None:
            tab.bind(r)
    fin = tab.final() if tape.prove else (None, None)
    x_end = tape.field(b"leaf.x", fin[0])
    y_end = tape.field(b"leaf.y", fin[1])
    require(claim == s_mul(x_end, y_end), "leaf terminal")
    return point, x_end, y_end


def leaf_fast(tape, cfg, pv, g):
    """Sumcheck for sum_{i, c} V (V - 1) = 0: column bits from the Gram, then row bits."""
    c = cfg
    lk = log2i(c.k)
    point, claim, tab = [], ZERO, None
    for i in range(lk + c.nleaf):
        msg = None
        if tape.prove:
            if i < lk:
                e = eq_table(point)
                msg = quad_msg(block_forms(g, e, i), block_sums(np.diag(g).copy(), e, i), ONE)
            else:
                if tab is None:
                    res = k_bits_dot(pv.vp, jnp.asarray(flat_limbs(eq_table(point))))
                    x = jnp.transpose(res, (0, 2, 1)).reshape(1 << c.nleaf, 3)
                    tab = PairTable(x, f_sub(x, jnp.asarray(s_arr(ONE))[None, :], jnp))
                msg = tab.msg()
        r, claim = round_step(tape, b"leaf", claim, msg)
        point.append(r)
        if tape.prove and tab is not None:
            tab.bind(r)
    x_end = tape.field(b"leaf.x", tab.final()[0] if tape.prove else None)
    require(claim == s_mul(x_end, s_sub(x_end, ONE)), "leaf terminal")
    return point[:lk], point[lk:], x_end


def io_weights(cfg, tw, upub):
    """Weights on the 256 public record bits, and the constant from the fixed ties."""
    t = cfg.tape
    w = t.width
    if not hasattr(t, "io"):
        consts = [(i, bits) for i, (_, bits) in enumerate(t.ties) if bits is not None]
        outs = [i for i, (_, bits) in enumerate(t.ties) if bits is None]
        pos = np.array([word * w + bit for word, bit in t.record])
        t.io = (np.array([i for i, _ in consts], np.intp),
                np.array([bits for _, bits in consts], np.int64).reshape(-1), outs, pos)
    idx, fixed, outs, pos = t.io
    tw = tw.reshape(-1, w, 3)
    tc = f_sum(tw[idx].reshape(-1, 3)[fixed != 0])
    pw = np.concatenate((f_neg(upub), tw[outs].reshape(-1, 3)))[pos]
    return pw, a_s(tc)


def io_eval(cfg, records, pw, el, orig):
    """sum over instances of el[lane] orig[column] <pw, record bits>."""
    if cpu:
        return cpu.scalar("io", cfg.lanes, cfg.k, records, pw, el, orig)
    vals = np.arange(256)
    bits = ((vals[:, None] >> np.arange(8)[None, :]) & 1).astype(np.int64)
    lut = int_dot_f(bits, np.transpose(pw.reshape(32, 8, 3), (1, 0, 2)))      # [value, byte, 3]
    acc = np.zeros((cfg.instances, 3), dtype=np.uint64)
    for y in range(32):
        acc = fp_add(acc, lut[records[:, y], y])
    per_col = f_sum(f_mul(acc.reshape(cfg.lanes, cfg.k, 3), el[:, None, :]), 0)
    return a_s(f_dot(per_col, orig))


# ---------------------------------------------------------------------------
# The protocol. Prover and verifier walk the same function; every prover-only
# step sits behind `tape.prove`, so the two transcripts cannot drift apart.
# ---------------------------------------------------------------------------
def protocol(tape, cfg, keys, records, pv=None, cdt=None, rnd=os.urandom):
    c, prove = cfg, tape.prove
    k, t = c.k, c.t
    lap = (lambda name, t0, *sync: pv.lap(name, t0, *sync)) if prove else (lambda name, t0, *sync: t0)
    t0 = time.perf_counter()
    if c.relation is None:
        require(records.shape == (c.instances, 32), "public record length")
    else:
        tape.absorb(b"affine.cone", c.relation.cone)
    tape.absorb(b"statement", c.describe().encode())
    tape.absorb(b"records", hashlib.blake2b(records, digest_size=32).digest())
    tail = Tail(tape, c.plan, keys.tail, commit=pv.commit_tail if prove else None, rnd=rnd,
                limbs=keys.dtail if prove else None, image=pv.nonce_image if prove else None)
    dl = (lambda name: getattr(keys, name)) if prove else (lambda name: None)

    # Shared-block commitment, bound before the projection is drawn.
    tail.bind(0, "W", {"OD": pv.commit()} if prove else None)
    t0 = lap("commit", t0)
    seed = tape.xof(b"bin1", 32)
    if cpu and not prove:
        stream = cpu.pool.submit(cpu.xof, b"spliff/jax-mxu/bin1\0" + seed, 64 * c.h)
    aux = None
    if prove:
        aux = {"OY": pv.bin1(seed)}
        t0 = lap("bin1", t0)
        g = pv.gram()
        t0 = lap("gram", t0)

    alpha = None
    if c.fast:
        tail.bind(0, "Y", aux)
        t0 = lap("aux", t0)
        pc, row, x_end = leaf_fast(tape, c, pv, g if prove else None)
        colw = eq_table(pc)
        orig, leafval = colw, x_end
    else:
        if prove:
            tail.gram = g
            aux["G"] = np.moveaxis(digits_of(fp_from_int(g), 2, 16), -1, 0)
        tail.bind(0, "Y", aux)
        alpha = draw_alpha(tape, k, t)
        if prove:
            t0 = lap("aux", t0)
            t0 = lap("fold", t0, *pv.fold(alpha))
        mix = tape.chal(b"mix", 2 * t + 1)
        a, d, gamma = mix[:t], mix[t:2 * t], a_s(mix[2 * t])
        aa, dd = int_dot_f(alpha, a), int_dot_f(alpha, d)
        beta = tape.field(b"beta", a_s(f_dot(aa, int_dot_f(g, dd))) if prove else None)
        delta = tape.field(b"delta", a_s(f_dot(aa, f_int(np.diag(g)))) if prove else None)
        pd, vdiag = diag_sumcheck(tape, k, delta, g if prove else None, aa)
        row, x_end, y_end = leaf_spliff(tape, c, pv, a, d, gamma, s_sub(beta, s_mul(gamma, delta)))
        mm = tape.chal(b"open.mix", 2)
        col = f_sum(f_mul(np.stack((a, d)), mm[:, None, :]))
        colw = np.zeros((c.jp, 3), dtype=np.uint64)
        colw[:t] = col
        orig = int_dot_f(alpha, col)
        leafval = s_add(s_mul(a_s(mm[0]), x_end), s_mul(a_s(mm[1]), s_add(y_end, gamma)))
    t0 = lap("leaf", t0)

    # Pull the leaf point back through the gates; no gate is evaluated forward.
    tp = c.tape
    el = eq_table(row[:c.ll])
    extra = None
    if c.relation is not None:
        affine = c.relation.prepare(tape, row, orig)
        rhs = leafval
        if prove:
            uw, bias, extra = affine(pv)
            rhs = s_add(rhs, bias)
    else:
        tw = tape.chal(b"tie", len(tp.ties) * tp.width)
        uw_, kconst, upub = tp.adjoint(eq_table(row[c.ll:])[:tp.n0], tw)
        uw = np.zeros((c.gn, 3), dtype=np.uint64)
        uw[:tp.m0] = uw_
        pw, tieconst = io_weights(c, tw, upub)
        total = a_s(f_sum(orig))
        rhs = s_add(s_add(leafval, s_mul(total, s_sub(tieconst, kconst))), io_eval(c, records, pw, el, orig))

    # The projection check Y = J W rides on the same opening: random weights over the
    # 256 projection rows and over the blocks turn it into one more linear form on the rows.
    xy = [a_s(x) for x in tape.chal(b"proj", 8 + c.nb)]
    lam = tape.chal(b"proj.mix", 1)[0]
    wj, blk = eq_table(xy[:8]), eq_table(xy[8:])
    seg = None
    if prove:
        opening = OpenSeg(c, pv, uw, el, colw, f_mul(pv.proj_weights(wj), lam[None, :]), blk)
        seg = [JointOpening(opening, extra) if extra is not None else opening]
    vy = tape.field(b"proj.v", seg[0].claim_y if prove else None)

    # First opening: one sumcheck over the rows and columns of the opened table.
    lj = log2i(c.jp)
    point, claim, final = sumcheck(tape, b"open", c.r + lj, s_add(rhs, vy), seg)
    vpt = tape.field(b"open.v", final[0] if prove else None)
    if prove:
        require(claim == s_mul(vpt, final[1]), "opening evaluation")
    else:
        # This identity doesn't feed the transcript. Overlap its XOF with
        # all subsequent checks, but always enforce it before accepting.
        if cpu:
            projection = cpu.pool.submit(cpu.project, stream, point[:c.hb], wj)
        def check_opening():
            expected = claim
            if c.relation is not None:
                weights, bias, linear = affine(None)
                # Each quadratic round is affine in its incoming claim,
                # with coefficient r. Postpone public-key expansion until
                # every independent wire and terminal check has passed.
                for r in point:
                    bias = s_mul(bias, r)
                expected = s_add(expected, bias)
            else:
                weights, linear = uw, None
            gate = s_mul(mle(weights, point[c.ll:c.r]), eq_scalar(row[:c.ll], point[:c.ll]))
            sy = (projection.result() if cpu else
                  a_s(f_dot(small_dot_f(bin1_matrix(seed, c.h), eq_table(point[:c.hb])), wj)))
            q = s_add(gate, s_mul(a_s(lam), s_mul(sy, eq_scalar(xy[8:], point[c.hb:c.r]))))
            q = s_mul(q, mle(colw, point[c.r:]))
            if linear is not None:
                q = s_add(q, linear.mle(point))
            require(expected == s_mul(vpt, q), "opening evaluation")
    pk, pt_, pb, pj = point[:5], point[5:c.hb], point[c.hb:c.r], point[c.r:]
    et, eb = eq_table(pt_), eq_table(pb)

    def padded(x, n):
        out = np.zeros((n,) + x.shape[1:], dtype=np.uint64)
        out[:x.shape[0]] = x
        return out.reshape(-1, 3)

    tail.bind(0, "E", {"E": f_digits(padded(pv.ring_evals(et, eb), c.jp), 4, 16)} if prove else None)
    ch = draw_ring(tape, b"c0", c.j)
    d0 = None
    if prove:
        rz, ez = pv.fold0(ch, et)
        d0 = {"RZ": rz, "EZ": f_digits(padded(ez.reshape(c.bp, D, 3), c.bp), 4, 16)}
    tail.bind(0, "Z0", d0)
    y0 = tape.chal(b"y0", D)
    xi = [a_s(x) for x in tape.chal(b"xi", 7 + c.nb)]
    xk, xr, xb = xi[:5], xi[5:7], xi[7:]
    qpos = WOuter([WVec(dig_vec(4, 16)), WEq(xr), WEq(xb)])
    qy = WOuter([WEq(xy[5:8]), WEq(xy[8:])])
    d2 = None
    if prove:
        d2 = {"ED": f_digits(padded(pv.rec_evals(pv.rd, qpos.table(), alpha), c.jp), 4, 16),
              "EY": f_digits(padded(pv.rec_evals(pv.ry, qy.table(), alpha), c.jp), 4, 16)}
    tail.bind(0, "ED", d2)
    c2 = draw_ring(tape, b"c2", c.j)
    cb = draw_ring(tape, b"cb", c.b)
    ceff = c2 if c.fast else alpha @ c2
    d1 = None
    if prove:
        zd, zy, z1 = pv.fold1(ceff, cb)
        d1 = {"ZD": int_digits(zd, 4, 16), "ZY": int_digits(zy, 4, 16), "Z1": int_digits(z1, 4, 16)}
    tail.bind(0, "ZZ", d1)
    t0 = lap("bridge", t0)

    w1 = tape.chal(b"w1", IMG).reshape(RK, D, 3)
    w2 = tape.chal(b"w2", IMG).reshape(RK, D, 3)
    w3 = tape.chal(b"w3", IMG).reshape(RK, D, 3)
    y1, y2, y3 = tape.chal(b"y1", D), tape.chal(b"y2", D), tape.chal(b"y3", D)
    mu = [a_s(m) for m in tape.chal(b"mu", 12)]
    neg = lambda x: s_sub(ZERO, x)
    cl = {}
    # value of the opened table at the point
    add_claim(cl, "E", mu[0], WOuter([WEq(pk), WEq(pj)]))
    # evaluations of z0 agree with the folded column evaluations
    add_claim(cl, "EZ", mu[1], WOuter([WVec(y0), WEq(pb)]))
    add_claim(cl, "E", neg(mu[1]), WRing(ch, y0[None], c.jp))
    # block images of z0 agree with the folded block images
    add_claim(cl, "RZ", mu[2], WOuter([WEq(xk), WEq(xr), WEq(xb)]))
    add_claim(cl, "ED", neg(mu[2]), WRing(ch, eq_table(xk)[None], c.jp))
    # the folded image-digit record: its image and its evaluations
    add_claim(cl, "ZD", mu[3], WKey(keys.a1, w1, dl("d1")))
    add_claim(cl, "OD", neg(mu[3]), WRing(ceff, w1))
    add_claim(cl, "ZD", mu[4], WOuter([WVec(y1), qpos]))
    add_claim(cl, "ED", neg(mu[4]), WRing(c2, y1[None], c.jp))
    # the block fold of z0: its image and its evaluations
    add_claim(cl, "Z1", mu[5], WKey(keys.a0, w3, dl("d0")))
    add_claim(cl, "RZ", neg(mu[5]), WRing(cb, w3, c.bp))
    add_claim(cl, "Z1", mu[6], WOuter([WVec(y3), WVec(et)]))
    add_claim(cl, "EZ", neg(mu[6]), WRing(cb, y3[None], c.bp))
    # the projection records: the claimed value, the folded record's image and evaluations
    add_claim(cl, "EY", mu[9], WOuter([WEq(xy[:5]), WVec(colw)]))
    add_claim(cl, "ZY", mu[10], WKey(keys.a1y, w2, dl("d1y")))
    add_claim(cl, "OY", neg(mu[10]), WRing(ceff, w2))
    add_claim(cl, "ZY", mu[11], WOuter([WVec(y2), qy]))
    add_claim(cl, "EY", neg(mu[11]), WRing(c2, y2[None], c.jp))
    target = s_add(s_mul(mu[0], vpt), s_mul(mu[9], s_mul(vy, s_inv(a_s(lam)))))
    if not c.fast:
        ed = eq_table(pd)
        cl["G"] = [(mu[7], aa, dd), (mu[8], ed, ed)]
        target = s_add(target, s_add(s_mul(mu[7], beta), s_mul(mu[8], vdiag)))
    for l in range(c.plan.n - 1):
        cl, target = tail.hop(l, cl, target)
    tail.finish(cl, target, cdt)
    if not prove:
        check_opening()
    t0 = lap("outer", t0)
    return tail


CDT = None


def get_cdt():
    global CDT
    if CDT is None:
        CDT = GaussCDT()
    return CDT


def prove(cfg, keys, pv, key, rnd=os.urandom):
    """One proof for fresh private inputs drawn on the device from `key`.

    Returns (proof bytes, public records, stage seconds, Gaussian attempts).
    """
    pv.clock = {}
    start = time.perf_counter()
    records = pv.trace(key)
    pv.lap("trace", start, pv.wp, pv.vp)
    tape = Tape(limit=cfg.limit)
    tail = protocol(tape, cfg, keys, records, pv, get_cdt(), rnd)
    clock = dict(pv.clock)
    clock.update({"tail." + n: v for n, v in tail.clock.items()})
    clock["total"] = time.perf_counter() - start
    return bytes(tape.buf), records, clock, tail.tries


def verify(cfg, keys, records, proof):
    """Standalone verifier: public records and proof bytes only. Raises Reject."""
    saved = dict(FIELD)
    FIELD["dev"] = FIELD["cpu"] = None                    # no JAX in verification
    try:
        records = np.frombuffer(bytes(records), dtype=np.uint8)
        if cfg.relation is None:
            records = records.reshape(-1, 32)
        protocol(Tape(proof, cfg.limit), cfg, keys, records)
    except (ValueError, IndexError, OverflowError, ZeroDivisionError, struct.error) as exc:
        raise Reject(f"malformed proof: {exc}")
    finally:
        FIELD.update(saved)
    return True


# ---------------------------------------------------------------------------
# Files, benchmark driver and command line.
# ---------------------------------------------------------------------------
SMALL = {}        # test-size overrides for `bench small=1`; empty for the real parameters


def make_cfg(work, arm, k):
    return Cfg(work, arm, k, **SMALL) if not SMALL else Cfg(work, arm, k, 2 * k, **SMALL)


@lru_cache(maxsize=8)
def verifier_setup(work, k, arm, small):
    circ = WORKLOADS[work][0]
    if cpu and not small and circ in cpu.tables:
        width, words = cpu.tables[circ]
        plan = LinTape(width)
        plan.ops = range(words)
        plan.edges = cpu.array(circ + "/edges")
        plan.wires = [cpu.array(f"{circ}/wire{i}") for i in range(4)]
        plan.cone, plan.ties, plan.wit, plan.pub = plan.wires
        plan.io = tuple(cpu.array(f"{circ}/io{i}") for i in range(4))
        cfg = Cfg(work, arm, k, program=plan)
    else:
        cfg = make_cfg(work, arm, k)
    return cfg, Keys(cfg)


def verify_files(work, k, arm, public_path, proof_path):
    """Read a public batch and a proof from disk and check them. Returns milliseconds."""
    start = time.perf_counter()
    cfg, keys = verifier_setup(work, k, arm, tuple(SMALL.items()))
    with open(public_path, "rb") as f:
        public = f.read(32 * cfg.instances + 1)
    with open(proof_path, "rb") as f:
        proof = f.read((cfg.limit or Tape.LIMIT) + 1)
    require(len(public) == 32 * cfg.instances, "public record length")
    verify(cfg, keys, public, proof)
    return (time.perf_counter() - start) * 1e3


def corruption_check(work, k, arm, public_path, proof_path, flips=3):
    """Flip single bits of the proof file and of the public file; every copy must be rejected."""
    with open(proof_path, "rb") as f:
        proof = f.read()
    with open(public_path, "rb") as f:
        public = f.read()
    rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(proof, digest_size=8).digest(), "little"))
    tmp = proof_path + ".flip"
    targets = [0, 8 * len(proof) - 1] + rng.integers(0, 8 * len(proof), size=flips).tolist()
    try:
        for bit in targets:
            mut = bytearray(proof)
            mut[bit // 8] ^= 1 << (bit % 8)
            with open(tmp, "wb") as f:
                f.write(mut)
            try:
                verify_files(work, k, arm, public_path, tmp)
            except Reject:
                continue
            raise RuntimeError(f"corrupted proof accepted (bit {bit})")
        mut = bytearray(public)
        mut[len(mut) // 2] ^= 1
        with open(tmp, "wb") as f:
            f.write(mut)
        try:
            verify_files(work, k, arm, tmp, proof_path)
        except Reject:
            return len(targets) + 1
        raise RuntimeError("corrupted public batch accepted")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


STAGES = ["trace", "commit", "bin1", "gram", "aux", "fold", "leaf", "bridge", "outer"]
FIELDS = (["work", "K", "arm", "device", "proof_bytes", "trials", "verify_n", "verify_ms", "verify_max_ms",
           "attempts"] + STAGES + ["total", "total_min", "total_max", "hop0", "hop1", "terminal",
                                   "records_per_s", "live_gbit_s", "padded_gbit_s", "corruptions_rejected"])


def device_name():
    dev = jax.devices()[0]
    return f"{dev.platform}:{getattr(dev, 'device_kind', dev)}".replace(",", " ")


def describe_host():
    """Device and host facts for the log: accelerator model, memory, CPU."""
    lines = [f"jax {jax.__version__} numpy {np.__version__} python {sys.version.split()[0]}"]
    for dev in jax.devices():
        stats = {}
        try:
            stats = dev.memory_stats() or {}
        except Exception:
            pass
        lines.append(f"device {dev} platform={dev.platform} kind={getattr(dev, 'device_kind', '?')} "
                     f"bytes_limit={stats.get('bytes_limit')}")
    cpu = "?"
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((l.split(":", 1)[1].strip() for l in f if l.startswith("model name")), "?")
    except OSError:
        pass
    lines.append(f"host cpu {cpu} x{os.cpu_count()} accelerator_env={os.environ.get('TPU_ACCELERATOR_TYPE')}")
    return lines


def audited_size(work, k, arm, base):
    """Report a size only after the standalone positive and mutation controls."""
    script = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "test_proof_tampering.py")
    proof_path = base + ".proof"
    subprocess.run([sys.executable, "-B", script, "--public", base + ".public",
                    "--proof", proof_path, "--tamper-public", "--",
                    sys.executable, "-B", __file__, "verify", work, str(k), arm,
                    "{public}", "{proof}"], check=True)
    return os.path.getsize(proof_path)


def bench(out_csv, workdir, works, ks, arms, trials, verify_n, audit=False):
    os.makedirs(workdir, exist_ok=True)
    med = lambda xs: float(np.median(xs))
    rows = []
    for line in describe_host():
        print(line, flush=True)
    print("field kernels:", choose_field_device(lambda m: print(" ", m, flush=True)), flush=True)
    for k in ks:
        for work in works:
            runs = {}
            for arm in arms:
                cfg = make_cfg(work, arm, k)
                t0 = time.perf_counter()
                keys = Keys(cfg, device=True)
                pv = Prover(cfg, keys)
                base = os.path.join(workdir, f"{work}-{k}-{arm}")
                proof, records, clock, _ = prove(cfg, keys, pv, jax.random.PRNGKey(1))
                with open(base + ".public", "wb") as f:
                    f.write(records.tobytes())
                with open(base + ".proof", "wb") as f:
                    f.write(proof)
                verify_files(work, k, arm, base + ".public", base + ".proof")
                rejected = corruption_check(work, k, arm, base + ".public", base + ".proof")
                print(f"warm-up {work} K={k} {arm}: {time.perf_counter() - t0:.1f}s incl. compile, "
                      f"{rejected} corruptions rejected", flush=True)
                runs[arm] = dict(cfg=cfg, keys=keys, pv=pv, base=base, clocks=[], tries=[],
                                 rejected=rejected)
            for trial in range(trials):
                key = jax.random.PRNGKey(1000 + trial)
                order = arms if trial % 2 == 0 else arms[::-1]
                for arm in order:
                    r = runs[arm]
                    proof, records, clock, tries = prove(r["cfg"], r["keys"], r["pv"], key)
                    r["clocks"].append(clock)
                    r["tries"].append(tries)
                    r["last"] = (proof, records)
            for arm in arms:
                r = runs[arm]
                cfg = r["cfg"]
                proof, records = r["last"]
                with open(r["base"] + ".public", "wb") as f:
                    f.write(records.tobytes())
                with open(r["base"] + ".proof", "wb") as f:
                    f.write(proof)
                vt = [verify_files(work, k, arm, r["base"] + ".public", r["base"] + ".proof") for _ in range(verify_n)]
                tot = [c["total"] for c in r["clocks"]]
                size = audited_size(work, k, arm, r["base"]) if audit else ""
                row = {"work": work, "K": k, "arm": arm, "device": device_name(), "proof_bytes": size,
                       "trials": trials, "verify_n": verify_n, "verify_ms": round(med(vt), 3),
                       "verify_max_ms": round(max(vt), 3), "attempts": med(r["tries"]),
                       "corruptions_rejected": r["rejected"]}
                for s in STAGES:
                    row[s] = round(med([c.get(s, 0.0) for c in r["clocks"]]) * 1e3, 3)
                row["total"] = round(med(tot) * 1e3, 3)
                row["total_min"], row["total_max"] = round(min(tot) * 1e3, 3), round(max(tot) * 1e3, 3)
                for name, key_ in (("hop0", "tail.hop0"), ("hop1", "tail.hop1"), ("terminal", "tail.term")):
                    row[name] = round(med([c.get(key_, 0.0) for c in r["clocks"]]) * 1e3, 3)
                row["records_per_s"] = round(cfg.instances / med(tot), 1)
                row["live_gbit_s"] = round(cfg.tape.m0 * cfg.instances / med(tot) / 1e9, 4)
                row["padded_gbit_s"] = round(cfg.bp * cfg.h * k / med(tot) / 1e9, 4)
                rows.append(row)
                print(",".join(str(row[f]) for f in FIELDS), flush=True)
                with open(out_csv, "w") as f:
                    f.write(",".join(FIELDS) + "\n")
                    for x in rows:
                        f.write(",".join(str(x[c]) for c in FIELDS) + "\n")
            del runs
    return rows


def main(argv):
    if len(argv) in (6, 7) and argv[0] == "verify":
        try:
            args = (argv[1], int(argv[2]), argv[3], argv[4], argv[5])
            ms = verify_files(*args)
            if len(argv) == 7:
                count = int(argv[6])
                require(count > 0, "repeat count")
                times = [verify_files(*args) for _ in range(count)]
                print(f"warm file verification, n={count}, median={np.median(times):.3f} ms, "
                      f"min={min(times):.3f} ms, max={max(times):.3f} ms")
        except (Reject, OSError, KeyError, ValueError) as exc:
            print(f"REJECT {exc}", file=sys.stderr)
            return 1
        print(f"ACCEPT,{argv[1]},{argv[2]},{argv[3]},{ms:.3f}")
        return 0
    if argv and argv[0] == "bench":
        opt = dict(a.split("=", 1) for a in argv[1:])
        if opt.get("audit") == "1" and opt.get("small") == "1":
            raise SystemExit("The standalone audit uses full configurations.")
        if opt.get("small") == "1":
            SMALL.update(hb=12, heights=(4096, 1024, 512), limit=10 ** 7)
        bench(opt.get("out", "tpu_results.csv"), opt.get("dir", "mxu-proofs"),
              opt.get("works", "sha16,sha64,simon,blake3").split(","),
              [int(x) for x in opt.get("k", "256,1024").split(",")],
              opt.get("arms", "spliff,fastbool").split(","),
              int(opt.get("trials", "5")), int(opt.get("verify", "5")), opt.get("audit") == "1")
        return 0
    print("usage: tpu_mxu_prover.py bench [out=CSV] [dir=DIR] [works=..] [k=..] [arms=..] [trials=N] [verify=N] [small=1] [audit=1]\n"
          "       tpu_mxu_prover.py verify WORK K ARM PUBLIC PROOF [REPEATS]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
