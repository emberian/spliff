#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""PM60 positive-cone Gram folding and FastBool, with a standalone CPU verifier.

Both arms authenticate the individual bit columns. Folding uses the same
commitments by linearity, including the secret and error coordinates.
The row sumchecks end at two independently padded evaluations per column.
"""
from discrete_gaussian import GaussCDT, get_cdt, norm_sq, wide, accept, VAR
import hashlib
import os
import struct
import subprocess
import sys
import time

import numpy as np
from functools import lru_cache
from mxu_cpu import cpu


P60 = P = (1 << 60) - 399
LOW = (1 << 60) - 1
NONCUBE = 3
D, RK = 64, 20
IMG = D * RK
CH_MAX = 8
ZETA16 = 155081206635847819
assert pow(ZETA16, 8, P) == P-1 and pow(NONCUBE, (P-1)//3, P) != 1


# ---------------------------------------------------------------------------
# F_p and F_p^3 arithmetic on uint64 arrays. `xp` is numpy or jax.numpy.
# An F element is a trailing axis of three canonical residues.
# ---------------------------------------------------------------------------
def fp_red(x, xp=np):
    """Reduce any uint64 value to [0, p)."""
    s = (x & LOW) + 399*(x >> 60)
    return xp.where(s >= P, s - P, s)


def fp_add(a, b, xp=np):
    s = a + b
    return xp.where(s >= P, s - P, s)


def fp_sub(a, b, xp=np):
    s = a + (P - b)
    return xp.where(s >= P, s - P, s)


def fp_mul(a, b, xp=np):
    """Multiply canonical residues. Split the high part before multiplying by 399."""
    mask = (1 << 30) - 1
    a0, a1 = a & mask, a >> 30
    b0, b1 = b & mask, b >> 30
    mid = a0*b1 + a1*b0
    high = a1*b1 + (mid >> 30)
    top = 399*(high >> 30)
    return fp_red(a0*b0 + ((mid & mask) << 30) + 399*(high & mask) +
                  ((top & mask) << 30) + 399*(top >> 30), xp)


def fp_pow2(x, e, xp=np):
    return fp_mul(x, xp.uint64(pow(2, e, P)), xp)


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


def f_mul(a, b, xp=np):
    if xp is np and cpu and max(a.size, b.size) >= 768:
        shape = np.broadcast_shapes(a.shape, b.shape)
        out = np.empty(shape, np.uint64)
        def expand(x):
            return np.ascontiguousarray(x if x.size == 3 else np.broadcast_to(x, shape))
        cpu.lib.pm60_mul(out.size//3, int(a.size != 3), int(b.size != 3), expand(a), expand(b), out)
        return out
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
    that every partial sum stays below 2^53 in integer matrix products.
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
    limbs = [((v2 >> np.uint64(21 * j)) & np.uint64((1 << 21) - 1)).astype(np.int64) for j in range(3)]
    rest, k = m, 0
    while True:
        chunk = ((rest + (1 << 20)) & ((1 << 21) - 1)) - (1 << 20)
        rest = (rest - chunk) >> 21
        cf = chunk.astype(np.int64)
        for j in range(3):
            part = fp_from_int(cf @ limbs[j])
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
    LIMIT = 1 << 31

    def __init__(self, proof=None, limit=None):
        self.limit = self.LIMIT if limit is None else limit
        self.prove = proof is None
        self.buf = bytearray() if self.prove else bytes(proof)
        self.pos = 0
        self.h = hashlib.blake2b(b"spliff/pm60/mxu/v2\0", digest_size=32)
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
        return uniform(self.xof(tag, 24*n), 3*n, lambda: self.xof(tag+b".more", 256)).reshape(n, 3)

    def chal1(self, tag):
        return a_s(self.chal(tag)[0])

    def end(self):
        require(self.pos == len(self.buf), "trailing bytes")
        require(len(self.buf) <= self.limit, "proof size")


def uniform(buf, n, refill):
    a = np.frombuffer(buf, "<u8") & np.uint64(LOW)
    a = a[a < P]
    while len(a) < n:
        v = np.frombuffer(refill(), "<u8") & np.uint64(LOW)
        a = np.concatenate([a, v[v < P]])
    return a[:n]


def xof_fp(label, n):
    tag = b"spliff/pm60/mxu/key/v2\0" + label
    stream = hashlib.shake_256(tag)
    count = 8*n
    def refill():
        nonlocal count
        count += 256
        return stream.digest(count)[-256:]
    return uniform(cpu.xof(tag, 8*n) if cpu else stream.digest(count), n, refill)


def ring_challenges(raw, n):
    """n ring elements with coefficients uniform in [-CH_MAX, CH_MAX] from XOF bytes."""
    b = np.frombuffer(raw, dtype=np.uint8)
    b = b[b < 255][: n * D]
    require(b.size == n * D, "challenge stream")
    return (b.astype(np.int64) % (2 * CH_MAX + 1) - CH_MAX).reshape(n, D)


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


def kjit(fn=None, static=()):
    """jax.jit when JAX is present; the identity otherwise."""
    if jax is None:
        return fn if fn is not None else (lambda f: f)
    if fn is None:
        return lambda f: jax.jit(f, static_argnames=static)
    return jax.jit(fn)


@kjit
def k_bin1(wp, j):
    """Bin1 projection of every block: j int8 [256, H] in {-1, 0, 1} -> int32 [Bp, 256, K]."""
    tile = min(4096, wp.shape[1])
    def one(w):
        def add_panel(acc, pair):
            a, b = pair
            return acc + dev_gemm(a, dev_unpack(b)), None
        panels = j.reshape(256, -1, tile).swapaxes(0, 1)
        return lax.scan(add_panel, jnp.zeros((256, 32*w.shape[1]), jnp.int32),
                        (panels, w.reshape(-1, tile, w.shape[-1])))[0]
    return lax.map(one, wp)


@kjit
def k_gram(vp):
    """K x K Gram of the packed cone rows, accumulated tile by tile."""
    def body(acc, v):
        b = dev_unpack(v)
        return acc + dev_gemm(b.T, b), None
    k = vp.shape[-1] * 32
    vp = vp.reshape(-1, min(4096, vp.shape[1]), k//32)
    acc, _ = lax.scan(body, jnp.zeros((k, k), dtype=jnp.int32), vp)
    return acc


@kjit
def k_fold(wp, alpha):
    """INT8 fold of every tile: bits [.., n, K] times alpha [K, T] -> int32 [.., n, T]."""
    panels = wp.reshape(-1, min(4096, wp.shape[1]), wp.shape[-1])
    return lax.map(lambda w: dev_gemm(dev_unpack(w), alpha), panels).reshape(*wp.shape[:-1], -1)


@kjit
def k_bits_dot(vp, f):
    """Packed rows [tiles, rows, K/32] times f limbs [8, R, K] -> residues [tiles, R, rows]."""
    panels = vp.reshape(-1, min(4096, vp.shape[1]), vp.shape[-1])
    a = lax.map(lambda t: dev_matvec(f, dev_unpack(t).T[:, :, None]), panels)
    return a.swapaxes(1, 2).reshape(*vp.shape[:-1], -1).swapaxes(1, 2)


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
    return int_dot_f(m, v)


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


def _pair_bind(x, q, r, xp):
    x0, x1, q0, q1 = x[0::2], x[1::2], q[0::2], q[1::2]
    return (f_add(x0, f_mul(f_sub(x1, x0, xp), r[None, :], xp), xp),
            f_add(q0, f_mul(f_sub(q1, q0, xp), r[None, :], xp), xp))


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


def host_image(key, x):
    """Image of one integer column on the host: residues [IMG]."""
    xr = np.asarray(x, dtype=np.int64).reshape(-1, D)
    if cpu and key.shape == (RK, len(xr), D) and np.abs(xr).max() < 1 << 44:
        out = np.empty(IMG, np.uint64)
        cpu.lib.image(len(xr), key, np.ascontiguousarray(xr), out)
        return out
    return np.concatenate([ring_mul_f(xr, f_lift(key[r]))[:, 0] for r in range(RK)])


WORKLOADS = {"sha16": ("sha", 16384), "sha64": ("sha", 65536), "simon": ("simon", 65536),
             "blake3": ("blake3", 65536)}
TAPES = {}


def circuit_tape(circ):
    if circ not in TAPES:
        TAPES[circ] = {"sha": sha256_tape, "blake3": blake3_tape, "simon": simon_tape}[circ]()
    return TAPES[circ]


def draw_alpha(tape, k, t):
    out = np.zeros(0, dtype=np.int64)
    while out.size < k * t:
        b = np.frombuffer(tape.xof(b"alpha", 2 * k * t), dtype=np.uint8)
        out = np.concatenate([out, b[b < 255].astype(np.int64) - 127])
    return out[:k * t].reshape(k, t)


def _fits(bound, n):
    return bound <= 127 * (256 ** n - 1) // 255


def limbs_for(bound):
    n = 1
    while not _fits(bound, n):
        n += 1
    return n


class Prover:
    def __init__(self, cfg, keys):
        self.cfg, self.keys = cfg, keys
        if cfg.relation is None:
            self.trace_fn = make_trace(cfg)

    def lap(self, name, t0, *sync):
        for s in sync:
            jax.block_until_ready(s)
        self.clock[name] = self.clock.get(name, 0.0) + time.perf_counter() - t0
        return time.perf_counter()

    def trace(self, key):
        self.wp, self.vp, words = self.trace_fn(key)
        return records_from_planes(self.cfg.tape, np.asarray(words))


@lru_cache(maxsize=8)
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

@kjit
def image_panel(key, x):
    """One panel. Expand one rank at a time, never the full rotation matrix."""
    idx = jnp.arange(D)
    delta = idx[:, None] - idx[None, :]
    def rank(k):
        rot = fp_centered(k, jnp)[:, delta % D]
        rot = jnp.where(delta < 0, -rot, rot).transpose(1, 0, 2).reshape(D, -1)
        a = jnp.moveaxis(limbs_of(rot, 8, jnp), -1, 0)
        return dev_matvec(a, x.T[:, :, None])
    return lax.map(rank, key).reshape(IMG, -1).T


def images(key, x):
    """[columns, rings*D] signed bytes -> [columns, IMG] canonical residues."""
    require(x.dtype == np.int8 and x.shape[1] == key.shape[1]*D, "image shape")
    out = np.zeros((len(x), IMG), np.uint64)
    for i in range(0, x.shape[1], 4096):
        k = jnp.asarray(key[:, i//D:(i+4096)//D])
        for j in range(0, len(x), 256):
            sub = x[j:j+256, i:i+4096]
            panel = image_panel(k, jnp.asarray(sub))
            out[j:j+len(sub)] = fp_add(out[j:j+len(sub)], np.asarray(panel))
    return out


def random_fields(rnd, shape):
    n = 3*int(np.prod(shape))
    return uniform(rnd(8*n), n, lambda: rnd(256)).reshape(*shape, 3)


def ring_digits(values):
    """Encode each F^D vector as 24 signed-byte rings, component then radix."""
    lim = limbs_of(fp_centered(values), 8)
    return lim.swapaxes(-3, -2).swapaxes(-2, -1).reshape(*values.shape[:-2], 24*D)


def radix_weights(weights):
    """Dual of ring_digits: F coefficient weights for a ring-linear evaluation."""
    powers = f_int(1 << np.arange(0, 64, 8))
    basis = np.eye(3, dtype=np.uint64)
    w = f_mul(weights[..., None, :], basis)
    return f_mul(w[..., None, :], powers).reshape(-1, 3)


class Cfg:
    """All dimensions are derived before reading any proof bytes."""
    def __init__(self, work, arm, k, instances=None, hb=16, limit=None, relation=None, program=None):
        require(arm in ("spliff", "fastbool") and k in (32, 64, 256, 1024), "profile")
        require(10 <= hb <= 16, "height")
        self.work, self.arm, self.k, self.limit = work, arm, k, limit
        self.relation = relation
        self.fast = arm == "fastbool"
        if relation is None:
            self.circ, n = WORKLOADS[work]
        else:
            require(instances == k, "one relation instance per column")
            self.circ, n = work, k
        self.instances = n if instances is None else instances
        self.lanes = self.instances // k
        require(self.lanes > 0 and self.lanes*k == self.instances and
                self.lanes & (self.lanes-1) == 0, "lanes")
        self.tape = program or relation or circuit_tape(self.circ)
        self.hb, self.h, self.r = hb, 1 << hb, 1 << (hb-6)
        self.rounds = hb-6+2
        self.ll = log2i(self.lanes)
        self.nrows = self.tape.n0 * self.lanes
        self.b = -(-self.tape.m0*self.lanes // self.h)
        self.bp = pow2ceil(self.b)
        self.nleaf = max(hb, (self.nrows-1).bit_length())
        self.vb = (1 << self.nleaf)//self.h
        self.gn = self.bp*self.h//self.lanes
        self.t = 0 if self.fast else 19
        self.ybound = 1296*self.h
        # Per block and folded column. The verifier also proves every W bit.
        self.zbound = 16*k*127**2*self.h
        self.ybits = 3
        self.gbits = self.nleaf+1
        self.ywidth = self.bp*k*max(1, 256//self.r)
        self.ycols = -(-self.ywidth//D)
        self.sizes = dict(W=self.bp*k, V=self.vb*k, Y=self.ybits*self.ycols)
        self.sizes["G"] = 0 if self.fast else -(-(k*k*self.gbits)//self.h)
        self.sizes["S"] = -(-(self.bp*(k*self.ybound.bit_length() +
                                      self.t*self.zbound.bit_length()))//self.h)
        self.cols = sum(self.sizes.values())
        self.bits = self.cols - self.sizes['Y']
        # Bound the residuals before mixing. Y = JW fixes the lift even if
        # its signed decomposition is malicious. W,V,G and slack are bit tables.
        require(2*(256*self.h**2 + 3*self.ybound) < P, "Y lift")
        require(2*(self.h*(127*k)**2 + 3*self.zbound) < P, "Z lift")
        require(2*((1 << self.nleaf) + (1 << self.gbits))*(127*k)**2 < P, "Gram lift")
        require(IMG >= 1280 and D == 64 and P == P60, "PM60 commitment dimensions")
        require(self.h <= 65536 and self.lanes <= self.h, "packed tile dimensions")
        self.width = self.h + (48+RK)*D
        self.lib_width = (5*self.rounds*24+RK)*D
        require(self.proof_bytes <= (self.limit or Tape.LIMIT), "proof exceeds profile limit")

    @property
    def proof_bytes(self):
        # All fields and images are fixed length, including both last responses.
        return ((self.cols+1)*(IMG*8+2*D*24) + self.rounds*5*24 +
                2*32 + 8*(self.width+self.lib_width+2*IMG))

    def key_shapes(self):
        return [(f"columns/{self.width}".encode(), self.width),
                (f"libra/{self.lib_width}".encode(), self.lib_width)]

    def describe(self):
        return (f"SPLIFF-PM60/mxu/v2 {self.work} {self.arm} K={self.k} N={self.instances} "
                f"H={self.h} T={self.t} q={P} D={D} rank={RK} g={NONCUBE} "
                f"width={self.width} mask={self.lib_width} var={VAR} ch={CH_MAX}")


class Keys:
    def __init__(self, cfg, device=False):
        self.data, self.libra = [make_key(label, height) for label, height in cfg.key_shapes()]
        self.profile = cfg.describe()


@kjit
def response_tile(x, c):
    """Negacyclic ring mix of a panel of signed-byte columns."""
    return dev_gemm(x.reshape(len(x), -1, D).transpose(1, 0, 2).reshape(-1, len(x)*D), c)


def shift_of(x, c):
    out = np.zeros((x.shape[1]//D, D), np.int64)
    panel = min(128, (4 << 20)//x.shape[1])
    for j in range(0, len(x), panel):
        rot = ring_matrix(c[j:j+panel]).astype(np.int8).reshape(-1, D)
        out += np.asarray(response_tile(jnp.asarray(x[j:j+panel]), jnp.asarray(rot)))
    return out.ravel()


def ring_mix(c, values):
    """Sum c_i values_i, over rank or over extension components."""
    if cpu:
        v = np.ascontiguousarray(values.swapaxes(-2, -1))
        out = np.empty(v.shape[1:], np.uint64)
        cpu.lib.pm60_fold(len(c), out.size//D, np.ascontiguousarray(c), v, out)
        return out.swapaxes(-2, -1)
    a = np.ascontiguousarray(values.transpose(0, 2, 1, 3)).reshape(len(c)*D, -1, 3)
    out = np.zeros((D, a.shape[1], 3), np.uint64)
    for i in range(0, len(c), 256):
        rot = ring_matrix(c[i:i+256]).reshape(-1, D).T
        out = f_add(out, int_dot_f(rot, a[i*D:i*D+len(rot.T)]))
    return out.transpose(1, 0, 2)


class Commitment:
    """A[data, pads, s] + e. The error block is the identity, s has rank 20."""
    def __init__(self, key, rnd):
        self.key, self.rnd = key, rnd
        self.x, self.u = [], []

    def bind(self, tape, tag, count, data):
        if not count:
            return
        val = None
        if tape.prove:
            # Short independent secret and error for every column, including auxiliary data.
            noise = np.empty((count, 2*IMG), np.int8)
            for i in range(0, count, 64):
                block = noise[i:i+64]
                sample = get_cdt(7).draw(block.size, self.rnd)
                require(np.max(np.abs(sample)) <= 127, "blind overflow")
                block[:] = sample.reshape(block.shape)
            x = np.concatenate((data, noise.astype(np.int8)), 1)
            self.x.append(x)
            val = fp_add(images(self.key, x[:, :-IMG]), fp_from_int(x[:, -IMG:]))
        raw = tape.msg(tag, to_bytes(val) if tape.prove else None, count*IMG*8)
        u = np.frombuffer(raw, "<u8").reshape(count, RK, D)
        require(bool((u < P).all()), "noncanonical image")
        self.u.append(u)

    def open(self, tape, tag, q, ev):
        """Open all columns at the same ring-linear forms with one masked response.

        All evaluations are bound before the short ring challenges. The two
        maps (commitment and evaluation) are reconstructed from the response.
        """
        u = np.concatenate(self.u)
        n, h = len(u), self.key.shape[1]*D + IMG
        require(q.shape[1:] == ((h-2*IMG)//D, 3), "evaluation width")
        e = tape.fields(tag+b".ev", ev, n*len(q)*D).reshape(n, len(q), D, 3)
        base = tape.h.copy()

        def maps(z):
            image = fp_add(host_image(self.key, z[:-IMG]), fp_from_int(z[-IMG:]))
            vals = int_dot_f(z[:-2*IMG].reshape(-1, D).T, q.transpose(1, 0, 2))
            return image.reshape(RK, D), vals.swapaxes(0, 1)

        def digest(image, vals):
            hh = base.copy()
            hh.update(tag + to_bytes(image) + to_bytes(vals))
            return hh.digest()

        def challenges(seed):
            buf = hashlib.shake_256(b"SPLIFF-PM60/mxu/open/v2" + tag + seed)
            return ring_challenges(buf.digest(2*n*D+128), n)

        tries = 0
        z = seed = None
        if tape.prove:
            x = np.concatenate(self.x)
            for tries in range(1, 257):
                y = wide(h, self.rnd)
                seed = digest(*maps(y))
                shift = shift_of(x, challenges(seed))
                if accept(y, shift, self.rnd):
                    z = y + shift
                    break
            require(z is not None, "Gaussian retry limit")
        seed = tape.msg(tag+b".seed", seed, 32)
        raw = tape.msg(tag+b".z", z.astype("<i8").tobytes() if tape.prove else None, 8*h)
        z = np.frombuffer(raw, "<i8")
        require(max(abs(int(z.min())), abs(int(z.max())))**2 <= 484*VAR, "response bound")
        require(3*norm_sq(z) <= 4*h*VAR, "response norm")
        if not tape.prove:
            c = challenges(seed)
            image, vals = maps(z)
            images = u[..., None] if cpu else f_lift(u)
            image = fp_sub(image, ring_mix(c, images)[..., 0])
            vals = f_sub(vals, ring_mix(c, e))
            require(digest(image, vals) == seed, "terminal opening")
        return e, tries


def dot(a, b):
    return a_s(f_dot(a.reshape(-1, 3), b.reshape(-1, 3)))


def add(*args):
    return tuple(sum(v) % P for v in zip(*args))


def times(a, b):
    return f_mul(a, s_arr(b))


def line(a, b, r):
    return f_add(a, times(f_sub(b, a), r))


def total(x):
    return a_s(f_sum(x.reshape(-1, 3)))


def mask_weights(point):
    """Independent zero-sum bases (1-2X), X(X-1), X²(X-1).

    Normalize each by the number of Boolean assignments remaining in
    its round. Its free coefficients then add directly to the wire message.
    """
    coeffs = [[], []]
    for i, r in enumerate(point):
        c = s_mul(r, s_sub(r, ONE))
        v = [s_sub(ONE, s_add(r, r)), c, s_mul(r, c)]
        for j, part in enumerate(coeffs):
            part.extend(s_mul(x, s_int(pow(2, i+1-len(point), P))) for x in v[:2+j])
    a, b = map(len, coeffs)
    return np.array([coeffs[0]+[ZERO]*b, [ZERO]*a+coeffs[1]], np.uint64)


def eval_round(claim, msg, r):
    # g(X) = g0 + (claim-2*g0) X + X(X-1)(u + v X)
    g0, u = msg[:2]
    if len(msg) == 3:
        u = s_add(u, s_mul(msg[2], r))
    return add(g0, s_mul(r, add(s_sub(claim, s_add(g0, g0)), s_mul(s_sub(r, ONE), u))))


class Libra:
    """The quadratic and cubic streams share a row point, never mask coins."""
    def __init__(self, tape, cfg, keys, rnd):
        self.tape = tape
        self.bank = Commitment(keys.libra, rnd)
        self.coef = None
        if tape.prove:
            self.coef = random_fields(rnd, (5*cfg.rounds, D))
        self.bank.bind(tape, b"mask", 1, ring_digits(self.coef).reshape(1, -1) if tape.prove else None)
        self.point = []
        self.rounds = cfg.rounds
        self.carry = [ZERO, ZERO]

    def step(self, claims, messages):
        i = len(self.point)
        wire = []
        for j in range(2):
            msg = None
            if self.tape.prove:
                off = (2*self.rounds if j else 0) + i*(2+j)
                mask = [a_s(x) for x in self.coef[off:off+2+j, 0]]
                mask[0] = s_add(mask[0], s_mul(self.carry[j], HALF))
                msg = np.array([s_add(x, y) for x, y in zip(messages[j], mask)], np.uint64)
            wire.append(list(map(a_s, self.tape.fields(b"round", msg, 2+j))))
        r = self.tape.chal1(b"row")
        self.point.append(r)
        for j in range(2):
            value = eval_round(claims[j], wire[j], r)
            if self.tape.prove:
                actual = eval_round(s_sub(claims[j], self.carry[j]), messages[j], r)
                self.carry[j] = s_sub(value, actual)
            claims[j] = value
        return r

    def open(self):
        weights = mask_weights(self.point)
        q = np.stack([radix_weights(row) for row in weights])
        ev = None
        if self.tape.prove:
            ev = np.stack([f_sum(f_mul(self.coef, row[:, None])) for row in weights])
        fields, tries = self.bank.open(self.tape, b"libra", q, ev)
        return [a_s(v) for v in fields[0, :, 0]], tries


HALF = s_int((P+1)//2)

def weighted(x, v):
    """Sum over the penultimate axis of a product with broadcasting."""
    if cpu:
        shape = np.broadcast_shapes(x.shape, v.shape)
        out = np.empty(shape[:-2]+(3,), np.uint64)
        cpu.lib.pm60_mix(out.size//3, shape[-2], np.ascontiguousarray(np.broadcast_to(x, shape)),
                         np.ascontiguousarray(np.broadcast_to(v, shape)), out)
        return out
    return f_sum(f_mul(x, v), -2)


def row_project(x, e):
    return weighted(np.moveaxis(x, 0, -2), e)


def mxu_contract(x, weights):
    """Short signed integer rows against full field weights. Tile both operands."""
    x = np.asarray(x)
    shape = x.shape[:-1]
    m = x.reshape(-1, x.shape[-1])
    w = np.asarray(weights).reshape(x.shape[-1], -1, 3)
    # Split signed rows and all field coefficients before each dot.
    nl = limbs_for(max(abs(int(m.min())), abs(int(m.max()))))
    tile = min(len(m), 8192, (1 << 20)//(m.shape[1]*nl))
    key = jnp.asarray(f_limbs(w.reshape(len(w), -1)).transpose(1, 0, 2))
    parts = []
    for j in range(0, len(m), tile):
        data = jnp.asarray(m[j:j+tile])
        parts.append(np.asarray(mxu_rows(data, key, nl)).T)
    return np.concatenate(parts).reshape(shape+weights.shape[1:])


@kjit(static=("nl",))
def mxu_rows(x, key, nl):
    return dev_matvec(key, limbs_of(x.T, nl, jnp))


def bit_planes(x, n):
    return ((x.reshape(-1, 1) >> np.arange(n)) & 1).astype(np.int8).ravel()


def flat_columns(x, count, h):
    a = np.zeros(count*h, dtype=x.dtype)
    a[:len(x)] = x
    return a.reshape(count, h)


def packed_columns(w):
    return planes_to_bits(np.asarray(w)).transpose(0, 2, 1).reshape(-1, w.shape[1]).view(np.int8)


def y_table(c, y):
    """Place projections down the ring-row axis so the norm weight is constant there."""
    out = np.zeros((c.r, c.ycols*D), y.dtype)
    out[:min(256, c.r), :c.ywidth] = y.reshape(c.ywidth, -1).T
    return out


def y_digits(c, y):
    a = limbs_of(y_table(c, y), c.ybits)
    return a.reshape(c.r, c.ycols, D, c.ybits).transpose(3, 1, 0, 2).reshape(-1, c.h)


def no_wrap_slack(bound, norm):
    require(np.all((norm >= 0) & (norm <= bound)), "norm bound")
    return bit_planes(bound-norm, bound.bit_length())


def slack_weights(bound, rho):
    powers = 1 << np.arange(bound.bit_length())
    return f_scale(rho[:, None], powers.astype(np.uint64)).reshape(-1, 3)


class Products:
    """Sum of row inner products. Keep column and coefficient indices local."""
    def __init__(self, rows):
        self.rows = rows
        self.pairs = []

    def append(self, a, b):
        shape = np.broadcast_shapes(a.shape, b.shape)
        self.pairs.append(tuple(np.ascontiguousarray(np.broadcast_to(v, shape)).reshape(self.rows, -1, 3)
                                for v in (a, b)))

    def msg(self):
        q0 = lead = ZERO
        for a, b in self.pairs:
            q0 = s_add(q0, dot(a[::2], b[::2]))
            lead = s_add(lead, dot(f_sub(a[1::2], a[::2]), f_sub(b[1::2], b[::2])))
        return q0, lead

    def bind(self, r):
        self.pairs = [_pair_bind(a, b, s_arr(r), np) for a, b in self.pairs]
        self.rows //= 2

    def value(self):
        return add(*(dot(a, b) for a, b in self.pairs))

    def pad(self, extra):
        def extend(x, p, left):
            zero = np.zeros_like(x)
            return np.stack([x[0], p[0] if left else zero[0], zero[0] if left else p[0], zero[0]])
        self.pairs = [(extend(a, x, True), extend(b, y, False))
                      for (a, b), (x, y) in zip(self.pairs, extra.pairs, strict=True)]
        self.rows = 4


class Equations:
    """Build the same bilinear forms on the prover tables and on the CPU endpoints."""
    def __init__(self, tape, c, records, seed, alpha):
        self.c, self.alpha = c, alpha
        self.seed = seed
        k = c.k
        self.chi = tape.chal(b"bit.rows", c.r)
        self.rho = tape.chal(b"bit.columns", c.bits*D).reshape(c.bits, D, 3)
        self.yw = tape.chal(b"Y.norm", c.bp*k)
        self.zw = tape.chal(b"Z.norm", c.bp*c.t)
        self.jw = tape.chal(b"Y.rows", max(256, c.r))
        self.proj = tape.chal(b"Y.columns", k)
        self.bw = tape.chal(b"Y.blocks", c.bp)
        self.orig = tape.chal(b"cone.columns", k)
        self.row = list(map(a_s, tape.chal(b"cone.rows", c.nleaf)))
        self.linear = None
        total_col = a_s(f_sum(self.orig))
        if c.relation:
            self.uw, target, self.linear = c.relation.prepare(tape, self.row, self.orig)
        else:
            tp = c.tape
            tw = tape.chal(b"tie", len(tp.ties)*tp.width)
            uw, const, up = tp.adjoint(eq_table(self.row[c.ll:])[:tp.n0], tw)
            self.uw = np.zeros((c.gn, 3), np.uint64)
            self.uw[:tp.m0] = uw
            pw, fixed = io_weights(c, tw, up)
            el = eq_table(self.row[:c.ll])
            target = add(s_mul(total_col, s_sub(fixed, const)), io_eval(c, records, pw, el, self.orig))
        self.sw = slack_weights(c.ybound, self.yw)
        self.target = add(target, s_mul(s_int(c.ybound), total(self.yw)))
        if not c.fast:
            self.target = add(self.target, s_mul(s_int(c.zbound), total(self.zw)))
            self.sw = np.concatenate((self.sw, slack_weights(c.zbound, self.zw)))
            # V2 and V6 independently of V7. Mix both indices of the Gram
            # identity, and draw a fresh vector for the linear column sums.
            self.a, self.d, self.l = tape.chal(b"Gram.mix", 3*c.t).reshape(3, c.t, 3)
            self.v6 = int_dot_f(alpha, self.l)
            aa, dd = int_dot_f(alpha, self.a), int_dot_f(alpha, self.d)
            skew = tape.chal(b"Gram.symmetry", k*k).reshape(k, k, 3)
            gw = f_sub(f_sub(skew, skew.swapaxes(0, 1)), f_mul(aa[:, None], dd))
            ix = np.diag_indices(k)
            gw[ix] = f_sub(gw[ix], self.v6)
            self.gw = gw.reshape(-1, 3)

    def products(self, pv=None, left=None, right=None, e=None, unit=ONE):
        c, k = self.c, self.c.k
        real = pv is not None
        n = c.r if real else 1
        p = Products(n)
        # The two high coordinates of the sumcheck isolate the pads. Every
        # public weight vanishes off the real corner, including constants.
        def public(q):
            return q if real else times(row_project(q, e)[None], unit)

        def view(a, blocks):
            return a.reshape(blocks, k, D, 3).transpose(0, 2, 1, 3)[None]

        def column(name, weight):
            if real:
                x = pv.wp if name == "W" else pv.vp
                v = k_bits_dot(x, jnp.asarray(np.swapaxes(f_limbs(weight), 0, 1)))
                return np.asarray(v).transpose(0, 2, 1).reshape(-1, c.r, D, 3).swapaxes(0, 1)
            return weighted(view(left[name], c.bp if name == "W" else c.vb), weight)

        def flat(name, weight):
            cols = c.sizes[name]
            q = np.zeros((cols*c.h, 3), np.uint64)
            q[:len(weight)] = weight
            q = q.reshape(cols, c.r, D, 3).swapaxes(0, 1)
            v = (f_int(pv.blocks[name].reshape(cols, c.r, D).swapaxes(0, 1)) if real else left[name][None])
            p.append(v, public(q))

        # Affine cone and public ties. V includes every padded row.
        gate = f_mul(self.uw[:, None], eq_table(self.row[:c.ll])).reshape(c.bp, c.r, D, 3)
        p.append(column("W", self.orig), public(gate.swapaxes(0, 1)))
        cone = f_neg(eq_table(self.row)).reshape(c.vb, c.r, D, 3)
        p.append(column("V", self.orig), public(cone.swapaxes(0, 1)))
        if self.linear is not None:
            x = pv.blocks["W"] if real else left["W"]
            a, b = self.linear.products(c, x, real)
            p.append(a, public(b))

        # V5. The full JW=Y tie also proves J(W alpha)=Y alpha.
        jm = pv.jm if real else bin1_matrix(self.seed, c.h)
        j = mxu_contract(jm.T, self.jw[:256]) if real else int_dot_f(jm.T, self.jw[:256])
        p.append(column("W", self.proj), public(f_mul(j.reshape(c.r, 1, D, 3), self.bw[:, None])))
        copies = max(1, 256//c.r)
        ycol = f_mul(self.bw[:, None], self.proj).reshape(-1, 3)
        yq = f_mul(ycol[:, None, None], self.jw.reshape(copies, -1, 3)).reshape(c.ywidth, c.r, 3)
        if real:
            ya = yb = f_int(pv.y[:, :c.ywidth])
        else:
            def decode(x):
                a = x["Y"].reshape(c.ybits, -1, 3)
                return int_dot_f(1 << (8*np.arange(c.ybits)), a)[None, :c.ywidth]
            ya, yb = decode(left), decode(right)
        p.append(ya, public(f_neg(yq.swapaxes(0, 1))))
        # V1. Each 256-entry projection has its own norm and bit-decomposed slack.
        p.append(ya, f_mul(yb, np.repeat(self.yw, copies, axis=0)))
        flat("S", self.sw)
        if not c.fast:
            # V3 and V4. Z is a linear image of the authenticated W,
            # including both MLWE blind blocks. No second source of Z exists.
            def folded(name, side, blocks):
                if real:
                    z = pv.z if name == "W" else pv.vf
                    return f_int(z.reshape(blocks, c.r, D, c.t).swapaxes(0, 1))
                x = view(side[name], blocks)
                return int_dot_f(self.alpha.T, np.moveaxis(x, -2, 0)).transpose(1, 2, 3, 0, 4)
            za = folded("W", left, c.bp)
            zb = za if real else folded("W", right, c.bp)
            p.append(za, f_mul(zb, self.zw.reshape(c.bp, 1, c.t, 3)))
            # V6 and V7 on the actual committed V. Gram entries are unsigned bits.
            va = folded("V", left, c.vb)
            vb = va if real else folded("V", right, c.vb)
            p.append(weighted(va, self.l), s_arr(unit))
            p.append(weighted(va, self.a), weighted(vb, self.d))
            gw = f_scale(self.gw[:, None], (1 << np.arange(c.gbits)).astype(np.uint64))
            flat("G", gw.reshape(-1, 3))
        return p


@kjit
def prefix_tile(x, f):
    """Bind low ring-row variables on the MXU, keeping the high rows separate."""
    low = f.shape[-1]
    a = x.reshape(len(x), -1, low, D).transpose(2, 0, 1, 3).reshape(low, -1)
    y = dev_matvec(f, a[:, :, None])
    return y.T.reshape(len(x), -1, D, 3)


def projected(x, point):
    f = jnp.asarray(f_limbs(eq_table(point)).swapaxes(0, 1))
    # <= 32K live extension elements per panel, 24 partial products each.
    step = min(256, max(1, (32768 << len(point))//x.shape[1]))
    for j in range(0, len(x), step):
        yield j, np.asarray(prefix_tile(jnp.asarray(x[j:j+step]), f))


def bit_data(blocks):
    return np.concatenate([a for name, a in blocks.items() if name != "Y"])


def bit_msg(eq, bits, point, chi):
    """Cubic zero check. Also include the direct FastBool cone sum in that arm."""
    c = eq.c
    lo = chi[::2]
    diff = f_sub(chi[1::2], lo)
    q0 = u = v = ZERO
    for j, x in projected(bits, point):
        n = len(x)
        a, b = x[:, ::2], x[:, 1::2]
        delta = f_sub(b, a)
        rho = eq.rho[j:j+n, None]
        # X(t)(X(t)-1) = L0(1-t) + L1 t + A t(t-1).
        # Multiply by the affine row weight to obtain the third coefficient.
        one = s_arr(ONE)
        l0 = f_mul(a, f_sub(a, one))
        l1 = f_mul(b, f_sub(b, one))
        lead = f_mul(delta, delta)
        def contract(z):
            return f_sum(weighted(z, rho))
        qa, qb, ql = contract(l0), contract(l1), contract(lead)
        q0 = add(q0, dot(lo, qa))
        u = add(u, dot(lo, ql), dot(diff, f_sub(qb, qa)))
        v = add(v, dot(diff, ql))
        if c.fast:
            start, end = max(0, c.sizes["W"]-j), min(n, c.sizes["W"]+c.sizes["V"]-j)
            if end > start:
                q0 = add(q0, total(l0[start:end]))
                u = add(u, total(lead[start:end]))
    return q0, u, v


def split(c, values):
    groups = np.cumsum(list(c.sizes.values()))[:-1]
    return dict(zip(c.sizes, np.split(values, groups), strict=True))


def bit_end(eq, left, right, unit, chi):
    a, b = bit_data(left), bit_data(right)
    weights = times(eq.rho, chi)
    if eq.c.fast:
        start = len(left["W"])
        sl = slice(start, start+len(left["V"]))
        weights[sl] = f_add(weights[sl], s_arr(ONE))
    return f_mul(a, weights), f_sub(b, s_arr(unit))


def eval_weights(e, u, v):
    # Real corner (0,0), left-only (1,0), right-only (0,1), zero (1,1).
    unit = s_mul(s_sub(ONE, u), s_sub(ONE, v))
    l = s_mul(u, s_sub(ONE, v))
    r = s_mul(s_sub(ONE, u), v)
    q = np.zeros((2, len(e)+48, 3), np.uint64)
    q[:, :len(e)] = times(e, unit)
    q[0, len(e):len(e)+24] = radix_weights(s_arr(l))
    q[1, len(e)+24:] = radix_weights(s_arr(r))
    return q, unit, l, r


def sumchecks(tape, eq, bank, commitment, pv):
    c = eq.c
    claims = [eq.target, ZERO]
    chi = eq.chi
    if tape.prove:
        bits = bit_data(pv.blocks)
        p = eq.products(pv)
        require(p.value() == eq.target, "cone, projection, Gram or norm residual")
    for _ in range(c.rounds-2):
        msg = (p.msg(), bit_msg(eq, bits, bank.point, chi)) if tape.prove else None
        r = bank.step(claims, msg)
        chi = line(chi[::2], chi[1::2], r)
        if tape.prove:
            p.bind(r)
    e, chi = eq_table(bank.point), a_s(chi[0])
    if tape.prove:
        real = np.concatenate([a[:, 0] for _, a in projected(np.concatenate(list(pv.blocks.values())), bank.point)])
        pads = np.concatenate(pv.pads)
        ml, mr = split(c, pads[:, 0]), split(c, pads[:, 1])
        p.pad(eq.products(left=ml, right=mr, e=e, unit=ZERO))
        actual = split(c, real)
        bit, extra = Products(1), Products(1)
        bit.append(*bit_end(eq, actual, actual, ONE, chi))
        extra.append(*bit_end(eq, ml, mr, ZERO, chi))
        bit.pad(extra)
    for _ in range(2):
        msg = (p.msg(), (*bit.msg(), ZERO)) if tape.prove else None
        r = bank.step(claims, msg)
        if tape.prove:
            p.bind(r)
            bit.bind(r)
    q, unit, l, r = eval_weights(e, *bank.point[-2:])
    require(l != ZERO and r != ZERO, "degenerate pad point")
    ev = None
    if tape.prove:
        ev = f_add(times(real[:, None], unit), f_mul(pads, np.array([l, r], np.uint64)[:, None]))
    return claims, chi, e, q, unit, ev


def protocol(tape, cfg, keys, records, pv=None, rnd=os.urandom):
    c = cfg
    require(c.describe() == keys.profile, "wrong key profile")
    start = time.perf_counter()
    if c.relation is None:
        require(records.shape == (c.instances, 32), "public record length")
    else:
        tape.absorb(b"affine.cone", c.relation.cone)
        require(bytes(records) == c.relation.data, "relation statement")
    tape.absorb(b"statement", c.describe().encode())
    tape.absorb(b"records", hashlib.blake2b(records, digest_size=32).digest())
    data = Commitment(keys.data, rnd)
    if tape.prove:
        pv.blocks, pv.pads = {}, []

    def bind(name, x=None):
        n = c.sizes[name]
        payload = None
        if tape.prove:
            require(x.shape == (n, c.h), name+" shape")
            pv.blocks[name] = x
            masks = random_fields(rnd, (n, 2, D))
            pv.pads.append(masks)
            payload = np.concatenate([x, ring_digits(masks).reshape(n, 48*D)], 1)
        data.bind(tape, name.encode(), n, payload)

    bind("W", packed_columns(pv.wp) if tape.prove else None)
    bind("V", packed_columns(pv.vp) if tape.prove else None)
    seed = tape.xof(b"bin1", 32)
    if tape.prove:
        start = pv.lap("commit", start)
        pv.jm = bin1_matrix(seed, c.h)
        y = np.asarray(k_bin1(pv.wp, jnp.asarray(pv.jm))).swapaxes(1, 2).astype(np.int64)
        pv.y = y_table(c, y)
        slack = no_wrap_slack(c.ybound, np.sum(y*y, axis=-1))
        start = pv.lap("bin1", start)
        if not c.fast:
            g = np.asarray(k_gram(pv.vp))
            start = pv.lap("gram", start)
    bind("Y", y_digits(c, y) if tape.prove else None)
    alpha = None
    if not c.fast:
        bind("G", flat_columns(bit_planes(g, c.gbits), c.sizes["G"], c.h) if tape.prove else None)
        alpha = draw_alpha(tape, c.k, c.t)
        if tape.prove:
            start = pv.lap("aux", start)
            a = jnp.asarray(alpha, jnp.int8)
            pv.z = np.asarray(k_fold(pv.wp, a))
            pv.vf = np.asarray(k_fold(pv.vp, a))
            norm = np.sum(pv.z.astype(np.int64)**2, axis=1)
            slack = np.concatenate((slack, no_wrap_slack(c.zbound, norm)))
            start = pv.lap("fold", start)
    elif tape.prove:
        pv.blocks["G"] = np.empty((0, c.h), np.int8)
        start = pv.lap("aux", start)
    bind("S", flat_columns(slack, c.sizes["S"], c.h) if tape.prove else None)
    bank = Libra(tape, c, keys, rnd)
    eq = Equations(tape, c, records, seed, alpha)
    if tape.prove:
        start = pv.lap("bridge", start)
    claims, chi, e, q, unit, ev = sumchecks(tape, eq, bank, data, pv)
    if tape.prove:
        start = pv.lap("leaf", start)
    masks, m = bank.open()
    fields, n = data.open(tape, b"columns", q, ev)
    tape.end()
    left, right = split(c, fields[:, 0]), split(c, fields[:, 1])
    require(claims[1] == add(masks[1], dot(*bit_end(eq, left, right, unit, chi))), "Boolean endpoint")
    products = eq.products(left=left, right=right, e=e, unit=unit)
    require(claims[0] == add(masks[0], products.value()), "fold endpoint")
    if tape.prove:
        pv.lap("outer", start)
    return m+n


def prove(cfg, keys, pv, key, rnd=os.urandom):
    pv.clock = {}
    start = time.perf_counter()
    records = pv.trace(key)
    pv.lap("trace", start, pv.wp, pv.vp)
    tape = Tape(limit=cfg.limit)
    tries = protocol(tape, cfg, keys, records, pv, rnd)
    pv.clock["total"] = time.perf_counter()-start
    require(len(tape.buf) == cfg.proof_bytes, "wire layout")
    return bytes(tape.buf), records, dict(pv.clock), tries


def verify(cfg, keys, records, proof):
    """No JAX device, private data or externally supplied transcript pin."""
    require(len(proof) == cfg.proof_bytes, "proof length")
    try:
        records = np.frombuffer(bytes(records), dtype=np.uint8)
        if cfg.relation is None:
            records = records.reshape(-1, 32)
        protocol(Tape(proof, cfg.limit), cfg, keys, records)
    except (ValueError, IndexError, OverflowError, ZeroDivisionError, struct.error) as exc:
        raise Reject(f"malformed proof: {exc}") from exc
    return True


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
        proof = f.read(cfg.proof_bytes + 1)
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
           "attempts"] + STAGES + ["total", "total_min", "total_max",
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
                    "{public}", "{proof}"] + (["--small"] if SMALL else []), check=True)
    return os.path.getsize(proof_path)


def bench(out_csv, workdir, works, ks, arms, trials, verify_n, audit=False):
    os.makedirs(workdir, exist_ok=True)
    med = lambda xs: float(np.median(xs))
    rows = []
    for line in describe_host():
        print(line, flush=True)
    print("PM60 host kernels", "C++" if cpu else "NumPy", flush=True)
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
    if argv and argv[0] == "verify" and argv[-1] == "--small":
        SMALL.update(hb=12)
        argv = argv[:-1]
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
        if opt.get("small") == "1":
            SMALL.update(hb=12)
        bench(opt.get("out", "tpu_results.csv"), opt.get("dir", "mxu-proofs"),
              opt.get("works", "sha16,sha64,simon,blake3").split(","),
              [int(x) for x in opt.get("k", "256,1024").split(",")],
              opt.get("arms", "spliff,fastbool").split(","),
              int(opt.get("trials", "5")), int(opt.get("verify", "5")), opt.get("audit") == "1")
        return 0
    print("usage: tpu_mxu_prover.py bench [out=CSV] [dir=DIR] [works=..] [k=..] [arms=..] [trials=N] [verify=N] [small=1] [audit=1]\n"
          "       tpu_mxu_prover.py verify WORK K ARM PUBLIC PROOF [REPEATS] [--small]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
