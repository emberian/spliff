#!/usr/bin/env python3
"""Gate-level cost model and parameter checks for the shielded-pool design in PRIVATE_CASH_ARCHITECTURE.md.

Standard library only. Run: PYTHONDONTWRITEBYTECODE=1 python3 docs/private-cash/cash_calc.py

* Every circuit count is produced by building the circuit with the positive-cone
  gadgets of section 1 (the CONE1 Carry2 / Skip24 discipline of prover/libspliff)
  and evaluating it on concrete inputs. Hash outputs are compared with hashlib
  (SHA3-256) and with test vectors produced by the bundled BLAKE3 C library
  (third_party/blake3). Every honest cone row must evaluate to 0 or 1, and
  tampering with an internal witness bit must make the cone energy positive.
* The profile checks pin the native parameters and check exact arithmetic
  bounds. They do not estimate hardness or certify the combined protocol.
* Nothing here measures a prover. No proving time, throughput, complete proof size
  or on-chain cost is claimed.
"""
import hashlib
import math
import random
from fractions import Fraction
from functools import cache, lru_cache
from pathlib import Path

if not __debug__:
    raise SystemExit("The calculator requires assertions. Run without -O.")

# ===========================================================================
# 1. Positive-cone gadget builder
# ===========================================================================


class Cone:
    """Positive-cone circuit builder.

    A bit is a tuple (value, is_const, expr). expr is None unless record=True; then it
    maps wire index -> integer coefficient, with key -1 for the constant term.
    New wires are committed witness bits ('w') or cone rows ('r'). A row is a virtual
    affine wire whose booleanity v(v - 1) = 0 enters the folded Gram energy.

      xor / and : 1 witness z, 1 row x + y - 2z            (Williams-Xi: z = x AND y)
      Carry2    : column of <= 3 bits, 1 witness l, row s = sum - 2l
      Skip24    : column of <= 7 bits, 2 witnesses l, h, rows l and s = sum - 2l - 4h
      secret    : fresh private input bit, 1 witness, 1 booleanity row
      gate row  : a pure linear row with no new witness (CONE1 PureLinear)

    Compile-time constants (tags, IVs, padding, flags, deployment constants) are
    propagated: XOR/AND with a constant and columns with at most one variable bit are
    affine and cost nothing. Per-statement public inputs are NOT constants: a gate on a
    public bit costs the same as a gate on a witness bit (see `public`).
    """

    def __init__(self, record=False):
        self.record = record
        self.w = self.r = 0
        self.bad = 0          # honest rows evaluating outside {0, 1}
        self.eq_bad = 0       # violated linear equalities
        self.vals, self.defs, self.kind, self.eqs = [], [], [], []

    # -- wires ---------------------------------------------------------------
    def const(self, b):
        return (b, True, {-1: b} if self.record else None)

    def _expr(self, parts, k=0):
        v, e = k, ({-1: k} if self.record else None)
        for c, (bv, _, be) in parts:
            v += c * bv
            if self.record:
                for key, x in be.items():
                    e[key] = e.get(key, 0) + c * x
        return v, e

    def affine(self, parts, k=0):
        v, e = self._expr(parts, k)
        if all(b[1] for _, b in parts):
            return self.const(v)
        return (v, False, e)

    def _wire(self, kind, value, expr=None):
        if kind == 'w' or kind == 'i':
            self.w += 1
        elif kind == 'r':
            self.r += 1
            if value not in (0, 1):
                self.bad += 1
        if not self.record:
            return (value, False, None)
        self.vals.append(value)
        self.defs.append(expr)
        self.kind.append(kind)
        return (value, False, {len(self.vals) - 1: 1})

    def wit(self, value):
        return self._wire('w', value)

    def row(self, parts, k=0):
        v, e = self._expr(parts, k)
        return self._wire('r', v, e)

    def secret(self, b):
        if not self.record:
            self.w += 1
            self.r += 1
            self.bad += b not in (0, 1)
            return (b, False, None)
        x = self._wire('i', b)
        self.row([(1, x)])
        return x

    def public(self, b):
        """A per-statement public input: known to the verifier, no booleanity row,
        no committed bit, but not a compile-time constant."""
        return self._wire('p', b)

    def existing(self, b):
        """A wire committed by an earlier, separately counted gadget."""
        return self._wire('x', b)

    def equal(self, a, b):
        if a[0] != b[0]:
            self.eq_bad += 1
        if self.record:
            self.eqs.append((a[2], b[2]))

    # -- gadgets -------------------------------------------------------------
    def xor(self, a, b):
        if a[1] or b[1]:
            if a[1]:
                a, b = b, a
            return a if b[0] == 0 else self.affine([(-1, a)], 1)
        z = self.wit(a[0] & b[0])
        return self.row([(1, a), (1, b), (-2, z)])

    def and_(self, a, b):
        if a[1] or b[1]:
            if a[1]:
                a, b = b, a
            return a if b[0] else self.const(0)
        z = self.wit(a[0] & b[0])
        self.row([(1, a), (1, b), (-2, z)])
        return z

    def column(self, bits):
        """Sum of weight-1 boolean bits. Returns (s, carries); a carry is (shift, bit)
        with shift 1 to the next column and shift 2 to the column after."""
        k = sum(b[0] for b in bits if b[1])
        var = [b for b in bits if not b[1]]
        total = k + sum(b[0] for b in var)
        if not var:
            return self.const(total & 1), [(1, self.const(total >> 1 & 1)), (2, self.const(total >> 2 & 1))]
        if len(var) == 1:
            v = var[0]

            def f(s):
                lo, hi = (k >> s) & 1, ((k + 1) >> s) & 1
                return self.const(lo) if lo == hi else self.affine([(hi - lo, v)], lo)
            return f(0), [(1, f(1)), (2, f(2))]
        parts = [(1, b) for b in bits]
        if k + len(var) <= 3:
            l = self.wit(total >> 1 & 1)
            return self.row(parts + [(-2, l)]), [(1, l)]
        if k + len(var) <= 7:
            l, h = self.wit(total >> 1 & 1), self.wit(total >> 2 & 1)
            self.row([(1, l)])
            return self.row(parts + [(-2, l), (-4, h)]), [(1, l), (2, h)]
        raise ValueError('column wider than Skip24')

    def add(self, *words):
        """Sum of equal-width words modulo 2^width (LSB-first bit lists)."""
        n = len(words[0])
        pend = [[] for _ in range(n)]
        out = []
        for i in range(n):
            s, carries = self.column([w[i] for w in words] + pend[i])
            out.append(s)
            for sh, c in carries:
                if i + sh < n and not (c[1] and c[0] == 0):
                    pend[i + sh].append(c)
        return out

    # -- tamper check (record mode) -----------------------------------------
    def energy(self, flips=()):
        """Re-evaluate every row after flipping the given witness wires. Returns
        (sum over rows of v(v-1), number of violated equalities)."""
        vals = list(self.vals)
        for i in flips:
            vals[i] ^= 1
        en = 0
        for i, (k, d) in enumerate(zip(self.kind, self.defs)):
            if k == 'r':
                v = d[-1] + sum(c * vals[j] for j, c in d.items() if j >= 0)
                vals[i] = v
                en += v * (v - 1)

        def ev(e):
            return e[-1] + sum(c * vals[j] for j, c in e.items() if j >= 0)
        return en, sum(ev(a) != ev(b) for a, b in self.eqs)


class Ints:
    """Reference arithmetic on width-n integers (same interface as Bits)."""

    def __init__(self, n):
        self.n, self.m = n, (1 << n) - 1

    def add(self, *ws):
        return sum(ws) & self.m

    def xor(self, a, b):
        return a ^ b

    def parity(self, *ws):
        x = 0
        for w in ws:
            x ^= w
        return x

    def and_(self, a, b):
        return a & b

    def andn(self, a, b):
        return ~a & b & self.m

    def rotr(self, a, r):
        r %= self.n
        return ((a >> r) | (a << (self.n - r))) & self.m

    def rotl(self, a, r):
        return self.rotr(a, self.n - r % self.n)

    def const(self, v):
        return v & self.m


@cache
def addition_shape(width, inputs):
    """Propagate variable masks and fixed ones through Carry2 and Skip24."""
    pending = [[] for _ in range(width+2)]
    cost = mask = 0
    for i in range(width):
        column = [((v >> i) & 1, (m >> i) & 1) for v, m in inputs] + pending[i]
        lo = sum(x for x, _ in column)
        var = sum(m for _, m in column)
        hi = lo + var
        assert hi <= 7
        if var:
            mask |= 1 << i
        if var >= 2:
            cost += 1 + (hi >= 4)
            pending[i+1].append((0, 1))
            if hi >= 4:
                pending[i+2].append((0, 1))
        else:
            for shift in (1, 2):
                a, b = lo >> shift & 1, hi >> shift & 1
                pending[i+shift].append((a & b, a ^ b))
    return mask, cost


class Packed:
    """Word evaluation with one variable mask per word. Recorded runs use Bits."""
    def __init__(self, cone, n):
        self.c, self.n, self.mask = cone, n, (1 << n)-1

    def charge(self, n):
        self.c.w += n
        self.c.r += n

    def pack(self, bits):
        return Bits.value(bits), sum((not b[1]) << i for i, b in enumerate(bits))

    def unpack(self, word):
        v, m = word
        return [(v >> i & 1, not (m >> i & 1), None) for i in range(self.n)]

    def const(self, x):
        return x & self.mask, 0

    def xor(self, a, b):
        self.charge((a[1] & b[1]).bit_count())
        return a[0] ^ b[0], a[1] | b[1]

    def and_(self, a, b):
        x, u = a
        y, v = b
        self.charge((u & v).bit_count())
        return x & y, (u & v) | (u & y) | (v & x)

    def andn(self, a, b):
        # Bits.andn explicitly builds an affine complement, preserving constants.
        return self.and_((self.mask ^ a[0], a[1]), b)

    def parity(self, *words):
        value = one = two = fixed = maybe = four = 0
        for x, m in words:
            value ^= x
            two |= one & m
            one |= m
            # Bit-sliced population count of the maximum column sum.
            a = x | m
            four |= fixed & maybe & a
            maybe ^= fixed & a
            fixed ^= a
        self.charge(two.bit_count() + (two & four).bit_count())
        return value, one

    def add(self, *words):
        m, cost = addition_shape(self.n, tuple((x & ~mask, mask) for x, mask in words))
        self.charge(cost)
        return sum(x for x, _ in words) & self.mask, m

    def rotl(self, word, shift):
        v, m = word
        back = self.n-shift
        return ((v << shift) | (v >> back)) & self.mask, ((m << shift) | (m >> back)) & self.mask

    def rotr(self, word, shift):
        return self.rotl(word, self.n-shift)


class Bits:
    """Width-n words as LSB-first lists of cone bits."""

    def __init__(self, cone, n):
        self.c, self.n = cone, n

    def add(self, *ws):
        return self.c.add(*ws)

    def xor(self, a, b):
        return [self.c.xor(x, y) for x, y in zip(a, b)]

    def parity(self, *ws):
        return [self.c.column(list(col))[0] for col in zip(*ws)]

    def and_(self, a, b):
        return [self.c.and_(x, y) for x, y in zip(a, b)]

    def andn(self, a, b):
        return [self.c.and_(self.c.affine([(-1, x)], 1), y) for x, y in zip(a, b)]

    def rotr(self, a, r):
        r %= self.n
        return a[r:] + a[:r]

    def rotl(self, a, r):
        return self.rotr(a, self.n - r % self.n)

    def const(self, v):
        return [self.c.const(v >> i & 1) for i in range(self.n)]

    @staticmethod
    def value(w):
        return sum(b[0] << i for i, b in enumerate(w))


@cache
def byte_bits(value, fixed):
    return [(value >> i & 1, fixed, None) for i in range(8)]


def bytes_to_bits(cone, kind, data):
    """kind in const / secret / public / existing; LSB-first bits per byte."""
    if not cone.record:
        if kind == 'secret':
            cone.w += 8*len(data)
            cone.r += 8*len(data)
        return [byte_bits(byte, kind == 'const') for byte in data]
    make = {'const': cone.const, 'secret': cone.secret, 'public': cone.public, 'existing': cone.existing}[kind]
    return [[make(byte >> j & 1) for j in range(8)] for byte in data]


def bits_value(bytebits):
    return bytes(sum(b[0] << j for j, b in enumerate(bb)) for bb in bytebits)


def self_test_gadgets():
    # Walk a trie of all triples, extending the three operands one bit
    # at a time. Check each distinct carry transition on the recorded circuit.
    @cache
    def transition(incoming, later, bits):
        c = Cone(record=True)
        inputs = tuple(bits >> i & 1 for i in range(3))
        digit, carries = c.column([c.secret(v) for v in inputs + incoming])
        assert c.energy() == (0, 0)
        lo = later + tuple(b[0] for shift, b in carries if shift == 1)
        hi = tuple(b[0] for shift, b in carries if shift == 2)
        return lo, hi, digit[0], sum(inputs)

    states = [((), (), 0, 0)]
    for i in range(4):
        following = []
        for incoming, later, value, total in states:
            for bits in range(8):
                lo, hi, digit, weight = transition(incoming, later, bits)
                following.append((lo, hi, value + (digit << i), total + (weight << i)))
        states = following
    assert len(states) == 4096 and all(v == s % 16 for _, _, v, s in states)
    # Every internal witness bit of one sample is pinned: flipping it raises energy.
    c = Cone(record=True)
    words = [[c.secret(v >> i & 1) for i in range(8)] for v in (201, 77, 154)]
    c.add(*words)
    internal = [i for i, k in enumerate(c.kind) if k == 'w']
    assert internal and all(c.energy([i])[0] > 0 for i in internal)
    # XOR / AND truth tables over witness, public and constant operands.
    for a in (0, 1):
        for b in (0, 1):
            for ka in ('secret', 'const'):
                for kb in ('secret', 'public', 'const'):
                    c = Cone()
                    x = c.secret(a) if ka == 'secret' else c.const(a)
                    y = {'secret': c.secret, 'public': c.public, 'const': c.const}[kb](b)
                    assert c.xor(x, y)[0] == a ^ b and c.and_(x, y)[0] == a & b and c.bad == 0
    return 'exhaustive 4-bit Skip24 adds (4,096 cases), tamper and XOR/AND truth tables passed'


# ===========================================================================
# 2. Hash circuits: BLAKE3, Keccak-f[1600], wide 3-branch Feistel sponge
# ===========================================================================

B3_IV = [0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]
B3_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]
CHUNK_START, CHUNK_END, ROOT, KEYED_HASH = 1, 2, 8, 16


def b3_compress(E, cv, block, counter, blen, flags):
    v = list(cv) + [E.const(x) for x in B3_IV[:4]] + [
        E.const(counter & 0xFFFFFFFF), E.const(counter >> 32), E.const(blen), E.const(flags)]
    m = list(block)

    def g(a, b, c, d, x, y):
        v[a] = E.add(v[a], v[b], x)
        v[d] = E.rotr(E.xor(v[d], v[a]), 16)
        v[c] = E.add(v[c], v[d])
        v[b] = E.rotr(E.xor(v[b], v[c]), 12)
        v[a] = E.add(v[a], v[b], y)
        v[d] = E.rotr(E.xor(v[d], v[a]), 8)
        v[c] = E.add(v[c], v[d])
        v[b] = E.rotr(E.xor(v[b], v[c]), 7)
    for r in range(7):
        g(0, 4, 8, 12, m[0], m[1])
        g(1, 5, 9, 13, m[2], m[3])
        g(2, 6, 10, 14, m[4], m[5])
        g(3, 7, 11, 15, m[6], m[7])
        g(0, 5, 10, 15, m[8], m[9])
        g(1, 6, 11, 12, m[10], m[11])
        g(2, 7, 8, 13, m[12], m[13])
        g(3, 4, 9, 14, m[14], m[15])
        m = [m[i] for i in B3_PERM]
    return [E.xor(v[i], v[i + 8]) for i in range(8)]


def _key_words(key):
    return [int.from_bytes(key[4 * i:4 * i + 4], 'little') for i in range(8)] if key else B3_IV[:]


# Repeated negative controls use the same deterministic fixture messages.
@lru_cache(maxsize=64)
def blake3_ref(msg, key=None):
    """BLAKE3 of one chunk (<= 1024 bytes), 32-byte output."""
    assert len(msg) <= 1024
    E = Ints(32)
    cv = _key_words(key)
    blocks = [msg[i:i + 64] for i in range(0, len(msg), 64)] or [b'']
    for j, blk in enumerate(blocks):
        flags = (KEYED_HASH if key else 0) | (CHUNK_START if j == 0 else 0)
        if j == len(blocks) - 1:
            flags |= CHUNK_END | ROOT
        words = [int.from_bytes(blk.ljust(64, b'\0')[4 * i:4 * i + 4], 'little') for i in range(16)]
        cv = b3_compress(E, cv, words, 0, len(blk), flags)
    return b''.join(x.to_bytes(4, 'little') for x in cv)


@cache
def hash_shape(shape, key):
    # Fixed zero and one have distinct codes. The circuit layout depends
    # only on those codes and the positions of variable bits.
    bits = [[(v & 1, v < 2, None) for v in shape[i:i+8]] for i in range(0, len(shape), 8)]
    c = Cone()
    out = _blake3_gates(c, bits, key)
    assert c.bad == 0 and c.w == c.r and all(not b[1] for byte in out for b in byte)
    return c.w


def blake3_cone(cone, bytebits, key=None):
    if cone.record:
        return _blake3_gates(cone, bytebits, key)
    shape = bytes(b[0] if b[1] else 2 for byte in bytebits for b in byte)
    if 2 not in shape:
        return _blake3_gates(cone, bytebits, key)
    cost = hash_shape(shape, key)
    cone.w += cost
    cone.r += cost
    return bytes_to_bits(cone, 'existing', blake3_ref(bits_value(bytebits), key))


def _blake3_gates(cone, bytebits, key=None, *, engine=Packed):
    """The same hash over cone bits. bytebits: list of 8-bit lists. Returns 32 bytes of bits."""
    E = Bits(cone, 32) if cone.record else engine(cone, 32)
    cv = [E.const(x) for x in _key_words(key)]
    zero = [cone.const(0)] * 8
    nblk = max(1, -(-len(bytebits) // 64))
    for j in range(nblk):
        blk = bytebits[64 * j:64 * j + 64]
        padded = blk + [zero] * (64 - len(blk))
        words = [sum(padded[4 * i:4 * i + 4], []) for i in range(16)]
        flags = (KEYED_HASH if key else 0) | (CHUNK_START if j == 0 else 0)
        if j == nblk - 1:
            flags |= CHUNK_END | ROOT
        if not cone.record:
            words = list(map(E.pack, words))
        cv = b3_compress(E, cv, words, 0, len(blk), flags)
    out = sum(cv if cone.record else map(E.unpack, cv), [])
    return [out[8 * i:8 * i + 8] for i in range(32)]


# Test vectors from third_party/blake3 (C reference): m[i] = (7 i + 3) mod 256,
# key[i] = 0xa0 + i.
KAT_MSG = bytes((7 * i + 3) & 0xFF for i in range(256))
KAT_KEY = bytes(0xA0 + i for i in range(32))
BLAKE3_KATS = [
    (b'', None, 'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262'),
    (b'abc', None, '6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85'),
    (KAT_MSG[:64], None, '5be24e499b8524251b3c29a2bf64c6311f06d1ed45b6dbd0fc7969ca1d40a8a1'),
    (KAT_MSG[:135], None, '541d28dd8921efc7ce97e7968431ed0f948562d4adf334b8bf0012833cb6a8b9'),
    (KAT_MSG[:64], KAT_KEY, 'aea124a60c965414d373f2b23bb4e6224546fc82fb303282bfe9c97c3935542b'),
    (KAT_MSG[:111], KAT_KEY, '337f2b1614a48eb0ffa067a68602f4ecd211f06c64525fb43ecebaef35e7ef24'),
]

KECCAK_ROT = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]]


def _keccak_rc():
    R, out = 1, []
    for _ in range(24):
        rc = 0
        for j in range(7):
            R = ((R << 1) ^ ((R >> 7) * 0x71)) % 256
            if R & 2:
                rc ^= 1 << ((1 << j) - 1)
        out.append(rc)
    return out


KECCAK_RC = _keccak_rc()


def keccak_f(E, A):
    """Keccak-f[1600] on lanes A[x][y]. Theta is one 5-input parity per column bit and
    one 3-input parity per state bit; chi is ANDN plus XOR."""
    A = [list(col) for col in A]
    for rc in KECCAK_RC:
        C = [E.parity(*A[x]) for x in range(5)]
        A = [[E.parity(A[x][y], C[(x - 1) % 5], E.rotl(C[(x + 1) % 5], 1)) for y in range(5)] for x in range(5)]
        B = [[None] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                B[y][(2 * x + 3 * y) % 5] = E.rotl(A[x][y], KECCAK_ROT[x][y])
        A = [[E.xor(B[x][y], E.andn(B[(x + 1) % 5][y], B[(x + 2) % 5][y])) for y in range(5)] for x in range(5)]
        A[0][0] = E.xor(A[0][0], E.const(rc))
    return A


def sha3_256_cone(cone, bytebits):
    """SHA3-256 of a message shorter than the 136-byte rate (one permutation)."""
    assert len(bytebits) < 136
    pad = [cone.const(0)] * 8
    state = list(bytebits) + [[cone.const(0x06 >> j & 1) for j in range(8)]]
    state += [pad] * (135 - len(state)) + [[cone.const(0x80 >> j & 1) for j in range(8)]]
    state += [pad] * (200 - len(state))
    lanes = [[sum(state[8 * (x + 5 * y):8 * (x + 5 * y) + 8], []) for y in range(5)] for x in range(5)]
    if cone.record:
        A = keccak_f(Bits(cone, 64), lanes)
        out = sum((A[x][0] for x in range(4)), [])
    else:
        E = Packed(cone, 64)
        A = keccak_f(E, [list(map(E.pack, col)) for col in lanes])
        out = sum((E.unpack(A[x][0]) for x in range(4)), [])
    return [out[8 * i:8 * i + 8] for i in range(32)]


# Wide Feistel alternative: a non-standard placeholder, never cryptanalysed.
GFN_ROUNDS = 96
_rc = hashlib.shake_256(b'spliff/private-cash/gfn384/round-constants/v1').digest(16 * GFN_ROUNDS)
GFN_RC = [int.from_bytes(_rc[16 * i:16 * i + 16], 'little') for i in range(GFN_ROUNDS)]
_iv = hashlib.shake_256(b'spliff/private-cash/gfn384/merkle-node-64B/v1').digest(32)
GFN_IV = (int.from_bytes(_iv[:16], 'little'), int.from_bytes(_iv[16:], 'little'))


def gfn_perm(E, x0, x1, x2):
    """Type-1 generalized Feistel on three 128-bit branches with the SIMON round
    function f(x) = (x<<<1 & x<<<8) ^ (x<<<2) and public round constants."""
    for rc in GFN_RC:
        p = E.and_(E.rotl(x0, 1), E.rotl(x0, 8))
        x0, x1, x2 = E.xor(E.parity(x1, p, E.rotl(x0, 2)), E.const(rc)), x2, x0
    return x0, x1, x2


def gfn_node(E, blocks):
    """Fixed-length 64-byte sponge: rate 128 bits (x0), capacity 256 bits (x1, x2) with a
    length/domain IV in the capacity, four absorb permutations and one squeeze
    permutation for a 256-bit digest."""
    x0, x1, x2 = E.const(0), E.const(GFN_IV[0]), E.const(GFN_IV[1])
    for blk in blocks:
        x0, x1, x2 = gfn_perm(E, E.xor(x0, blk), x1, x2)
    out0 = x0
    x0, x1, x2 = gfn_perm(E, x0, x1, x2)
    return out0, x0


class ProbeWords(Packed):
    """Rebuild each sampled word with the scalar gate builder and flip its witnesses."""
    def checked(self, operation, words):
        start = self.c.w
        result = getattr(super(), operation)(*words)
        while self.c.probes and self.c.probes[-1] < self.c.w:
            offset = self.c.probes.pop() - start
            scalar = Cone(record=True)
            args = [[scalar.const(v) if fixed else scalar.existing(v)
                     for v, fixed, _ in self.unpack(w)] for w in words]
            out = getattr(Bits(scalar, self.n), operation)(*args)
            assert self.pack(out) == result and scalar.w == self.c.w - start
            witnesses = [i for i, kind in enumerate(scalar.kind) if kind == 'w']
            assert scalar.bad == 0 and scalar.energy([witnesses[offset]])[0] > 0
        return result

    def xor(self, a, b):
        return self.checked('xor', (a, b))

    def add(self, *words):
        return self.checked('add', words)


def check_hashes():
    rng = random.Random(7)
    # BLAKE3 reference against the C library vectors.
    for msg, key, want in BLAKE3_KATS:
        assert blake3_ref(msg, key).hex() == want, (len(msg), key is not None)
    # Cone circuits against the references: 3-block unkeyed and 1-block keyed.
    for msg, key, want in (BLAKE3_KATS[3], BLAKE3_KATS[4]):
        c = Cone()
        out = _blake3_gates(c, bytes_to_bits(c, 'secret', msg), key)
        assert bits_value(out).hex() == want and c.bad == 0
    # Sample across all seven rounds and check the corresponding scalar rows.
    c = Cone()
    c.probes = sorted(rng.sample(range(512, 512+17724), 64), reverse=True)
    out = _blake3_gates(c, bytes_to_bits(c, 'secret', KAT_MSG[:64]), KAT_KEY, engine=ProbeWords)
    assert bits_value(out).hex() == BLAKE3_KATS[4][2]
    assert c.w == c.r == 17724+512 and not c.probes and not c.bad
    # SHA3-256 against hashlib.
    msg = bytes(rng.randrange(256) for _ in range(64))
    c = Cone()
    out = sha3_256_cone(c, bytes_to_bits(c, 'secret', msg))
    assert bits_value(out) == hashlib.sha3_256(msg).digest() and c.bad == 0
    # Feistel sponge circuit against its integer reference.
    blocks = [rng.getrandbits(128) for _ in range(4)]
    want = gfn_node(Ints(128), blocks)
    c = Cone()
    E = Packed(c, 128)
    got = gfn_node(E, [(b, E.mask) for b in blocks])
    assert tuple(w[0] for w in got) == want and c.bad == 0
    return 'BLAKE3 (6 C-library vectors, 2 cone circuits, 64 tamper flips), SHA3-256 and Feistel references passed'


def cost(fn):
    c = Cone()
    fn(c)
    assert c.bad == 0 and c.eq_bad == 0
    return c


def merkle_level(c, hash_kind, rng):
    """One Merkle level: fresh sibling, existing current digest and path bit, the
    two-AND swap left = cur - b cur + b sib, right = cur + sib - left, one node hash."""
    cur = [c.existing(rng.randrange(2)) for _ in range(256)]
    sib = [c.secret(rng.randrange(2)) for _ in range(256)]
    b = c.existing(rng.randrange(2))
    left, right = [], []
    for x, y in zip(cur, sib):
        z, zz = c.and_(b, x), c.and_(b, y)
        lft = c.affine([(1, x), (-1, z), (1, zz)])
        left.append(lft)
        right.append(c.affine([(1, x), (1, y), (-1, lft)]))
    if hash_kind == 'blake3':
        bb = left + right
        blake3_cone(c, [bb[8 * i:8 * i + 8] for i in range(64)], KAT_KEY)
    elif hash_kind == 'sha3':
        bb = left + right
        sha3_256_cone(c, [bb[8 * i:8 * i + 8] for i in range(64)])
    else:
        bb = left + right
        E = Packed(c, 128)
        gfn_node(E, [E.pack(bb[128*i:128*i+128]) for i in range(4)])


def hash_costs():
    rng = random.Random(11)
    rows = {}
    blk = cost(lambda c: blake3_cone(c, bytes_to_bits(c, 'existing', KAT_MSG[:64]), KAT_KEY))
    rows['blake3'] = blk.w
    sha = cost(lambda c: sha3_256_cone(c, bytes_to_bits(c, 'existing', KAT_MSG[:64])))
    rows['sha3'] = sha.w
    def gfn(c):
        B = Packed(c, 128)
        gfn_node(B, [(rng.getrandbits(128), B.mask) for _ in range(4)])
    rows['gfn'] = cost(gfn).w

    def simon(c):
        # Rejected baseline: one 68-round SIMON-128 Feistel permutation (128-bit state).
        B = Packed(c, 64)
        L, R = (rng.getrandbits(64), B.mask), (rng.getrandbits(64), B.mask)
        for _ in range(68):
            p = B.and_(B.rotl(L, 1), B.rotl(L, 8))
            L, R = B.parity(R, p, B.rotl(L, 2)), L
    rows['simon128'] = cost(simon).w
    levels = {k: cost(lambda c, k=k: merkle_level(c, k, rng)).w for k in ('blake3', 'sha3', 'gfn')}
    assert rows == dict(blake3=17724, sha3=130112, gfn=123264, simon128=8704)
    assert all(levels[k] == rows[k]+768 for k in levels)
    return rows, levels


# ===========================================================================
# 3. Spend circuit (2-in-2-out, two asset slots, BLAKE3 everywhere)
# ===========================================================================

TAG_PK, TAG_OWN, TAG_NOTE, TAG_NF = b'DRGPOOL5/PK/v2', b'DRGOWN/v2', b'DRGPN5\x02', b'DRGNF5\x02'
POOL_SCOPE = hashlib.sha256(b'example deployment').digest()   # deployment constant
MERKLE_KEY = KAT_KEY                                          # deployment constant


def u128_bits(c, kind, v):
    assert 0 <= v < 1 << 128
    make = {'secret': c.secret, 'public': c.public, 'const': c.const}[kind]
    return [make(v >> i & 1) for i in range(128)]


def spend_circuit(c, rng, amounts_in, amounts_out, fee, pub, assets_in, assets_out, sel_out,
                  dummy=(0, 0), depth=32):
    """Builds everything except the D Merkle levels (counted separately, identical per
    level). Values are concrete; equalities against public outputs are free."""
    parts = {}

    def mark(name, w0):
        parts[name] = parts.get(name, 0) + c.w - w0

    in_assets, in_amounts = [], []
    for n in range(2):
        w0 = c.w
        sk = bytes_to_bits(c, 'secret', bytes(rng.randrange(256) for _ in range(32)))
        pk = blake3_cone(c, bytes_to_bits(c, 'const', TAG_PK) + sk)
        vk = bytes_to_bits(c, 'secret', bytes(rng.randrange(256) for _ in range(32)))
        own = blake3_cone(c, bytes_to_bits(c, 'const', TAG_OWN) + pk + vk)
        mark('owner key and predicate hashes', w0)
        w0 = c.w
        asset = bytes_to_bits(c, 'secret', assets_in[n])
        amt = bytes_to_bits(c, 'secret', amounts_in[n].to_bytes(16, 'little'))
        app = bytes_to_bits(c, 'secret', bytes(32))
        salt = bytes_to_bits(c, 'secret', bytes(rng.randrange(256) for _ in range(24)))
        cm = blake3_cone(c, bytes_to_bits(c, 'const', TAG_NOTE) + asset + amt + own + app + salt)
        mark('input note commitments (143 B)', w0)
        w0 = c.w
        # Every path selector enters the nullifier. Reserve bit 63 for dummies.
        assert depth in (32, 40)
        idx = rng.getrandbits(depth)
        is_dummy = c.secret(dummy[n])
        low = bytes_to_bits(c, 'secret', idx.to_bytes(depth//8, 'little'))
        high = bytes_to_bits(c, 'const', bytes(7-depth//8)) + [[c.const(0)] * 7 + [is_dummy]]
        blake3_cone(c, bytes_to_bits(c, 'const', TAG_NF) + sk + cm + low + high
                    + bytes_to_bits(c, 'const', POOL_SCOPE))
        mark('nullifiers (111 B)', w0)
        w0 = c.w
        # Dummy gating: amount bits and the root check are disabled by is_dummy.
        for byte in amt:
            for b in byte:
                c.row([(1, b), (1, is_dummy)])
        anchor = [c.public(b[0]) for b in sum(cm, [])]   # stand-in for the Merkle root
        for x, a in zip(sum(cm, []), anchor):
            c.row([(1, c.xor(x, a)), (-1, is_dummy)], 1)
        mark('dummy gating (amount, root)', w0)
        in_assets.append(sum(asset, []))
        in_amounts.append(sum(amt, []))
    w0 = c.w
    routed = [[], []]
    for n in range(2):
        asset = sum(bytes_to_bits(c, 'secret', assets_out[n]), [])
        amt = sum(bytes_to_bits(c, 'secret', amounts_out[n].to_bytes(16, 'little')), [])
        e = c.secret(sel_out[n])
        for a, t0, t1 in zip(asset, in_assets[0], in_assets[1]):
            c.equal(a, c.affine([(1, t0), (-1, c.and_(e, t0)), (1, c.and_(e, t1))]))
        v1 = [c.and_(e, b) for b in amt]
        routed[1].append(v1)
        routed[0].append([c.affine([(1, b), (-1, x)]) for b, x in zip(amt, v1)])
        own = bytes_to_bits(c, 'secret', bytes(rng.randrange(256) for _ in range(32)))
        app = bytes_to_bits(c, 'secret', bytes(32))
        salt = bytes_to_bits(c, 'secret', bytes(rng.randrange(256) for _ in range(24)))
        a8 = [asset[8 * i:8 * i + 8] for i in range(32)]
        m8 = [amt[8 * i:8 * i + 8] for i in range(16)]
        blake3_cone(c, bytes_to_bits(c, 'const', TAG_NOTE) + a8 + m8 + own + app + salt)
    mark('output notes, asset routing', w0)
    w0 = c.w
    z2 = [c.const(0)] * 2
    for k in range(2):
        rhs = c.add(routed[k][0] + z2, routed[k][1] + z2, u128_bits(c, 'public', fee[k]) + z2,
                    u128_bits(c, 'public', pub[k]) + z2)
        for x, y in zip(in_amounts[k] + z2, rhs):
            c.equal(x, y)
    mark('exact 130-bit conservation per slot', w0)
    return parts


def spend_costs(levels):
    rng = random.Random(5)
    A, B = hashlib.sha256(b'asset A').digest(), hashlib.sha256(b'asset B').digest()
    good = dict(amounts_in=(10**30, 7), amounts_out=(10**30 - 25, 5), fee=(20, 0), pub=(5, 2),
                assets_in=(A, B), assets_out=(A, B), sel_out=(0, 1))
    c = Cone()
    parts = spend_circuit(c, rng, **good)
    assert c.bad == 0 and c.eq_bad == 0
    # Negative controls: inflation by one unit, wrong asset slot, dummy with value.
    for bad in (dict(good, amounts_out=(10**30 - 24, 5)), dict(good, sel_out=(1, 1)),
                dict(good, dummy=(0, 1))):
        cc = Cone()
        spend_circuit(cc, random.Random(5), **bad)
        assert cc.bad + cc.eq_bad > 0
    deep = Cone()
    spend_circuit(deep, random.Random(5), **good, depth=40)
    assert deep.bad == deep.eq_bad == 0
    assert c.r-c.w == deep.r-deep.w == 768
    blake3_ref.cache_clear()
    return parts, c.w, {d: model.w + 2*d*levels['blake3'] for d, model in ((32, c), (40, deep))}


# ===========================================================================
# 4. Native profile and exact arithmetic checks
# ===========================================================================

TARGET = 135
CHAILLOUX_LOYER = "0.257"
P0, P1 = 2147483137, 2147478017
Q36 = (1 << 36) - 303
PROFILES = ((256, 18, 7), (1024, 19, 8))


def profile_checks(totals):
    """Cross-check against production constants without running an attack estimator."""
    root = Path(__file__).resolve().parents[2]
    # Read just the published target and convention as text. The hardware
    # verifier has a different commitment layout from this pool design.
    convention = (root / 'prover/linux-avx512-vulkan-xdna2/verify_params.py').read_text().splitlines()
    assert any(line.partition('#')[0].strip() == f'TARGET_BITS = {TARGET}' for line in convention)
    assert any('CHAILLOUX_LOYER =' in line and line.rstrip().endswith(CHAILLOUX_LOYER)
               for line in convention)
    headers = root / 'prover/libspliff/include/spliff'

    def source(name):
        return ' '.join(' '.join(line.partition('//')[0] for line in (headers / name).read_text().splitlines()).split())
    common, cone, outer = map(source, ('common.hpp', 'cone.hpp', 'outer_pcs.hpp'))
    assert f'P_B4[2] = {{{P0}u, {P1}u}}' in common
    assert 'Q36 = (1ULL << 36) - 303ULL' in common
    assert 'arity_k <= 256 ? 18 : 19' in cone and 'arity_k <= 256 ? 7 : 8' in cone
    assert 'R(256), H_blk(65536)' in cone
    assert 'kb_leaf = 20' in outer and 'leaf_linf_bound = 528884' in outer
    assert 'u128(leaf_var) * u128(n_leaf_scalars) * 135ULL) / 100ULL' in outer
    assert all((p-1) % 512 == 0 for p in (P0, P1))
    assert 'vector<int>{96, 20, 8, 5, 4, 4}' in outer and 'vector<int>{128, 24, 10, 6, 4, 4}' in outer
    assert 'cdt_level = 8' in outer and 'm_leaf = 6' in outer
    assert '22 : (idx == 1 ? 20 : (idx == 2 ? 19 : 18))' in outer
    assert 85**6 > Q36 and 2*528884 < Q36
    assert 4*((1 << 128)-1) < 1 << 130
    assert totals == {32: 1559644, 40: 1855532}, totals
    for k, tau, rank in PROFILES:
        # Coupled symmetric Gram bound plus resampling, scripts/verify_params.py.
        s = 255
        error = (Fraction(k, s**tau) + Fraction(1, s**(2*tau)) +
                 sum(Fraction(2, s**(tau+i)) for i in range(tau)))
        assert error * 2**TARGET < 1
        assert (tau, rank) == {256: (18, 7), 1024: (19, 8)}[k]
        # Honest bit-column fold and folded Gram entries for either depth.
        peak = k*127
        assert peak < min(P0, P1)//2
        for bits in totals.values():
            padded = ((bits+65535)//65536)*65536
            assert (padded+768)*peak**2 < min(P0*P1, (1 << 61)-1)//2
        yield f'B4 K={k}, rank={rank}, d=256, T={tau}, Gram + resampling bound ≈ 2^-{-math.log2(error):.2f}'
    yield f'B4 primes {P0}, {P1}, Bin1 rows 256, block height 65536'
    yield f'Q36={Q36}, d=64, extension degree 8, six balanced base-85 digits'
    yield 'Terminal rank 20, infinity cap 528884, squared norm cap floor(135*variance*dimension/100)'
    yield f'PQ target >= {TARGET} bits (Chailloux-Loyer convention, {CHAILLOUX_LOYER}). No end-to-end certificate.'


def main():
    print('1.', self_test_gadgets())
    print('2.', check_hashes())
    hashes, levels = hash_costs()
    print('\n   Committed bits per hash invocation (rows equal committed bits in this model)')
    print(f'   {"BLAKE3 keyed, one 64-byte block (Merkle node)":58} {hashes["blake3"]:9,}')
    print(f'   {"SHA3-256, 64-byte message (one Keccak-f[1600])":58} {hashes["sha3"]:9,}')
    print(f'   {"3-branch Feistel sponge, 96 rounds, 5 permutations":58} {hashes["gfn"]:9,}')
    print(f'   {"SIMON-128 one permutation (128-bit output, REJECTED)":58} {hashes["simon128"]:9,}')
    print('\n   One Merkle level (sibling 256 + swap 512 + node hash)')
    for k, v in levels.items():
        print(f'   {k:58} {v:9,}   depth 32: {32 * v:11,}   depth 40: {40 * v:11,}')
    parts, base, totals = spend_costs(levels)
    print('\n3. 2-in-2-out spend, BLAKE3 (balanced tx accepted; inflation, wrong slot, valued dummy rejected)')
    for name, v in parts.items():
        print(f'   {name:58} {v:9,}')
    print(f'   {"subtotal without Merkle paths":58} {base:9,}')
    for d, v in totals.items():
        print(f'   {"total, two Merkle paths of depth " + str(d):58} {v:9,}')
    print('\n4. Native profile and arithmetic bounds')
    for line in profile_checks(totals):
        print('  ', line)
    print('\nPASS (cost model and parameter checks; no prover measurement)')


if __name__ == '__main__':
    main()
