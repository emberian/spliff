#!/usr/bin/env python3
"""Gate-level cost model and parameter checks for the shielded-pool design in README.md.

Standard library only. Run: PYTHONDONTWRITEBYTECODE=1 python3 docs/private-cash/cash_calc.py

* Every circuit count is produced by building the circuit with the positive-cone
  gadgets of section 1 (the CONE1 Carry2 / Skip24 discipline of prover/libspliff)
  and evaluating it on concrete inputs. Hash outputs are compared with hashlib
  (SHA3-256) and with test vectors produced by the bundled BLAKE3 C library
  (third_party/blake3). Every honest cone row must evaluate to 0 or 1, and
  tampering with an internal witness bit must make the cone energy positive.
* Section 5 evaluates first-order Core-SVP heuristics (Micciancio-Regev subdimension,
  Chen's root-Hermite model). They are estimates, not a security proof, and were
  not cross-checked with the lattice estimator.
* Nothing here measures a prover. No proving time, throughput, complete proof size
  or on-chain cost is claimed.
"""
import hashlib
import math
import random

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


def bytes_to_bits(cone, kind, data):
    """kind in const / secret / public / existing; LSB-first bits per byte."""
    make = {'const': cone.const, 'secret': cone.secret, 'public': cone.public, 'existing': cone.existing}[kind]
    return [[make(byte >> j & 1) for j in range(8)] for byte in data]


def bits_value(bytebits):
    return bytes(sum(b[0] << j for j, b in enumerate(bb)) for bb in bytebits)


def self_test_gadgets():
    # Exhaustive 4-bit, 3-operand addition (Skip24 columns) with tamper detection.
    for x in range(16):
        for y in range(16):
            for z in range(16):
                c = Cone(record=True)
                words = [[c.secret(v >> i & 1) for i in range(4)] for v in (x, y, z)]
                s = c.add(*words)
                assert Bits.value(s) == (x + y + z) % 16 and c.bad == 0
                assert c.energy() == (0, 0)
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


def blake3_cone(cone, bytebits, key=None):
    """The same hash over cone bits. bytebits: list of 8-bit lists. Returns 32 bytes of bits."""
    E = Bits(cone, 32)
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
        cv = b3_compress(E, cv, words, 0, len(blk), flags)
    out = sum(cv, [])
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
    A = keccak_f(Bits(cone, 64), lanes)
    out = sum((A[x][0] for x in range(4)), [])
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


def check_hashes():
    rng = random.Random(7)
    # BLAKE3 reference against the C library vectors.
    for msg, key, want in BLAKE3_KATS:
        assert blake3_ref(msg, key).hex() == want, (len(msg), key is not None)
    # Cone circuits against the references: 3-block unkeyed and 1-block keyed.
    for msg, key, want in (BLAKE3_KATS[3], BLAKE3_KATS[4]):
        c = Cone()
        out = blake3_cone(c, bytes_to_bits(c, 'secret', msg), key)
        assert bits_value(out).hex() == want and c.bad == 0
    # Tamper test on a recorded BLAKE3 compression: flip 64 random internal witnesses.
    c = Cone(record=True)
    blake3_cone(c, bytes_to_bits(c, 'secret', KAT_MSG[:64]), KAT_KEY)
    internal = [i for i, k in enumerate(c.kind) if k == 'w']
    assert c.energy() == (0, 0)
    assert all(c.energy([i])[0] > 0 for i in rng.sample(internal, 64))
    # SHA3-256 against hashlib.
    msg = bytes(rng.randrange(256) for _ in range(64))
    c = Cone()
    out = sha3_256_cone(c, bytes_to_bits(c, 'secret', msg))
    assert bits_value(out) == hashlib.sha3_256(msg).digest() and c.bad == 0
    # Feistel sponge circuit against its integer reference.
    blocks = [rng.getrandbits(128) for _ in range(4)]
    want = gfn_node(Ints(128), blocks)
    c = Cone()
    got = gfn_node(Bits(c, 128), [[c.secret(b >> i & 1) for i in range(128)] for b in blocks])
    assert tuple(Bits.value(w) for w in got) == want and c.bad == 0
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
        gfn_node(Bits(c, 128), [bb[128 * i:128 * i + 128] for i in range(4)])


def hash_costs():
    rng = random.Random(11)
    rows = {}
    blk = cost(lambda c: blake3_cone(c, bytes_to_bits(c, 'existing', KAT_MSG[:64]), KAT_KEY))
    rows['blake3'] = blk.w
    sha = cost(lambda c: sha3_256_cone(c, bytes_to_bits(c, 'existing', KAT_MSG[:64])))
    rows['sha3'] = sha.w
    def gfn(c):
        B = Bits(c, 128)
        gfn_node(B, [[c.existing(rng.randrange(2)) for _ in range(128)] for _ in range(4)])
    rows['gfn'] = cost(gfn).w

    def simon(c):
        # Rejected baseline: one 68-round SIMON-128 Feistel permutation (128-bit state).
        B = Bits(c, 64)
        L = [c.existing(rng.randrange(2)) for _ in range(64)]
        R = [c.existing(rng.randrange(2)) for _ in range(64)]
        for _ in range(68):
            p = B.and_(B.rotl(L, 1), B.rotl(L, 8))
            L, R = B.parity(R, p, B.rotl(L, 2)), L
    rows['simon128'] = cost(simon).w
    levels = {k: cost(lambda c, k=k: merkle_level(c, k, rng)).w for k in ('blake3', 'sha3', 'gfn')}
    return rows, levels


# ===========================================================================
# 3. Spend circuit (2-in-2-out, two asset slots, BLAKE3 everywhere)
# ===========================================================================

TAG_PK, TAG_OWN, TAG_NOTE, TAG_NF = b'DRGPOOL5/PK/v2', b'DRGOWN/v2', b'DRGPN5\x02', b'DRGNF5\x02'
POOL_SCOPE = hashlib.sha256(b'example deployment').digest()   # deployment constant
MERKLE_KEY = KAT_KEY                                          # deployment constant


def u128_bits(c, kind, v):
    make = {'secret': c.secret, 'public': c.public, 'const': c.const}[kind]
    return [make(v >> i & 1) for i in range(128)]


def spend_circuit(c, rng, amounts_in, amounts_out, fee, pub, assets_in, assets_out, sel_out,
                  dummy=(0, 0)):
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
        # leaf_idx: low 32 bits are the Merkle path selectors, bit 63 is is_dummy.
        idx = rng.getrandbits(32)
        is_dummy = c.secret(dummy[n])
        low = bytes_to_bits(c, 'secret', idx.to_bytes(4, 'little'))
        high = bytes_to_bits(c, 'const', bytes(3)) + [[c.const(0)] * 7 + [is_dummy]]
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
    base = c.w
    return parts, base, {d: base + 2 * d * levels['blake3'] for d in (32, 40)}


# ===========================================================================
# 4. Leakage traps (constructive)
# ===========================================================================

def single_column_blinding_leak():
    """Z = W A + w0 a0^T leaks W A N for every integer N with a0^T N = 0."""
    rng = random.Random(3)
    M, K, tau = 40, 8, 17
    W = [[rng.randrange(2) for _ in range(K)] for _ in range(M)]
    A = [[rng.randrange(-127, 128) for _ in range(tau)] for _ in range(K)]
    a0 = [rng.randrange(1, 128)] + [rng.randrange(-127, 128) for _ in range(tau - 1)]
    w0 = [rng.randrange(-2**40, 2**40) for _ in range(M)]
    Z = [[sum(W[i][k] * A[k][j] for k in range(K)) + w0[i] * a0[j] for j in range(tau)] for i in range(M)]
    N = [[(a0[0] if r == j else 0) - (a0[j] if r == 0 else 0) for j in range(1, tau)] for r in range(tau)]
    assert all(sum(a0[r] * N[r][j] for r in range(tau)) == 0 for j in range(tau - 1))
    ZN = [[sum(Z[i][r] * N[r][j] for r in range(tau)) for j in range(tau - 1)] for i in range(M)]
    WAN = [[sum(sum(W[i][k] * A[k][r] for k in range(K)) * N[r][j] for r in range(tau))
            for j in range(tau - 1)] for i in range(M)]
    assert ZN == WAN
    return tau - 1


# ===========================================================================
# 5. Lattice parameter checks (first-order Core-SVP heuristics)
# ===========================================================================

def chen_delta(b):
    """Root-Hermite factor of BKZ-b in Chen's asymptotic model."""
    return (((math.pi * b) ** (1.0 / b)) * b / (2.0 * math.pi * math.e)) ** (1.0 / (2.0 * (b - 1)))


def _bkz_for_delta(delta):
    if chen_delta(50) <= delta:
        return 50
    lo, hi = 50, 100000
    while lo < hi:
        mid = (lo + hi) // 2
        if chen_delta(mid) <= delta:
            hi = mid
        else:
            lo = mid + 1
    return lo


def msis_core_svp(n_sis, q, beta):
    """Euclidean MSIS with the optimal subdimension: ln delta = (ln beta)^2 / (4 n ln q).
    Returns (BKZ block size, quantum Core-SVP bits 0.265 b). Assumes enough columns."""
    if beta >= q:
        return 0, 0.0
    b = _bkz_for_delta(math.exp(math.log(beta) ** 2 / (4.0 * n_sis * math.log(q))))
    return b, 0.265 * b


def lwe_primal_core_svp(n_lwe, q, sigma):
    """Rough primal-attack estimate: ln delta = ln(q / (sqrt(2 pi e) sigma))^2 / (4 n ln q)."""
    ratio = q / (math.sqrt(2.0 * math.pi * math.e) * sigma)
    b = _bkz_for_delta(math.exp(math.log(ratio) ** 2 / (4.0 * n_lwe * math.log(q))))
    return b, 0.265 * b


def lattice_checks():
    out = []
    q64 = 2**64 - 59
    tau, B_alpha, delta_max = 17, 127, 254
    # Uniform flooding: hiding one coordinate of W A at distance 2^-128 needs a range
    # above 2^127 ||W A||_inf, which exceeds q for every K considered.
    for M, K in ((2**16, 16), (2**18, 64)):
        flood = 2**127 * B_alpha * K
        assert flood > q64
        out.append(f'flooding at K={K}: 2^{math.log2(flood):.1f} per coordinate > q = 2^64 (M={M})')
    # Overstretched MLWE: ternary blinding at rank 4 over q = 2^64 - 59.
    _, bits = lwe_primal_core_svp(4 * 256, q64, math.sqrt(2 / 3))
    assert bits < 30
    out.append(f'ternary rank-4 MLWE blinding over q = 2^64-59: about {bits:.1f} quantum bits (trap)')
    _, bits = lwe_primal_core_svp(8 * 256, q64, 2.0**22)
    assert bits >= 128
    out.append(f'rank-8 MLWE with sigma = 2^22: about {bits:.1f} quantum bits')
    # One terminal Gaussian rejection step: tail t with 2 exp(-t^2/2) = 2^-128 and
    # eta solving t/eta + 1/(2 eta^2) = 1, so the repetition rate is e.
    t = math.sqrt(2.0 * 129.0 * math.log(2.0))
    eta = (t + math.sqrt(t * t + 2.0)) / 2.0
    assert abs(t / eta + 1 / (2 * eta * eta) - 1) < 1e-12
    out.append(f'rejection: t = {t:.4f}, eta = {eta:.4f}, expected repetitions = e')
    # Direct stage-1 opening Z = W A + R over q = 2^64 - 59.
    for M, K, kappa in ((2**16, 16, 6), (2**18, 64, 7)):
        T = B_alpha * K * math.sqrt(M * tau)
        sigma = eta * T
        B_col = 1.05 * math.sqrt(M) * sigma
        beta = max(4.0 * delta_max * B_col, B_col + K * B_alpha * 2.25 * math.sqrt(M) + 2.25 * B_col)
        assert beta < q64 / 2
        b, bits = msis_core_svp(kappa * 256, q64, beta)
        assert bits >= 128
        out.append(f'stage-1 M=2^{int(math.log2(M))}, K={K}: beta = 2^{math.log2(beta):.2f} < q/2, '
                   f'kappa={kappa}, d=256: BKZ-{b}, {bits:.1f} quantum bits')
    # 32-bit tail q = 2^32 - 527, d = 64.
    q32, d_bar = 2**32 - 527, 64
    leaf = 32 * d_bar
    sigma_leaf = eta * 16.0 * math.sqrt(leaf) * 4.0
    beta_bar = 16.0 * 1.15 * math.sqrt(leaf) * sigma_leaf
    assert beta_bar < q32 / 2
    kappa_bar = 1
    while msis_core_svp(kappa_bar * d_bar, q32, beta_bar)[1] < 128.0:
        kappa_bar += 1
    b, bits = msis_core_svp(kappa_bar * d_bar, q32, beta_bar)
    out.append(f'32-bit tail: beta = 2^{math.log2(beta_bar):.2f} < q/2, kappa_bar = {kappa_bar}: '
               f'BKZ-{b}, {bits:.1f} quantum bits')
    # Leftover-hash blinding of a rank-4, d = 256 commitment over q = 2^64 - 59.
    target = 4 * 256 * math.log2(q64)
    coords = math.ceil((target + 256) / 16)
    assert coords * 16 - target >= 256
    out.append(f'LHL: {coords:,} uniform int16 blinding coordinates give statistical distance '
               f'<= 2^-{(coords * 16 - target) / 2:.0f} (needs a universal family; see README)')
    return out, dict(eta=eta, t=t, sigma_leaf=sigma_leaf, kappa_bar=kappa_bar)


def proof_size_model(p):
    """Only components determined by the parameters above. Not a proof-size claim."""
    q64_bits, q32_bits = 64, 32
    rows = [
        ('witness root u1 (kappa=4, d=256, 64-bit)', 4 * 256 * q64_bits // 8),
        ('Gram root (kappa=4, d=256, 64-bit)', 4 * 256 * q64_bits // 8),
        (f'tail root (kappa_bar={p["kappa_bar"]}, d=64, 32-bit)', p['kappa_bar'] * 64 * q32_bits // 8),
        ('20-round degree-2 sumcheck over F_{q^2}', 20 * 3 * 16),
        ('terminal leaf response (2,048 Gaussian coordinates)',
         2048 * (math.ceil(math.log2(2 * p['t'] * p['sigma_leaf'])) + 1) // 8),
    ]
    missing = ['Gram-relation Sigma proof (z_Sigma, V2/V6/V7 openings)', 'projection rows',
               'tail opening for the remaining committed columns', 'per-hop cascade data']
    return rows, missing


# ===========================================================================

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
    print(f'\n4. Single-column blinding leaves a {single_column_blinding_leak()}-dimensional exact leak (Z N = W A N)')
    out, p = lattice_checks()
    print('\n5. Lattice checks (first-order heuristics)')
    for line in out:
        print('  ', line)
    rows, missing = proof_size_model(p)
    print('\n6. Parameter-determined proof components (bytes)')
    for name, v in rows:
        print(f'   {name:58} {v:9,}')
    print(f'   {"sum of modeled components (lower bound only)":58} {sum(v for _, v in rows):9,}')
    print('   not modeled:', '; '.join(missing))
    print('\nPASS (cost model and parameter checks; no prover measurement)')


if __name__ == '__main__':
    main()
