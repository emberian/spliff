#!/usr/bin/env python3
"""64-step GLWE blind rotation with a shared CONE1 gadget and one MXU opening."""
import argparse
import struct
import sys
import time
from statistics import median
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "prover/jax-tpu"))
import tpu_mxu_prover as mx

K, WIDTH, Q, LEVELS = 64, 128, 1 << 20, 4
BIAS = 0x88888
MAGIC = b"CMUX64v1"
MODS = ((2013265921, 31), (998244353, 3))


@cache
def transform(n, p, root, inverse):
    psi = pow(root, (p - 1) // (2*n), p)
    assert pow(psi, n, p) == p-1
    if inverse:
        psi = pow(psi, -1, p)
    twist = np.array([pow(psi, j, p) for j in range(n)], np.int64)
    idx = np.arange(n)
    rev = np.zeros_like(idx)
    for i in range(mx.log2i(n)):
        rev = 2*rev + ((idx >> i) & 1)
    return twist, rev


def ntt(a, p, root, inverse=False):
    """Twisted negacyclic transform. Each butterfly stage batches all polynomials."""
    n = a.shape[-1]
    twist, rev = transform(n, p, root, inverse)
    v = a % p if inverse else (a % p) * twist % p
    v = np.ascontiguousarray(v[..., rev])
    for i in range(mx.log2i(n)):
        h = 1 << i
        blocks = v.reshape(-1, 2, h)
        lo = blocks[:, 0].copy()
        hi = blocks[:, 1] * twist[::n//h] % p
        blocks[:, 0] = (lo + hi) % p
        blocks[:, 1] = (lo - hi) % p
    return v * twist % p * pow(n, -1, p) % p if inverse else v


def product(a, b, contract=False):
    """Exact integer negacyclic products, optionally summing eight GGSW rows."""
    residues = []
    for p, root in MODS:
        v = ntt(a, p, root) * ntt(b, p, root) % p
        if contract:
            v = v.sum(axis=0)
        residues.append(ntt(v, p, root, True))
    p, q = (m[0] for m in MODS)
    x, y = residues
    z = x + p * (((y-x) * pow(p, -1, q)) % q)
    return np.where(z > p*q//2, z-p*q, z)


def fixture(n, seed):
    """No secret key or control bits enter the public file."""
    rng = np.random.default_rng(seed)
    sk = rng.integers(2, size=n)
    bits = rng.integers(2, size=K)
    mask = rng.integers(Q, size=K)
    mask[:3] = Q//(4*n), Q-1, 0
    a = rng.integers(Q, size=(1+K*8, n))
    b = product(a, sk) + rng.integers(-1, 2, size=a.shape)
    b[0] += rng.choice([-Q//8, Q//8], size=n)
    keys = np.stack((a[1:], b[1:]), axis=1).reshape(K, 8, 2, n)
    keys[:, np.arange(8), np.arange(8)//4, 0] += bits[:, None] * (16 << (4*(np.arange(8)%4)))
    return np.stack((a[0], b[0])) % Q, mask, keys % Q


def switches(mask, n):
    step = Q//(2*n)
    return (mask + step//2)//step


def execute(start, mask, keys):
    """Only the state dependency is sequential. All bits and coefficients are batched."""
    n = start.shape[-1]
    w = np.zeros((K, 2, n, WIDTH), np.uint8)
    v = np.empty_like(w)
    x = start
    for i, shift in enumerate(switches(mask, n)):
        j = np.arange(n) - shift
        rot = x[:, j % n] * (1 - 2*((j//n) & 1))
        t, d = np.divmod(rot - x, Q)
        biased = (d + BIAS) % Q
        digits = ((biased[:, None] >> (4*np.arange(1, 5)[:, None])) & 15) - 8
        raw = x + product(keys[i], digits.reshape(8, 1, n), contract=True)
        h, x = np.divmod(raw, Q)
        # |external| <= 8 rows * n * 8 * (Q-1). A signed 19-bit quotient suffices.
        mx.require(np.all((-2**18 <= h) & (h < 2**18)), "quotient")
        fields = d | ((t+2) << 20) | (x << 22) | ((h+2**18) << 42)
        w[i, ..., :61] = (fields[..., None] >> np.arange(61)) & 1
        shifts = np.arange(4, 21)
        w[i, ..., 111:] = ((d[..., None] & ((1 << shifts)-1)) + (BIAS & ((1 << shifts)-1))) >> shifts
        v[i] = w[i]
        v[i, ..., 111:] = (biased[..., None] >> (shifts-1)) & 1
    return x, w, v


@cache
def compile_cone(n):
    """Emit CONE1 and the corresponding affine maps on one coefficient.

    The 17 Carry2 rows add rounding and centering biases to bits 3..19.
    The last 16 virtual sum bits are the four offset-binary gadget digits.
    """
    # One instance per coefficient, covering both components of all
    # steps. CONE1 puts the tied wires first and then the solved carries.
    copies = K*2
    inputs, count = copies*111, copies*17
    base = 2 + inputs
    ops = base + copies*WIDTH
    header = f"CONE1 CMUX64-N{n}-Q20-B16-L4\n".encode()
    buf = bytearray(header + struct.pack("<5I", copies*WIDTH, inputs, copies*16, inputs, count))
    sums = np.arange(ops, ops+count).reshape(copies, 17)
    buf += np.arange(base, base+inputs, dtype="<u4").tobytes()
    buf += sums.astype("<u4").tobytes()
    buf += sums[:, 1:].astype("<u4").tobytes()
    mat = np.eye(WIDTH, dtype=np.int64)
    bias = np.zeros(WIDTH, np.int64)
    for i in range(17):
        bit, carry = 3+i, 111+i
        terms = [(bit, 1), (carry, -2)]
        if i:
            terms.append((carry-1, 1))
        bias[carry] = BIAS >> bit & 1
        mat[carry] = 0
        for j, scale in terms:
            mat[carry, j] = scale
    # Assemble one operation stream for all copies, including variable
    # arities. Only the 17 different carries have distinct wiring patterns.
    wires = np.arange(copies, dtype=np.uint32)
    streams = []
    for row in range(111, WIDTH):
        indices = np.flatnonzero(mat[row])
        length = len(indices) + int(bias[row])
        record = np.empty((copies, 1 + 5*length), np.uint8)
        record[:, 0] = length
        terms = record[:, 1:].view([("wire", "<u4"), ("scale", "i1")])
        reloc = np.where(indices < 111, wires[:, None]*111 + indices,
                         inputs + wires[:, None]*17 + indices - 111)
        terms["wire"][:, :len(indices)] = base + reloc
        terms["scale"][:, :len(indices)] = mat[row, indices]
        if bias[row]:
            terms[:, -1] = (1, 1)
        streams.append(record)
    buf += np.concatenate(streams, axis=1).tobytes()
    return bytes(buf), mat, bias


def serialize(start, mask, keys, output):
    return (MAGIC + struct.pack("<I", start.shape[-1]) +
            b"".join(np.asarray(a, "<u4").tobytes() for a in (start, mask, keys, output)))


def parse(data):
    mx.require(len(data) >= 12 and data[:8] == MAGIC, "public header")
    n, = struct.unpack_from("<I", data, 8)
    mx.require(n in (1024, 2048) and len(data) == 12 + 4*(4*n + K + K*16*n), "public dimensions")
    a = np.frombuffer(data, "<u4", offset=12).astype(np.int64)
    mx.require(a.max() < Q, "public residue")
    return a[:2*n].reshape(2, n), a[2*n:2*n+K], a[2*n+K:-2*n].reshape(K, 8, 2, n), a[-2*n:].reshape(2, n)


def adjoint_product(keys, powers):
    """M^T (1,r,...,r^(N-1)) from the public key alone, linear in its length."""
    n = keys.shape[-1]
    out = np.empty(keys.shape + (3,), np.uint64)
    if mx.cpu:
        mx.cpu.lib.geometric(keys.size//n, n, keys, powers, out)
    else:
        v = mx.int_dot_f(keys, powers[:-1])
        wrap = mx.f_add(powers[-1], mx.s_arr(mx.ONE))
        for i in range(n):
            out[..., i, :] = v
            v = mx.f_sub(mx.f_mul(v, powers[1]), mx.f_scale(wrap, keys[..., n-1-i].astype(np.uint64)))
    return out


HB = 14
R = (1 << HB)//mx.D


class LinearClaim:
    """Keep all 64 original step columns in the public-key equations."""
    def __init__(self, basis, weights):
        self.basis = basis
        self.weights = weights.reshape(-1, len(basis), 3)

    def products(self, c, x, real):
        # Block order: component, coefficient panel, low/high half of
        # the word. Rejoin the two halves before applying the seven bases.
        rows = c.r if real else 1
        shape = (-1, 2, K, rows, mx.D)
        w = x.reshape(shape if real else shape + (3,))
        words = w.swapaxes(0, 2)
        # [K, half, panel, row, D] -> [row, K*panel, half*D]
        words = np.moveaxis(words, (3, 1), (0, 3))
        if real:
            a = mx.mxu_contract(words.reshape(rows, -1, WIDTH), mx.f_int(self.basis.T))
        else:
            words = words.reshape(-1, WIDTH, 3)
            a = mx.int_dot_f(self.basis, words.swapaxes(0, 1)).swapaxes(0, 1)[None]
        return a, self.weights.reshape(-1, c.r, 7, 3).swapaxes(0, 1)


class Rotation:
    def __init__(self, data):
        self.data = data
        self.start, self.mask, self.keys, self.output = parse(data)
        self.n = self.start.shape[-1]
        self.cone, self.mat, self.bias = compile_cone(self.n)
        self.m0 = self.n0 = 2*self.n*WIDTH

    def cfg(self, arm="spliff"):
        return mx.Cfg("cmux64-pm60", arm, K, instances=K, hb=HB, relation=self)

    def prepare(self, tape, row, orig):
        r = tape.chal1(b"cmux.coefficient")
        u, v = tape.chal(b"cmux.step", K*4).reshape(2, K, 2, 1, 3)
        output = tape.chal(b"cmux.output", 2)
        return self.opening(row, orig, r, u, v, output)

    def opening(self, row, orig, r, u, v, output):
        n = self.n
        # Pull the Boolean cone back once, then tensor with all coefficient slots.
        lo = mx.eq_table(row[:6] + [row[HB]])
        adj = mx.int_dot_f(self.mat.T, lo)
        hi = mx.eq_table(row[6:HB] + row[HB+1:])
        uw = mx.f_mul(hi[:, None], adj).reshape(-1, R, 2, mx.D, 3).swapaxes(1, 2).reshape(-1, 3)
        constant = mx.s_mul(mx.a_s(mx.int_dot_f(self.bias, lo)), mx.a_s(mx.f_sum(orig)))

        # Batch independent step/component equations at one random polynomial point.
        # u*(d+Q*t+x-rot(x)) + v*(y+Q*h-x-M*digits) + end*(y_last-output).
        powers = [mx.ONE]
        for _ in range(n):
            powers.append(mx.s_mul(powers[-1], r))
        powers = np.asarray(powers, np.uint64)
        end = mx.f_mul(output[:, None], powers[:-1])
        left, right = mx.f_mul(u, powers[:-1]), mx.f_mul(v, powers[:-1])
        idx = np.arange(n) + switches(self.mask, n)[:, None]
        rot = mx.f_mul(u, powers[idx % n][:, None])
        rot = np.where(((idx//n) & 1)[:, None, :, None], mx.f_neg(rot), rot)
        prev = mx.f_sub(mx.f_sub(left, rot), right)
        y = mx.f_add(right, np.concatenate((prev[1:], end[None])))
        adj_key = adjoint_product(self.keys, powers)
        digit = mx.f_sum(mx.f_mul(adj_key, v[:, None]), 2).reshape(K, 2, LEVELS, n, 3)
        weights = np.concatenate((left[:, :, None], y[:, :, None], right[:, :, None], digit), 2)
        weights = np.moveaxis(weights, 2, 3)
        basis = np.zeros((7, WIDTH), np.int64)
        basis[0, :22] = 1 << np.arange(22)
        basis[1, 22:42] = 1 << np.arange(20)
        basis[2, 42:61] = Q << np.arange(19)
        radix = 1 << np.arange(4)
        basis[3:] = -(radix @ self.mat[-16:].reshape(4, 4, WIDTH))
        offsets = np.r_[-2*Q, 0, -Q*2**18, 8-self.bias[-16:].reshape(4, 4) @ radix]
        constant = mx.s_add(constant, mx.a_s(mx.int_dot_f(self.start.ravel(), prev[0].reshape(-1, 3))))
        constant = mx.s_sub(constant, mx.a_s(mx.int_dot_f(self.output.ravel(), end.reshape(-1, 3))))
        totals = mx.f_sum(weights.reshape(-1, 7, 3))
        constant = mx.s_add(constant, mx.a_s(mx.int_dot_f(offsets, totals)))
        return uw, mx.s_sub(mx.ZERO, constant), LinearClaim(basis, weights)


class RotationProver(mx.Prover):
    def trace(self, inputs):
        data, witness, rows = inputs
        def packed(x):
            x = x.reshape(K, -1, R, 2, mx.D).swapaxes(2, 3)
            bits = np.packbits(x.reshape(K, -1).T, axis=1, bitorder="little")
            return mx.jnp.asarray(np.ascontiguousarray(bits).view("<u4").reshape(self.cfg.bp, self.cfg.h, K//32))
        self.wp, self.vp = packed(witness), packed(rows)
        return np.frombuffer(data, np.uint8)


def verify(public, proof, arm="spliff"):
    relation = Rotation(public)
    cfg = relation.cfg(arm)
    return mx.verify(cfg, mx.Keys(cfg), public, proof)


def witness_bytes(w):
    by_coeff = np.moveaxis(w, 2, 0)
    inputs = by_coeff[..., :111].reshape(len(by_coeff), -1)
    carries = by_coeff[..., 111:].reshape(len(by_coeff), -1)
    return np.packbits(np.concatenate((inputs, carries), axis=1), bitorder="little").tobytes()


def load_witness(raw, relation):
    n = relation.n
    mx.require(len(raw)*8 == n*K*2*WIDTH, "witness length")
    bits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little").reshape(n, -1)
    a, b = np.split(bits, [K*2*111], axis=1)
    w = np.concatenate([x.reshape(n, K, 2, -1) for x in (a, b)], axis=-1)
    w = np.ascontiguousarray(np.moveaxis(w, 0, 2))
    # Evaluate the emitted affine rows in parallel over the entire trace.
    rows = w.copy()
    carry = w[..., 111:].astype(np.int16)
    add = w[..., 3:20] + relation.bias[111:] - 2*carry
    add[..., 1:] += carry[..., :-1]
    mx.require(np.all((add == 0) | (add == 1)), "gadget cone")
    rows[..., 111:] = add
    return w, rows


def prove(directory, n, seed, arm="spliff", trials=0):
    start, mask, keys = fixture(n, seed)
    output, w, rows = execute(start, mask, keys)
    data = serialize(start, mask, keys, output)
    relation = Rotation(data)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/"rotation.cone").write_bytes(relation.cone)
    (directory/"rotation.witness").write_bytes(witness_bytes(w))
    w, checked = load_witness((directory/"rotation.witness").read_bytes(), relation)
    mx.require(np.array_equal(rows, checked), "circuit output")
    (directory/"rotation.public").write_bytes(data)
    arms = ("spliff", "fastbool") if arm == "both" else (arm,)
    jobs = {}
    for name in arms:
        cfg = relation.cfg(name)
        pk = mx.Keys(cfg, device=True)
        jobs[name] = cfg, pk, RotationProver(cfg, pk), [], []
    for i in range(trials+1):
        for name in (arms if i % 2 == 0 else arms[::-1]):
            cfg, pk, pv, clocks, verification = jobs[name]
            proof, _, clock, attempts = mx.prove(cfg, pk, pv, (data, w, checked))
            path = directory/("rotation.proof" if name == "spliff" else "rotation.fastbool.proof")
            path.write_bytes(proof)
            start = time.perf_counter()
            verify((directory/"rotation.public").read_bytes(), path.read_bytes(), name)
            seconds = time.perf_counter()-start
            if i:
                clocks.append(clock)
                verification.append(seconds)
            print(f"N={n} arm={name} trial={i} attempts={attempts} prove={clock['total']:.3f} "
                  f"verify={seconds:.3f} bytes={len(proof)}", flush=True)
    if trials:
        for name, (_, _, _, clocks, verification) in jobs.items():
            stages = " ".join(f"{s}={median(t.get(s, 0) for t in clocks):.3f}" for s in mx.STAGES+["total"])
            print(f"N={n} {name} median {stages} verify={median(verification):.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("prove")
    create.add_argument("directory", type=Path)
    create.add_argument("--n", type=int, choices=(1024, 2048), default=1024)
    create.add_argument("--seed", type=int, default=42)
    create.add_argument("--arm", choices=("spliff", "fastbool", "both"), default="spliff")
    create.add_argument("--trials", type=int, default=0, help="additional paired warm runs")
    check = commands.add_parser("verify")
    check.add_argument("--arm", choices=("spliff", "fastbool"), default="spliff")
    check.add_argument("public", type=Path)
    check.add_argument("proof", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prove":
            mx.require(args.trials >= 0, 'negative trial count')
            prove(args.directory, args.n, args.seed, args.arm, args.trials)
        else:
            verify(args.public.read_bytes(), args.proof.read_bytes(), args.arm)
    except (mx.Reject, OSError) as error:
        print("REJECT", error, file=sys.stderr)
        return 1
    print("ACCEPT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
