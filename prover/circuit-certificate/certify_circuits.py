#!/usr/bin/env python3
"""Deterministic certificate for the per-instance affine circuits."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256, shake_256
from functools import cache
from itertools import product
import json
from math import isqrt
import os
from pathlib import Path
from struct import Struct, pack, iter_unpack, unpack_from
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
SOURCES = {
    "linux-avx512-vulkan-xdna2": ("x86_backend", "linux-avx512-vulkan-xdna2/src"),
    "cuda-tensorcore": ("cuda_backend", "cuda-tensorcore"),
}
GATES = HERE.parents[1] / "lean/PositiveConeGram/Gates.lean"
MANIFEST = HERE / "manifest.json"
LEAN = HERE.parents[1] / "lean"
BITSLICED_TEST = HERE / "test_emitted_bitsliced.cpp"


class Invalid(Exception):
    pass


def require(ok, detail):
    if not ok:
        raise Invalid(detail)


def section(text, start, end):
    require(text.count(start) == 1, f"missing or ambiguous source marker {start}")
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


def emitters():
    """Avoid SDK dependencies. Copy whole definitions, without editing their bodies."""
    gates = sha256(GATES.read_bytes()).hexdigest()
    require(gates == "8da7ffcfe29d2ab0a6532ee3dfcfd4a7947c83e88b1f8f1c812a12e123bb6e9a",
            "Gates.lean changed. Recheck the correspondence of the integer rules.")
    sources = {}
    headers = []
    for source, (namespace, directory) in SOURCES.items():
        root = HERE.parent / directory
        code = (root / "circuit.hpp").read_bytes()
        s = code.decode()
        common = (root / "common.hpp").read_text()
        # Pin the actual public bindings, constant slot, operation evaluation and
        # row lookup. CUDA records a bad output flag instead of returning early.
        verifier = (root / "verifier.hpp").read_text()
        evaluator = section(verifier,
                            "        vector<Line> mem(dag.size());", "        ok[task] = 1;")
        expected = ("e0249405eb5c872c564905010849e3bec56270bdc3cac924bcb0c331b227eecf"
                    if namespace == "cuda_backend" else
                    "fd2b69e23ffee9aa4e10cb6d709f31428bef1a0a2b40000fa5d0180ba0e27e17")
        require(sha256(evaluator.encode()).hexdigest() == expected,
                f"{source} verifier evaluator changed, review public ties")
        require('circuit(dag, s.' + ('kind' if namespace == 'cuda_backend' else 'sim') + ');'
                in verifier, f"{source} verifier circuit selection")
        if namespace == "cuda_backend":
            require("return std::find(badIO.begin(), badIO.end(), 1) != badIO.end() ? "
                    "Relation::Public : Relation::Good;" in verifier, "CUDA output rejection")
        parts = [
            section(common, "enum Kind", "extern") if namespace == "x86_backend" else "",
            section(common, "using std::array", "static void require" if namespace == "x86_backend"
                    else "constexpr u32 P[]"),
            section(common, "constexpr int L =", "inline unsigned rev8") if namespace == "cuda_backend" else "",
            section(s, '#include "common.hpp"\n', '// Independent native reference').split('\n', 1)[1],
            section(s, "struct Shape {", "struct Statement"),
            section(s, "template <class Word> struct Packed" if namespace == "x86_backend"
                    else "struct Packed {", "#if defined(__AVX512F__)" if namespace == "x86_backend"
                    else "static void trace("),
        ]
        body = '\n'.join(parts)
        headers.append("namespace " + namespace + " {\n" + body + "\n}\n")
        sources[source] = {"circuit.hpp": sha256(code).hexdigest(),
                           "compiled_sections": sha256(body.encode()).hexdigest(),
                           "verifier_evaluator": expected}
    affine = (HERE.parent / "streaming-low-ram/affine.hpp").read_text()
    transducer = section(affine, "struct Program {", "// Each register")
    headers.append("namespace streaming { using namespace x86_backend;\n" + transducer + "\n}\n")
    sources["streaming-low-ram"] = {"register_fixture": sha256(transducer.encode()).hexdigest()}

    # Compile the production solver and interpreter. The host-specific file
    # hash providers are outside the slice. Python hashes the exact bytes.
    cone = (HERE.parent / "libspliff/include/spliff/cone.hpp").read_text()
    body = (section(cone, "struct ConeOp {", "    static ConeDesc load(")
            + section(cone, "    inline void eval_64lanes(", "    // Reverse-DAG transpose")
            + "};\n")
    headers.append("namespace runtime {\n" + body + "}\n")
    sources["libspliff"] = {
        "compiled_sections": sha256(body.encode()).hexdigest(),
        "adjoint": sha256(section(cone, "    inline void adjoint_fp3_split(", "\n};").encode()).hexdigest(),
    }
    sem = HERE.parents[1] / "apps/semvm-contracts"
    builder = (sem / "builder.hpp").read_text()
    hashes = (sem / "hashes.hpp").read_text()
    body = (builder[builder.index("using Bit = int;"):]
            + section(hashes, "inline array<Word, 4> Dag::blake3_compress", "constexpr u64 keccakRC"))
    headers.append("namespace sem { using namespace runtime;\n" + body + "}\n")
    sources["semvm-contracts"] = {"compiled_sections": sha256(body.encode()).hexdigest()}
    sources["reference_checker"] = sha256(Path(__file__).read_bytes()).hexdigest()
    sources["native_checker"] = sha256((HERE / "certify_circuits.cpp").read_bytes()).hexdigest()
    sources["bitsliced_checker"] = sha256(BITSLICED_TEST.read_bytes()).hexdigest()
    sources["bitsliced_emitter"] = sha256((LEAN / "EmitCone.lean").read_bytes()).hexdigest()
    return "".join(headers), {"Gates.lean": gates, "sources_sha256": sources}


def build(work):
    headers, pins = emitters()
    (work / "emitters.hpp").write_text(headers)
    exe = work / "certify_circuits"
    env = dict(os.environ, TMPDIR=str(work), CLANG_MODULE_CACHE_PATH=str(work / "modules"))
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra",
                    "-I", str(work), str(HERE / "certify_circuits.cpp"), "-o", str(exe)],
                   check=True, cwd=work, env=env)
    return exe, pins


def reference_row(d, wire):
    """Independent reverse substitution in Python integers for CW1 spot checks."""
    weight = Counter({wire: 1})
    for j in range(wire, d.base - 1, -1):
        factor = weight.pop(j, 0)
        if factor:
            for src, scale in d.ops[j - d.base]:
                weight[src] += factor * scale
    row = bytearray()
    for column, coeff in sorted(weight.items()):
        if not coeff:
            continue
        row.extend(column.to_bytes(2, "little"))
        v = 2 * abs(coeff) - int(coeff < 0)
        while v > 127:
            v, digit = divmod(v, 128)
            row.append(128 + digit)
        row.append(v)
    return bytes(row) + bytes(2)


def boundaries(d):
    # Include the first four skip pairs for SHA and more than one round for
    # SIMON. The last output exercises deep substitution and the tie prefix.
    header = f"CW1 {d.n} {d.n} {d.inputs} {d.outputs} {d.ties}\n".encode()
    first = d.ties + 72 if d.ties else 132
    prefix = header + b"".join(reference_row(d, wire) for wire in d.rows[:first])
    suffix = (d.inputs + d.outputs - 1).to_bytes(2, "little") + reference_row(d, d.out[-1])
    return prefix, suffix


def expand(exe, source, name, raw, known, ends, export=None):
    """Bind the streamed sparse matrix to the exact program being certified."""
    h = sha256()
    size = 0
    first, last = ends
    tail = b""
    cmd = [exe, source, name, "matrix"]
    with known.open("rb") as trace, subprocess.Popen(
            cmd, stdin=trace, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        prefix = proc.stdout.read(len(raw))
        start = proc.stdout.read(len(first))
        h.update(start)
        size += len(start)
        if export:
            export.write(start)
        while chunk := proc.stdout.read(1024 * 1024):
            h.update(chunk)
            size += len(chunk)
            tail = chunk[-len(last):] if len(chunk) >= len(last) else (tail + chunk)[-len(last):]
            if export:
                export.write(chunk)
        stats = proc.stderr.read().decode()
        require(proc.wait() == 0, f"{source} {name} expansion failed: {stats}")
        require(prefix == raw, "DAG changed before expansion")
        require((start, tail) == ends, "CW1 disagrees with Python reverse substitution")
    keys = "L_nnz B_nnz c_nnz tie_lhs_nnz diag_1 diag_neg2 diag_neg4 max_abs_bits"
    return dict(zip(keys.split(), map(int, stats.split()), strict=True),
                sha256=h.hexdigest(), bytes=size)


@dataclass
class Program:
    n: int
    inputs: int
    outputs: int
    wbase: int
    base: int
    ties: int
    rows: list[int]
    out: list[int]
    ops: list[tuple[tuple[int, int], ...]]

    @classmethod
    def parse(cls, raw):
        head, rows, out, *ops = raw.splitlines()
        n, p, q, wb, base, count, ties = map(int, head.split())
        require((wb, base) == (p + 2, p + 2 + n), "wire layout")
        rows, out = list(map(int, rows.split())), list(map(int, out.split()))
        require((len(rows), len(out), len(ops)) == (n, q, count), "incomplete DAG")
        terms = []
        for i, line in enumerate(ops):
            numbers = iter(map(int, line.split()))
            op = tuple(zip(numbers, numbers, strict=True))
            require(1 <= len(op) <= 9 and all(0 < x < base + i for x, _ in op),
                    f"non-topological operation {i}")
            terms.append(op)
        return cls(n, p, q, wb, base, ties, rows, out, terms)


def cone_header(name, d, count):
    name = "rv64im_mul_add_xor" if name == "rv64im" else name
    encoded = bytearray(f"CONE1 {name}\n".encode())
    encoded.extend(pack("<5I", d.n, d.inputs, d.outputs, d.ties, count))
    for wires in (d.rows, d.out):
        encoded.extend(pack(f"<{len(wires)}I", *wires))
    return encoded


def encode_cone(name, d):
    """Re-encode the verified graph in EmitCone.lean order, including every signed term."""
    encoded = cone_header(name, d, len(d.ops))
    for op in d.ops:
        encoded.append(len(op))
        for src, scale in op:
            encoded.extend(pack("<Ib", src, scale))
    return bytes(encoded)


def check_cone(name, d, raw):
    require(encode_cone(name, d) == raw, f"{name} CONE1 descriptor disagrees with DAG")
    return sha256(raw).hexdigest()


def round_constants():
    """FIPS 180-4 §4.2.2, floor(cbrt(p * 2^96)) modulo 2^32."""
    primes = []
    p = 2
    while len(primes) < 64:
        if all(p % q for q in primes if q <= isqrt(p)):
            primes.append(p)
            lo, hi = 0, 1 << 36
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if mid**3 <= p << 96:
                    lo = mid
                else:
                    hi = mid
            require(lo**3 <= p << 96 < (lo + 1)**3, "cube root")
            yield lo & 0xffffffff
        p += 1


def simon_keys():
    """Designers' implementation guide §4, including the two final z bits."""
    mask = (1 << 64) - 1
    keys = [int.from_bytes(bytes(range(i, i + 8)), "little") for i in (0, 8)]
    z = 0x7369f885192c0ef5 | (1 << 64)
    for i in range(66):
        x = keys[-1]
        r3 = (x >> 3) | ((x & 7) << 61)
        r4 = (r3 >> 1) | ((r3 & 1) << 63)
        keys.append(keys[-2] ^ r3 ^ r4 ^ (mask - 3) ^ ((z >> i) & 1))
    return keys


def ror(word, n):
    # Words are lists of wire IDs in increasing order of bit significance.
    return word[n:] + word[:n]


def bits(words, width):
    return [(x >> j) & 1 for x in words for j in range(width)]


@cache
def gate_table(arity):
    # Constants simply restrict the domain. Check the entire domain once
    # per rule, including the initial carry position.
    table = {}
    for inputs in product((0, 1), repeat=arity):
        s = sum(inputs)
        solutions = [((s - u) // 2, u) for u in (0, 1) if (s - u) % 2 == 0]
        a, b = inputs[:2]
        c = inputs[2] if arity == 3 else 0
        ref = ((a & b) ^ (a & c) ^ (b & c), a ^ b ^ c)
        require(solutions == [ref], "carry rule")
        table[inputs] = ref
    return table


@cache
def skip_table():
    for inputs in product((0, 1), repeat=7):
        s = sum(inputs)
        solutions = [(l, (s - u - 2*l) // 4, u) for l, u in product((0, 1), repeat=2)
                     if (s - u - 2*l) % 4 == 0]
        require(solutions == [((s >> 1) & 1, s >> 2, s & 1)], "skip rule")


@cache
def check_simon_bit(k):
    land, parity = gate_table(2), gate_table(3)
    for a, b, c, u in product((0, 1), repeat=4):
        v = parity[u, land[a, b][0], c][1]
        require((1-v if k else v) == ((a & b) ^ u ^ c ^ k), "SIMON composition")


class Proof:
    """Consume the unlabelled operations and rows in reference-equation order."""

    def __init__(self, dag):
        self.d = dag
        self.row = self.op = 0
        self.where = "input"
        self.proven = set(range(dag.wbase))  # zero, one, public input bits
        self.rules = Counter()
        self.slices = Counter()
        self.cases = Counter()
        self.word_adds = Counter()
        self.diag = Counter()
        self.complements = 0
        self.two_term = 0

    def fail(self, what):
        raise Invalid(f"{self.where}, row {self.row}, op {self.op}: {what}")

    def check_bits(self, ids):
        for x in ids:
            if x not in self.proven:
                self.fail(f"wire {x} has no prior Boolean derivation")

    def match(self, terms):
        # No hidden reassociation, zero-source terms are elided by Dag::emit.
        expected = tuple((x, k) for x, k in terms if x != 0)
        if self.op >= len(self.d.ops) or self.d.ops[self.op] != expected:
            self.fail(f"expected {expected}, got {self.d.ops[self.op:self.op+1]}")
        y = self.d.base + self.op
        self.op += 1
        return y

    def bind(self, ids, rule, diagonal):
        if self.d.rows[self.row:self.row + len(ids)] != ids:
            self.fail(f"expected {rule} rows {ids}")
        self.row += len(ids)
        self.rules[rule] += 1
        self.diag.update(diagonal)

    def record(self, label, arity):
        self.slices[label] += 1
        self.cases[label] += 1 << arity

    def neg(self, x):
        self.check_bits([x])
        y = self.match([(1, 1), (x, -1)])
        self.proven.add(y)
        self.complements += 1
        return y

    def gate(self, label, *args):
        """Check the AND or full-adder iff, with z ranging over all integers."""
        self.check_bits(args)
        arity = len(args)
        require(arity in (2, 3), "gate arity")
        z = self.d.wbase + self.row
        y = self.match([(x, 1) for x in args] + [(z, -2)])
        self.bind([y], "and" if arity == 2 else "full_adder", [-2])
        self.two_term += args.count(0) == arity - 2
        table = gate_table(arity)
        self.record(label, arity)
        self.proven.update((z, y))
        return z, y, table

    def skip(self, label, args):
        self.check_bits(args)
        require(len(args) == 7, "skip fan-in")
        low = self.d.wbase + self.row
        high = low + 1
        y = self.match([(x, 1) for x in args] + [(low, -2), (high, -4)])
        self.bind([low, y], "skip_pair", [1, -4])
        skip_table()
        self.record(label, 7)
        self.proven.update((low, high, y))
        return low, high, y

    def choose(self, e, f, g):
        p, _, left = self.gate("Ch.AND", e, f)
        t, _, right = self.gate("Ch.AND", self.neg(e), g)
        self.check_bits([p, t])
        y = self.match([(p, 1), (t, 1)])
        # Addition is Boolean ONLY after checking the shared selector.
        for a, b, c in product((0, 1), repeat=3):
            x1, x2 = left[a, b][0], right[1-a, c][0]
            if x1*x2 or x1 + x2 != (b if a else c):
                self.fail("Ch disjointness or mux")
        self.record("Ch.composed", 3)
        self.proven.add(y)
        return y

    def sigma(self, label, word, a, b, c, shift=False):
        last = word[c:] + [0]*c if shift else ror(word, c)
        return [self.gate(label, *args)[1]
                for args in zip(ror(word, a), ror(word, b), last, strict=True)]

    def add(self, label, *words):
        """Check the slice equations and their weighted sum modulo 2^32."""
        require(len(words) in (2, 4, 5) and all(len(w) == 32 for w in words), "add shape")
        out, low, high = [], [], []
        for i, operands in enumerate(zip(*words, strict=True)):
            carry = low[i-1] if i else 0
            if len(words) == 2:
                l, y, _ = self.gate(label, *operands, carry)
            else:
                skip = high[i-2] if i >= 2 else 0
                padded = operands if len(words) == 5 else (*operands, 0)
                l, h, y = self.skip(label, (*padded, carry, skip))
                high.append(h)
            low.append(l)
            out.append(y)
        self.check_add(label, words, out)
        return out

    def check_add(self, label, words, out):
        residual = Counter()
        for i, y in enumerate(out):
            # Sum 2^i * (actual RHS_i - y_i), subtract the reference
            # (sum(words) - out). Every internal carry must cancel.
            for x, coeff in self.d.ops[y - self.d.base]:
                residual[x] += coeff << i
            residual[y] -= 1 << i
        for i in range(32):
            for word in words:
                residual[word[i]] -= 1 << i
            residual[out[i]] += 1 << i
        if any(x and coeff % (1 << 32) for x, coeff in residual.items()):
            self.fail(f"{label} residual after weighting")
        self.word_adds[label] += 1

    def sha256(self):
        d = self.d
        require((d.n, d.inputs, d.outputs, d.ties) == (27648, 768, 256, 768), "SHA layout/ties")
        return self.sha_body()

    def sha_body(self):
        d = self.d
        ins = []
        for j in range(d.inputs):
            x = d.wbase + j
            self.bind([x], "inputBit", [1])
            self.proven.add(x)
            ins.append(x)  # verifier equality W[j] = P[j]
        words = [ins[i:i+32] for i in range(0, 768, 32)]
        iv, w = words[:8], words[8:]
        for t in range(16, 64):
            self.where = f"W[{t}]"
            s0 = self.sigma("sigma0", w[t-15], 7, 18, 3, True)
            s1 = self.sigma("sigma1", w[t-2], 17, 19, 10, True)
            w.append(self.add("schedule", w[t-16], s0, w[t-7], s1))
        state = iv
        ks = list(round_constants())
        require(len(ks) == 64, "round constant count")
        for t, k in enumerate(ks):
            self.where = f"SHA round {t}"
            a, b, c, d0, e, f, g, h = state
            s1 = self.sigma("Sigma1", e, 6, 11, 25)
            ch = [self.choose(*args) for args in zip(e, f, g, strict=True)]
            new_a, new_e = self.sha_update(a, b, c, d0, h, s1, ch, w[t], bits([k], 32))
            state = [new_a, a, b, c, new_e, e, f, g]
        self.where = "feed-forward"
        return [x for v, init in zip(state, iv, strict=True)
                for x in self.add("feed_forward", v, init)]

    def sha_update(self, a, b, c, d, h, s1, ch, w, k):
        t1 = self.add("T1", h, s1, ch, w, k)
        s0 = self.sigma("Sigma0", a, 2, 13, 22)
        maj = [self.gate("Maj", *args)[0] for args in zip(a, b, c, strict=True)]
        t2 = self.add("T2", s0, maj)
        new_e = self.add("d+T1", d, t1)
        return self.add("T1+T2", t1, t2), new_e

    def blake3(self):
        """One full 64-byte BLAKE3 root block, counter 0, flags START|END|ROOT."""
        d = self.d
        require((d.n, d.inputs, d.outputs, d.ties) == (18944, 768, 256, 768), "BLAKE3 layout/ties")
        return self.blake_body()

    def blake_add(self, a, b, m):
        ab = self.add("a+b", a, b)
        return self.add("a+b+m", ab, m)

    def xor_rotate(self, a, b, rotation):
        return ror([self.gate("BLAKE3.XOR", x, y)[1]
                    for x, y in zip(a, b, strict=True)], rotation)

    def blake_body(self):
        d = self.d
        words = []
        for j in range(d.inputs):
            x = d.wbase + j
            self.bind([x], "inputBit", [1])
            self.proven.add(x)
            if j % 32 == 0:
                words.append([])
            words[-1].append(x)
        state = words[:8] + [bits([x], 32) for x in
                             (0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0, 0, 64, 11)]
        msg = words[8:]
        perm = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)

        for rnd in range(7):
            for i, (a, b, c, h) in enumerate((
                    (0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
                    (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14))):
                self.where = f"BLAKE3 round {rnd} G[{i}]"
                for j, (r1, r2) in enumerate(((16, 12), (8, 7))):
                    state[a] = self.blake_add(state[a], state[b], msg[2*i + j])
                    state[h] = self.xor_rotate(state[h], state[a], r1)
                    state[c] = self.add("c+d", state[c], state[h])
                    state[b] = self.xor_rotate(state[b], state[c], r2)
            msg = [msg[j] for j in perm]
        self.where = "BLAKE3 feed-forward"
        return [x for i in range(8) for x in self.xor_rotate(state[i], state[8+i], 0)]

    def simon(self):
        d = self.d
        require((d.n, d.inputs, d.outputs, d.ties) == (8704, 128, 128, 0), "SIMON layout/ties")
        x, y = list(range(2, 66)), list(range(66, 130))
        keys = simon_keys()
        require(len(keys) == 68, "SIMON key count")
        for t, key in enumerate(keys):
            self.where = f"SIMON round {t}"
            new_x = []
            for x1, x8, x2, yi, k in zip(ror(x, -1), ror(x, -8), ror(x, -2), y,
                                         bits([key], 64), strict=True):
                p, _, _ = self.gate("SIMON.AND", x1, x8)
                _, q, _ = self.gate("SIMON.XOR", yi, p, x2)
                new_x.append(self.neg(q) if k else q)
                check_simon_bit(k)
                self.record("SIMON.composed", 4)
            x, y = new_x, x
        return x + y

    def rv64im(self):
        d = self.d
        require((d.n, d.inputs, d.outputs, d.ties) == (4416, 192, 64, 192), "RV64IM layout/ties")
        for j in range(192):
            self.bind([d.wbase + j], "inputBit", [1])
            self.proven.add(d.wbase + j)
        x, y, acc = [list(range(start, start + 64)) for start in range(d.wbase, d.wbase + 192, 64)]
        for i in range(64):
            self.where = f"RV64IM product row {i}"
            carry = 0
            for j in range(i, 64):
                term = self.gate("MUL", x[j-i], y[i])[0]
                carry, acc[j], _ = self.gate("ADD", acc[j], term, carry)
        self.where = "RV64IM output"
        return [self.gate("XOR", a, b)[1] for a, b in zip(acc, y, strict=True)]

    def verify(self, name):
        d = self.d
        checks = {"sha256": self.sha256, "simon": self.simon, "blake3": self.blake3, "rv64im": self.rv64im}
        require(name in checks, "unknown circuit")
        expected = checks[name]()
        self.check_bits(d.out)
        if d.out != expected:
            self.fail("public output wiring")
        if self.row != d.n or self.op != len(d.ops):
            self.fail("unconsumed rows or operations")
        if self.proven != set(range(d.base + len(d.ops))):
            self.fail("incomplete Boolean provenance")
        require(sum(self.diag.values()) == d.n, "pivot count")
        return {
            "rows": self.row, "witness_bits": d.n, "inputs": d.inputs, "outputs": d.outputs,
            "input_ties": d.ties, "ops": self.op, "rules": dict(self.rules),
            "complements": self.complements, "two_nonzero_operands": self.two_term,
            "word_additions": dict(self.word_adds), "slice_counts": dict(self.slices),
            "truth_assignments": dict(self.cases), "total_assignments": sum(self.cases.values()),
            "det_sign": (-1)**(self.diag[-2] + self.diag[-4]),
            "det_exponent_2": self.diag[-2] + 2*self.diag[-4],
            "untied_solution_count_exponent_2": self.rules["inputBit"],
        }


def trace(d, public, witness=None):
    """Concrete check on the original ops. A supplied witness is only replayed."""
    make = witness is None
    if make:
        witness = public[:d.ties] + [0]*(d.n - d.ties)
    require(len(public) == d.inputs and len(witness) == d.n, "trace size")
    mem = [0, 1] + public + witness
    for op in d.ops:
        x, scale = op[-1]
        if make and scale == -4:
            s = sum(k * mem[j] for j, k in op[:-2])
            mem[op[-2][0]] = (s >> 1) & 1
            mem[x] = s >> 2
        elif make and scale == -2:
            mem[x] = sum(k * mem[j] for j, k in op[:-1]) >> 1
        mem.append(sum(k * mem[j] for j, k in op))
    require(set(mem) <= {0, 1}, "non-Boolean trace")
    return mem[d.wbase:d.base], [mem[i] for i in d.rows], [mem[i] for i in d.out]


def known_answers(d, name, path):
    if name == "sha256":
        def sha_case(message):
            iv = bytes.fromhex("6a09e667bb67ae853c6ef372a54ff53a510e527f9b05688c1f83d9ab5be0cd19")
            block = message + b'\x80' + bytes(55 - len(message)) + (len(message)*8).to_bytes(8, "big")

            def split(b):
                return bits([int.from_bytes(b[i:i+4], "big") for i in range(0, len(b), 4)], 32)

            p = split(iv + block)
            w, v, out = trace(d, p)
            require(w[:d.ties] == p and out == split(sha256(message).digest()), "SHA KAT")
            return p, w, v, out

        public, w, v, out = sha_case(b'abc')
        _, other, other_v, other_out = sha_case(b'')
        # Two distinct integer witnesses satisfy the bare cone at the SAME P.
        require(w != other and other[:d.ties] != public, "input counterexample")
        require(trace(d, public, other) == (other, other_v, other_out), "untied replay")
    elif name == "blake3":
        iv = (0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19)
        public = bits(iv, 32) + bits(range(64), 8)
        w, v, out = trace(d, public)
        digest = bytes.fromhex("4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98")
        require(out == bits(digest, 8), "BLAKE3 KAT")
    elif name == "rv64im":
        x, y, z = 0xffffffffffffffff, 0x123456789abcdef, 0x7777777777777777
        public = bits([x, y, z], 64)
        w, v, out = trace(d, public)
        require(out == bits([(x*y+z) ^ y], 64), "RV64IM KAT")
    else:
        public = bits([0x6373656420737265, 0x6c6c657661727420], 64)
        w, v, out = trace(d, public)
        require(out == bits([0x49681b1e1e54fe3f, 0x65aa832af84e0bbc], 64), "SIMON KAT")
    path.write_text(''.join(''.join(map(str, part)) + '\n' for part in (public + out, w, v)))
    return public, out


CIRCUITS = ("sha256", "simon", "rv64im", "blake3")
DESCRIPTORS = {"sha256": "sha256.cone", "simon": "simon128.cone",
               "rv64im": "rv64im.cone", "blake3": "blake3.cone"}


def variants(name):
    if name == "rv64im":
        return ["libspliff"]
    if name == "blake3":
        return ["cuda-tensorcore"]
    return [*SOURCES, "streaming-low-ram"] + (["cuda-tensorcore_sha64"] if name == "sha256" else [])


def packed_input(name, count):
    # Independent bit planes. BLAKE3 has a fixed IV in the SemVM region.
    raw = shake_256(("packed/" + name).encode()).digest(count * 8)
    if name == "blake3":
        iv = (0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19)
        raw = b"".join(bytes([bit * 255]) * 8 for bit in bits(iv, 32)) + raw[256*8:]
    return raw


def packed_trace(name, data):
    """Replay the compact signed row operator on 64 inputs with Boolean gates."""
    key = "rv64im_mul_add_xor" if name == "rv64im" else name
    header = f"CONE1 {key}\n".encode()
    require(data.startswith(header), f"{name} header")
    n, p, q, ties, count = unpack_from("<5I", data, len(header))
    off = len(header) + 20
    rows = unpack_from(f"<{n+q}I", data, off)
    off += 4 * len(rows)
    raw = packed_input(name, p)
    inputs = unpack_from(f"<{p}Q", raw)
    ones = (1 << 64) - 1
    mem = [0, ones, *inputs, *inputs[:ties]] + [0] * (n - ties)
    wb = 2 + p
    two = Struct("<IbIbIb").unpack_from
    three = Struct("<IbIbIbIb").unpack_from
    for _ in range(count):
        arity = data[off]
        off += 1
        # Two inputs plus carry, or a full adder, account for most rows.
        if arity == 3 or arity == 4:
            if arity == 3:
                a, ka, b, kb, z, k = two(data, off)
                c, kc = 0, 1
            else:
                a, ka, b, kb, c, kc, z, k = three(data, off)
            if k == -2:
                require(ka == kb == kc == 1, "unit coefficient")
                x, y, carry = mem[a], mem[b], mem[c]
                mem[z] = (x & y) | ((x ^ y) & carry)
                mem.append(x ^ y ^ carry)
                off += arity * 5
                continue
        end = off + arity * 5
        terms = list(iter_unpack("<Ib", data[off:end]))
        off = end
        last, scale = terms[-1]
        # Pure linear NOT and disjoint Ch sum.
        if scale == -1:
            require(terms[0] == (1, 1) and arity == 2, "NOT")
            mem.append(ones ^ mem[last])
            continue
        if scale == 1:
            a, b = mem[terms[0][0]], mem[last]
            require(not a & b and arity == 2, "disjoint sum")
            mem.append(a | b)
            continue
        skip = scale == -4
        low = terms[-2][0] if skip else last
        lo = hi = top = 0
        for src, k in terms[:-2 if skip else -1]:
            require(k == 1, "unit coefficient")
            x = mem[src]
            carry = lo & x
            lo ^= x
            top ^= hi & carry
            hi ^= carry
        mem[low] = hi
        if skip:
            mem[last] = top
        else:
            require(scale == -2 and not top, "carry")
        mem.append(lo)
    require(off == len(data), "trailing bytes")
    planes = mem[wb:wb+n] + [mem[i] for i in rows[:n]] + list(inputs) + [mem[i] for i in rows[n:]]
    return raw, pack(f"<{len(planes)}Q", *planes)


def native_traces(exe, circuits):
    """One process, one framed input per operator, fixed size W/V/I/O replies."""
    request = bytearray()
    lengths = {}
    for name, (data, inputs) in circuits.items():
        n, p, q = unpack_from("<3I", data, data.index(b"\n") + 1)
        require(len(inputs) == 8 * p, "input planes")
        lengths[name] = 8 * (2 * n + p + q)
        request.extend(pack("<I", len(data)))
        request.extend(data)
        request.extend(inputs)
    actual = subprocess.check_output([exe, "packed", *circuits], input=request)
    require(len(actual) == sum(lengths.values()), "native trace length")
    traces = {}
    offset = 0
    for name, length in lengths.items():
        traces[name] = memoryview(actual)[offset:offset+length]
        offset += length
    return traces


def certify(exe, work, name, export, expand_matrix=True):
    sources = variants(name)
    reference = sources[0]
    programs = {s: subprocess.check_output([exe, s, name, "dag"]) for s in sources}
    raw = programs[reference]
    for source, program in programs.items():
        require(raw == program, f"{name} program differs in {source}")
    d = Program.parse(raw)
    proof = Proof(d)
    result = proof.verify(name)
    filename = DESCRIPTORS[name]
    data = (HERE.parent / "cones" / filename).read_bytes()
    cone = {filename: check_cone(name, d, data)}
    known = work / (name + ".trace")
    known_answers(d, name, known)
    inputs, expected = packed_trace(name, data)
    actual = native_traces(exe, {name: (data, inputs)})[name]
    require(actual == expected, f"{name} packed trace mismatch")
    print(f"{name}: {d.n:,} rows, {result['total_assignments']:,} assignments, "
          f"{len(sources)} DAG source(s), packed planes and known answers passed", flush=True)
    if export:
        (export / (name + ".dag")).write_bytes(raw)
    dag_digest = sha256(raw).hexdigest()
    fields = {"dag_sha256": dag_digest, "packed_sha256": sha256(actual).hexdigest(),
              "dag_sha256_by_source": {k: sha256(v).hexdigest() for k, v in programs.items()},
              "compact_sha256": sha256(data).hexdigest(), "cone_sha256": cone, "proof": result}
    if expand_matrix:
        # Equality of every source byte was checked above. Substitution is
        # deterministic, so expand the common program only once.
        with ((export / (name + ".cw1")).open("xb") if export else nullcontext()) as stream:
            matrix = expand(exe, reference, name, raw, known, boundaries(d), stream)
        require(matrix["bytes"] > 0 and matrix["L_nnz"] >= d.n, "empty expansion")
        require((matrix["diag_1"], matrix["diag_neg2"], matrix["diag_neg4"]) ==
                (proof.diag[1], proof.diag[-2], proof.diag[-4]), "diagonal mismatch")
        if name == "sha256":
            require(matrix["B_nnz"] == 0, "unexpected SHA public coefficient")
        fields.update(operator=matrix, operator_sha256_by_source=dict.fromkeys(sources, matrix["sha256"]))
    return fields


def check_manifest(expected, actual, key="manifest"):
    if isinstance(expected, dict) and isinstance(actual, dict):
        require(expected.keys() == actual.keys(),
                f"{key} fields changed: {sorted(expected.keys() ^ actual.keys())}")
        for name in expected:
            check_manifest(expected[name], actual[name], f"{key}.{name}")
    else:
        require(type(expected) is type(actual) and expected == actual,
                f"{key} mismatch: expected {expected!r}, got {actual!r}")


class Reference(Proof):
    """Lower the reference equations directly into CONE1 for fast replay.

    Issuance separately checks integer identities and Boolean provenance on
    the native DAG. Here we need just the ordered edges, rows and ties.
    """
    pair = Struct("<BIbIb").pack
    binary = Struct("<BIbIbIb").pack
    ternary = Struct("<BIbIbIbIb").pack

    def __init__(self, d):
        super().__init__(d)
        self.body = bytearray()

    def bind(self, ids, rule, diagonal):
        self.d.rows.extend(ids)
        self.row += len(ids)

    def neg(self, x):
        self.body.extend(self.pair(2, 1, 1, x, -1))
        self.op += 1
        return self.d.base + self.op - 1

    def gate(self, label, a, b, c=0):
        z = self.d.wbase + self.row
        y = self.d.base + self.op
        if a and b and c:
            self.body.extend(self.ternary(4, a, 1, b, 1, c, 1, z, -2))
        elif a and b:
            self.body.extend(self.binary(3, a, 1, b, 1, z, -2))
        else:
            self.emit_terms((a, b, c), z)
        self.d.rows.append(y)
        self.row += 1
        self.op += 1
        return z, y, None

    def emit_terms(self, args, low, high=None):
        terms = [pack("<Ib", x, 1) for x in args if x]
        terms.append(pack("<Ib", low, -2))
        if high is not None:
            terms.append(pack("<Ib", high, -4))
        self.body.append(len(terms))
        self.body.extend(b"".join(terms))

    def skip(self, label, args):
        low = self.d.wbase + self.row
        y = self.d.base + self.op
        self.emit_terms(args, low, low + 1)
        self.d.rows.extend((low, y))
        self.row += 2
        self.op += 1
        return low, low + 1, y

    def choose(self, e, f, g):
        p = self.gate("Ch.AND", e, f)[0]
        t = self.gate("Ch.AND", self.neg(e), g)[0]
        self.body.extend(self.pair(2, p, 1, t, 1))
        self.op += 1
        return self.d.base + self.op - 1

    def check_add(self, label, words, out):
        pass  # Proof.check_add consumes the native DAG at issuance.


class WeightedReference(Reference):
    """Independently lower the optional Lean descriptors.

    A group of n rows encodes an (n+1)-bit total. Only its exported bits
    have planes. The signed affine temporaries inside the group do not.
    """

    def __init__(self, d, planes):
        super().__init__(d)
        self.planes = {0: 0, 1: (1 << 64) - 1}
        self.planes.update(enumerate(planes, d.wbase))

    def weighted(self, words, n):
        z = self.d.wbase + self.row
        y = 0
        for i in reversed(range(n)):
            terms = ([(y, 2)] if y else []) + [(z + i, -2)]
            terms.extend((word[i], 1) for word in words if i < len(word) and word[i])
            require(len(terms) <= 9, "weighted arity")
            self.body.append(len(terms))
            for term in terms:
                self.body.extend(pack("<Ib", *term))
            y = self.d.base + self.op
            self.op += 1
        ids = [y, *range(z, z + n)]
        self.d.rows.extend(ids[1:-1] + [y])
        self.row += n

        # Use ordinary ripple addition on 64 lanes as an independent
        # computation of the unique exported bits of this weighted group.
        total = [0] * (n + 1)
        for word in words:
            carry = 0
            for i, a in enumerate(total):
                b = self.planes[word[i]] if i < len(word) else 0
                total[i] = a ^ b ^ carry
                carry = (a & b) | ((a ^ b) & carry)
            require(not carry, "weighted overflow")
        self.planes.update(zip(ids, total, strict=True))
        return ids

    def gate(self, label, a, b, c=0):
        unit, high = self.weighted(([a], [b], [c]), 1)
        return high, unit, None

    def add(self, label, *words):
        n = 31 + (len(words) - 1).bit_length()
        return self.weighted(words, n)[:32]

    def choose(self, e, f, g):
        eq = self.gate("XNOR", e, f, 1)[1]
        return self.gate("Maj", f, g, eq)[0]

    def sha_update(self, a, b, c, d, h, s1, ch, w, k):
        s0 = self.sigma("Sigma0", a, 2, 13, 22)
        maj = [self.gate("Maj", *args)[0] for args in zip(a, b, c, strict=True)]
        common = (h, s1, ch, k, w)
        return self.add("new_a", *common, s0, maj), self.add("new_e", d, *common)

    def blake_add(self, a, b, m):
        return self.add("a+b+m", a, b, m)

    def xor_rotate(self, a, b, rotation):
        return [self.gate("BLAKE3.XOR", x, y)[1]
                for x, y in zip(ror(a, rotation), ror(b, rotation), strict=True)]


def check_compact(directory):
    """Check separate compact files against equations and the issued output planes."""
    for name, n in (("sha256", 20272), ("blake3", 15472)):
        native = (HERE.parent / "cones" / DESCRIPTORS[name]).read_bytes()
        raw, trace_bytes = packed_trace(name, native)
        d = Program(n, 768, 256, 770, 770 + n, 768, [], [], [])
        ref = WeightedReference(d, unpack_from("<768Q", raw))
        d.out = ref.sha_body() if name == "sha256" else ref.blake_body()
        require(ref.row == len(d.rows) == n and len(d.out) == d.outputs, "weighted dimensions")
        key = name + "-compact"
        data = (directory / (key + ".cone")).read_bytes()
        require(cone_header(key, d, ref.op) + ref.body == data, f"{key} differs from equations")
        outputs = pack("<256Q", *(ref.planes[i] for i in d.out))
        require(outputs == trace_bytes[-len(outputs):], f"{key} output mismatch")
        print(f"PASS  {key} ordered descriptor, {n:,} rows and 64 output lanes")


def test_bitsliced(directory, expected, flags):
    """Authenticate the pins actually compiled into the C++ evaluation functions."""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "check"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra",
                        *flags, "-I", directory, BITSLICED_TEST, "-o", exe], check=True)
        report = subprocess.check_output([exe, directory], text=True)
    pins = {}
    for line in report.splitlines():
        if line.startswith("PIN "):
            _, filename, digest = line.split()
            require(filename not in pins, f"duplicate kernel pin {filename}")
            pins[filename] = digest
    check_manifest({name: sha256((directory / name).read_bytes()).hexdigest()
                    for name in expected}, pins, "kernel pins")
    for line in report.splitlines():
        if not line.startswith("PIN "):
            print(line, flush=True)


def check_bitsliced():
    """Generate from the Lean builders into private, separate include directories."""
    for compact in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp).resolve()
            mode = ["--compact"] if compact else []
            subprocess.run(["lake", "exe", "emit-cone", *mode, "--emit-bitsliced", directory],
                           cwd=LEAN, check=True)
            if compact:
                check_compact(directory)
            expected = []
            for name, filename in DESCRIPTORS.items():
                if compact and name in ("sha256", "blake3"):
                    filename = name + "-compact.cone"
                else:
                    require((directory / filename).read_bytes() ==
                            (HERE.parent / "cones" / filename).read_bytes(), f"stale {filename}")
                expected.append(filename)
            test_bitsliced(directory, expected, ["-DTEST_COMPACT"] if compact else [])


def check_osaka(directory):
    issued = HERE.parents[1] / "apps/evm-block/emitted"
    tables = json.loads((issued / "manifest.json").read_text())["tables"]
    names = {table["name"] for table in tables}
    require(len(names) == len(tables) == 19, "Osaka table count")
    expected = [name + ext for name in names for ext in (".cone", ".zmeta")]
    for filename in expected:
        require((issued / filename).read_bytes() == (directory / filename).read_bytes(),
                f"Osaka descriptor differs: {filename}")
    test_bitsliced(directory, expected, ["-DTEST_ZKEVM"])


def reference_cone(name):
    n, p, q, ties = {"sha256": (27648, 768, 256, 768), "simon": (8704, 128, 128, 0),
                     "rv64im": (4416, 192, 64, 192), "blake3": (18944, 768, 256, 768)}[name]
    d = Program(n, p, q, p + 2, p + 2 + n, ties, [], [], [])
    proof = Reference(d)
    d.out = getattr(proof, name)()
    require(len(d.rows) == n and len(d.out) == q, "reference shape")
    return cone_header(name, d, proof.op) + proof.body


def evidence_digest(manifest):
    """Detect stale edits to the issued statistics as well as the replayed fields."""
    fields = {k: v for k, v in manifest.items() if k != "evidence_sha256"}
    return sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def live_checker(directory, pins):
    """Cache only the executable, keyed by all checked source sections."""
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / ("packed-" + evidence_digest(pins))
    if not exe.is_file():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            compiled, actual = build(Path(tmp).resolve())
            check_manifest(pins, actual, "build inputs")
            compiled.replace(exe)
    return exe


def replay(manifest, live=None):
    """Verify a previously issued native certificate, including its source pins."""
    _, pins = emitters()
    check_manifest(set(manifest), {*pins, "format", "evidence_sha256", *CIRCUITS})
    check_manifest("CW1", manifest["format"])
    for key, value in pins.items():
        check_manifest(manifest[key], value, key)
    exe = live_checker(live, pins) if live else None
    requests = {}
    traces = {}
    for name in CIRCUITS:
        cert = manifest[name]
        filename = DESCRIPTORS[name]
        data = (HERE.parent / "cones" / filename).read_bytes()
        # Live mode compares the ordered native graphs in C++.
        if not exe:
            require(data == reference_cone(name), f"{filename} disagrees with reference equations")
        check_manifest(cert["cone_sha256"], {filename: sha256(data).hexdigest()})
        check_manifest(cert["compact_sha256"], sha256(data).hexdigest(), name + ".compact")
        check_manifest(cert["dag_sha256_by_source"], dict.fromkeys(variants(name), cert["dag_sha256"]))
        check_manifest(cert["operator_sha256_by_source"],
                       dict.fromkeys(variants(name), cert["operator"]["sha256"]))
        if exe:
            requests[name] = data, packed_input(name, cert["proof"]["inputs"])
        else:
            _, traces[name] = packed_trace(name, data)
    if exe:
        traces = native_traces(exe, requests)
    for name, trace_bytes in traces.items():
        check_manifest(manifest[name]["packed_sha256"], sha256(trace_bytes).hexdigest(), name + ".packed")
    check_manifest(manifest["evidence_sha256"], evidence_digest(manifest), "issued evidence")
    mode = "live native" if exe else "independent Python"
    print(f"PASS  ordered operators and {mode} 64-lane traces for " + ", ".join(CIRCUITS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, metavar="DIR",
                        help="run the native packed emitters, caching the executable in DIR")
    parser.add_argument("--native", action="store_true", help="compile and run all native emitters")
    parser.add_argument("--full", action="store_true", help="also expand and hash common CW1 matrices")
    parser.add_argument("--write-manifest", action="store_true",
                        help="replace manifest.json after all checks pass")
    parser.add_argument("--export", action="store_true",
                        help="also save compact DAGs and CW1 operators in a new directory (~2.6 GB)")
    parser.add_argument("--compact-dir", type=Path, metavar="DIR",
                        help="also check separate descriptors from emit-cone --compact")
    parser.add_argument("--bitsliced", action="store_true",
                        help="generate, compile and test standard and compact Lean kernels")
    parser.add_argument("--zkevm-bitsliced-dir", type=Path, metavar="DIR",
                        help="check Osaka --emit-binary and --emit-c-kernels outputs in DIR")
    args = parser.parse_args()
    full = args.export or args.write_manifest or args.full
    if args.live and (args.native or full):
        parser.error("--live is for fast replay only")
    if args.compact_dir:
        check_compact(args.compact_dir)
    if args.bitsliced or args.write_manifest:
        check_bitsliced()
    if args.zkevm_bitsliced_dir:
        check_osaka(args.zkevm_bitsliced_dir.resolve())
    if not (args.native or full):
        replay(json.loads(MANIFEST.read_text()), args.live)
        return
    export = Path(tempfile.mkdtemp(prefix="operators-", dir=HERE)) if args.export else None
    if export:
        print(f"Exporting to {export}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        exe, result = build(work)
        result["format"] = "CW1"
        for name in CIRCUITS:
            result[name] = certify(exe, work, name, export, full)
        if full:
            result["evidence_sha256"] = evidence_digest(result)
        if args.write_manifest:
            pending = work / MANIFEST.name
            pending.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
            pending.replace(MANIFEST)
        else:
            expected = json.loads(MANIFEST.read_text())
            if not full:
                check_manifest(expected["evidence_sha256"], evidence_digest(expected), "issued evidence")
                del expected["evidence_sha256"]
                for name in CIRCUITS:
                    del expected[name]["operator"], expected[name]["operator_sha256_by_source"]
            check_manifest(expected, result)
    print("PASS  manifest.json " + ("written" if args.write_manifest else "verified"))


if __name__ == "__main__":
    try:
        main()
    except (Invalid, subprocess.CalledProcessError, OSError, ValueError, KeyError, IndexError) as error:
        raise SystemExit(f"FAIL  {error}") from error
