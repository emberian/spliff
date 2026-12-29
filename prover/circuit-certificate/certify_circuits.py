#!/usr/bin/env python3
"""Deterministic certificate for the per-instance affine circuits."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from math import isqrt
import os
from pathlib import Path
from struct import pack
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
SOURCES = {
    "apple-metal": ("opt", "apple-metal"),
    "linux-avx512-vulkan-xdna2": ("x86_backend", "linux-avx512-vulkan-xdna2/src"),
    "cuda-tensorcore": ("cuda_backend", "cuda-tensorcore"),
}
GATES = HERE.parents[1] / "lean/PositiveConeGram/Gates.lean"
MANIFEST = HERE / "manifest.json"


class Invalid(Exception):
    pass


def require(ok, detail):
    if not ok:
        raise Invalid(detail)


def section(text, start, end):
    require(text.count(start) == 1, f"missing or ambiguous source marker {start}")
    i = text.index(start)
    return text[i:text.index(end, i + len(start))]


def build(work):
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
            section(s, "struct Op {", "#ifdef ARITY\ntemplate <class U> static void traceWords"
                    if namespace == "x86_backend" else "static void trace("),
            section(s, "template <class B> void circuit(B &q, bool sim)", "static void trace(")
            if namespace == "x86_backend" else "",
        ]
        body = '\n'.join(parts)
        headers.append("namespace " + namespace + " {\n" + body + "\n}\n")
        sources[source] = {"circuit.hpp": sha256(code).hexdigest(),
                           "compiled_sections": sha256(body.encode()).hexdigest(),
                           "verifier_evaluator": expected}
    root = HERE.parent / "ablation"
    base = (root / "circuit.hpp").read_text()
    common = (root / "common.hpp").read_text()
    affine = (HERE.parent / "streaming-low-ram/affine.hpp").read_text()
    transducer = section(affine, "struct Program {", "// Each register")
    body = "\n".join([
        section(common, "using std::array", "constexpr u32 P[]"),
        section(base, '#include "common.hpp"\n', '// Independent native reference').split('\n', 1)[1],
        section(base, "struct Shape {", "struct Statement"),
        section(base, "struct Op {", "static void trace("),
        transducer,
    ])
    headers.append("namespace streaming {\n" + body + "\n}\n")
    sources["streaming-low-ram"] = {
        "program": sha256(transducer.encode()).hexdigest(),
        "compiled_sections": sha256(body.encode()).hexdigest(),
        "evaluator": sha256(section(affine, "struct Affine {", "// Transpose taken").encode()).hexdigest(),
    }
    (work / "emitters.hpp").write_text("".join(headers))
    exe = work / "certify_circuits"
    env = dict(os.environ, TMPDIR=str(work), CLANG_MODULE_CACHE_PATH=str(work / "modules"))
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-Wall", "-Wextra",
                    "-I", str(work), str(HERE / "certify_circuits.cpp"), "-o", str(exe)],
                   check=True, cwd=work, env=env)
    return exe, {"Gates.lean": gates, "sources_sha256": sources}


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


def check_cone(name, d, raw):
    """Re-encode the verified graph in EmitCone.lean order, including every signed term."""
    encoded = bytearray(f"CONE1 {name}\n".encode())
    encoded.extend(pack("<5I", d.n, d.inputs, d.outputs, d.ties, len(d.ops)))
    for wires in (d.rows, d.out):
        encoded.extend(pack(f"<{len(wires)}I", *wires))
    for op in d.ops:
        encoded.append(len(op))
        for src, scale in op:
            encoded.extend(pack("<Ib", src, scale))
    require(encoded == raw, f"{name} CONE1 descriptor disagrees with DAG")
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
        # The matched equation has unit input coefficients. Quantify even
        # over positions later specialized to constants (e.g. an initial carry).
        table = {}
        for inputs in product((0, 1), repeat=arity):
            s = sum(inputs)
            solutions = [((s - u) // 2, u) for u in (0, 1) if (s - u) % 2 == 0]
            a, b = inputs[:2]
            c = inputs[2] if arity == 3 else 0
            ref = ((a & b) ^ (a & c) ^ (b & c), a ^ b ^ c)
            if solutions != [ref]:
                self.fail(f"{label} {inputs}: {solutions} != {[ref]}")
            table[inputs] = solutions[0]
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
        for inputs in product((0, 1), repeat=7):
            s = sum(inputs)
            # Only l and u are rows. Divisibility determines *every* integer h.
            solutions = [(l, (s - u - 2*l) // 4, u) for l, u in product((0, 1), repeat=2)
                         if (s - u - 2*l) % 4 == 0]
            if not 0 <= s <= 7 or solutions != [((s >> 1) & 1, s >> 2, s & 1)]:
                self.fail(f"{label} {inputs}: {solutions}")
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
        residual = Counter()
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
        return out

    def sha256(self):
        d = self.d
        require((d.n, d.inputs, d.outputs, d.ties) == (27648, 768, 256, 768), "SHA layout/ties")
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
            t1 = self.add("T1", h, s1, ch, w[t], bits([k], 32))
            s0 = self.sigma("Sigma0", a, 2, 13, 22)
            maj = [self.gate("Maj", *args)[0] for args in zip(a, b, c, strict=True)]
            t2 = self.add("T2", s0, maj)
            new_e = self.add("d+T1", d0, t1)
            new_a = self.add("T1+T2", t1, t2)
            state = [new_a, a, b, c, new_e, e, f, g]
        self.where = "feed-forward"
        return [x for v, init in zip(state, iv, strict=True)
                for x in self.add("feed_forward", v, init)]

    def blake3(self):
        """One full 64-byte BLAKE3 root block, counter 0, flags START|END|ROOT."""
        d = self.d
        require((d.n, d.inputs, d.outputs, d.ties) == (18944, 768, 256, 768), "BLAKE3 layout/ties")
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

        def xor_rotate(a, b, rotation):
            return ror([self.gate("BLAKE3.XOR", x, y)[1]
                        for x, y in zip(a, b, strict=True)], rotation)

        for rnd in range(7):
            for i, (a, b, c, h) in enumerate((
                    (0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
                    (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14))):
                self.where = f"BLAKE3 round {rnd} G[{i}]"
                for j, (r1, r2) in enumerate(((16, 12), (8, 7))):
                    ab = self.add("a+b", state[a], state[b])
                    state[a] = self.add("a+b+m", ab, msg[2*i + j])
                    state[h] = xor_rotate(state[h], state[a], r1)
                    state[c] = self.add("c+d", state[c], state[h])
                    state[b] = xor_rotate(state[b], state[c], r2)
            msg = [msg[j] for j in perm]
        self.where = "BLAKE3 feed-forward"
        return [x for i in range(8) for x in xor_rotate(state[i], state[8+i], 0)]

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
                p, _, land = self.gate("SIMON.AND", x1, x8)
                _, q, parity = self.gate("SIMON.XOR", yi, p, x2)
                new_x.append(self.neg(q) if k else q)
                for a, b, c, u in product((0, 1), repeat=4):
                    v = parity[u, land[a, b][0], c][1]
                    if (1-v if k else v) != ((a & b) ^ u ^ c ^ k):
                        self.fail("SIMON composition")
                self.record("SIMON.composed", 4)
            x, y = new_x, x
        return x + y

    def verify(self, name):
        d = self.d
        checks = {"sha256": self.sha256, "simon": self.simon, "blake3": self.blake3}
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
    else:
        public = bits([0x6373656420737265, 0x6c6c657661727420], 64)
        w, v, out = trace(d, public)
        require(out == bits([0x49681b1e1e54fe3f, 0x65aa832af84e0bbc], 64), "SIMON KAT")
    path.write_text(''.join(''.join(map(str, part)) + '\n' for part in (public + out, w, v)))


def certify(exe, work, name, export):
    variants = ["cuda-tensorcore"] if name == "blake3" else [*SOURCES, "streaming-low-ram"]
    reference = variants[0]
    if name == "sha256":
        variants.append("cuda-tensorcore_sha64")
    programs = {s: subprocess.check_output([exe, s, name, "dag"]) for s in variants}
    raw = programs[reference]
    for source, program in programs.items():
        require(raw == program, f"{name} program differs in {source}")
    d = Program.parse(raw)
    proof = Proof(d)
    result = proof.verify(name)
    cone = {}
    if name != "blake3":
        filename = "sha256.cone" if name == "sha256" else "simon128.cone"
        data = (HERE.parent / "cones" / filename).read_bytes()
        cone[filename] = check_cone(name, d, data)
    known = work / (name + ".trace")
    known_answers(d, name, known)
    ends = boundaries(d)
    print(f"{name}: {d.n:,} rows, {result['total_assignments']:,} assignments, "
          f"{len(variants)} DAG source(s), known answers passed", flush=True)
    if export:
        (export / (name + ".dag")).write_bytes(raw)
    matrices = {}
    for source in variants:
        save = export and source == reference
        with ((export / (name + ".cw1")).open("xb") if save else nullcontext()) as stream:
            matrix = expand(exe, source, name, raw, known, ends, stream)
        require(matrix["bytes"] > 0 and matrix["L_nnz"] >= d.n, "empty expansion")
        require((matrix["diag_1"], matrix["diag_neg2"], matrix["diag_neg4"]) ==
                (proof.diag[1], proof.diag[-2], proof.diag[-4]), "diagonal mismatch")
        if name == "sha256":
            require(matrix["B_nnz"] == 0, "unexpected SHA public coefficient")
        matrices[source] = matrix
        require(matrix == matrices[reference], f"{source} {name} expansion mismatch")
        print(f"  {source}  {matrix['sha256']}", flush=True)
    return {"dag_sha256": sha256(raw).hexdigest(), "operator": matrices[reference],
            "dag_sha256_by_source": {k: sha256(v).hexdigest() for k, v in programs.items()},
            "cone_sha256": cone,
            "operator_sha256_by_source": {k: v["sha256"] for k, v in matrices.items()},
            "proof": result}


def check_manifest(expected, actual, key="manifest"):
    if isinstance(expected, dict) and isinstance(actual, dict):
        require(expected.keys() == actual.keys(),
                f"{key} fields changed: {sorted(expected.keys() ^ actual.keys())}")
        for name in expected:
            check_manifest(expected[name], actual[name], f"{key}.{name}")
    else:
        require(type(expected) is type(actual) and expected == actual,
                f"{key} mismatch: expected {expected!r}, got {actual!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-manifest", action="store_true",
                        help="replace manifest.json after all checks pass")
    parser.add_argument("--export", action="store_true",
                        help="also save compact DAGs and CW1 operators in a new directory (~2.6 GB)")
    args = parser.parse_args()
    export = Path(tempfile.mkdtemp(prefix="operators-", dir=HERE)) if args.export else None
    if export:
        print(f"Exporting to {export}", flush=True)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        work = Path(tmp)
        exe, result = build(work)
        result["format"] = "CW1"
        for name in ("sha256", "simon", "blake3"):
            result[name] = certify(exe, work, name, export)
        if args.write_manifest:
            pending = work / MANIFEST.name
            pending.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n')
            pending.replace(MANIFEST)
        else:
            check_manifest(json.loads(MANIFEST.read_text()), result)
    print("PASS  manifest.json " + ("written" if args.write_manifest else "verified"))


if __name__ == "__main__":
    try:
        main()
    except (Invalid, subprocess.CalledProcessError, OSError, ValueError) as error:
        raise SystemExit(f"FAIL  {error}") from error
