"""Stage Lean's two CONE1 families and specialize only the CUDA array views."""
import hashlib
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

PROVER = Path(__file__).resolve().parents[2]
# File stem -> (descriptor key, slots, inputs, outputs, input ties)
CONES = {
    "sha256": ("sha256", 27648, 768, 256, 768),
    "blake3": ("blake3", 18944, 768, 256, 768),
    "simon128": ("simon", 8704, 128, 128, 0),
    "rv64im": ("rv64im_mul_add_xor", 4416, 192, 64, 192),
    "sha256_compact": ("sha256-compact", 20272, 768, 256, 768),
    "blake3_compact": ("blake3-compact", 15472, 768, 256, 768),
}
# Native wire identifiers 0..3 remain unchanged. The order also indexes the
# digest prefix and reverse directory in each standalone parameter image.
NATIVE = {"sha16": 27136, "sha64": 27136, "simon": 17408, "blake3": 18688}
LEAN = {
    "sha16c": "sha256_compact", "sha64c": "sha256_compact",
    "blake16c": "blake3_compact", "blake64c": "blake3_compact",
    "sha16l": "sha256", "sha64l": "sha256", "blake16l": "blake3", "blake64l": "blake3",
    "simon128": "simon128", "rv64im": "rv64im",
}


def records(work):
    return 16384 if work.startswith(("sha16", "blake16")) else 65536


def gates(work):
    return NATIVE[work] if work in NATIVE else CONES[LEAN[work]][1]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit_weighted(data, offset, n, p, q, ties, count):
    """Check the induction premises of Compact.weighted_gate_iff group by group.

    The sum bounds use arbitrary Boolean inputs. Never assign a Boolean bound
    to an internal Horner wire, or let one escape as a row or port.
    """
    wb, base = 2 + p, 2 + p + n
    check(ties + count == n, "compact dimensions")
    rows = struct.unpack_from(f"<{n+q}I", data, offset)
    offset += 4 * len(rows)
    check(rows[:ties] == tuple(range(wb, wb + ties)), "input rows")
    exported = {1, *rows[:ties]}
    start = 0
    peak = 0
    group = []
    for i in range(count):
        size = data[offset]
        check(1 <= size <= 9, "affine arity")
        offset += 1
        terms = list(struct.iter_unpack("<Ib", data[offset:offset + size * 5]))
        offset += size * 5
        if i > start:
            check(terms.pop(0) == (base + i - 1, 2), "Horner edge")
        group.append(terms)
        if rows[ties + i] != base + i:
            check(rows[ties + i] == wb + ties + i, "nonterminal row")
            continue
        slot = wb + ties + start
        total = 0
        for b, op in enumerate(reversed(group)):
            check(op and op[0] == (slot + b, -2), "weighted slot")
            check(all(k == 1 and src in exported for src, k in op[1:]), "non-Boolean operand")
            total += (len(op) - 1) << b
        limit = 1 << (len(group) + 1)
        check(total < limit, "column overflow")
        # For integral slots already bounded by twice the per-block response
        # radius, the residual of this group cannot wrap modulo 2^61-1.
        for k in (256, 1024):
            radius = 127 * k * 256
            check(total + (limit - 2) * (2 * radius) + 1 < 2**61 - 1, "weighted lift")
        peak = max(peak, len(group))
        exported.update(range(slot, slot + len(group)))
        exported.add(base + i)
        start = i + 1
        group.clear()
    check(start == count and offset == len(data), "unfinished program or trailing bytes")
    check(set(rows[n:]) <= exported, "non-Boolean output")
    return peak


def specialize(header):
    # Leave the order and body of every compressor untouched. One thread
    # computes one 32-bit slice. Adjacent threads share a 128-byte plane.
    sig = "const Word* p, Word* w, Word* v"
    parts = re.findall(r"void (part\d+)\(", header)
    check(parts and header.count(sig) == len(parts) + 4, "Lean function signature")
    header = header.replace(sig, "Input p, Planes w, Planes v").replace("Word* out)", "Output out)")
    header = header.replace("SPLIFF_CONE_FN void part", "__device__ __noinline__ void part")
    header = header.replace("SPLIFF_CONE_FN void eval", "__device__ __forceinline__ void eval")
    header, calls = re.subn(r"  (part\d+)\(p, w, v\);", r"  \1<Word>(p, w, v);", header)
    check(calls == len(parts), "Lean part calls")
    return header


def install(root, standard, weighted):
    sys.path.insert(0, str(PROVER / "circuit-certificate"))
    import certify_circuits
    certify_circuits.check_compact(weighted)
    pins = {}
    for directory, tag in ((standard, "ordinary"), (weighted, "weighted")):
        header = (directory / "emitted_cones_bitsliced.hpp").read_text()
        for stem, (key, n, p, q, ties) in CONES.items():
            compact = stem.endswith("_compact")
            if stem not in ("simon128", "rv64im") and compact != (directory == weighted):
                continue
            name = (key if compact else stem) + ".cone"
            data = (directory / name).read_bytes()
            if not compact:
                check(data == (PROVER / "cones" / name).read_bytes(), f"stale {name}")
            magic = f"CONE1 {key}\n".encode()
            dims = struct.unpack_from("<5I", data, len(magic))
            check(data.startswith(magic) and dims[:4] == (n, p, q, ties), f"bad {name}")
            if compact:
                peak = audit_weighted(data, len(magic) + 20, *dims)
                print(f"{stem} max group {peak} slots")
            digest = hashlib.sha256(data).hexdigest()
            pin = (f"namespace {stem} {{\ninline constexpr unsigned inputs={p}, n={n}, outputs={q};\n"
                   f'inline constexpr char cone_sha256[] = "{digest}";')
            check(header.count(pin) == 1, f"wrong emitted kernel for {name}")
            pins[stem] = digest
            (root / (stem + ".cone")).write_bytes(data)
        (root / (tag + ".cuh")).write_text(specialize(header).replace(
            "namespace spliff_bitsliced {", f"namespace {tag} {{"))
    with (root / "workloads.inc").open("w") as out:
        for work, n in NATIVE.items():
            p = 512 if work == "blake3" else 256
            q = 128 if work == "simon" else 256
            print(f'    {{"{work}", {records(work)}, {n}, {p}, {q}}},', file=out)
        for work, stem in LEAN.items():
            key, n, p, q, ties = CONES[stem]
            print(f'    {{"{work}", {records(work)}, {n}, {p}, {q}, {ties}, '
                  f'"{stem}", "{key}", "{pins[stem]}"}},', file=out)
    (root / "traces.inc").write_text("".join(
        f"TRACE({stem}, {'weighted' if stem.endswith('_compact') else 'ordinary'})\n"
        for stem in CONES))
    (root / "works.txt").write_text("\n".join((*NATIVE, *LEAN)) + "\n")


def emit(root):
    with tempfile.TemporaryDirectory() as d:
        standard, weighted = Path(d) / "standard", Path(d) / "weighted"
        for directory, flags in ((standard, []), (weighted, ["--compact"])):
            subprocess.run(["lake", "exe", "emit-cone", *flags, "--emit-bitsliced", directory],
                           cwd=PROVER.parent / "lean", check=True)
        install(root, standard, weighted)
