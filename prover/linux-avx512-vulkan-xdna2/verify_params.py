#!/usr/bin/env python3
"""Check the compiled Linux Q36 profile using integer arithmetic.

Only displayed logarithms use floating point. See the shared-block formulas in
paper/measurements.py and the response inequalities in section 5 of the paper.
No inference about hardness, extraction or a hidden witness is made here.
"""

import argparse
import csv
import math
import re
import subprocess
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ARITIES = (256, 1024)


class Layer(NamedTuple):
    height: int
    stride: int
    width: int
    image_digits: int
    field_digits: int
    planes: int
    lift_digits: int


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compiled(k):
    target = f"build/profile{k}"
    subprocess.run(["make", "--no-print-directory", "-s", target], cwd=HERE, check=True)
    data = subprocess.check_output([HERE / target], cwd=HERE, text=True)
    p, layers, work = {}, [], {}
    for line in data.splitlines():
        name, *values = line.split()
        if name == "layer":
            layers.append(Layer(*map(int, values)))
        elif name == "work":
            work[values[0]] = tuple(map(int, values[1:]))
        else:
            check(name not in p and len(values) == 1, line)
            p[name] = int(values[0])
    check(p["K"] == k and len(layers) == 6, "profile selection")
    check(set(work) == {"sha16", "sha64", "blake3", "simon"}, "workload list")
    return p, layers, work


def ceildiv(n, d):
    return (n + d - 1) // d


def lg(n):
    return (n - 1).bit_length()


def algebra(p, layers):
    k, h = p["K"], p["H"]
    check(h == 65536 and p["R"] == 256 and p["projection_sq"] == 1296 * h, "block")
    check((p["T"], p["block_rank"]) == {256: (18, 7), 1024: (19, 8)}[k], "arity")
    check((p["p1"], p["p2"]) == (2147483137, 2147478017), "B4 primes")
    q4 = p["p1"] * p["p2"]
    n4 = p["block_degree"] * p["block_rank"]
    check(
        p["block_degree"] == 256 and n4 == p["block_width"] == layers[0].width // 2,
        "B4 dimension",
    )
    beta0 = math.isqrt(h - 1) + 1
    check(p["zmax"] == 127 * k, "fold range")
    col = p["zmax"] * beta0
    uniq = 4 * 254 * col
    cons = (1 + 2 * p["zmax"]) * col
    check(0 < uniq < q4 and 0 < cons < q4, "B4 radii")
    print(
        f"K={k} B4 n_sis={n4} log2_q={math.log2(q4):.9f} "
        f"log2_beta_uniq={math.log2(uniq):.6f} log2_beta_cons={math.log2(cons):.6f}"
    )

    q, d, slots = p["q"], p["D"], p["slots"]
    check(q == 2**36 - 303 and q % 32 == 17, "Q36 modulus")
    check(d == 64 and slots == p["degree"] == 8 and d == slots * p["degree"], "slots")
    check(
        pow(p["omega"], slots, q) == q - 1
        and pow(q, 8, 128) == 1
        and pow(q, 4, 128) != 1,
        "root and order",
    )
    # The opening challenge has magnitudes up to three.
    check(all(slots**4 * b**slots < q for b in (2, 4, 6)), "unit bound")
    n = d * p["rank"]
    check(
        n == p["width"] == 1280 and all(a.width == n for a in layers[1:]),
        "Q36 dimension",
    )
    check(p["limbs"] == 3 and p["radix"] ** p["limbs"] == 2**36, "carry limbs")
    for i, a in enumerate(layers):
        check(
            a.height % d == a.stride % d == 0 and 0 < a.height <= a.stride <= 2048 * d,
            f"layer {i} ring count",
        )
    check(
        p["blind"] % d == 0
        and p["m_eq"] == p["rank"] + 2 * 3
        and p["m_mlwe"] == 10
        and p["blind"] // d >= p["m_eq"] + p["m_mlwe"],
        "m_blind >= m_eq + m_mlwe",
    )
    count = layers[-1].height + p["pad"] + 2 * p["terms"] * d + p["blind"]
    check(count == p["response"] == layers[-1].stride, "response length")
    var = p["variance"]
    check(
        (p["base_sigma"], p["scale"]) == (16384, 8192)
        and var == p["base_sigma"] ** 2 * (p["scale"] ** 2 + 1),
        "CDT variance",
    )
    check(
        p["shift_sq"] == var // 144
        and p["at_limit"] == 1
        and p["negative"] == p["over_limit"] == 0,
        "sigma >= 12 * ||shift||_2",
    )
    check(
        p["coord_sq"] == 14**2 * var
        and 4 * p["coord_sq"] < q * q
        and p["coord_sq"] < 2**62,
        "14 sigma and signed wire bounds",
    )
    check(
        p["norm_sq"] == 4 * var * count // 3 and 4 * p["norm_sq"] < q * q,
        "two bounded responses",
    )
    print(
        f"  Q36 v6 n_sis={n} log2_q={math.log2(q):.9f} "
        f"log2_beta_response={math.log2(p['norm_sq']) / 2:.6f} "
        f"log2_beta_difference={math.log2(4 * p['norm_sq']) / 2:.6f}"
    )
    print(
        f"  m_blind={p['blind'] // d} m_eq={p['m_eq']} m_mlwe={p['m_mlwe']} "
        f"leaf_rings={count // d} variance={var} max_shift_sq={p['shift_sq']}"
    )


def wire(p, layers, m, blocks, fast):
    k, h, d = p["K"], p["H"], p["D"]
    last = len(layers) - 1
    cols = [0] * len(layers)
    prefixes = []
    check(blocks == ceildiv(m, h), "B4 block count")
    cols[0] = k * blocks
    bank = (last - 1) * p["bank_size"] + 2 * lg(h // d) + 1
    check(bank == p["bank_fields"] == 249, "bank packing")
    check(
        (p["image_bits"], layers[-1].image_digits, layers[-1].planes) == (9, 4, 4),
        "final image and integer digit counts",
    )

    def bind(i, length, image=False):
        if i == last and not cols[i]:
            length += 24 * bank
        if i == last:
            prefixes.append((ceildiv(length, d), 512 if image else 128))
        n = ceildiv(length, layers[i].height)
        cols[i] += n
        if i < last:
            bind(i + 1, n * layers[i].width * layers[i + 1].image_digits, True)

    rounds = lg(m) + (lg(k) if fast else 0) + 1
    bind(1, cols[0] * layers[0].width)
    bind(1, cols[0] * p["R"] + (0 if fast else 2 * k * k) + 12 * (2 * rounds + 3))
    size = 32 + 24 + 48 * rounds + 72 + 24 + 48 * lg(h // d)
    for i, a in enumerate(layers[:-1]):
        child = layers[i + 1]
        count = cols[i] if i or fast else blocks * p["T"]
        if i:
            r = lg(a.height) + lg(count)
            check(2 * r + 1 <= p["bank_size"], f"mask pairs at layer {i}")
            size += 24 + 48 * r
        if i + 1 == last:
            check(
                count * d * 8 * 32768 < 127 * 256 ** (child.planes - 1),
                "balanced fold digits",
            )
        bind(i + 1, count * d * 3 * child.field_digits)
        bind(i + 1, a.height * child.planes + a.width * p["limbs"] * child.lift_digits)
    check(len(prefixes) == 12 and cols[-1] in (20, 21), "prefix schedule")
    # The reference profile follows the same schedule up to this point.
    # Count its materialized images, evaluations and fixed-width response.
    n = cols[-1]
    r = lg((layers[-1].height + p["pad"]) // d) + lg(d) + lg(n)
    check(r <= p["terms"], "reference terminal masks")
    reference = size + 48 * r + n * (p["width"] * 36 // 8 + d * 24) + d * 24
    reference += 32 + p["response"] * 4
    return size, prefixes, reference


class Bounds(NamedTuple):
    fixed: int
    upper: int
    rings: int
    shift_sq: int
    variance: int


V8 = ((16, 1756, 3), (8, 992, 2), (6, 790, 2), (5, 688, 2), (3, 472, 0))
# Wire accounting only. The shared challenge sampler has no row_op(1).
# For one column the individual challenge ceiling ColumnOp applies.
ONE_COLUMN = ((32, 3210, 3), (12, 1378, 2), (6, 790, 2), (4, 580, 3), (1, 289, 0))


def schedule(p, size, prefixes):
    d, q = p["D"], p["q"]
    root, blind, leaf = p["prefix_rank"], p["prefix_blind"], p["leaf_rank"]
    check((root, blind, leaf, p["leaf_blind"]) == (6, 23, 20, 36), "opening ranks")
    check(
        blind >= root + p["m_mlwe"] and p["leaf_blind"] >= p["m_eq"] + p["m_mlwe"],
        "Q36 blind dimensions",
    )
    check(
        (p["wide"], p["den"], p["base"], p["small"]) == (12, 1, 149, 42),
        "fold parameters",
    )
    check(
        (p["aux"], p["lift_pad"], p["reps"], p["steps"]) == (3, 5, 5, 5), "lift shape"
    )
    check(all(0 < n + blind <= 2048 for n, _ in prefixes), "prefix ring count")
    mass = sum(n * b * d for n, b in prefixes)
    check(mass <= p["max_mass"] and 2 * mass + 3 < 43 * p["top"], "carry encoding")
    check(
        p["max_aux"] == 42 * p["top"] + (85**4 - 1) // 2
        and 2 * (63 * mass + 128 * p["max_aux"] + 63) < q,
        "lift range",
    )

    # Send the independently reconstructed prefix lengths to the compiled
    # Layout and Hop::bound methods. Cross-check every fold in integers.
    shape = " ".join(f"{n} {b}" for n, b in prefixes)
    data = subprocess.check_output(
        [HERE / f"build/profile{p['K']}", "opening"],
        input=f"{len(prefixes)} {shape}\n",
        text=True,
        cwd=HERE,
    )
    hops = [line.split() for line in data.splitlines()]
    check(len(hops) == p["steps"], "compiled schedule")
    bounds, folds = model(p, size, prefixes, V8)
    for i, expected in enumerate(folds):
        check(
            hops[i][0] == "hop" and tuple(map(int, hops[i][1:])) == expected,
            f"compiled fold {i}",
        )
    check(bounds.upper < p["limit"] == 131072, "wire limit")
    return bounds


def model(p, size, prefixes, steps):
    d, q = p["D"], p["q"]
    root, blind, leaf = p["prefix_rank"], p["prefix_blind"], p["leaf_rank"]
    folds = []
    small, digit = d * p["small"] ** 2, d * (p["base"] // 2) ** 2
    limits = []
    for n, b in prefixes:
        limits += [d * b * b] * n + [small] * blind
    limits += [small] * p["aux"] + [digit] * p["lift_pad"]
    size += len(prefixes) * root * 288 + p["reps"] * ceildiv(7 * 36, 8)
    for m, row, dz in steps:
        rank = 5 if dz else leaf
        h = ceildiv(len(limits), m)
        slots = lg(h) + 3
        rounds = slots + lg(m)
        masks = 5 * ceildiv(2 * rounds if dz else slots + rounds, 8)
        n = h + (1 if dz else masks + p["leaf_blind"])
        cm = m * rank * 5 + masks + blind
        ev = m * 5 + blind
        check(max(n, cm, ev) <= 2048, "opening ring count")
        size += rounds * 72
        sums = [sum(limits[r::h]) for r in range(h)]
        sums += (
            [m * small] if dz else [m * digit] * masks + [m * small] * p["leaf_blind"]
        )
        shift = var = a = b = 0
        if dz:
            size += 2 * root * 288
            limits = []
            for total in sums:
                norm = math.isqrt(row * total - 1) + 1
                for _ in range(dz - 1):
                    norm = ceildiv(norm + 8 * (p["base"] // 2), p["base"])
                limits += [digit] * (dz - 1) + [norm**2]
            for count in (cm, ev):
                limits += [digit] * (count - blind) + [small] * blind
        else:
            size += 36 * lg(m) + m * (rank + 1) * 288 + 32 + 1
            shift = row * sum(sums)
            candidates = []
            v = 64
            for threes in range(25):
                w = v
                for twos in range(7):
                    if 144 * shift <= w < 2**62:
                        candidates.append((w, threes, twos))
                    w = 4 * w + 64
                v = 9 * v + 64
            var, a, b = min(candidates)
            check(
                var >= 144 * shift and 4 * 196 * var < q * q,
                "leaf shift or coordinate bound",
            )
        folds.append((m, rank, dz, h, rounds, masks, n, cm, ev, row, shift, var, a, b))
    # Rice selects a shortest canonical code. Cauchy-Schwarz bounds the
    # sum of unary quotients for any admissible choice of remainder bits.
    count = n * d
    beta2 = 4 * count * var // 3
    check(4 * beta2 < q * q, "leaf response difference")
    max_zz = 2 * math.isqrt(196 * var)
    bits = min(
        count * (k + 1) + (2 * math.isqrt(count * beta2) >> k)
        for k in range(p["rice_max_k"] + 1)
        if max_zz >> k <= p["rice_max_q"]
    )
    upper = size + ceildiv(bits, 8)
    return Bounds(size, upper, n, shift, var), folds


def check_ranges(row, label):
    timings = (
        "load attempts total trace commit projection gram fold leaf bridge outer "
        "bridge_outer gpu_trace gpu_commit gpu_bin1 gpu_gram gpu_fold gpu_init "
        "gpu_rounds gpu_aux gpu_bridge gpu_outer gpu_total gpu_gram_bin1 verify"
    )
    for field in timings.split():
        lo = float(row[field + "_min"])
        median = float(row[field])
        hi = float(row[field + "_max"])
        check(0 <= lo <= median <= hi < math.inf, f"{label} {field} range")
    check(
        float(row["total_min"]) > 0
        and float(row["verify_min"]) > 0
        and float(row["tamper_seconds"]) > 0
        and 0 <= int(row["verify_ge10"]) <= int(row["verify_ge8"]) <= 7
        and all(re.fullmatch("[0-9a-f]{64}", row[f + "_sha256"]) for f in ("proof", "public")),
        f"{label} measurement evidence",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports", action="store_true", help="also check the saved reports and their timing ranges"
    )
    parser.add_argument(
        "--compare", action="store_true", help="model the one-column wire for sha64 SPLIFF"
    )
    args = parser.parse_args()
    sizes, reference = {}, {}
    for k in ARITIES:
        p, layers, work = compiled(k)
        algebra(p, layers)
        for name, shape in work.items():
            for arm in ("spliff", "fastbool"):
                key = name, k, arm
                size, prefixes, reference[key] = wire(
                    p, layers, *shape, arm == "fastbool"
                )
                sizes[key] = schedule(p, size, prefixes)
                if args.compare and name == "sha64" and arm == "spliff":
                    n = sum(r + p["prefix_blind"] for r, _ in prefixes)
                    n += p["aux"] + p["lift_pad"]
                    print(f"  sha64 SPLIFF K={k} initial_rings={n}")
                    for label, steps in (("v8", V8), ("one-column estimate", ONE_COLUMN)):
                        bound, folds = model(p, size, prefixes, steps)
                        _, _, dz, _, _, _, n0, cm, ev, *_ = folds[0]
                        print(
                            f"    {label} after_first={dz * n0 + cm + ev} "
                            f"leaf_rings={bound.rings} fixed={bound.fixed} "
                            f"max_bytes={bound.upper} limit={p['limit']}"
                        )
        bounds = [v for key, v in sizes.items() if key[1] == k]
        beta2 = max(4 * x.rings * p["D"] * x.variance // 3 for x in bounds)
        print(
            f"  Q36 v8 n_sis={p['leaf_rank'] * p['D']} log2_q={math.log2(p['q']):.9f} "
            f"log2_beta_response={math.log2(beta2) / 2:.6f} "
            f"log2_beta_difference={math.log2(4 * beta2) / 2:.6f}"
        )
        print(
            f"  roots n_sis={p['prefix_rank'] * p['D']} m_blind={p['prefix_blind']} "
            f"m_eq={p['prefix_rank']} m_mlwe={p['m_mlwe']}"
        )
        print(
            f"  leaf m_blind={p['leaf_blind']} m_eq={p['m_eq']} m_mlwe={p['m_mlwe']} "
            f"columns=3 rings={max(x.rings for x in bounds)} "
            f"max_shift_sq={max(x.shift_sq for x in bounds)} "
            f"min_variance={min(x.variance for x in bounds)} "
            f"max_bytes={max(x.upper for x in bounds)}"
        )
    if args.reports:
        check(
            (HERE / "radeon890m.csv").read_bytes()
            == (HERE / "zen5-vulkan.csv").read_bytes(),
            "the two integrated GPU reports must describe the same run",
        )
        for filename in (
            "rx6750xt.csv",
            "zen5-cpu.csv",
            "radeon890m.csv",
            "zen5-vulkan.csv",
        ):
            with (HERE / filename).open() as stream:
                seen = set()
                statements = {}
                for row in csv.DictReader(stream):
                    key = row["work"], int(row["K"]), row["arm"]
                    b = sizes[key]
                    check(
                        key not in seen
                        and row["profile"] == "b4-q36-v8"
                        and row["trials"] == row["verify_n"] == "7"
                        and row["rejected"] == "25"
                        and b.fixed + b.rings * 8
                        <= int(row["bytes_min"])
                        <= int(row["bytes"])
                        <= int(row["bytes_max"])
                        <= b.upper,
                        f"{filename} {key}",
                    )
                    check_ranges(row, f"{filename} {key}")
                    digest = statements.setdefault(key[:2], row["public_sha256"])
                    check(digest == row["public_sha256"], f"{filename} {key} public batch")
                    seen.add(key)
                check(seen == sizes.keys(), f"incomplete {filename}")
        expected = {
            (device, key)
            for device in ("rx6750xt", "zen5-cpu", "radeon890m")
            for key in reference
        }
        with (HERE / "v6-verifier.csv").open() as stream:
            for row in csv.DictReader(stream):
                key = row["work"], int(row["K"]), row["arm"]
                identity = row["backend"], key
                check(
                    identity in expected
                    and row["profile"] == "b4-q36-v6"
                    and row["verify_n"] == "7"
                    and row["rejected"] == "37"
                    and int(row["bytes"]) == reference[key],
                    f"reference {identity}",
                )
                expected.remove(identity)
        check(not expected, "incomplete reference report")
        print("PASS both profiles, three measured backends")
    print("PASS algebraic bounds and wire lengths")


if __name__ == "__main__":
    main()
