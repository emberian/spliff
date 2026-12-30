#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Finite PM60 checks for this wire. These are not lattice cost estimates."""
import math
import argparse
import sys
import os
from fractions import Fraction

if __name__ == "__main__" and "--tiles" not in sys.argv:
    os.environ.setdefault("MXU_SETUP", "1")
import tpu_mxu_prover as mx


def check():
    p = mx.P
    # Same Lucas witness as Spliff.SingleRingZeroBridge.lucas60.
    factors = (2, 2, 2, 2, 3, 7, 23, 71, 555767, 3780781)
    mx.require(p == 2**60-399 and math.prod(factors) == p-1, "factorization")
    mx.require(pow(15, p-1, p) == 1, "Lucas witness")
    for f in set(factors):
        mx.require(all(f % d for d in range(2, math.isqrt(f)+1)), "prime divisor")
        mx.require(math.gcd(pow(15, (p-1)//f, p)-1, p) == 1, "Lucas order")
    mx.require(pow(mx.NONCUBE, (p-1)//3, p) != 1, "cubic field")
    roots = {pow(mx.ZETA16, j, p) for j in range(1, 16, 2)}
    mx.require(len(roots) == 8 and all(pow(r, 8, p) == p-1 for r in roots), "slot roots")
    order = next(i for i in range(1, 2*mx.D+1) if pow(p, i, 2*mx.D) == 1)
    mx.require(order == 8 and mx.D == 8*order, "slot degree")
    mx.require(mx.RK == 20 and mx.IMG == 1280, "image rank")
    mx.require(2*mx.CH_MAX <= 63 and 63**8 * 8**4 < p, "unit margin")
    mx.require(255 % (2*mx.CH_MAX + 1) == 0, "unbiased ring alphabet")
    mx.require(65536*128**2 < 2**31, "int32 dot")
    mx.require(4*7*p*p < 2**128, "extension accumulation")
    mx.require(4096*mx.D*mx.CH_MAX*p < 2**127, "ring accumulation")

    cases = [mx.Cfg(w, arm, k) for w in mx.WORKLOADS
             for arm in ("spliff", "fastbool") for k in (256, 1024)]
    for n in (1024, 2048):
        class RotationShape:
            n0 = m0 = 2*n*128
        for arm in ("spliff", "fastbool"):
            cases.append(mx.Cfg("cmux64-pm60", arm, 64, instances=64, hb=14, relation=RotationShape()))
        q = 1 << 20
        mx.require(2*(8*n*8*(q-1)+2*q+q*(1 << 18)) < p, "CMUX lift")
    for c in cases:
        mx.require((c.width-48*mx.D-c.h) == mx.IMG, "MLWE secret dimension")
        mx.require((c.lib_width-5*c.rounds*24*mx.D) == mx.IMG, "Libra blind")
        mx.require(c.zbound.bit_length() < 63, "folded slack")
        mx.require(2*c.h*(127*c.k)**2 < 2**63, "folded norm accumulator")
        mx.require((1 << c.nleaf) < 2**31, "Gram entry")
        mx.require(484*mx.VAR < 2**126, "response encoding")
        mx.require(math.isqrt(484*mx.VAR)*max(c.width, c.lib_width)*p < 2**127, "response image")
        if not c.fast:
            # Paper §4, symmetric Gram count plus the row and port terms.
            # This is one interactive statistical term, not an FS or PQ claim.
            eps = Fraction(1, 255**(2*c.t)) + Fraction(2*255, 254*255**c.t)
            eps += Fraction(c.k+1, 255**c.t)
            mx.require(eps < Fraction(1, 2**135), "Gram statistical term")
    print(f"PASS PM60, eight degree-eight slots, {mx.IMG} coordinates, {len(cases)} layouts")
    print("Checked integer lifts, arithmetic margins and the interactive Gram count.")


def check_tiles():
    """Inspect the actual lowered operations, independent of backend FLOP counters."""
    import numpy as np
    i8 = np.int8
    for fn, shapes in [
        (mx.image_panel, [((mx.RK, 4096//mx.D, mx.D), np.uint64), ((256, 4096), i8)]),
        (mx.prefix_tile, [((2, 16384), i8), ((8, 3, 1), i8)]),
        (mx.response_tile, [((128, 22016), i8), ((8192, mx.D), i8)]),
        (mx.k_gram, [((1, 4096, 2), np.uint32)]),
        (mx.k_bin1, [((1, 16384, 2), np.uint32), ((256, 16384), i8)]),
        (mx.k_fold, [((1, 16384, 2), np.uint32), ((64, 19), i8)]),
    ]:
        lowered = fn.lower(*(mx.jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in shapes))
        dots = [l for l in lowered.as_text().splitlines() if "stablehlo.dot_general" in l]
        mx.require(dots and all(l.count("xi8>") == 2 and "xi32>" in l for l in dots), fn.__name__)
        stats = lowered.compile().memory_analysis()
        print(fn.__name__, "INT8 x INT8 -> INT32", "input", stats.argument_size_in_bytes,
              "temporary", stats.temp_size_in_bytes, "output", stats.output_size_in_bytes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", action="store_true", help="compile representative MXU panels")
    args = parser.parse_args()
    check()
    if args.tiles:
        check_tiles()
