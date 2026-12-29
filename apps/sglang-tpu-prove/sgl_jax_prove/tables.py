"""Public SiLU and exp lookup tables of the integer engine.

Entry i is the value at v = (i - 128) / 16:

    SILU_TABLE[i] = round(16 v / (1 + e^-v))
    EXP_TABLE[i]  = max(1, round(4096 e^(v - 127/16)))

The literals below are a copy of `src/tables.rs` in the sibling
`sparkprove-zkml` application, which the prover pins in its model digest.
`parse_rust_tables` reads that file so a test can compare the two, and
`derive_tables` recomputes both from exact rational bounds on e^x.
"""
from fractions import Fraction
from math import floor
import re

import numpy as np

EXP_TABLE = (
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4,
    4, 4, 5, 5, 5, 5, 6, 6, 7, 7, 7, 8, 8, 9, 10, 10,
    11, 12, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 26, 28,
    29, 31, 33, 35, 38, 40, 43, 46, 48, 52, 55, 58, 62, 66, 70, 75,
    80, 85, 90, 96, 103, 109, 116, 124, 132, 140, 149, 159, 169, 180, 192, 204,
    217, 231, 246, 262, 279, 297, 316, 336, 358, 381, 406, 432, 460, 489, 521, 554,
    590, 628, 669, 712, 758, 807, 859, 914, 973, 1036, 1102, 1174, 1249, 1330, 1416, 1507,
    1604, 1707, 1818, 1935, 2060, 2192, 2334, 2484, 2645, 2815, 2997, 3190, 3396, 3615, 3848, 4096,
)

SILU_TABLE = (
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -2, -2, -2, -2, -2, -2, -2, -2, -2, -2,
    -2, -2, -2, -3, -3, -3, -3, -3, -3, -3, -3, -3, -3, -4, -4, -4,
    -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,
    -4, -4, -4, -4, -4, -4, -3, -3, -3, -3, -2, -2, -2, -1, -1, 0,
    0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 58, 59, 60, 61, 62,
    63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
    79, 80, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
    96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
)

EXP = np.asarray(EXP_TABLE, dtype=np.int32)
SILU = np.asarray(SILU_TABLE, dtype=np.int32)


def parse_rust_tables(text):
    """Return (exp, silu) as tuples of 256 ints from the text of tables.rs."""
    found = {}
    for name in ("EXP_TABLE", "SILU_TABLE"):
        body = re.search(r"pub const %s: \[i32; 256\] = \[(.*?)\];" % name, text, re.S)
        if body is None:
            raise ValueError(f"{name} not found")
        values = tuple(int(t) for t in body.group(1).split(",") if t.strip())
        if len(values) != 256:
            raise ValueError(f"{name} has {len(values)} entries")
        found[name] = values
    return found["EXP_TABLE"], found["SILU_TABLE"]


def _exp_bounds(x, terms=120):
    # The terms after `terms` are below a geometric series with ratio
    # |x| / (terms + 1) < 1/2, so twice the next term bounds the tail.
    assert abs(x) <= 16
    total, term = Fraction(0), Fraction(1)
    for k in range(terms):
        total += term
        term *= x / (k + 1)
    return total - 2 * abs(term), total + 2 * abs(term)


def _nearest(lo, hi):
    n = floor(lo + Fraction(1, 2))
    assert n - Fraction(1, 2) < lo <= hi < n + Fraction(1, 2)
    return n


def derive_tables():
    """Recompute (exp, silu) with rational interval arithmetic, no floats."""
    silu, exp = [], []
    for i in range(256):
        v = Fraction(i - 128, 16)
        lo, hi = _exp_bounds(-v)
        a, b = 16 * v / (1 + lo), 16 * v / (1 + hi)
        silu.append(_nearest(min(a, b), max(a, b)))
        lo, hi = _exp_bounds(v - Fraction(127, 16))
        exp.append(max(1, _nearest(4096 * lo, 4096 * hi)))
    return tuple(exp), tuple(silu)
