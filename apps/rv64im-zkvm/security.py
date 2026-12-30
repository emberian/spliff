"""Check the v10/v11 parameter and response layout against the shared R36 profile.

The old v9 estimate used one p61 noise level and a single response length.
Both have changed. This test exercises the public bound recurrence
and checks the compiled profile. It cannot certify end-to-end PQ security.
"""
import argparse
from pathlib import Path
import re
import runpy
import tempfile

HERE = Path(__file__).resolve().parent
AMPERE = HERE.parents[1] / 'prover/cuda-tensorcore/ampere'
SPARK = HERE.parent / 'sparkprove-zkml'


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def layout():
    # Parse the generated C++ used on both platforms, including the
    # actual split, mask, blinding and Gaussian schedules.
    with tempfile.TemporaryDirectory() as tmp:
        header = Path(tmp) / 'compact36.hpp'
        runpy.run_path(str(AMPERE / 'compact36.py'))['stage'](header)
        source = header.read_text()
    cap = runpy.run_path(str(SPARK / 'security.py'))['Cap'](source)
    check('constexpr u64 Q36 = (1ULL << 36) - 303ULL' in source, 'Q36')
    check('constexpr u64 P = PRIME61;' in source, 'bridge modulus')
    check('constexpr int Limbs = 11, Reps = 5' in source, 'cross-field lift')
    check((cap.Root, cap.Blind, cap.Base, cap.Planes, cap.Small) == (6, 23, 149, 5, 42), 'prefix')
    check((cap.LeafRank, cap.LeafSecret, cap.ColumnOp) == (27, 24, 289), 'leaf')
    check(cap.cols == [32, 12, 8, 6, 3] and cap.ranks == [5, 5, 5, 5, 27], 'hop keys')
    check(cap.planes == [3, 2, 2, 2, 0] and (cap.Wide, cap.WideDen) == (12, 1), 'schedule')
    check('static_assert(LogM == 289 && LogMDen == 288)' in source, 'rejection factor')
    check('3 * total <= 4 * u128(z.size()) * var' in source and 'sq > 196 * u128(var)' in source,
          'reader response bounds')
    outer = (HERE / 'outer.hpp').read_text().split('#ifdef RV_RUNS', 1)[1].split('#elif', 1)[0]
    check('splitHeights[] = {2 * H, H}' in outer, 'p61 heights')
    check('longHeights[] = {2 * H, H, H}' in outer, 'long p61 heights')
    check('blockRank = 20;' in outer and 'splitRank = 20,' in outer, 'p61 ranks')
    check('proof.append(w.prove' in (HERE / 'tucked.hpp').read_text(), 'missing R36 prefix')
    return cap


def shapes(path):
    # The fixed profiles cover all twelve warm layouts. --profile checks every
    # distinct runtime shape from a CONE_PROFILE=1 capture.
    if not path:
        for rings in (9718, 10776, 11052, 11098, 12708, 12984, 13858):
            yield rings, None
        return
    groups = []
    for line in path.read_text().splitlines():
        if 'cap=shape ' in line:
            row = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)}
            if row['step'] == 0:
                groups.append([])
            groups[-1].append(row)
    check(groups, 'no cap shapes')
    for group in groups:
        check(len(group) == 5, 'incomplete cap trace')
        yield group[0]['rings'], group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path)
    args = parser.parse_args()
    cap = layout()
    print('RV block and two or three split keys: p61 rank 20, D=64')
    print('R36 prefix and fold roots: rank 6, 23 blinding rings')
    print('R36 columns: 32 -> 12 -> 8 -> 6 -> 3, ranks 5,5,5,5,27')
    print('R36 leaf: 51 blinding rings, 24 secret rings, operator bound 17')
    # Use the published 19,384-ring profile as a regression ceiling for
    # the absolute response limit. Check each proof's actual dimensions.
    reference = cap.run(19384, cap.Planes)[-1]
    for rings, observed in shapes(args.profile):
        check(0 < rings <= 19384, 'outside reference layout')
        hops = cap.run(rings, cap.Planes)
        if observed:
            for got, want in zip(observed, hops, strict=True):
                check(all(got.get(k) == want[k] for k in
                          ('step', 'rings', 'm', 'h', 'n', 'rank', 'next', 'var', 'shift', 'threes', 'twos')),
                      f'runtime mismatch at hop {want["step"]}')
        leaf = hops[-1]
        check(144 * leaf['shift'] <= leaf['var'], 'shift bound')
        check(196 * leaf['var'] < ((2**36 - 303) // 2)**2, 'coordinate wrap')
        check(leaf['n'] * leaf['var'] <= reference['n'] * reference['var'], 'response bound')
        print(f"{rings} rings, {leaf['n'] * 64} response coordinates, variance {leaf['var']}")
    print('PASS parameter and norm regression. The 135-bit PQ target remains uncertified.')


if __name__ == '__main__':
    main()
