"""Core-SVP estimates for the commitment keys used by the RV64IM receipts.

Module-SIS: the shortest vector BKZ-b finds in a q-ary lattice with n equations,
minimised over the sub-dimension. Module-LWE: primal uSVP and dual attacks, as in
the Dilithium and Kyber parameter scripts. A block size b costs 0.292 b bits
classically and 0.265 b bits quantumly. These are heuristic estimates of known
lattice attacks. They are not proofs, and they say nothing about the protocol's
extraction argument. Run `python3 -B security.py` to print the table and check
the constants against the C++ headers.
"""
from math import e, exp, log, log2, pi, sqrt
from pathlib import Path
import re
import sys

D = 64
QUANTUM, CLASSICAL = 0.265, 0.292


def delta(b):
    return ((pi * b) ** (1 / b) * b / (2 * pi * e)) ** (1 / (2 * (b - 1)))


def sis_block(n, logq, logbeta, columns):
    """Smallest block size whose reduced basis contains a vector of norm <= beta."""
    if logbeta >= logq:
        return 0
    for b in range(50, 4000):
        ld = log2(delta(b))
        d = min(columns, max(n + 1, round(sqrt(n * logq / ld))))
        if d * ld + n * logq / d <= logbeta:
            return b
    return 4000


def lwe_primal(n, m, logq, sigma):
    best = 4000
    for b in range(50, 2000):
        ld = log2(delta(b))
        for samples in range(max(1, m // 16), m + 1, max(1, m // 16)):
            d = n + samples + 1
            if d <= b:
                continue
            if log2(sigma * sqrt(b)) <= (2 * b - d - 1) * ld + samples * logq / d:
                best = min(best, b)
                break
        if best < 4000:
            break
    return best


def lwe_dual(n, m, logq, sigma):
    best = 4000.0
    for b in range(50, 2000):
        ld = log2(delta(b))
        for samples in range(max(1, m // 16), m + 1, max(1, m // 16)):
            d = n + samples
            length = 2 ** ((d - 1) * ld + n * logq / d)
            tau = length * sigma / 2 ** logq
            advantage_bits = 2 * pi * pi * tau * tau / log(2)
            repeats = max(0.0, 2 * advantage_bits - 0.2075 * b)
            best = min(best, b + repeats / QUANTUM)
        if best <= b:
            break
    return best


def bits(block):
    return QUANTUM * block, CLASSICAL * block


def constant(text, name):
    m = re.search(r'\b' + name + r'\s*=\s*([0-9]+)', text)
    assert m, name
    return int(m.group(1))


def report():
    here = Path(__file__).resolve().parent
    tucked = (here / 'tucked.hpp').read_text()
    outer = (here / 'outer.hpp').read_text()
    rank = constant(tucked, 'rank')
    blind = constant(tucked, 'blindRings')
    capacity = constant(tucked, 'capacity')
    assert 'padRings = blindRings / 2;' in tucked and 'height = capacity + padRings * D;' in tucked
    assert 'maskCoefficients = 2 * D * limbs, maskRows = maskCoefficients + 3 * limbs * D;' in tucked
    assert 'rows = height + maskRows, stride = 2 * rows;' in tucked
    mask_rows = 2 * D * 4 + 3 * 4 * D
    level = constant(tucked, 'noiseLevel')
    operator = constant(tucked, 'operatorBound')
    ratio = int(re.search(r'RV_RUNS.*?shiftRatio\s*=\s*([0-9]+)', outer, re.S).group(1))
    split = int(re.search(r'RV_RUNS.*?splitRank\s*=\s*([0-9]+)', outer, re.S).group(1))
    logq = log2(2 ** 61 - 1)
    variance = 64
    for _ in range(level):
        variance = 9 * variance + 64
    sigma = sqrt(variance)
    length = 2 * (capacity + blind // 2 * D + mask_rows)
    percent = constant(tucked, 'normPercent')
    assert length * percent <= 22784 * 135, 'absolute response bound exceeds v8'
    # The verifier accepts ||z||^2 <= percent/100 * sigma^2 * length. Two transcripts with
    # different challenges give c' U = A z' with ||z'|| <= 2B. Two such relaxed
    # openings of one root give a kernel vector of norm <= 2 * (2T) * (2B).
    response = sqrt(percent * length / 100) * sigma
    collision = 8 * operator * response
    rows = []
    b = sis_block(rank * D, logq, log2(collision), length)
    rows.append(('terminal key, relaxed-opening collision', rank, log2(collision), *bits(b)))
    # Inner keys bind signed 16-bit digit columns. Report the largest collision
    # norm for which each key still meets the target.
    limit = max(x / 4 for x in range(80, 240) if bits(sis_block(split * D, logq, x / 4, 1 << 20))[0] >= 135)
    rows.append(('cascade keys, largest 135-bit collision norm', split, limit, 135.0, 135.0 * CLASSICAL / QUANTUM))
    honest = log2(2 * 32768 * sqrt(131072))
    b = sis_block(split * D, logq, honest, 1 << 20)
    rows.append(('cascade keys, two honest digit columns', split, honest, *bits(b)))
    byte = sqrt((256 * 256 - 1) / 12)
    # The root and the three evaluation rings are 23 module equations in the
    # sixty blinding rings. The remaining rings are the LWE secret.
    n = (blind - rank - 3) * D
    hide = min(lwe_primal(n, (rank + 3) * D, logq, byte), lwe_dual(n, (rank + 3) * D, logq, byte))
    print(f'p = 2^61-1, D = {D}, shift ratio {ratio}, sigma = 2^{log2(sigma):.2f} (level {level})')
    print(f'terminal response: {length} coefficients, ||z|| <= 2^{log2(response):.2f}, operator bound {operator}')
    print(f'{"Module-SIS":48s}{"rank":>5s}{"log2 norm":>11s}{"PQ bits":>9s}{"classical":>10s}')
    for name, r, norm, pq, cl in rows:
        print(f'{name:48s}{r:5d}{norm:11.2f}{pq:9.1f}{cl:10.1f}')
    pq, cl = bits(hide)
    print(f'{"Module-LWE":48s}{"rings":>5s}{"sigma":>11s}{"PQ bits":>9s}{"classical":>10s}')
    print(f'{"terminal blinding, byte secrets":48s}{blind:5d}{byte:11.1f}{pq:9.1f}{cl:10.1f}')
    ok = rows[0][3] >= 135 and rows[2][3] >= 135 and pq >= 135 and ratio >= 144 and blind >= rank + 10
    print('PASS' if ok else 'FAIL', 'every estimate is at least 135 post-quantum bits' if ok else 'target of 135 post-quantum bits')
    return ok


if __name__ == '__main__':
    sys.exit(0 if report() else 1)
