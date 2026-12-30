# SPDX-License-Identifier: AGPL-3.0-or-later
"""Integer CDT and Bernoulli coins for PM60. Neither sampler is constant-time."""
from functools import lru_cache
import numpy as np

BITS = 256
PREC = BITS + 128
UNIT = 1 << PREC


def exp_minus(n, d):
    """Floor approximation to 2^PREC exp(-n/d) with integer arithmetic.

    Reduce to [0, 1/256], sum the alternating series, then square.
    The guard bits cover rounding at every step including the CDT recurrence.
    """
    if n <= 0:
        return UNIT
    if n >= PREC*d:
        return 0
    shifts = max(0, (256*n//d).bit_length())
    d <<= shifts
    t = v = UNIT
    i = 0
    while t:
        i += 1
        t = (t*n)//(d*i)
        v += -t if i & 1 else t
    for _ in range(shifts):
        v = (v*v) >> PREC
    return v


class GaussCDT:
    """Signed discrete Gaussian, 22 sigma truncation and 256 random bits.

    Generate w[k+1]/w[k] = exp(-(2k+1)/(2*sigma^2)) by a geometric
    recurrence. The integer CDF ends at exactly 2^256. Use the high word
    for the vector lookup and resolve *all* ties with the remaining words.
    """
    def __init__(self, sigma=1024):
        self.sigma = sigma
        # Enclose both initial ratios in outward-rounded integer intervals.
        # For arguments <= 1 there are at most nine squarings and fewer
        # than 50 alternating terms. Each term contributes <2 ulps before
        # squaring. 2^20 ulps covers propagation and every rounding.
        def bounds(d):
            mid = exp_minus(1, d)
            return mid-(1 << 20), mid+(1 << 20)

        def mul(a, b):
            return a[0]*b[0] >> PREC, (a[1]*b[1]+UNIT-1) >> PREC

        w = (UNIT, UNIT)
        ratio, step = bounds(2*sigma*sigma), bounds(sigma*sigma)
        sums = [w]
        for _ in range(22*sigma):
            w = mul(w, ratio)
            ratio = mul(ratio, step)
            sums.append((sums[-1][0]+2*w[0], sums[-1][1]+2*w[1]))
        # Bound prefix/(prefix+tail) monotonically, retaining the common
        # prefix in both places even at the very last nonzero masses.
        self.cut = []
        for a, b in sums:
            low = (a << BITS)//(a + (sums[-1][1]-b))
            high = (b << BITS)//(b + (sums[-1][0]-a))
            if low != high:
                raise ArithmeticError("ambiguous CDT cut")
            self.cut.append(low)
        self.hi = np.array([x >> 192 for x in self.cut[:-1]], np.uint64)

    def draw(self, n, rnd):
        from bisect import bisect_right
        raw = rnd(32*n)
        high = np.frombuffer(raw, '<u8').reshape(n, 4)[:, 3]
        mag = np.searchsorted(self.hi, high).astype(np.int64)
        for j in np.flatnonzero(high == self.hi[np.minimum(mag, len(self.hi)-1)]):
            mag[j] = bisect_right(self.cut, int.from_bytes(raw[32*j:32*j+32], 'little'))
        sign = np.unpackbits(np.frombuffer(rnd((n+7)//8), np.uint8))[:n]
        return np.where(sign, -mag, mag)


@lru_cache(None)
def get_cdt(sigma=1024):
    return GaussCDT(sigma)


def norm_sq(x):
    v = np.asarray(x, np.int64).ravel()
    if v.size and v.size % 32 == 0 and v.min() >= -(1 << 28) and v.max() <= 1 << 28:
        return sum(map(int, np.sum(v.reshape(-1, 32)**2, axis=1)))
    return sum(int(a)*int(a) for a in v)


# Convolve four independent CDTs. Each widening by 128 leaves conditional
# width >= 1024/sqrt(16385) for smoothing over the integer coset.
VAR = 1024**2 * sum(128**(2*i) for i in range(4))


def wide(n, rnd):
    x = get_cdt().draw(4*n, rnd).reshape(4, n)
    return ((x[0]*128 + x[1])*128 + x[2])*128 + x[3]


def accept(y, shift, rnd):
    """Lyubashevsky rejection, M = exp(1 + 1/800), whole opening."""
    if 400*norm_sq(shift) > VAR:
        return False
    delta = norm_sq(y + shift) - norm_sq(y)
    threshold = exp_minus(801*VAR + 400*delta, 800*VAR) >> (PREC-BITS)
    return int.from_bytes(rnd(BITS//8), 'little') < threshold
