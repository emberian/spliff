#!/usr/bin/env python3
"""Exact integer checks for the implementation. No lattice hardness estimates."""
from math import gcd, isqrt, prod

P = 2**60 - 399
ZETA = 155081206635847819


def require(condition, name):
    if not condition:
        raise ValueError(name)


def check():
    # Lucas witness and factors from Spliff.SingleRingZeroBridge.lucas60.
    factors = (2, 2, 2, 2, 3, 7, 23, 71, 555767, 3780781)
    require(prod(factors) == P-1 and pow(15, P-1, P) == 1, "Lucas product")
    for q in set(factors):
        require(all(q % d for d in range(2, isqrt(q)+1)), "prime factor")
        require(gcd(pow(15, (P-1)//q, P)-1, P) == 1, "Lucas order")
    require(P % 32 == 17 and pow(ZETA, 8, P) == P-1, "order 16")
    roots = {pow(ZETA, j, P) for j in range(1, 16, 2)}
    require(len(roots) == 8 and all(pow(w, 8, P) == P-1 for w in roots), "slot roots")
    for d in (64, 128):
        # Irreducible factor degree = order of P modulo 2d.
        order = next(i for i in range(1, d+1) if pow(P, i, 2*d) == 1)
        require(order == d//8, "slot degree")
    require(63**8 * 8**4 < P < 64**8 * 8**4, "strict unit threshold")
    require(5**64 > 2**128 and 2*2 <= 63, "challenge alphabet")
    require(128*(P-1)**2 < 2**128, "dot product")
    require(22*8*(P-1)**2+P < 2**128, "terminal partial")
    require(65536*255 < 2**31, "byte planes")
    for k, tau in ((256, 18), (1024, 19)):
        height = (65536//k)*27648
        blocks = (height+65535)//65536
        bound = k*127
        require(2*height*bound**2 < P//2, "honest integer Gram residual")
        require(blocks*127*bound < 2**31, "fold int32")
        require(2*blocks*127*bound < 257**4, "balanced digit capacity")
        require(blocks*127*bound*tau*127 < 2**63, "mixed column int64")
        print(f"K={k} tau={tau} rows<={height} blocks<={blocks} folded_abs<={blocks*127*bound}")
    print("PASS Prime, roots, dimensions and arithmetic bounds. No security bit claim.")


if __name__ == "__main__":
    check()
