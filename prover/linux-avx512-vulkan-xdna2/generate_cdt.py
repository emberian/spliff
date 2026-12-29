"""Magnitude CDF for a discrete Gaussian, sigma 16384, cut at 14 sigma."""

import argparse
from decimal import Decimal, localcontext
from pathlib import Path


def table():
    sigma = 16384
    with localcontext() as ctx:
        ctx.prec = 96
        # w(n+1)/w(n) = exp(-(2n+1)/(2*sigma^2)).
        ratio = (-Decimal(1) / (2 * sigma * sigma)).exp()
        step = ratio**2
        weight = Decimal(1)
        total = Decimal(1)
        cuts = []
        for _ in range(14 * sigma):
            cuts.append(total)
            weight *= ratio
            total += 2 * weight
            ratio *= step
        for x in cuts:
            c = int(x * (1 << 128) / total)
            if c < 1 << 128:
                yield c.to_bytes(16, "little")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--q36", action="store_true", help="use v5 response parameters")
    args = parser.parse_args()
    factors, scale = (58, 8192) if args.q36 else (54, 512)
    args.output.write_bytes(b"".join(table()))
    # Binary factors for exp(-x / (2 sigma^2)), Q192, little endian.
    with localcontext() as ctx:
        ctx.prec = 96
        with args.output.open("ab") as out:
            for i in range(factors):
                f = (-Decimal(1 << i) / (2 * 16384**2 * (scale**2 + 1))).exp()
                out.write(int(f * (1 << 192)).to_bytes(24, "little"))
