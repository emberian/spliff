"""Reproduce tables.bin with only Python's correctly rounded decimal operations."""
from decimal import Decimal as D, getcontext, ROUND_HALF_UP
from pathlib import Path
from struct import pack

getcontext().prec = 80
def quantize(x, bits):
    return int((x * (1 << bits)).to_integral_value(rounding=ROUND_HALF_UP))

tables = bytearray()
for i in range(1024):
    x = -D(i) / 64
    y = x.exp()
    sigmoid = y / (1 + y)
    for value in (x * sigmoid, sigmoid, (1 + y).ln(), y):
        tables.extend(pack('<i', quantize(value, 20)))

# Unit rotations at position one. All angles are at most one radian.
for i in range(32):
    x = D(10_000_000) ** (-D(i) / 32)
    c, s = D(1), x
    cos, sin = c, s
    for j in range(2, 64, 2):
        c *= -x*x / ((j-1)*j)
        s *= -x*x / (j*(j+1))
        cos += c
        sin += s
    tables.extend(pack('<qq', quantize(cos, 48), quantize(sin, 48)))
Path(__file__).with_name('tables.bin').write_bytes(tables)
