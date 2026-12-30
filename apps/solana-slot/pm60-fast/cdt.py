"""Generate integer magnitude cuts and fixed-point rejection factors."""

from decimal import Decimal, localcontext


def constants(precision):
    with localcontext() as ctx:
        ctx.prec = precision

        def cuts(s):
            w = [(-Decimal(i * i) / (2 * s * s)).exp() for i in range(s * 20)]
            total = 2 * sum(w) - 1
            running = 0
            a = []
            for i, x in enumerate(w):
                running += (2 if i else 1) * x
                c = int(running * (1 << 192) / total)
                if c >= (1 << 192) - 1:
                    break
                a.append(c)
            return a

        var = 256**2 * sum(32 ** (2 * i) for i in range(7))
        fac = [
            int((-Decimal(1 << i) / (2 * var)).exp() * (1 << 192)) for i in range(86)
        ]
        return cuts(7), cuts(256), fac


data = constants(110)
assert data == constants(180)
for name, values in zip(("small_cdf", "wide_cdf", "bernoulli"), data):
    print("constexpr array<u64,3>", name, "[]={")
    for v in values:
        print(
            "{"
            + ",".join(
                "0x%016xULL" % ((v >> i) & ((1 << 64) - 1)) for i in (0, 64, 128)
            )
            + "},"
        )
    print("};")
