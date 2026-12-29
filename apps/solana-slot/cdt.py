"""Generate the full magnitude CDF for integer sampling with sigma 8."""
from decimal import Decimal, localcontext

with localcontext() as ctx:
    ctx.prec = 130
    weights = [Decimal(1)] + [2 * (-Decimal(i * i) / 128).exp() for i in range(1, 161)]
    total = sum(weights)
    scale = 1 << 128
    cuts = []
    for i in range(1, len(weights)):
        cut = int((sum(weights[:i]) * scale / total).to_integral_value())
        if cut == scale:
            break
        cuts.append(cut)
    assert all(x < y for x, y in zip(cuts, cuts[1:]))
    assert scale // 21 < cuts[0] < scale // 20 and cuts[-1] > scale - 100
    for c in cuts:
        print(f"(u128(0x{c >> 64:016x}ULL) << 64) | 0x{c % (1 << 64):016x}ULL,")
