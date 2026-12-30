"""Core-SVP estimates for every commitment key of the R36 opening.

Module-SIS: the shortest vector BKZ-b finds in a q-ary lattice with n equations,
minimised over the sub-dimension. Module-LWE: primal uSVP and dual attacks. A
block size b costs 0.292 b bits classically and 0.257 b bits quantumly.

These are heuristic estimates of known lattice attacks on the stated norms. They
are not proofs and say nothing about the protocol's extraction argument. Only the
terminal key is estimated at a norm the verifier enforces. Every other key is
estimated at the distance between two vectors of the honest shape, and the
largest norm it tolerates at the target is printed beside it.

    python3 -B security.py --profile LOG

LOG is the stderr of a run with CONE_PROFILE=1. The script rebuilds the public
layout from the constants in csrc/cap.cpp and must reproduce every shape line.
"""
from math import e, isqrt, log, log2, pi, sqrt
from pathlib import Path
import argparse
import re
import sys

D = 64
Q36 = 2**36 - 303
QUANTUM, CLASSICAL, TARGET = 0.257, 0.292, 135.0


def delta(b):
    return ((pi * b) ** (1 / b) * b / (2 * pi * e)) ** (1 / (2 * (b - 1)))


def sis_block(n, logq, logbeta):
    """Smallest block size whose reduced basis contains a vector of norm <= beta."""
    if logbeta >= logq:
        return 0
    for b in range(50, 4000):
        ld = log2(delta(b))
        d = max(n + 1, round(sqrt(n * logq / ld)))
        if d * ld + n * logq / d <= logbeta:
            return b
    return 4000


def sis_tolerance(n, logq):
    """Largest log2 norm, in steps of 0.05, at which the key still meets the target."""
    best, x = 0.0, 4.0
    while x < logq:
        if QUANTUM * sis_block(n, logq, x) >= TARGET:
            best = x
        x += 0.05
    return best


def lwe_primal(n, m, logq, sigma):
    for b in range(50, 3000):
        ld = log2(delta(b))
        for samples in range(max(1, m // 32), m + 1, max(1, m // 32)):
            d = n + samples + 1
            if d > b and log2(sigma * sqrt(b)) <= (2 * b - d - 1) * ld + samples * logq / d:
                return b
    return 3000


def lwe_dual(n, m, logq, sigma):
    best = 4000.0
    for b in range(50, 3000):
        ld = log2(delta(b))
        for samples in range(max(1, m // 32), m + 1, max(1, m // 32)):
            d = n + samples
            length = 2 ** ((d - 1) * ld + n * logq / d)
            tau = length * sigma / 2**logq
            advantage_bits = 2 * pi * pi * tau * tau / log(2)
            repeats = max(0.0, 2 * advantage_bits - 0.2075 * b)
            best = min(best, b + repeats / QUANTUM)
        if best <= b:
            break
    return best


def constants(text, names):
    out = {}
    for name in names:
        m = re.search(r"\b" + name + r"\s*=\s*([0-9]+)", text)
        assert m, name
        out[name] = int(m.group(1))
    return out


def array(text, name):
    m = re.search(r"\b" + name + r"\[\]\s*=\s*\{([^}]*)\}", text)
    assert m, name
    return m.group(1)


def lg(n):
    return (n - 1).bit_length()


def root_up(x):
    r = isqrt(x)
    return r if r * r == x else r + 1


class Cap:
    """The public layout and norm limits of csrc/cap.cpp, in the same integers."""

    def __init__(self, text):
        c = constants(text, ["Blind", "Root", "FinalRoot", "Base", "Planes", "Small", "ColumnOp",
                             "Wide", "WideDen", "LeafRank", "LeafSecret"])
        self.__dict__.update(c)
        assert "Digit = Base / 2" in text and "LeafBlind = LeafRank + LeafSecret" in text
        assert "Small2 = 64 * Small * Small, Digit2 = 64 * Digit * Digit" in text
        self.digit = self.Base // 2
        self.small2, self.digit2 = 64 * self.Small**2, 64 * self.digit**2
        self.row = dict(zip(map(int, array(text, "width").split(",")), map(int, array(text, "limit").split(","))))
        self.cols = [int(x) for x in array(text, "cols").split(",")]
        self.ranks = [self.LeafRank if "LeafRank" in x else int(x) for x in array(text, "ranks").split(",")]
        self.planes = [int(x) for x in array(text, "planes").split(",")]
        m = re.search(r"3 \* total <= 4 \* u128\(z\.size\(\)\) \* var", text)
        assert m, "terminal norm check"
        assert "sq > 196 * u128(var)" in text

    def run(self, rings, pad):
        limits = [self.small2] * rings
        limits[rings - pad:] = [self.digit2] * pad
        hops = []
        for step, (m, rank, dz) in enumerate(zip(self.cols, self.ranks, self.planes)):
            leaf = dz == 0
            h = -(-rings // m)
            slots = lg(h) + 3
            variables = slots + lg(m)
            nmask = 2 * variables if dz else slots + variables
            maskrings = -(-nmask // 8) * self.Planes
            n = h + (1 if dz else maskrings + self.LeafRank + self.LeafSecret)
            cm = m * rank * self.Planes + maskrings + self.Blind
            ev = m * self.Planes + self.Blind
            off = n * dz
            nxt = off + cm + ev

            def limit(j, r):
                if r < h:
                    i = j * h + r
                    return limits[i] if i < len(limits) else 0
                return self.digit2 if leaf and r < h + maskrings else self.small2

            column = [sum(limit(j, r) for r in range(n)) for j in range(m)]
            total = [sum(limit(j, r) for j in range(m)) for r in range(n)]
            hop = dict(step=step, rings=rings, m=m, h=h, n=n, rank=rank, next=nxt, var=0, threes=0, twos=0, shift=0,
                       column=max(column), leaf=leaf)
            if leaf:
                shift = self.row[m] * sum(total)
                need = -(-shift * self.Wide**2 // self.WideDen**2)
                var = 0
                for a in range(25):
                    v = 64
                    for _ in range(a):
                        v = 9 * v + 64
                    for b in range(7):
                        if v >= need and v < 1 << 62 and (not var or v < var):
                            var, hop["threes"], hop["twos"] = v, a, b
                        v = 4 * v + 64
                assert var and 196 * var < (Q36 // 2) ** 2
                hop.update(var=var, shift=shift)
            else:
                out = [self.digit2] * nxt
                for r in range(n):
                    norm = root_up(self.row[m] * total[r])
                    for _ in range(dz - 1):
                        norm = (norm + 8 * self.digit + self.Base - 1) // self.Base
                    out[r * dz + dz - 1] = norm * norm
                out[off + cm - self.Blind:off + cm] = [self.small2] * self.Blind
                out[nxt - self.Blind:] = [self.small2] * self.Blind
                hop.update(cm_root=sum(out[off:off + cm]), ev_root=sum(out[off + cm:]))
                limits = out
            hops.append(hop)
            rings = nxt
        return hops


def profile_lines(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("cap=shape "):
            row = {k: int(float(v)) for k, v in (item.split("=") for item in line.split()[1:])}
            if row not in rows:
                rows.append(row)
    return rows


def report(args):
    here = Path(__file__).resolve().parent
    cap = Cap((here / "csrc" / "cap.cpp").read_text())
    terminal = (here / "src" / "terminal.rs").read_text()
    assert "const IMAGE: usize = 6 * 64;" in terminal and "const FINAL_IMAGE: usize = 7 * 64;" in terminal
    assert "const BLIND: usize = 23 * 64;" in terminal
    assert cap.Root == 6 and cap.FinalRoot == 7 and cap.Blind == 23
    lift = (here / "csrc" / "plane_lift.hpp").read_text()
    assert "static_assert(Aux == 6)" in lift
    aux = 6
    rings, roots = args.rings, args.roots
    folds = []
    if args.profile:
        shape = profile_lines(args.profile)
        assert shape, "no cap=shape lines"
        rings = shape[0]["rings"]
        layout = re.search(r"^bridge_roots=(\d+) final_digits=(\d+) folded_coeffs=(\d+)$",
                           Path(args.profile).read_text(), re.M)
        assert layout, "missing bridge layout"
        roots, digits, folded = map(int, layout.groups())
        assert 0 < 2 * folded <= digits and (3 * digits - folded) % D == 0
        assert args.roots is None or args.roots == roots
        final = (3 * digits - folded) // D + cap.Blind
        assert rings == roots * (10 * 7 * 256 // D + cap.Blind) + final + aux + cap.Planes
        folds = [tuple(map(int, row)) for row in re.findall(
            r"^digit_hop=(\d+) input=(\d+) h=(\d+) k=(\d+)$", Path(args.profile).read_text(), re.M)]
        assert 2 * len(folds) + 3 == roots
        carry = None
        for step, (hop, size, h, k) in enumerate(folds, 2):
            assert hop == step and (carry is None or carry == size)
            assert h == 1 << lg(h) and 4096 <= h <= 1 << 20 and k == -(-size // h)
            mask = 24 * lg(k * h) + 12
            carry = 2 * h + 10240 * k + 4 * 5120 + (-(-mask // 1024)) * 1024
        assert carry == digits and folded == folds[-1][2] + 5120
    if roots is None:
        roots = 9
    hops = cap.run(rings, cap.Planes)
    if args.profile:
        for want, got in zip(shape, hops):
            for key, value in want.items():
                assert got[key] == value, (key, value, got[key])
        assert len(shape) == len(hops)
    logq = log2(Q36)
    blind_sigma = sqrt((85 * 85 - 1) / 12)
    ok = True
    sis, lwe = [], []

    def sis_row(name, rank, lognorm):
        nonlocal ok
        b = sis_block(rank * D, logq, lognorm)
        sis.append((name, rank, lognorm, sis_tolerance(rank * D, logq), QUANTUM * b, CLASSICAL * b))
        ok &= QUANTUM * b >= TARGET

    def lwe_row(name, secret, samples, logmod, sigma, degree=D):
        nonlocal ok
        b = min(lwe_primal(secret * degree, samples * degree, logmod, sigma),
                lwe_dual(secret * degree, samples * degree, logmod, sigma))
        lwe.append((name, secret, sigma, QUANTUM * b, CLASSICAL * b))
        ok &= QUANTUM * b >= TARGET

    leaf = hops[-1]
    length = D * leaf["n"]
    sigma = sqrt(leaf["var"])
    alpha = cap.Wide / cap.WideDen
    # The verifier accepts ||z||^2 <= (4/3) sigma^2 length. Two transcripts that
    # differ in one challenge give c' t = A z' with ||z'|| <= 2B and operator norm
    # of c' at most 2T. Two such relaxed openings of one image give a kernel
    # vector of norm at most 2 (2T) (2B).
    response = sqrt(4 / 3 * length) * sigma
    collision = 8 * sqrt(cap.ColumnOp) * response
    sis_row("terminal key, relaxed-opening collision", leaf["rank"], log2(collision))
    for hop in hops[:-1]:
        sis_row(f"fold {hop['step']} column key, two honest columns", hop["rank"], log2(2 * sqrt(hop["column"])))
    digit = 2 * sqrt((10 * 7 * 256 // D + cap.Blind) * cap.small2)
    sis_row(f"{roots} deferred 61-bit root images, two honest preimages", cap.Root, log2(digit))
    last = rings - aux - cap.Planes - roots * (10 * 7 * 256 // D + cap.Blind)
    assert last > cap.Blind
    sis_row(f"final digit root ({last} rings), two honest preimages", cap.FinalRoot,
            log2(2 * sqrt(last * cap.small2)))
    for hop in hops[:-1]:
        sis_row(f"fold {hop['step']} commitment root, two honest preimages", cap.Root,
                log2(2 * sqrt(hop["cm_root"])))
        sis_row(f"fold {hop['step']} evaluation root, two honest preimages", cap.Root,
                log2(2 * sqrt(hop["ev_root"])))
    lwe_row("terminal column images, uniform base-85 secrets", cap.LeafSecret, leaf["rank"], logq, blind_sigma)
    lwe_row("final digit root image, uniform base-85 secrets", cap.Blind - cap.FinalRoot, cap.FinalRoot, logq,
            blind_sigma)
    lwe_row("R36 root images, uniform base-85 secrets", cap.Blind - cap.Root, cap.Root, logq, blind_sigma)
    # The 61-bit commitments of src/ntt.rs: rank seven over degree 256, with
    # blinding rings from the sigma = 8 sampler. Its largest columns hold 2^20
    # signed 16-bit digits.
    ntt = (here / "src" / "ntt.rs").read_text()
    assert "pub const D: usize = 256;" in ntt and "pub const RANK: usize = 7;" in ntt
    assert "(RANK + SECRET).next_multiple_of(4) * D" in ntt and "Width::BASE" in ntt
    secret = int(re.search(r"pub const SECRET: usize = ([0-9]+);", ntt).group(1))
    blind = -(-(7 + secret) // 4) * 4
    logp = log2(2**61 - 49663)
    b = sis_block(7 * 256, logp, log2(2 * 32768 * sqrt(1 << 20)))
    sis.append(("61-bit column keys, two honest 2^20-digit columns", 7, log2(2 * 32768 * sqrt(1 << 20)),
                sis_tolerance(7 * 256, logp), QUANTUM * b, CLASSICAL * b))
    ok &= QUANTUM * b >= TARGET
    lwe_row("61-bit column and root images, sigma = 8 secrets", blind - 7, 7, logp, 8.0, degree=256)

    for hop, size, h, k in folds:
        print(f"digit hop {hop} input={size} h={h} k={k}, covered by the 2^20 column bound")
    print(f"q = 2^36 - 303, D = {D}, bridge {rings} rings, alpha = {alpha:g}, "
          f"M = {pow(e, 12 / alpha + 1 / (2 * alpha * alpha)):.2f}")
    print(f"terminal: {leaf['m']} columns of {leaf['n']} rings, sigma = 2^{log2(sigma):.2f} "
          f"(radix-three steps {leaf['threes']}, radix-two steps {leaf['twos']}), "
          f"||shift|| <= 2^{log2(leaf['shift']) / 2:.2f}, ||z|| <= 2^{log2(response):.2f}, "
          f"operator bound {sqrt(cap.ColumnOp):g}")
    print(f'{"Module-SIS":58s}{"rank":>5s}{"log2 norm":>10s}{"tolerates":>10s}{"PQ bits":>9s}{"classical":>10s}')
    for name, rank, norm, tolerance, pq, cl in sis:
        print(f"{name:58s}{rank:5d}{norm:10.2f}{tolerance:10.2f}{pq:9.1f}{cl:10.1f}")
    print(f'{"Module-LWE":58s}{"rings":>5s}{"sigma":>10s}{"":>10s}{"PQ bits":>9s}{"classical":>10s}')
    for name, secret, s, pq, cl in lwe:
        print(f"{name:58s}{secret:5d}{s:10.1f}{'':>10s}{pq:9.1f}{cl:10.1f}")
    print("PASS" if ok else "FAIL", f"target {TARGET:g} post-quantum bits at {QUANTUM} b on every row")
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", help="stderr of a CONE_PROFILE=1 run")
    parser.add_argument("--rings", type=int, default=12649, help="bridge rings when no profile is given")
    parser.add_argument("--roots", type=int, help="deferred 61-bit roots (default from layout)")
    sys.exit(0 if report(parser.parse_args()) else 1)
