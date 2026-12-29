#!/usr/bin/env python3
"""Lattice estimate for the compact commitment parameters. Exits 1 below target.

Reads the constants from src/, rebuilds the wire layout (checked against
every proof length in the result CSVs) and estimates each commitment layer:

  binding  Module-SIS in the l2 norm over p = 2^61 - 1, as SVP in the q-ary
           lattice under the geometric series assumption, with the Chen
           root-Hermite factor.
  hiding   leftover hash lemma on the blind suffix where it applies,
           otherwise Module-LWE by the primal uSVP estimate (Alkim et al.).

Core-SVP exponents: 0.292 b classical, 0.265 b quantum (Laarhoven) and
0.257 b quantum (Chailloux-Loyer). The gate uses 0.257 b.

These are hardness estimates for stated norms. The protocol has no
extraction proof, so only the terminal norm is one the verifier enforces.
The others are stipulated below and printed as such.
"""
import argparse
import csv
import itertools
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG_Q = math.log2(2**61 - 1)
CLASSICAL, LAARHOVEN, CHAILLOUX_LOYER = 0.292, 0.265, 0.257
TARGET_BITS = 135        # every opening
TARGET_STAGE1_BITS = 275  # before a square-root rewinding loss
LOG_BETA_STEP = 38.0     # stipulated l2 extraction norm of one opening
LOG_BETA_UNIQ = 39.0     # two such openings of one stage-1 commitment
LHL_SLACK_BITS = 256     # 2 * 128 for the leftover hash lemma
PROOF_LIMIT = 96_000
LLL_LOG_DELTA = math.log2(1.0219)
SHAPES = {"sha16": (27136, 16384), "sha64": (27136, 65536),
          "simon": (17408, 65536), "blake3": (18688, 65536)}
# A layout that meets the gates, found by --search. Heights, pad rings, terms.
CANDIDATE = dict(height=[65536, 65536, 131072, 32768, 16384, 16384, 20480],
                 pad=32, terms=22, bank_pairs=29)


def log2_delta(b):
    """Chen (2013). The formula is not meaningful below b = 50."""
    return math.log2((math.pi * b) ** (1 / b) * b / (2 * math.pi * math.e)) / (2 * (b - 1))


def shortest(n, m, log_delta):
    """log2 of the shortest vector reduction reaches in {x : Ax = 0 mod q}."""
    d = min(m, max(n + 1, round(math.sqrt(n * LOG_Q / log_delta))))
    return min((t - 1) * log_delta + n * LOG_Q / t
               for t in {d, max(n + 1, d - 1), min(m, d + 1)})


def sis_blocksize(n, m, log_beta):
    """Smallest BKZ block size that finds a kernel vector of norm beta.

    0 when LLL already does, 1 when some block size under 50 does."""
    if log_beta >= LOG_Q or shortest(n, m, LLL_LOG_DELTA) <= log_beta:
        return 0
    lo, hi = 50, 1 << 14
    if shortest(n, m, log2_delta(lo)) <= log_beta:
        return 1  # between LLL and the range of the formula
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if shortest(n, m, log2_delta(mid)) <= log_beta else (mid, hi)
    return hi


def lwe_blocksize(secret, samples, sigma, log_q=LOG_Q):
    """Primal uSVP: sigma sqrt(b) <= delta^(2b-d-1) q^(m/d), d = m + secret + 1."""
    def breaks(b):
        ld = log2_delta(b)
        best = int(math.sqrt(log_q * (secret + 1) / ld)) - secret - 1
        for m in {samples, max(1, min(samples, best)), max(1, min(samples, best + 1))}:
            d = m + secret + 1
            if b <= d and math.log2(sigma * math.sqrt(b)) <= (2 * b - d - 1) * ld + log_q * m / d:
                return True
        return False
    for b in range(50, 1 << 13):
        if breaks(b):
            return b
    return 1 << 13


def self_test():
    """Published Core-SVP block sizes: Kyber round 3 and Falcon forgery."""
    lq = math.log2(3329)
    cases = [(lwe_blocksize(512, 512, math.sqrt(1.5), lq), 406),
             (lwe_blocksize(768, 768, 1.0, lq), 625),
             (lwe_blocksize(1024, 1024, 1.0, lq), 877)]
    global LOG_Q
    saved, LOG_Q = LOG_Q, math.log2(12289)
    cases += [(sis_blocksize(512, 1024, math.log2(5833.9)), 411),
              (sis_blocksize(1024, 2048, math.log2(8382.4)), 952)]
    LOG_Q = saved
    for got, want in cases:
        if abs(got - want) > 0.012 * want:
            sys.exit(f"estimator self-test: block size {got}, published {want}")


def constants(src):
    """Evaluate the integer constexpr definitions the layout depends on."""
    env = {}
    text = {name: (src / name).read_text() for name in
            ("common.hpp", "opening.hpp", "ring.hpp", "cascade.hpp", "gaussian.hpp", "circuit.hpp")}

    def take(name, pattern, **extra):
        m = re.search(pattern, text[name])
        if not m:
            sys.exit(f"{name}: expected /{pattern}/")
        for part in re.split(r",(?![^(]*\))", m[1]):
            key, expr = part.split("=", 1)
            env[key.strip()] = eval(expr.replace("i64(", "("), {}, {**env, **extra})

    take("common.hpp", r"constexpr int (H=65536, L=256, R=256)\b")
    take("opening.hpp", r"constexpr int (Sigma = \d+);")
    take("ring.hpp", r"constexpr int (D = \d+, rank = \d+, width = D \* rank);")
    take("ring.hpp", r"constexpr int (last = \d+);")
    m = re.search(r"constexpr int height\[\] = \{([^}]*)\};", text["ring.hpp"])
    env["height"] = [eval(x, {}, env) for x in m[1].split(",")]
    take("ring.hpp", r"constexpr int (pad = [^;]*terms = \d+);")
    take("ring.hpp", r"constexpr i64 (variance = [^;]*);")
    take("cascade.hpp", r"static constexpr int (bankSize = [^;]*);")
    # Facts read off the code rather than evaluated. Fail if it has moved on.
    for name, needle in (("ring.hpp", "x = (u8(x) & 15) - 8;"),
                         ("gaussian.hpp", "3 * sq <= 4 * i128(variance) * responseN"),
                         ("gaussian.hpp", "vector<u8> packed(responseN / 2 * 7);"),
                         ("cascade.hpp", "vector<i8> random((responseN - h) * n);"),
                         ("ring.hpp", "inline int bits(int i) { return i == last ? 8 : 16; }"),
                         ("common.hpp", "T=K==256?18:19"),
                         ("circuit.hpp", "17408"), ("circuit.hpp", "18688"), ("circuit.hpp", "27136")):
        if needle not in text[name]:
            sys.exit(f"{name}: no longer contains {needle!r}; update this script")
    assert len(env["height"]) == env["last"] + 1
    return dict(H=env["H"], R=env["R"], D=env["D"], rank0=env["rank"], rank=env["rank"],
                height=env["height"], pad=env["pad"] // env["D"], blind=env["blind"] // env["D"],
                terms=env["terms"], bank_pairs=(env["bankSize"] - 1) // 2, variance=env["variance"],
                response_bits=28)


def lg(n):
    return (n - 1).bit_length()


def layout(p, work, K, fast, commitments=True):
    """Columns and digits per layer and proof bytes, in the order cascade.hpp binds."""
    H, D, R, height = p["H"], p["D"], p["R"], p["height"]
    last = len(height) - 1
    n, instances = SHAPES[work]
    m = n * instances // K
    blocks, T = -(-m // H), 18 if K == 256 else 19
    digits = lambda step: 8 if step == last else 4
    width = lambda step: D * (p["rank0"] if step == 0 else p["rank"])
    cols, total = [0] * (last + 1), [0] * (last + 1)

    def bind(step, length):
        count = -(-length // height[step])
        cols[step] += count
        total[step] += length
        if step < last:
            bind(step + 1, count * width(step) * digits(step + 1))

    bank = 2 * p["bank_pairs"] + 1
    bind(last, bank * last * 24)
    cols[0] = total[0] = K * blocks
    total[0] *= H
    bind(1, K * blocks * width(0) * 4)
    rounds = lg(m) + (lg(K) if fast else 0) + 1
    bind(1, blocks * K * R + (0 if fast else 2 * K * K) + 12 * (2 * rounds + 3))
    bind(1, (K if fast else T) * blocks * D * 12)
    bind(1, H * 3)
    size = 32 + 24 + 48 * rounds + 72 + 24 + 48 * lg(H // D)
    for step in range(1, last):
        linear = lg(height[step] // D) + lg(D) + lg(cols[step])
        if 2 * linear > bank:
            return None
        size += 24 + 48 * linear
        bind(step + 1, cols[step] * D * 3 * digits(step + 1))
        bind(step + 1, height[step] * (5 if step + 1 == last else 3))
    active = height[last] + p["pad"] * D
    response = active + 2 * p["terms"] * D + p["blind"] * D
    if lg(active // D) + lg(D) + lg(cols[last]) > p["terms"]:
        return None
    size += 48 * (lg(active // D) + lg(D) + lg(cols[last]))
    size += cols[last] * (2 * D * 24 + (width(last) * 8 if commitments else 0))
    size += 32 + -(-response * p["response_bits"] // 8)
    return dict(bytes=size, cols=cols, digits=total, response=response)


CASES = [(w, k, f) for w in SHAPES for k in (256, 1024) for f in (False, True)]


def worst(p, **kw):
    runs = [layout(p, *case, **kw) for case in CASES]
    return None if None in runs else max(runs, key=lambda r: r["bytes"])


def check_records(p):
    """The layout must reproduce every recorded proof length."""
    seen = 0
    for name in ("rx6750xt.csv", "zen5-vulkan.csv", "zen5-cpu.csv"):
        path = HERE / name
        if not path.exists():
            continue
        for row in csv.DictReader(path.open()):
            got = layout(p, row["work"], int(row["K"]), row["arm"] == "fastbool")["bytes"]
            if got != int(row["bytes"]):
                sys.exit(f"{name}: {row['work']} K={row['K']} {row['arm']} has {row['bytes']} bytes, layout gives {got}")
            seen += 1
    return seen


def bits(b):
    if b < 50:
        return "broken by LLL" if b == 0 else "broken below b=50"
    return f"b={b}: {CHAILLOUX_LOYER * b:.0f} / {LAARHOVEN * b:.0f} / {CLASSICAL * b:.0f}"


def terminal_norm(p, response):
    """log2 of the l2 bound the verifier places on one response."""
    return 0.5 * math.log2(4 / 3 * p["variance"] * response)


def hiding(p):
    """Each terminal image is A_blind r + (the rest), r uniform signed bytes."""
    D, width, blind = p["D"], p["D"] * p["rank"], p["blind"] * p["D"]
    if 8 * blind >= LOG_Q * width + LHL_SLACK_BITS:
        return None, f"statistical: {8 * blind} blind bits against {LOG_Q * width:.0f} image bits"
    sigma = math.sqrt((256**2 - 1) / 12)
    b = lwe_blocksize(blind - width, width, sigma)
    return b, f"MLWE, {blind - width} secret and {width} error bytes, {bits(b)}"


def report(p, label):
    D, H = p["D"], p["H"]
    run = worst(p)
    last = len(p["height"]) - 1
    need = math.ceil(TARGET_BITS / CHAILLOUX_LOYER)
    need0 = math.ceil(TARGET_STAGE1_BITS / CHAILLOUX_LOYER)
    ok = True
    print(f"\n== {label} ==")
    print(f"stage-1 rank {p['rank0']} (n_SIS = {p['rank0'] * D}), outer rank {p['rank']} (n_SIS = {p['rank'] * D}), "
          f"heights {p['height']}, blind {p['blind']} rings")
    print("binding, as 'b: PQ 0.257b / PQ 0.265b / classical 0.292b':")
    b = sis_blocksize(p["rank0"] * D, H, LOG_BETA_UNIQ)
    ok &= b >= need0
    print(f"  stage 1, stipulated uniqueness norm 2^{LOG_BETA_UNIQ:g}: {bits(b)}  (need b >= {need0})")
    for step in range(1, last):
        b = sis_blocksize(p["rank"] * D, p["height"][step], LOG_BETA_STEP)
        ok &= b >= need
        print(f"  hop {step}, height {p['height'][step]}, stipulated norm 2^{LOG_BETA_STEP:g}: {bits(b)}  (need b >= {need})")
    z = terminal_norm(p, run["response"])
    b = sis_blocksize(p["rank"] * D, run["response"], z + 1)
    ok &= b >= need
    print(f"  terminal, {run['response']} coordinates, two accepted responses differ by at most 2^{z + 1:.1f}: {bits(b)}")
    b = sis_blocksize(p["rank"] * D, run["response"], LOG_BETA_STEP)
    ok &= b >= need
    print(f"  terminal, stipulated norm 2^{LOG_BETA_STEP:g}: {bits(b)}")
    relaxed = z + 1 + math.log2(2 * 15 * D)
    print(f"  terminal, if extraction also pays the challenge difference (2^{relaxed:.1f}): "
          f"{bits(sis_blocksize(p['rank'] * D, run['response'], relaxed))}  (not gated)")
    b, text = hiding(p)
    ok &= b is None or b >= need
    print(f"hiding of each terminal image: {text}")
    sizes = [layout(p, *case)["bytes"] for case in CASES]
    ok &= max(sizes) < PROOF_LIMIT
    print(f"proof bytes over the 16 cases: {min(sizes):,} to {max(sizes):,}  (limit {PROOF_LIMIT:,}); "
          f"{run['cols'][last]} terminal images of {p['rank'] * D * 8:,} bytes")
    return ok, run


def cost(p, run):
    """Ring products to commit, layer-1 table size and verifier key bytes."""
    D = p["D"]
    last = len(p["height"]) - 1
    first = run["digits"][0] // D * p["rank0"]
    rest = sum(run["cols"][s] * p["height"][s] // D * p["rank"] for s in range(1, last))
    strides = p["height"][:last] + [run["response"]]
    key = sum(n * (p["rank0"] if i == 0 else p["rank"]) * 8 for i, n in enumerate(strides))
    return first, rest, run["cols"][1] * p["H"], key


def minimal(p):
    """Smallest ranks and blind suffix that meet the gates, for a given layout."""
    D, H = p["D"], p["H"]
    q = dict(p)
    q["rank0"] = next(r for r in range(1, 200)
                      if sis_blocksize(r * D, H, LOG_BETA_UNIQ) >= math.ceil(TARGET_STAGE1_BITS / CHAILLOUX_LOYER))
    q["rank"] = next(r for r in range(1, 200)
                     if sis_blocksize(r * D, 8192, LOG_BETA_STEP) >= math.ceil(TARGET_BITS / CHAILLOUX_LOYER))
    sigma = math.sqrt((256**2 - 1) / 12)
    width = q["rank"] * D
    q["blind"] = next(r for r in range(q["rank"] + 1, 400)
                      if lwe_blocksize(r * D - width, width, sigma) >= math.ceil(TARGET_BITS / CHAILLOUX_LOYER))
    return q


def candidate(p):
    q = minimal({**p, **CANDIDATE})
    # The masking width follows the shift norm: columns times coordinates.
    old, new = worst(p), worst(q)
    grow = new["response"] * new["cols"][-1] / (old["response"] * old["cols"][-1])
    q["variance"] = p["variance"] * 4 ** max(0, math.ceil(math.log(grow, 4)))
    q["response_bits"] = p["response_bits"] + max(0, math.ceil(math.log(grow, 4)))
    return q


def search(p, **kw):
    """Exhaustive over power-of-two inner heights. Slow; confirms CANDIDATE."""
    best = None
    for last in (4, 5, 6, 7):
        for mid in itertools.product([8192, 16384, 32768, 65536, 131072], repeat=last - 2):
            if any(a < b for a, b in zip(mid, mid[1:])):
                continue
            for tail in range(8192, 32769, 1024):
                q = dict(p, height=[p["H"], p["H"], *mid, tail])
                run = worst(q, **kw)
                if run and (best is None or run["bytes"] < best[0]):
                    best = run["bytes"], q["height"]
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=HERE / "src")
    ap.add_argument("--search", action="store_true", help="re-derive the candidate layout")
    args = ap.parse_args()
    self_test()
    p = constants(args.src)
    print(f"layout reproduces {check_records(p)} recorded proof lengths")
    ok, run = report(p, "parameters in src/")
    q = candidate(p)
    met, grown = report(q, "smallest ranks and blind suffix that meet the gates, best layout found")
    a, b = cost(p, run), cost(q, grown)
    print(f"cost against src/: stage-1 ring products x{b[0] / a[0]:.1f}, later layers x{b[1] / a[1]:.0f}, "
          f"layer-1 table {a[2] / 1e6:.0f}M -> {b[2] / 1e6:.0f}M entries, verifier key {a[3] / 1e6:.1f} -> {b[3] / 1e6:.0f} MB")
    bare = worst(q, commitments=False)["bytes"]
    print(f"the same layout with no terminal images on the wire (not a sound protocol): {bare:,} bytes")
    if args.search:
        size, height = search(q)
        print(f"search: {size:,} bytes at heights {height}")
        size, height = search(q, commitments=False)
        print(f"search with no terminal images on the wire: {size:,} bytes at heights {height}")
    print("\nPASS" if ok else "\nFAIL: src/ is below target"
          + ("" if met else "; at the ranks that meet the estimates the proof is over the limit"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
