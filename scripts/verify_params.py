#!/usr/bin/env python3
"""Check finite Gram counts, NTT parameters and integer gadget truth tables."""
from pathlib import Path
import re
import itertools
import math
from fractions import Fraction


# ---------------------------------------------------------------------------
# 1. Exact verification of Pr[Alpha^T D Alpha = 0] theorem on small S and D
# ---------------------------------------------------------------------------
def exact_gram_zero_prob(D, S, tau):
    """Brute-force exact probability Pr_{Alpha <- S^{K x tau}}[Alpha^T D Alpha = 0]."""
    K = len(D)
    cols = list(itertools.product(S, repeat=K))
    total = len(cols) ** tau
    good = 0
    # Precompute D * col for each possible column
    Dcols = [
        tuple(sum(D[r][c] * col[c] for c in range(K)) for r in range(K))
        for col in cols
    ]
    # Precompute valid single columns: col^T D col == 0
    valid_idx = [
        idx
        for idx, (col, dcol) in enumerate(zip(cols, Dcols))
        if sum(col[r] * dcol[r] for r in range(K)) == 0
    ]
    # Check tau-tuples from valid_idx
    for tup in itertools.product(valid_idx, repeat=tau):
        ok = True
        for i in range(tau):
            ci = cols[tup[i]]
            for j in range(i + 1, tau):
                dj = Dcols[tup[j]]
                if sum(ci[r] * dj[r] for r in range(K)) != 0:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            good += 1
    return Fraction(good, total)


def theorem_gram_bound(M_S, tau, rank=2):
    """Our exact upper bound for symmetric nonzero D of rank >= 1."""
    if rank == 1:
        return Fraction(1, M_S**tau)
    # Sum_{i*=1..tau} M_S^{-2(i*-1)} * (2 / M_S) * M_S^{-(tau - i*)} + M_S^{-2*tau}
    s = Fraction(1, M_S ** (2 * tau))
    for istar in range(1, tau + 1):
        s += Fraction(2, M_S ** (2 * (istar - 1) + 1 + (tau - istar)))
    return s


def verify_gram_theorem():
    print("=== 1. Brute-Force Verification of Gram Zero-Probability Bound ===")
    test_cases = [
        ("rank1 diag(1,0)", [[1, 0], [0, 0]], 1),
        ("rank2 diag(1,-1)", [[1, 0], [0, -1]], 2),
        ("rank2 offdiag [[0,1],[1,0]]", [[0, 1], [1, 0]], 2),
        ("rank2 [[1,2],[2,1]]", [[1, 2], [2, 1]], 2),
        ("rank2 [[2,1],[1,-1]]", [[2, 1], [1, -1]], 2),
        ("rank3 diag(1,1,-2)", [[1, 0, 0], [0, 1, 0], [0, 0, -2]], 3),
        ("rank3 offdiag [[0,1,1],[1,0,1],[1,1,0]]", [[0, 1, 1], [1, 0, 1], [1, 1, 0]], 3),
    ]
    for S_name, S in [("{-1,0,1}", [-1, 0, 1]), ("{-2,-1,0,1}", [-2, -1, 0, 1]), ("{-2..2}", [-2, -1, 0, 1, 2])]:
        M_S = len(S)
        for name, D, rank in test_cases:
            if len(D) == 3 and M_S > 3:
                continue
            for tau in [1, 2, 3]:
                if len(D) == 3 and tau > 2:
                    continue
                exact = exact_gram_zero_prob(D, S, tau)
                bnd = theorem_gram_bound(M_S, tau, rank=min(rank, 2))
                naive = Fraction(2, M_S) ** tau
                assert exact <= bnd, f"VIOLATION: {name} S={S_name} tau={tau}: {exact} > {bnd}"
                if tau >= 2 and rank >= 2:
                    assert bnd < naive, f"Expected bnd < naive: {bnd} vs {naive}"
                print(
                    f"  {name:38s} | S={S_name:11s} tau={tau} | exact={float(exact):.6e} <= thm={float(bnd):.6e} (naive={float(naive):.6e})"
                )

    print("\n=== 2. Exact Minimum tau for <= 2^-128 (and ROM per-query <= 2^-128) ===")
    configs = [
        ("ternary {-1,0,1}", 3),
        ("INT4 [-7,7]", 15),
        ("INT4 [-8,7]", 16),
        ("INT8 sym [-127,127]", 255),
        ("INT8 [-128,127]", 256),
        ("INT16 sym [-32767,32767]", 65535),
        ("INT16 [-32768,32767]", 65536),
    ]
    for label, M_S in configs:
        # Tightest tau for standalone Gram bound <= 2^-128
        tau_gram = 1
        while theorem_gram_bound(M_S, tau_gram, rank=2) > Fraction(1, 2**128):
            tau_gram += 1
        b_gram = theorem_gram_bound(M_S, tau_gram, rank=2)
        bits_gram = -math.log2(float(b_gram))

        # Naive diagonal bound (2/M_S)^tau <= 2^-128
        tau_naive = 1
        while Fraction(2, M_S) ** tau_naive > Fraction(1, 2**128):
            tau_naive += 1

        # Combined per-query ROM error for K=64 and K=256: K/M_S^tau + thm_bound <= 2^-128
        tau_rom64 = 1
        while Fraction(64, M_S**tau_rom64) + theorem_gram_bound(M_S, tau_rom64, rank=2) > Fraction(1, 2**128):
            tau_rom64 += 1
        bits_rom64 = -math.log2(float(Fraction(64, M_S**tau_rom64) + theorem_gram_bound(M_S, tau_rom64, rank=2)))

        tau_rom256 = 1
        while Fraction(256, M_S**tau_rom256) + theorem_gram_bound(M_S, tau_rom256, rank=2) > Fraction(1, 2**128):
            tau_rom256 += 1
        bits_rom256 = -math.log2(float(Fraction(256, M_S**tau_rom256) + theorem_gram_bound(M_S, tau_rom256, rank=2)))

        print(
            f"  {label:24s} (|S|={M_S:5d}): naive tau={tau_naive:3d} -> exact Gram tau={tau_gram:2d} ({bits_gram:6.2f}b) | "
            f"ROM(K=64) tau={tau_rom64:2d} ({bits_rom64:6.2f}b) | ROM(K=256) tau={tau_rom256:2d} ({bits_rom256:6.2f}b)"
        )


# ---------------------------------------------------------------------------
# 2. Primality & NTT Prime Check
# ---------------------------------------------------------------------------
def is_prime(n):
    """Deterministic Miller-Rabin for all n < 2^64."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def find_ntt_primes():
    print("\n=== 3. NTT Prime Verification (p = 1 mod 2d) ===")
    for p in [12289, 40961, 59393, 61441, 65537]:
        print(f"  p={p:6d}: prime={is_prime(p)}, p mod 512 = {p % 512}")
    # Largest 16-bit primes p < 2^16 with p = 1 mod 512
    p16 = [p for p in range(65535, 10000, -1) if p % 512 == 1 and is_prime(p)]
    print(f"  Largest 16-bit NTT primes (mod 512 = 1): {p16[:6]}")
    # Largest 31-bit primes p < 2^31 with p = 1 mod 512
    p31 = []
    p = (2**31 - 1) - ((2**31 - 1 - 1) % 512)
    while len(p31) < 5:
        if is_prime(p):
            p31.append(p)
        p -= 512
    print(f"  Largest 31-bit NTT primes (mod 512 = 1): {p31}")
    # 41-bit and 64-bit primes
    for name, q in [("2^61 - 1", 2**61 - 1), ("2^64 - 59", 2**64 - 59), ("2^61 - 2^54 + 1", 2**61 - 2**54 + 1)]:
        print(f"  {name:18s} = {q}: prime={is_prime(q)}, q mod 8 = {q % 8}, q mod 512 = {q % 512}")
    return p16, p31


def verify_ram_positive_cone_truth_tables():
    print("\n=== 4. Exhaustive Truth-Table Verification of Positive-Cone RAM Gadgets ===")
    # 4a. Address ordering gadget: W_a = 4 (addresses 0..15)
    Wa = 4
    for a0 in range(2**Wa):
        for a1 in range(2**Wa):
            # Check all (s, u_bits)
            valid_solutions = []
            for s in [0, 1]:
                for u in range(2**Wa):
                    u_bits = [(u >> b) & 1 for b in range(Wa)]
                    lin_ok = (a1 - a0) == (u + 1 - s)
                    virt_ok = all((s + ub) in (0, 1) for ub in u_bits)
                    if lin_ok and virt_ok:
                        valid_solutions.append((s, u))
            if a1 == a0:
                assert valid_solutions == [(1, 0)], f"Fail eq at {a0},{a1}: {valid_solutions}"
            elif a1 > a0:
                assert valid_solutions == [(0, a1 - a0 - 1)], f"Fail gt at {a0},{a1}: {valid_solutions}"
            else:
                assert valid_solutions == [], f"Fail lt at {a0},{a1}: {valid_solutions}"
    print("  [PASS] Address ordering gadget (W_a=4): exact IFF for all 256 (a_i, a_{i+1}) pairs!")

    # 4b. Timestamp ordering gadget: W_t = 4 (timestamps 0..15), r in [0, 2^(W_t+1)-1]
    Wt = 4
    for t0 in range(2**Wt):
        for t1 in range(2**Wt):
            for s in [0, 1]:
                r = t1 - t0 + (2**Wt) * (1 - s) - 1
                in_range = 0 <= r < 2 ** (Wt + 1)
                expected = (t1 > t0) if s == 1 else True
                assert in_range == expected, f"Fail ts at t0={t0},t1={t1},s={s}: r={r}"
    print("  [PASS] Timestamp ordering gadget (W_t=4): exact IFF for all 512 (t_i, t_{i+1}, s) triples!")

    # 4c. Value continuity gadget: 1-bit per value bit (read_same = (1-w) & s)
    for w in [0, 1]:
        for s in [0, 1]:
            for v0 in [0, 1]:
                for v1 in [0, 1]:
                    # Check if there exists (rs, r) in {0,1}^2 satisfying all 3 virtual wires
                    sat = False
                    for rs in [0, 1]:
                        if ((1 - w) + s - 2 * rs) not in (0, 1):
                            continue
                        for r in [0, 1]:
                            c1 = ((1 - w) + v1 - 2 * r) in (0, 1)
                            c2 = (rs + v0 - 2 * r) in (0, 1)
                            if c1 and c2:
                                sat = True
                    expected = True if w == 1 else (v1 == v0 if s == 1 else v1 == 0)
                    assert sat == expected, f"Fail val at w={w},s={s},v0={v0},v1={v1}: sat={sat} != {expected}"
    print("  [PASS] Value continuity gadget (read-after-write & read-before-write): exact IFF for all 16 states!")

    # 4d. Williams-Xi Lemma 3.2: AND and Full-Adder without b(z) / b(c_out)
    def b_fn(a):
        return a * (a - 1)

    for x in range(-4, 6):
        for y in range(-4, 6):
            for z in range(-4, 6):
                val = b_fn(x) + b_fn(y) + b_fn(x + y - 2 * z)
                assert val >= 0
                is_zero = (val == 0)
                expected = (x in (0, 1)) and (y in (0, 1)) and (z == (x & y))
                assert is_zero == expected, f"AND fail at {x},{y},{z}"
    print("  [PASS] Williams-Xi Lemma 3.2 (AND without b(z)): exact IFF over [-4,5]^3!")

    for x in range(-3, 5):
        for y in range(-3, 5):
            for cin in range(-3, 5):
                for cout in range(-3, 5):
                    val = b_fn(x) + b_fn(y) + b_fn(cin) + b_fn(x + y + cin - 2 * cout)
                    assert val >= 0
                    is_zero = (val == 0)
                    expected = (
                        x in (0, 1) and y in (0, 1) and cin in (0, 1) and cout == ((x + y + cin) >> 1)
                    )
                    assert is_zero == expected, f"FullAdder fail at {x},{y},{cin},{cout}"
    print("  [PASS] Full-Adder without b(c_out): exact IFF over [-3,4]^4!")

    # 4e. Williams-Xi Lemma 3.3 simplified tilde_Lambda(r, c) under linear <1,r>=1, <1,c>=1
    # Test H = 2 with table X = [[0, 1], [1, 0]] (XOR table) over all integer vectors with sum=1, coords in [-2, 3]
    H = 2
    X = [[0, 1], [1, 0]]
    # J_X has 2H=4 rows indexed (a, o) in [(0,0),(0,1),(1,0),(1,1)] and H=2 cols b in [0,1]
    J_X = []
    for a in range(H):
        for o in range(2):
            J_X.append([1 if o != X[a][b] else 0 for b in range(H)])
    r_vecs = [v for v in itertools.product(range(-2, 4), repeat=2 * H) if sum(v) == 1]
    c_vecs = [v for v in itertools.product(range(-2, 4), repeat=H) if sum(v) == 1]
    min_nonzero = None
    for r in r_vecs:
        for c in c_vecs:
            psi_r = sum(b_fn(v) for v in r)
            psi_c = sum(b_fn(v) for v in c)
            cross = sum(r[i] * J_X[i][j] * c[j] for i in range(2 * H) for j in range(H))
            lam = (2 * H + 1) * (psi_r + psi_c) + 2 * cross
            assert lam >= 0, f"Negative tilde_Lambda at r={r}, c={c}: {lam}"
            # Check valid unit vector condition
            r_unit = all(v in (0, 1) for v in r) and sum(r) == 1
            c_unit = all(v in (0, 1) for v in c) and sum(c) == 1
            expected_zero = False
            if r_unit and c_unit:
                r_idx = r.index(1)
                a, o = r_idx // 2, r_idx % 2
                b = c.index(1)
                expected_zero = (o == X[a][b])
            assert (lam == 0) == expected_zero, f"IFF fail at r={r}, c={c}: lam={lam}"
            if lam > 0 and (min_nonzero is None or lam < min_nonzero):
                min_nonzero = lam
    print(f"  [PASS] Simplified 2D lookup tilde_Lambda(r,c) (H=2, <1,r>=<1,c>=1): exact IFF, min nonzero={min_nonzero}!")



def _parse_int(text: str, pattern: str, label: str) -> int:
    m = re.search(pattern, text)
    assert m, f"missing {label}"
    return int(m.group(1).replace("_", ""))


def check_v03_workspace():
    root = Path(__file__).resolve().parents[1]
    field_rs = (root / "crates/spliff-core/src/field.rs").read_text()
    codec_rs = (root / "crates/spliff-core/src/codec.rs").read_text()
    wire_rs = (root / "crates/spliff-core/src/wire.rs").read_text()
    p60_lean = (root / "lean/Spliff/P60.lean").read_text()

    # 1. PM60 prime, ZETA16 order, and Rust <-> Lean parity
    p60 = 2**60 - 399
    assert is_prime(p60), "P60 must be prime"
    assert "(1u64 << 60) - 399" in field_rs, "Rust P60 constant mismatch"
    assert _parse_int(p60_lean, r"def P60 : Nat := (\d+)", "Lean P60") == p60

    zeta16_rs = _parse_int(field_rs, r"pub const ZETA16: u64 = ([0-9_]+);", "Rust ZETA16")
    zeta16_lean = _parse_int(p60_lean, r"def ZETA16 : Nat := (\d+)", "Lean ZETA16")
    assert zeta16_rs == zeta16_lean == 155_081_206_635_847_819
    assert pow(zeta16_rs, 8, p60) == p60 - 1
    assert pow(zeta16_rs, 16, p60) == 1
    assert all(pow(zeta16_rs, k, p60) != 1 for k in range(1, 16))
    assert (p60 - 1) % 16 == 0 and ((p60 - 1) // 16) % 2 == 1

    # 2. B4 full-splitting NTT primes (≡ 1 mod 512) and dimensions
    b4_p1 = _parse_int(field_rs, r"pub const B4_P1: u32 = ([0-9_]+);", "Rust B4_P1")
    b4_p2 = _parse_int(field_rs, r"pub const B4_P2: u32 = ([0-9_]+);", "Rust B4_P2")
    b4_n = _parse_int(field_rs, r"pub const B4_N: usize = ([0-9_]+);", "Rust B4_N")
    b4_rank = _parse_int(field_rs, r"pub const B4_RANK: usize = ([0-9_]+);", "Rust B4_RANK")
    assert (b4_p1, b4_p2) == (2_013_265_921, 2_130_706_433)
    assert is_prime(b4_p1) and b4_p1 % (2 * b4_n) == 1
    assert is_prime(b4_p2) and b4_p2 % (2 * b4_n) == 1
    assert b4_n == 256 and b4_rank == 5

    # 3. PM60 ring degree, slots, 3-ring projection (S-1), and Whiteout/SHUTTLE profiles
    assert _parse_int(field_rs, r"pub const PM60_D: usize = (\d+);", "PM60_D") == 64
    assert _parse_int(field_rs, r"pub const PM60_SLOTS: usize = (\d+);", "PM60_SLOTS") == 8
    assert _parse_int(field_rs, r"pub const PM60_RANK: usize = (\d+);", "PM60_RANK") == 24
    ties = _parse_int(wire_rs, r"pub const TIES: usize = (\d+);", "wire TIES")
    assert ties == 3, f"expected 3 constant-term tie rings (S-1), got {ties}"
    assert Fraction(1, p60**ties) < Fraction(1, 2**179), "3-ring projection bound"
    assert _parse_int(codec_rs, r"pub const DROP_T: u32 = (\d+);", "DROP_T") == 18
    for variant in ("CompactZk = 1", "ZeroAbortZk = 2", "StatisticalLhlZk = 3", "StatisticalLhlZk72 = 4"):
        assert variant in codec_rs, f"missing TerminalProfile::{variant}"

    # 4. Statistical LHL V4 3-tie slot-character capacity (`s = 1..8`)
    for s in range(1, 9):
        bits_3tie = s * 8 * (72 + 24) * 18 - 12 * 18
        cap_3tie = s * 8 * 60 * (24 + ties)
        assert cap_3tie + 256 <= bits_3tie, f"V4 3-tie LHL shortfall at s={s}"

    # 5. Stage-1 Gram + linear port soundness (tau=18, K=256 and tau=19, K=1024)
    assert theorem_gram_bound(255, 18) + Fraction(257, 255**18) < Fraction(1, 2**128)
    assert theorem_gram_bound(255, 19) + Fraction(1025, 255**19) < Fraction(1, 2**128)
    print(
        "PASS  v0.3 Rust+Lean parameters (P60/ZETA16, B4 primes, 3-ring S-1 < 2^-179, "
        "Whiteout/SHUTTLE/V4 profiles, Gram tau=18/19)"
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run Python without -O so checks are enabled")
    verify_gram_theorem()
    find_ntt_primes()
    check_v03_workspace()
    assert math.comb(4768, 161) * 2**128 < 256**161
    print("PASS  finite byte sampler bound")
    verify_ram_positive_cone_truth_tables()
