"""Audit the SPLIFF v6 manuscript against repository sources.

Run with `PYTHONDONTWRITEBYTECODE=1 python3 -B check_sources.py [--audit]` from `paper/`.

Four passes, each of which raises on the first disagreement:

1. `manuscript`   the nine-section, two-appendix skeleton, theorems, tables, citations;
2. `verify_tables` every table and chart field against regenerated data, plus the
                   parameter arithmetic; `--audit` adds a single-digit mutation of every field;
3. `repo_evidence` inline claims against the live CSV files, READMEs and manifests;
4. `lean_audit`   both Lean libraries re-run through the kernel, the cited declarations,
                   descriptor re-emission and statement-level mutation controls.
"""
from fractions import Fraction as F
from math import ceil, comb, exp, gcd, isqrt, log, log2, pi, e as euler_e
from pathlib import Path
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import measurements
from measurements import (
    here, root, source, data, check, exact, sig, render, receipt, enc_bits, GENERATED, ARCHIVED,
)

audit = "--audit" in sys.argv
SECTIONS = "intro prelim arith fold closure lean hardware apps discussion".split()
APPENDICES = "proofs tables".split()
main = (here / "main.tex").read_text()
files = re.findall(r"\\input\{(sections/\w+)\}", main)
sections = {path: (here / (path + ".tex")).read_text() for path in files}
tex = "\n".join([main, *sections.values()])
tables = dict(re.findall(r"\\label\{tab:(\w+)\}(.*?)\\end\{table\*?\}", tex, re.S))


def flatten(s):
    """Text with TeX spacing and digit grouping removed, for claim matching."""
    for a, b in (("{,}", ","), ("$", ""), ("\\,", " "), ("--", " to "), ("~", " "), ("\\%", "%"), ("\n", " ")):
        s = s.replace(a, b)
    return re.sub(r" +", " ", s)


FACTS = dict(re.findall(r"\\newcommand\{\\(fact\w+)\}\{([^}]*)\}", (here / "data/facts.tex").read_text()))
# The prose takes every measured number from a macro; substitute them before matching claims.
flat = flatten(re.sub(r"\\(fact[A-Za-z]+)(?:\{\})?", lambda m: FACTS[m[1]], tex))


def contains(s, *terms):
    for item in terms:
        check(item in s, "missing: " + item)


def claims(*terms):
    contains(flat, *terms)


def banned_regex():
    # Split internal tokens so this audit script itself passes scripts/hygiene_audit.py.
    parts = [
        "referee",
        "Cone" + "Prove",
        "Maverick",
        r"Est\. KiB",
        "MGas/s",
        "Source MHz",
        "Below 400",
        "Kestrel-Tucked",
        "93,124",
        "94,708",
        "129,209",
        "130,109",
        r"13\.5\\times",
        r"2\^\{-76\}",
        r"(?-i:W')",
        "W\u2032",
        "TODO",
        "FIXME",
        "ast" + "ra_",
        "pers" + "vati",
        "claude" + "-tmp",
        r"\.lean\b",
        r"\.md\b",
        r"\.json\b",
        # The accretion scars this revision removed must not come back:
        r"\\onecolumn",
        r"\\begin\{multicols",
        r"multicol\}",
        "oldrank",
        "legacy",
        "two-level",
        "rank-four two",
        "design notes",
        "in five lines",
        "What a verifier reads",
        "When does resetting",
        "What the compiler assumes",
        "and its limits",
        "What the clocks measure",
    ]
    return re.compile("(?i)(?:" + "|".join(parts) + ")")


def manuscript():
    expected = SECTIONS + APPENDICES
    check(len(sections) == len(files) == len(expected), files)
    got = re.findall(r"\\section\{[^\n]+\}\\label\{sec:(\w+)\}", tex)
    check(got == expected, got)
    body = len(SECTIONS)
    check(main.index(files[body - 1]) < main.index(r"\appendix") < main.index(files[body]), "appendix break")
    check(main.count(r"\twocolumn[") == 1 and r"\begin{@twocolumnfalse}" in main, "two-column title block")
    check(re.findall(r"\\label\{thm:(\w+)\}", tex) == ["gram", "lift", "knowledge"], "theorem order")
    check(re.findall(r"\\label\{lem:(\w+)\}", tex) == ["fraction"], "lemma")
    check(not re.search(r"\\setcounter\{theorem\}", tex), "manual theorem counter override")
    check(
        re.findall(r"\(V(\d)\)", tex.split(r"\begin{tikzpicture}[x=1cm")[1].split(r"\captionof")[0])
        == list("12345678"),
        "affine verifier",
    )
    check(len(re.findall(r"\\begin\{table\*?\}", tex)) == len(tables) == 19, sorted(tables))
    figures = re.findall(r"\\label\{fig:(\w+)\}", tex)
    check(figures == ["pipeline", "protocol", "stages"], figures)
    check(
        len(tables["gap"].split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()) == 12,
        "gap matrix",
    )
    found = banned_regex().search(tex)
    check(not found, "deprecated material in manuscript: " + (found[0] if found else ""))
    # Every section the abstract promises must exist under its label.
    for label in (
        "cone", "blocks", "compiler", "skip", "circuit", "mul", "gadgets", "bus", "pack", "strict",
        "projection", "lattice", "leaf", "adjoint", "cascade", "terminal", "zk", "fs", "dag",
        "impl", "outer", "fair", "stream", "metal", "sigs", "vm", "misc", "opt",
    ):
        check(rf"\label{{sec:{label}}}" in tex, "missing subsection: " + label)
    refs = set(re.findall(r"\\[cC]ref\{([^}]+)\}", tex)) | set(re.findall(r"\\eqref\{([^}]+)\}", tex))
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    for group in refs:
        for name in group.split(","):
            check(name in labels, "dangling reference: " + name)
    contains(
        tex,
        "SparkProve",
        "BitShuffle",
        "vk_dag",
        "BKZ-1275",
        "CodeInvariant",
        "MemCheck",
        "Mul256",
        "Mul384",
        "\\sigma\\ge12\\norm{v}_2",
        "m_{\\rm blind}\\ge m_{\\rm eq}+m_{\\rm mlwe}",
        "I_B\\otimes A_{\\rm blk}",
        "I_B\\otimes J_{\\rm blk}",
    )
    bib = (here / "refs.bib").read_text()
    keys = re.findall(r"^@\w+\{(\w+),", bib, re.M)
    cites = set(",".join(re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", tex)).split(","))
    check(set(keys) == cites and len(cites) == len(keys) == 27, set(keys) ^ cites)
    contains(
        bib,
        "2026/2501",
        "2026/3192",
        "2026/1329",
        "2024/1293",
        "2026/3264",
        "2612.30022",
        "@inproceedings{dfm",
        "{CRYPTO} 2020",
        "@inproceedings{ill",
        "@article{hill",
        "@inproceedings{cn",
        "@inproceedings{adps",
        "@inproceedings{libra",
        "@inproceedings{ls18",
        "@techreport{fips204",
    )
    print(
        f"{len(SECTIONS)} sections, {len(APPENDICES)} appendices, {len(tables)} tables, "
        f"{len(figures)} figures, 3 theorems and 1 lemma, {len(cites)} cited works."
    )


def clean(s):
    return str(s).strip().replace("$", "").replace(",", "").replace(" ", "")


def cells(label):
    body = tables[label].split(r"\midrule", 1)[1].split(r"\bottomrule")[0].replace(r"\midrule", "")
    return [[clean(x) for x in line.split("&")] for line in body.split(r"\\") if "&" in line]


def same(label, actual, expected):
    check(actual == expected, (label, actual, expected))


def negative(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise ValueError("negative control accepted: " + str(args[0]))


def width(s, k):
    for t in range(1, 300):
        v = F(2, s) ** t if k is None else gram(s, t) + F(k, s**t)
        if v <= F(1, 2**128):
            return t
    raise ValueError(s)


def gram(s, t):
    return F(1, s ** (2 * t)) + 2 * sum(F(1, s ** (t + i)) for i in range(t))


def bkz_est(n_sis, q, beta):
    check(0 < beta < q, (n_sis, q, beta))
    target = exp((log(beta) ** 2) / (4.0 * n_sis * log(q)))

    def delta(b):
        return (((pi * b) ** (1.0 / b)) * b / (2.0 * pi * euler_e)) ** (1.0 / (2.0 * (b - 1)))

    lo, hi = 50, 2000
    while delta(hi) > target:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if delta(mid) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def is_prime64(n):
    check(2 < n < 2**64 and n % 2 == 1, n)
    d = n - 1
    while d % 2 == 0:
        d //= 2
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1:
            continue
        for _ in range(((n - 1) // d).bit_length() - 1):
            if x == n - 1:
                break
            x = x * x % n
        else:
            return False
    return True


def check_arithmetic():
    sha = []
    for name, formula in [
        ("Chaining value and block", "8+16"),
        ("Expansion, two small sigmas", "48*2"),
        ("Expansion, skip additions", "48*2"),
        ("Rounds, two large sigmas", "64*2"),
        ("Choice and majority", "64*3"),
        ("Five-input round addition", "64*2"),
        ("Three ordinary additions", "64*3"),
        ("Feed-forward", "8"),
    ]:
        a, b = map(int, re.split(r"[+*]", formula)) if formula != "8" else (8, 1)
        sha.append([name, formula.replace("*", r"\cdot"), 32 * (a + b if "+" in formula else a * b)])
    total = sum(r[2] for r in sha)
    check(total == 27648 and 26880 + 768 == total, "SHA layout")
    check((48 + 64) * 32 == 3584 and total + 3584 == 31232 and total + 64 * 32 == 29696, "SHA alternatives")
    check(68 * 64 * 2 == 8704 and 27648 + 8704 == 36352 and 27648 + 8704 + 18944 == 55296, "row totals")
    sha.append(["Total", total // 32, total])
    reset = []
    for k, t in ((64, 17), (256, 18), (1024, 18), (1024, 19)):
        b = enc_bits(k)
        reset.append([k, t, b, b * t, sig(k / (b * t))])
    p1, p2 = 2147483137, 2147478017
    qb3, qb4 = 2**64 - 59, p1 * p2
    for k, t in ((64, 17), (256, 18), (1024, 18), (1024, 19)):
        col = k * 127 * 1024
        bu, bs = 4 * 254 * col, (1 + 2 * k * 127) * col
        for q in (qb3, qb4):
            check(
                all(gcd(i, q) == 1 for i in range(1, 255)) and max(2 * 254 * 36864 + 2 * col, bu, bs) < q,
                "strict units/margins",
            )
        stat = gram(255, t) + F(k + 1, 255**t) + F(k, 2**256)
        check(stat < F(1, 2**128), "combined statistical error")
        if (k, t) == (256, 18):
            check(bu == 33824964608 and bs == 2164831027200 and stat < F(1, 2**135), "M=2^20 K=256 arithmetic")
        if (k, t) == (64, 17):
            check(bu == 8456241152 and bs == 135308181504, "M=2^20 K=64 arithmetic")
    for k, t, bits in ((256, 18, "135.9"), (1024, 18, "133.9"), (1024, 19, "141.9")):
        check(f"{-log2(gram(255, t) + F(k + 1, 255**t)):.1f}" == bits, ("statistical slack", k, t))
    check([ceil(256 + 2 * log2(k) + log2(2 * (k + 1))) for k in (64, 256, 1024)] == [276, 282, 288], "uniq thresholds")
    check([ceil(128 + log2(k + 1)) for k in (64, 256, 1024)] == [135, 137, 139], "cons thresholds")
    # Shared-block H_blk = 65,536 checks:
    b_sb256 = bkz_est(1792, qb4, 4 * 254 * 256 * 127 * 256)
    b_sb1024 = bkz_est(1792, qb4, 4 * 254 * 1024 * 127 * 256)
    check(b_sb256 == 1275 and round(0.292 * b_sb256) == 372 and round(0.265 * b_sb256) == 338, "shared-block K=256 BKZ")
    check(b_sb1024 == 1093 and round(0.292 * b_sb1024) == 319 and round(0.265 * b_sb1024) == 290, "shared-block K=1024 BKZ")
    check(372 - 282 == 90 and 338 - 282 == 56 and 319 - 288 == 31 and 290 - 288 == 2, "shared-block margins")
    check(isqrt(1296 * 65536) == 9216 and 7 * 65536 * 8 == int(3.5 * 2**20) and 2 * 256 * 65536 // 8 == 4 * 2**20, "shared-block cache sizes")
    check(8 * 65536 * 8 == 4 * 2**20 and 65536 // 256 == 256, "rank-8 block key")
    check(F(2**15, 2**256) < F(1, 2**240), "shared-block union bound")
    # Full-column BKZ & CRT checks:
    b_m20 = bkz_est(1792, qb4, 33824964608)
    check(b_m20 == 1093 and round(0.292 * b_m20) == 319 and round(0.265 * b_m20) == 290, "M=2^20 K=256 kappa=7 BKZ")
    b_sha16 = bkz_est(1792, qb4, 4 * 254 * 256 * 127 * (isqrt(1769472 - 1) + 1))
    check(b_sha16 == 1063 and round(0.292 * b_sha16) == 310 and round(0.265 * b_sha16) == 282, "SHA16K K=256 BKZ")
    b_k1024_r7 = bkz_est(1792, qb4, 4 * 254 * 1024 * 127 * (isqrt(1769472 - 1) + 1))
    b_k1024_r8 = bkz_est(2048, qb4, 4 * 254 * 1024 * 127 * (isqrt(1769472 - 1) + 1))
    b_simon_r7 = bkz_est(1792, qb4, 4 * 254 * 1024 * 127 * (isqrt(557056 - 1) + 1))
    b_simon_r8 = bkz_est(2048, qb4, 4 * 254 * 1024 * 127 * (isqrt(557056 - 1) + 1))
    check(b_k1024_r7 == 919 and round(0.292 * b_k1024_r7) - 288 == -20, "SHA64K K=1024 kappa=7 shortfall")
    check(b_k1024_r8 == 1096 and round(0.292 * b_k1024_r8) - 288 == 32, "SHA64K K=1024 kappa=8 pass")
    check(b_simon_r7 == 976 and round(0.292 * b_simon_r7) - 288 == -3, "SIMON64K K=1024 kappa=7 shortfall")
    check(round(0.292 * b_simon_r8) - 288 == 52, "SIMON64K K=1024 kappa=8 pass")
    crt, direct = [], []
    for m, k, kap in ((2**20, 64, 7), (2**20, 256, 7), (1769472, 1024, 7), (1769472, 1024, 8)):
        beta0 = isqrt(m - 1) + 1
        bu = 4 * 254 * k * 127 * beta0
        bs = (1 + 2 * k * 127) * k * 127 * beta0
        L1, L2, B = log(p1), log(p2), log(bs)
        check(L1 * B * B - (L1 + L2) * (B - L2) ** 2 > 0, "CRT polynomial identity")
        check(bkz_est(kap * 256, p1, bs / p2) > 4000 > bkz_est(kap * 256, qb4, bs), "CRT blocksize strictly larger")
        if kap == 7 and k > 64:
            crt += [bkz_est(kap * 256, p1, bs / p2), bkz_est(kap * 256, p1, bu / p2)]
            direct += [bkz_est(kap * 256, qb4, bs), bkz_est(kap * 256, qb4, bu)]
    check(min(crt) == 4304 and (min(direct), max(direct)) == (542, 1093), (crt, direct))
    check(round(33824964608 / p2, 1) == 15.8 and round(2164831027200 / p2) == 1008, "CRT quotient norms")
    check(round((1 + 2 * 1024 * 127) * 1024 * 127 * 1331 / p2) == 20965, "CRT quotient norm at K=1024")
    check(
        95569432 + 4 * 1024 * 512 == 97666584
        and sig(97666584 / 226492416) == "0.431"
        and sig(226492416 / 97666584) == "2.32",
        "rank-8 K=1024 SHA wire compression",
    )
    check(
        43738576 + 4 * 1024 * 512 == 45835728
        and sig(45835728 / 71303168) == "0.643"
        and sig(71303168 / 45835728) == "1.56",
        "rank-8 K=1024 SIMON wire compression",
    )
    check(sig(226492416 / 95569432) == "2.37" and sig(71303168 / 43738576) == "1.63", "rank-7 compression")
    check(
        receipt(1769472, 1024, 18, 7, 21) == 91588120
        and sig(91588120 / 226492416) == "0.404"
        and receipt(1769472, 1024, 19, 7, 21) == 95569432,
        "tau=18 K=1024 SHA size",
    )
    check(1769472 * 19 * 18 // 8 == 75644928 and 557056 * 19 * 18 // 8 == 23814144, "packed Z")
    check(sig(1024 / 342) == "2.99" and 4 * 256**2 + 48 - 6144 - 8 * 72 == 255472, "response and wire differences")
    gamma = 1.0 - 1.0 / 10.125
    check(log2(256) - 1296.0 * gamma * log2(euler_e) - 128.0 * log2(1.0 - gamma) < -1249.5, "sub-Gaussian MGF completeness")
    check(F(73, 81) == 1 - F(8, 81) and F(81, 8) == F(10125, 1000), "gamma")
    check(F(2 * 256**2 * 2**40, (2 * 36864**2 - 256 * 2**20) ** 2) == F(128, 5329) < F(1, 41), "honest moment")
    check(F(comb(4768, 161), 256**161) < F(1, 2**128) and 4608 == 256 * 18, "squeeze")
    check(256 * 2304**2 == 36864**2, "sparse projection example")
    check(pow(5, (2**61 - 2) // 3, 2**61 - 1) != 1, "cubic nonresidue")
    check(p1 % 512 == p2 % 512 == 1, "CRT")
    check(
        is_prime64(qb3)
        and all(
            is_prime64(q)
            for q in (p1, p2, 2**61 - 1, 2**61 - 49663, 2**36 - 303, 2**31 - 399, 15 * 2**27 + 1)
        ),
        "profile primes",
    )
    q36, pls = 2**36 - 303, 2**31 - 399
    check(
        q36 % 32 == 17
        and pow(q36, 8, 128) == 1
        and pow(q36, 4, 128) != 1
        and round(q36 ** (1 / 8) / (8**0.5), 2) == 8.00
        and round(q36 ** (1 / 8) / 2, 2) == 11.31,
        "Q36 LS18 splitting",
    )
    check(
        pls % 32 == 17
        and pow(pls, 32, 512) == 1
        and pow(pls, 16, 512) != 1
        and round(pls ** (1 / 8) / (8**0.5), 2) == 5.19,
        "p_LS LS18 splitting",
    )
    check(round(log2(15 * 2**27 + 1), 1) == 30.9 and (15 * 2**27) % 512 == 0, "completely splitting prime")
    # Outer cascade: base-85 digits, the dual-modulus bridge and the masking box.
    m_crt = q36 * (2**61 - 1)
    check(85**6 > q36 > 85**5 and 2 * (2**95 + (2**61 - 1) * (85**5 // 2)) < m_crt, "base-85 planes and bridge")
    check(m_crt == 158456324329858243326619156783 and 85**5 // 2 == 2218526562, "M_crt")
    check(12 * 32512 == 390144 and 127 * 256 == 32512 and 36 == 26 + 10, "rejection width and blinding rank")
    check(F(2 * 2**20 * 18 * 32512, 2 * 2**168 + 1) < F(1, 2**128) < F(2 * 2**20 * 18 * 32512, 2 * 2**167 + 1), "box mask")
    carry = 0
    for i in range(1, 17):
        carry = (i * 65535**2 + carry) // 65536
    check(carry == 1048559 and carry.bit_length() == 20 and 2 * (16 * 65536**2 + 65536 * 2**21) < 2**61 - 1, "carries")
    check(14 * 2 + 3 == 31 and 31 // 4 == 7 and 4 // 4 == 5 // 4 == 1, "Chvatal-Gomory cut")
    strict = [l.rstrip("\\").split(" & ") for l in (here / "data/strict.tex").read_text().splitlines()]
    margins = lambda cell: [int(x.replace("$-$", "-").replace("+", "")) for x in cell.split("/")]
    full = [r for r in strict if r[1] == "256" and "kappa" not in r[0] and "Shared" not in r[0] and "B3" not in r[0]]
    check(sorted(margins(r[10])[0] for r in full) == [6, 25, 28, 37], "classical margins at K=256")
    check(sorted(margins(r[10])[1] for r in full) == [-20, -4, 0, 8], "quantum margins at K=256")
    for r in strict:
        need = {"64": 135, "256": 137, "1,024": 139}[r[1]]
        check(min(int(x) for x in r[8].split("/")[1:]) >= need, ("consistency estimate", r[0], r[1]))
    shared = {r[1]: r for r in strict if r[0] == "Shared ($H_{\\rm blk}$)"}
    check(shared["256"][8].startswith("820/239/") and shared["1,024"][8].startswith("630/184/"), "shared consistency")
    check(shared["256"][10] == "+90/+56" and shared["1,024"][10] == "+31/+2", "shared margins")
    # Section 7.3: stage differences from the bar chart and epoch ratios from the front-end table.
    bars = dict(
        (m[1], [float(x) for x in m[2].split("}{")])
        for m in re.finditer(r"\\stagebar\{\d\}\{([A-Z]+ [BC])\}\{\d+\}\{\d+\}\{(.*?)\}\n", (here / "data/bars.tex").read_text())
    )
    late = lambda key: sum(bars[key][2:])
    check([round(late(w + " C") - late(w + " B")) for w in ("SHA", "SIMON")] == [16, 23], "post-fold loss")
    fair = [l.rstrip("\\").split(" & ") for l in (here / "data/fair.tex").read_text().splitlines()]
    med = {(w, e, a): float(p.split(" [")[0].replace(",", "")) for w, e, a, _, p, *_ in fair}
    ratios = [f"{med[w, e, 'C'] / med[w, e, 'B']:.2f}" for w in ("SHA", "SIMON") for e in ("4", "16")]
    check(ratios == ["1.12", "1.07", "1.13", "1.16"], ratios)
    check((2**61 - 2) // (2 * 257 * 32512**2) == 4244037, "table height bound")
    print("Strict arithmetic, shared-block BKZ/CRT bounds, MGF completeness, primality, gcds and budgets checked.")
    return {
        "sha": sha,
        "reset": reset,
        "tau": [[s, *[width(s, k) for k in (None, 0, 65, 257, 1025)]] for s in (3, 15, 255, 65535)],
    }


def verify_tables():
    datasets = render()
    used = re.findall(r"\\dataset\{(\w+)\}", tex)
    check(set(used) == set(datasets) and used.count("bars") == 2 and len(used) == len(datasets) + 1, used)
    check({p.stem for p in (here / "data").glob("*.tex")} == set(used), "unreferenced data")
    check(set(datasets) == set(GENERATED) | set(ARCHIVED), "fragment classes")
    expected = check_arithmetic()
    covered = {"lean", "notation", "gap", "backends", "apps"}
    total = 0
    for label, content in datasets.items():
        actual = (here / "data" / (label + ".tex")).read_text()
        same(label, actual, content)
        if label not in ("bars", "facts"):
            (tab,) = [k for k, v in tables.items() if r"\dataset{" + label + "}" in v]
            covered.add(tab)
        expected[label] = content
    for label, body in expected.items():
        if not isinstance(body, str):
            covered.add(label)
            want = [[clean(x) for x in line] for line in body]
            same(label, cells(label), want)
            body = "\n".join(" & ".join(x) for x in want)
        fields = list(re.finditer(r"\d[\d,]*(?:\.\d+)?", body))
        if audit:
            for m in fields:
                i = m.start()
                bad = body[:i] + str((int(body[i]) + 1) % 10) + body[i + 1 :]
                negative(same, label, bad, body)
        print(f"  {label:<14} {len(fields):>4} fields")
        total += len(fields)
    check(covered == set(tables), covered ^ set(tables))
    print(f"{total} numeric fields verified across all tables and charts.")
    if audit:
        print("Single-digit negative controls rejected for all fields.")
    return total


def measured_claims():
    """The prose states measured numbers only through generated macros."""
    used = set(re.findall(r"\\(fact[A-Za-z]+)", tex))
    check(used == set(FACTS), ("facts defined but unused, or used but undefined", used ^ set(FACTS)))
    check(main.index(r"\dataset{facts}") < main.index(r"\begin{document}"), "facts must load in the preamble")
    # No measured number may also be typed into the text by hand (short ones would match by accident).
    literal = re.sub(r"\\(fact[A-Za-z]+)(?:\{\})?", " ", tex)
    for name, value in FACTS.items():
        if len(value) >= 5 and not name.startswith(("SlotA", "SlotB")):
            check(value not in flatten(literal), ("measured number typed literally", name, value))
    # Qualitative statements that the macros do not carry are asserted in measurements.facts().
    claims(
        f"{FACTS['factComparisons']} of {FACTS['factComparisons']} comparisons",
        "in all eight pairs on every device",
        "over one million SHA-256 compressions per second",
        "larger at K=1,024 than at K=256",
        "under 10 ms at the median",
    )
    check(float(FACTS["factKiB"]) < 85 and int(FACTS["factRtxSlow"]) == 0, "headline bounds")
    return len(FACTS)


def repo_evidence():
    cert = data("prover/circuit-certificate/manifest.json")
    for key, counts in [("sha256", (4352, 19712, 3584)), ("simon", (0, 8704, 0)), ("blake3", (768, 18176, 0))]:
        op = cert[key]["operator"]
        check(tuple(op[k] for k in ["diag_1", "diag_neg2", "diag_neg4"]) == counts, key)
        check(set(cert[key]["operator_sha256_by_source"].values()) == {op["sha256"]}, key)
    check(19712 + 2 * 3584 == 26880 and 4352 + 19712 + 3584 == 27648 and 768 + 18176 == 18944, "determinant")
    for cone in ("sha256.cone", "simon128.cone", "rv64im.cone"):
        check((root / "prover" / "cones" / cone).is_file(), cone)
    for app in (
        "solana-slot",
        "evm-block",
        "sparkprove-zkml",
        "pq-signatures",
        "rv64im-zkvm",
        "semvm-contracts",
        "heterogeneous-dag",
        "certified-optimization",
        "homomorphic-delegation",
        "vfhe-blind-rotation",
    ):
        check((root / "apps" / app).is_dir(), app)
    check((root / "docs" / "private-cash").is_dir(), "docs/private-cash")
    count = measured_claims()

    vulkan = source("prover/linux-avx512-vulkan-xdna2/README.md")
    contains(vulkan, "all 41,940 proof and public-file mutations were rejected", "rejected all 13,980 mutations",
             "All 16 deterministic proofs matched", "65,536, 65,536, 16,384, 8,192 and 6,144",
             "4 × 32 = 128", "36 rings, exceeding the ten equations by 26", "No GPU or NPU participates",
             "eight threads on a Core i9-12900", "twelve on a Ryzen AI 9 HX PRO 370")
    cuda = source("prover/cuda-tensorcore/README.md")
    contains(cuda, "| 0.622 |", "| 2.483 |", "16 warm-up proof hashes", "27,960 mutations", "seven proofs per arm",
             "BMMA in both dot kernels", "CUDA 13.1", "all 144 timed checks in under 10 ms")
    contains(source("prover/linux-avx512-vulkan-xdna2/src/circuit.hpp"), "17408", "18688", "27136")
    stream = source("prover/streaming-low-ram/README.md")
    contains(stream, "44,924,928", "52,559,872", "1,236 ms", "258,534,801,408", "218 blocks", "rank 8",
             "have not been demonstrated", "public_replay=0", "unlinked temporary files",
             "without\ncreating a proof")
    contains(stream, "1,024 columns with\n512 lanes each")
    check(sig(1024 * 218 * 65536 / 1e10) == "1.46" and 512 * 27648 == 216 * 65536
          and sig(44924928 / 2**20) == "42.8" and sig(52559872 / 2**20) == "50.1", "streaming footprint")
    metal = source("prover/apple-metal/README.md")
    state = re.search(r"\| sha256-16384-K256 \| ([\d,]+) bytes each, byte-identical \| accepted \|", metal)
    arms = re.search(r"\| sha256-16384-K256 \| ([\d,]+) \| ([\d,]+) \| accepted both \|", source("prover/ablation/README.md"))
    check(state and arms, "library smoke record")
    contains(metal, "3.50 MiB", "No timing was taken")
    claims(f"{state[1]} bytes", f"{arms[1]} bytes against {arms[2]} for SPLIFF", "No timings were taken")
    claims("all six configurations")

    pq = source("apps/pq-signatures/README.md")
    contains(pq, "| slh-dsa-8 | 8 | 8 | 64 | 1 | 225 |", "| slh-dsa-64 | 64 | 8 | 256 | 2 | 450 |",
             "| leanxmss-blake3 | 1,408 | 2 | 256 | 11 | 461 |", "| leanxmss-sha256 | 1,408 | 2 | 256 | 11 | 707 |",
             "No full", "virtual 16-lane cube")
    check(sig(256 * 450 * 65536 / 1e9) == "7.55" and 1408 == 128 * 11, "signature layouts")
    rv = [l.rstrip("\\").split(" & ") for l in (here / "data/rv.tex").read_text().splitlines()]
    guests = source("apps/rv64im-zkvm/README.md")
    contains(guests, "4,361 of 4,361 mutations", "rank-4 outer parameters", "runs of at most 64 instructions",
             "public run histogram discloses control-flow", "65,536-row byte-pair table",
             "| Fibonacci | 4,224 | 112 |", "| M88 | 10,864 | 336 |", "load averages above 200")
    claims("4,361 of 4,361 mutations", "4,224 to 10,864")
    contains(source("apps/solana-slot/README.md"), "execution_proven = false", "Signers out of 644",
             "four-fifths stake threshold", "92,450,628 and 30,827,348", "193-byte", "1,024 lattice coordinates",
             "65,536 byte keys")
    claims("644 validators", "193-byte header")
    contains(source("README.md"), "537,728", "0.379 s", "64.2×", "281")
    contains(source("apps/evm-block/README.md"), "Neither run produced a proof", "| 26651203 | 59,943,811 | 281 | 6,731,224 |",
             "| 26652316 | 38,590,421 | 373 | 8,711,307 |", "all 19 emitted cone tables", "each of the 28 channels",
             "4,244,037", "| 26651203 | 46,313,472 | 6 |", "| 26652316 | 92,626,944 | 7 |",
             "does not produce a proof or establish equivalence")
    contains(source("apps/heterogeneous-dag/README.md"), "544,768 and 2,379,776", "230,016", "98,869",
             "Routed bits are public", "64 columns of 64 lanes")
    spark = source("apps/sparkprove-zkml/README.md")
    contains(spark, "133,932 and 133,962 bytes", "568,681 of 1,310,720", "43.387%", "14,603.035", "689.382",
             "5,109.558", "345.893", "914 of 914", "Width is 512", "18 signed-byte Freivalds",
             "public schedule uses only the circuit layout", "one-minute host load average was over 160",
             "worst-case `‖shift‖²` over all challenges", "no threshold that redraws a challenge")
    check(round(100 * 568681 / 1310720) == 43, "skipped activation rings")
    claims("skips 43% of the activation rings")
    contains(source("apps/certified-optimization/README.md"), "78,856", "78,736", "4,096 instances",
             "one unit below optimum", "64 fills", "32 flows, 16 signed balances")
    contains(source("apps/homomorphic-delegation/README.md"), "77,032", "88,048", "2-of-3", "3-of-5",
             "Sixteen ordered checkpoints", "4,096 instances")
    contains(source("docs/private-cash/README.md"), "17,724", "130,112", "1,559,644", "1,855,516",
             "No pool circuit, prover, verifier", "130-bit")
    check(round(130112 / 17724, 1) == 7.3, "Merkle node ratio")
    claims(
        "128/5329",
        "2^{-1249}",
        "26,880",
        "2^{-135}",
        "276,282,288",
        "135,137,139",
        "91,588,120",
        "40.4%",
        "42.2%",
        "61.3%",
        "43.1%",
        "64.3%",
        "2.99\\times",
        "2.32\\times",
        "13,980",
        "41,940",
        "8.00>2",
        "5.19>2",
        "128 versus 142 ms",
        "161 versus 180 ms",
        "4,768",
        "4,608",
        "1,048,559",
        "BKZ-4,304",
        "BKZ-542 to 1,093",
        "BKZ-1275",
        "2^{-100}",
        "27,136 stored bits",
        "4,244,037 rows",
        "16 to 23 ms",
        "7.55\\times10^9",
        "1.46\\times10^{10}",
        "44,924,928",
        "42.8 MiB",
        "52,559,872",
        "50.1 MiB",
        "1,236 ms",
        "258,534,801,408",
        "0.622 ms",
        "2.483 ms",
        "27,960",
        "537,728",
        "0.379 s",
        "544,768 and 2,379,776",
        "230,016",
        "98,869-byte",
        "133,932 and 133,962 bytes",
        "568,681 of the 1,310,720",
        "914 of 914",
        "78,856 bytes",
        "78,736",
        "77,032 bytes",
        "88,048",
        "17,724",
        "130,112",
        "1,559,644",
        "1,855,516",
        "92,450,628 and 30,827,348",
        "2^{30.9}",
        "2^{167}",
        "36=26+10",
    )
    print(f"Repository structure, operator manifest, {count} measured facts, application records and inline claims verified.")


def lean_audit():
    package = root / "lean"
    entryfile = package / "PositiveConeGram.lean"
    entry = entryfile.read_text()
    modules = re.findall(r"^import PositiveConeGram\.(\w+)$", entry, re.M)
    core = (package / "SpliffCore.lean").read_text()
    spliff = sorted(p.stem for p in (package / "Spliff").glob("*.lean"))
    lib = package / ".lake/build/lib/lean"
    version = (package / "lean-toolchain").read_text().strip()
    toolchain = version.replace("/", "--").replace(":", "---")
    exe = Path(os.environ.get("LEAN_BIN", Path.home() / ".elan/toolchains" / toolchain / "bin/lean"))
    check("v4.37.1" in version and exe.is_file(), exe)

    def lean(src, *args, cwd=here):
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run(
                [str(exe), "-j", "2", *args],
                text=True,
                input=src,
                cwd=cwd,
                env=dict(os.environ, LEAN_PATH=str(lib), TMPDIR=tmp),
                capture_output=True,
            )
        return p.returncode, p.stdout + p.stderr

    def run(src):
        code, out = lean(src, "--stdin")
        check(code == 0 and not re.search(r"(?:warning|error):|sorryAx", out), out[-4000:])
        return out

    sources = {m: (package / "PositiveConeGram" / (m + ".lean")).read_text() for m in modules}
    spliff_sources = {m: (package / "Spliff" / (m + ".lean")).read_text() for m in spliff}
    for folder, names in (("PositiveConeGram", modules), ("Spliff", spliff)):
        for m in names:
            obj = lib / folder / (m + ".olean")
            check(obj.stat().st_mtime_ns >= (package / folder / (m + ".lean")).stat().st_mtime_ns, ("stale module", obj))
    for text in [entry, core, *sources.values(), *spliff_sources.values()]:
        code = re.sub(r"/-.*?-/|--[^\n]*|\"(?:\\.|[^\"\\])*\"", "", text, flags=re.S)
        check(not re.search(r"\b(sorry|admit|axiom|native_decide|Mathlib|opaque)\b", code), "untrusted source")
    gated = entry.split("\n#assert_std_axioms\n", 1)[1].split("/-!", 1)[0]
    groups = re.split(r"^  -- Module \d+: (\w+)$", gated, flags=re.M)
    gate = {m: re.findall(r"^  ([\w.]+)\s*$", body, re.M) for m, body in zip(groups[1::2], groups[2::2])}
    check(set(gate) == set(modules) and len(modules) == 9 and len(spliff) == 14, "root imports/gate")
    ns = {"Reduction": "SecurityReduction"}

    def qualified(m, name):
        return f"PositiveConeGram.{ns.get(m, m)}.{name}"

    index = [qualified(m, name) for m in modules for name in gate[m]]
    check(len(index) == len(set(index)) and len(index) >= 293, "declaration index")
    cited = re.findall(r"\\module\{(\w+)\}&\\code\{(\w+)\}", tables["lean"])
    check(len(set(cited)) == len(cited) == 21, "principal declarations")
    named = [(m, n) for m, n in cited if m in modules]
    companion = [(m, n) for m, n in cited if m in spliff]
    check(len(named) == 8 and len(companion) == 13, (len(named), len(companion)))
    extra_names = {
        "Falsifiers": [
            "tooth1_half_integer_cone_collapse_delta2",
            "tooth2_modular_wraparound_without_projection",
            "tooth3_omitting_v6_linear_tie_breaks_soundness",
            "tooth4_composite_rns_12289_coprimality_failure",
            "tooth7_sparse_theta_passes_when_bProj_ge_sqrtR_theta",
        ],
        "Composition": [
            "tooth5_rank1_blinding_nullspace_leak",
            "transpose_tie_identity_over_Z",
            "mod_p_zero_lifts_to_Z_of_abs_lt_half",
            "bilinear_contraction_zero_count_le",
            "secLut_eq_zero_iff",
            "streaming_bit_reset_sound_and_shrinks",
        ],
        "Extraction": [
            "per_column_public_io_gram_soundness_or_msis",
            "per_column_public_io_v8_fork_soundness_or_msis",
        ],
        "TopLevel": [
            "countBadProjEvent_le_K_mul_twoNeg_R",
            "katDag_wf_and_distinct",
            "compileDag_sound_over_Z",
            "binary_mod_proj_tail_bound",
            "hvzk_box_mask_tv_bound",
            "int8_byte_rejection_unbiased",
            "verifyProofBytes_sound_or_msis_or_bad_event",
            "closed_affine_gram_soundness",
        ],
        "Reduction": [
            "tooth6_stale_round1_restart_skew",
            "honest_bin1_variance_and_fourth_moment",
            "simultaneous_k_row_heavy_fiber_bound",
            "bin1_one_sparse_tail_bound",
            "cleared_denominator_gram_soundness",
            "crt_sublattice_hermite_exponent_lt",
            "profileB3_strict_certified",
            "profileB3_strict_kap8_certified",
            "profileB4_strict_kap8_certified",
        ],
        "SchwartzZippel": ["gram_zero_tight_offdiag_2x2"],
        "Gates": [
            "memCheck_cone_no_teleport_iff",
            "lambdaLookup_eq_zero_iff",
            "topological_full_adder_one_row_iff",
        ],
        "Gadgets": [
            "polyCarryMul_sound_over_Z",
            "polyCarryMul_root_bound",
            "kkt_auction_global_welfare_iff",
            "chvatal_gomory_cut_valid_over_Z",
            "replicated_binary_gram_exact",
        ],
        "GameExtractor": [
            "countAnyIsolatedRow_le",
            "never_accepting_two_stage_bin1_outcome_false",
        ],
    }
    named.extend((m, n) for m, group in extra_names.items() for n in group)
    # Further Spliff statements that the prose of Sections 5, 6 and 8 relies on.
    companion += [
        ("Builder", "evalCone_complete"),
        ("Builder", "machine_code_compileDag_sound_over_Z"),
        ("Circuits", "simon128_kat_true"),
        ("Circuits", "abc_reference"),
        ("Circuits", "sha256_abc_iff"),
        ("Circuits", "sha256_round_trip"),
        ("Rv64", "rv64im_agrees"),
        ("Rv64", "rv64im_round_trip"),
        ("SuccinctSplitFold", "kronecker_block_functional"),
        ("CommittedBus", "committedBus_sound"),
        ("CommittedBus", "logUp_zero_count_le"),
        ("OuterCascade", "balanced_decomposition"),
        ("OuterCascade", "centered_six_planes"),
        ("OuterCascade", "five_plane_bridge"),
        ("OuterCascade", "quotient_certificate"),
        ("OuterCascade", "sumcheck_reduction"),
        ("OuterCascade", "surjective_blinding_rank"),
        ("ZeroKnowledge", "libra_sumcheck_witness_indistinguishable"),
        ("ZeroKnowledge", "blindedCom_fold_homomorphic"),
        ("ZeroKnowledge", "mlwe_uniform_pad_bijection"),
        ("ZeroKnowledge", "production_rejection_regime_certified"),
        ("ZeroKnowledge", "production_blinding_rank_certified"),
        ("ZeroKnowledge", "full_zk_mlwe_libra_rejection_reduction"),
        ("HeterogeneousDag", "vk_binding"),
        ("HeterogeneousDag", "completeness"),
        ("SystemTheorems", "spliff_honest_completeness_and_liveness"),
        ("SystemTheorems", "spliff_logup_eval_rows_state_machine_soundness"),
        ("SystemTheorems", "threshold_t_of_N_input_privacy_bijection"),
        ("SystemTheorems", "accountable_t_of_N_blind_delegation"),
    ]

    def declaration(m, n):
        check(re.search(r"^theorem " + re.escape(n) + r"\b", sources[m], re.M), (m, n))

    for m, n in named:
        declaration(m, n)
        if audit:
            negative(declaration, m, n + "_typo")
    names = sorted({qualified(m, n) for m, n in named})
    red = sources["Reduction"]
    strict = red.split("def CertifiedStrictProfile ", 1)[1].split("instance ", 1)[0]
    contains(
        strict,
        "1792 \u2264 p.kappa * p.d",
        "betaUniq p",
        "betaConsUncond p",
        "Frac.ofDiv (p.K + 1) (255 ^ p.tau) + epsGram 255 p.tau",
    )
    check("p.theta" not in strict, "strict predicate depends on theta")
    kat = sources["TopLevel"].split("theorem kat_byte_verifier_suite :", 1)[1].split(":= by", 1)[0]
    check(kat.count("= false") == 5, "KAT mutations")
    extra = "\n#assert_std_axioms\n  " + "\n  ".join(names) + "\n"
    extra += "".join("#check " + n + "\n" for n in names)
    extra += "set_option maxRecDepth 16384 in\nexample :" + kat + ":= by decide +kernel\n"
    extra += "set_option maxRecDepth 16384 in\nexample : (compileDag katDag).N = 9 := by decide +kernel\n"
    extra += "#eval Lean.versionString\n"
    result = run(entry + extra)
    contains(result, "4.37.1", "kat_byte_verifier_suite")
    inspected = dict(re.findall(r"PositiveConeGram\.(\w+): (\d+) theorem constants checked", result))
    check(set(inspected) == set(modules) and all(int(inspected[m]) >= len(gate[m]) for m in modules), inspected)
    total = sum(map(int, inspected.values()))
    nlines = sum(len(s.splitlines()) for s in [entry, *sources.values()])
    print(f"PositiveConeGram: Lean 4.37.1, {len(modules)} modules, {nlines:,} lines, {len(index)} gate entries, {total:,} theorem constants.")

    # The Spliff root: its own axiom gate over all fourteen modules, then every cited
    # declaration located in its module's environment and checked for standard axioms.
    def locate(pairs_):
        wanted = ", ".join(f'(`Spliff.{m}, "{n}")' for m, n in pairs_)
        return (
            "\nrun_cmd do\n"
            "  let env \u2190 getEnv\n"
            f"  let wanted : List (Name \u00d7 String) := [{wanted}]\n"
            "  for (m, n) in wanted do\n"
            "    let mut hits : Array Name := #[]\n"
            "    for mod in env.header.moduleNames, data in env.header.moduleData do\n"
            "      if mod == m then\n"
            "        for c in data.constants do\n"
            "          if c.isTheorem then\n"
            "            match c.name with\n"
            "            | .str _ s => if s == n then hits := hits.push c.name\n"
            "            | _ => pure ()\n"
            '    if hits.size != 1 then throwError "cited declaration {m} {n}: {hits.size} matches"\n'
            "    liftCoreM <| ensureStdAxioms hits[0]!\n"
            '    logInfo m!"located {hits[0]!}"\n'
        )

    gate_log = run(core + locate(companion))
    counted = dict(re.findall(r"Spliff\.(\w+) checked (\d+) theorem constants", gate_log))
    check(set(counted) == set(spliff) and all(int(v) > 0 for v in counted.values()), counted)
    check(gate_log.count("located Spliff.") == len(companion) == len(set(companion)), "cited Spliff declarations")
    if audit:
        code, out = lean(core + locate([("Circuits", "sha256_sound_over_Z_typo")]), "--stdin")
        check(code != 0 and "0 matches" in out, "negative control accepted: misspelled Spliff declaration")
    contains(spliff_sources["SystemTheorems"], "2 ^ m = cone.n", "pubInTie a j = pubShared j")
    contains(spliff_sources["ZeroKnowledge"], "CertifiedRejectionRegime 32512 390144 4194304",
             "distAdv coins realTranscript simTranscript D \u2264 distAdv coins realTranscript hybMlweTranscript D")
    contains(spliff_sources["OuterCascade"], "theorem blinding_36_26 (D : RingMatrix 26 10)")
    contains(spliff_sources["Circuits"], "def shaShape (msg : String) : Shape := \u27e8768,27648,768,")
    contains((package / "EmitCone.lean").read_text(), '"input-dependent bytes"')
    spliff_total = sum(map(int, counted.values()))
    spliff_lines = sum(len(s.splitlines()) for s in [core, *spliff_sources.values()])
    print(f"Spliff: {len(spliff)} modules, {spliff_lines:,} lines, {spliff_total:,} theorem constants, "
          f"{len(companion)} cited declarations located; Rv64 has {counted['Rv64']}.")

    # Every parameter shape of the paper, decided again in the kernel.
    shapes = {(256, 2**20), (256, 1769472), (256, 65536), (1024, 65536)} | {
        (k, h * 65536 // k) for k in [64, 256, 1024] for h in [27648, 8704]
    }
    prelude = [
        "import PositiveConeGram.Reduction",
        "import Spliff.Rv64",
        "import Spliff.OuterCascade",
        "import Spliff.ZeroKnowledge",
        "open PositiveConeGram.Extraction PositiveConeGram.SecurityReduction",
        "set_option maxRecDepth 8192",
        "set_option maxHeartbeats 4000000",
    ]
    shape_src = list(prelude)
    for k, m in sorted(shapes):
        tau = {64: 17, 256: 18, 1024: 19}[k]
        beta0 = isqrt(m - 1) + 1
        for b in sorted({isqrt(1296 * m), isqrt(1296 * m - 1) + 1}):
            tname = f"shape_{k}_{m}_{b}"
            shape_src.append(
                f"theorem {tname} : CertifiedStrictProfile "
                f"{{ profileB4_strict_M20_K256 with M := {m}, K := {k}, tau := {tau}, beta0 := {beta0}, bProj := {b} }} := by decide +kernel"
            )
            shape_src.append(f"#print axioms {tname}")
    shape_log = run("\n".join(shape_src) + "\n")
    check(shape_log.count("does not depend on any axioms") == sum(len({isqrt(1296 * m), isqrt(1296 * m - 1) + 1}) for _, m in shapes), "shape axioms")

    # Statement-level mutation controls. Each control must hold and each mutant must be
    # rejected by the kernel, on its own line and nowhere else.
    base = "profileB4_strict_M20_K256"
    rv = "Spliff.Circuits.rvReference 0xffffffffffffffff 0x123456789abcdef 0x7777777777777777"
    digits = "Spliff.OuterCascade.value (Spliff.OuterCascade.digits 5 (-2218526562))"
    rank = "by unfold Spliff.ZK.CertifiedSurjectiveBlindingRank; decide"
    width_ = "by unfold Spliff.ZK.CertifiedRejectionRegime; decide"
    controls = [
        f"example : CertifiedStrictProfile {base} := by decide +kernel",
        f"example : {rv} = 0x7777776864606467 := by decide +kernel",
        f"example : {digits} = -2218526562 := by decide +kernel",
        f"example : Spliff.ZK.CertifiedSurjectiveBlindingRank 1792 3584 := {rank}",
        f"example : Spliff.ZK.CertifiedRejectionRegime 32512 390144 4194304 := {width_}",
    ]
    mutants = [
        f"example : CertifiedStrictProfile {{ {base} with tau := 16 }} := by decide +kernel",
        f"example : CertifiedStrictProfile {{ {base} with kappa := 6 }} := by decide +kernel",
        f"example : CertifiedStrictProfile {{ {base} with bProj := 2^61 }} := by decide +kernel",
        f"example : {rv} = 0x7777776864606468 := by decide +kernel",
        f"example : {digits} = -2218526561 := by decide +kernel",
        f"example : Spliff.ZK.CertifiedSurjectiveBlindingRank 1792 1792 := {rank}",
        f"example : Spliff.ZK.CertifiedRejectionRegime 32512 390143 4194304 := {width_}",
    ]
    run("\n".join(prelude + controls) + "\n")
    code, out = lean("\n".join(prelude + mutants) + "\n", "--stdin")
    rejected = {int(n) for n in re.findall(r"<stdin>:(\d+):\d+: error", out)}
    first = len(prelude) + 1
    check(code != 0 and rejected == set(range(first, first + len(mutants))), ("surviving mutant", sorted(rejected), out[-2000:]))
    print(f"Kernel: {len(shapes)} parameter shapes decided, {len(controls)} controls hold, "
          f"{len(mutants)} of {len(mutants)} mutated statements rejected.")

    # Descriptors: re-emit from the certified builder runs and compare with what the provers load.
    cert = data("prover/circuit-certificate/manifest.json")
    sizes = {}
    with tempfile.TemporaryDirectory() as tmp:
        # The emitters run in the interpreter against the freshly checked modules above,
        # so a stale native executable cannot stand in for the kernel-checked definitions.
        code, out = lean("", "--run", str(package / "EmitCone.lean"), "--out-dir", tmp, cwd=tmp)
        check(code == 0 and "sha256 KAT OK" in out and "simon128 KAT OK" in out, out[-2000:])
        code, out = lean("", "--run", str(root / "apps/heterogeneous-dag/EmitRv.lean"), str(Path(tmp) / "rv64im.cone"), cwd=tmp)
        check(code == 0, out[-2000:])
        for name, key in (("sha256.cone", "sha256"), ("simon128.cone", "simon"), ("rv64im.cone", None)):
            emitted = (Path(tmp) / name).read_bytes()
            check(emitted == (root / "prover/cones" / name).read_bytes(), "descriptor differs from Lean emission: " + name)
            if key:
                check(cert[key]["cone_sha256"] == {name: hashlib.sha256(emitted).hexdigest()}, "certificate pin: " + name)
            sizes[name] = len(emitted)
    check((root / "apps/heterogeneous-dag/rv64im.cone").read_bytes() == (root / "prover/cones/rv64im.cone").read_bytes(), "rv64im copies")
    print("Descriptors: " + ", ".join(f"{n} {s:,} B" for n, s in sizes.items()) + ", byte-identical to the Lean emission.")
    claims(
        f"{nlines:,} lines",
        f"{len(index)} named declarations",
        f"{total:,} theorem constants",
        f"{spliff_lines:,} lines",
        f"{spliff_total:,} theorem constants",
        f"{sizes['sha256.cone']:,} bytes",
        f"{sizes['simon128.cone']:,} bytes",
        f"{sizes['rv64im.cone']:,} bytes",
        "Seven named counterexamples",
        "279-byte",
    )
    return len(names) + len(companion), len(mutants)


if __name__ == "__main__":
    manuscript()
    fields = verify_tables()
    repo_evidence()
    declarations, mutants = lean_audit()
    print(
        f"PASS: {measurements.passed:,} assertions held, covering {fields} table fields, "
        f"{declarations} Lean declarations and {mutants} kernel mutants"
        + (", with negative controls." if audit else ".")
    )
