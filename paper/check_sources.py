"""Audit the SPLIFF v0.2.0 manuscript against repository sources.

Run with `PYTHONDONTWRITEBYTECODE=1 python3 -B check_sources.py [--audit]` from `paper/`.

Four passes, each of which raises on the first disagreement:

1. `manuscript`   the nine-section, two-appendix skeleton, theorems, tables, citations;
2. `verify_tables` every table and chart field against regenerated data, plus the
                   parameter arithmetic; `--audit` adds a single-digit mutation of every field;
3. `repo_evidence` inline claims against the live CSV files, READMEs and manifests;
4. `lean_audit`   rebuild the four roots at 05ab8b2, the supplement at a84755e and the
                   compiled reader's module at 6cbf6c3, check declarations, re-emit
                   descriptors and reject kernel mutants.
"""
from fractions import Fraction as F
from math import ceil, comb, exp, gcd, isqrt, log, log2, pi, e as euler_e
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
sys.dont_write_bytecode = True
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
flat = flatten(re.sub(r"\\(fact[A-Za-z]+)(?:\{\})?", lambda m: FACTS.get(m[1],m[1]), tex))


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
    check(len(re.findall(r"\\begin\{table\*?\}", tex)) == len(tables) == 25, sorted(tables))
    figures = re.findall(r"\\label\{fig:(\w+)\}", tex)
    check(figures == ["pipeline", "protocol", "stages"], figures)
    # The one table of formal results: every row has a statement, assumptions and exclusions.
    results = tables["gap"].split(r"\midrule")[1].split(r"\bottomrule")[0].strip().splitlines()
    check(len(results) == 21 and all(row.count("&") == 3 and row.endswith(r"\\") for row in results), "results table")
    check(sum(row.startswith("Reader & ") for row in results) == 1, "compiled reader row")
    check(sum(row.startswith("Shared ($3'$)") for row in results) == 1, "shared-block supplement")
    contains(tex, "shared-block and single-ring results", "Outside the result", "Required inputs",
             "epsGramExact", "SPLIFF-PM60", "openingProbability", "BKZ-1326")
    # The masthead of the house style.
    contains(
        main,
        "pdfauthor={Ember Arlynx}",
        "Ember Arlynx\\par}",
        r"\texttt{ember@ember.software} \quad$\cdot$\quad ORCID 0009-0002-3750-9516",
        r"30 December 2026 \quad$\cdot$\quad \emph{IACR AI Policy: Predominantly AI-generated work}",
        "v0.2.0",
        r"\href{https://doi.org/10.5281/zenodo.25770422}{\texttt{doi:10.5281/zenodo.25770422}} (all versions)",
    )
    abstract = main.split(r"\textbf{\color{sea}Abstract}\enspace", 1)[1].split(r"\end{list}", 1)[0].strip()
    words = len(re.sub(r"\$[^$]*\$|\\[a-zA-Z]+(?:\{\})?", "x", abstract).split())
    check("\n\n" not in abstract and 150 <= words <= 200, ("abstract is one paragraph of 150 to 200 words", words))
    values = {name.removeprefix("fact"): value for name, value in FACTS.items()}
    check(measurements.plain_abstract(main, values) == data("paper/deposit/hexagon.json")["abstract"],
          "the deposit must reproduce the complete abstract")
    found = banned_regex().search(re.sub(r"\\href\{[^}]*\}", "", tex))
    check(not found, "deprecated material in manuscript: " + (found[0] if found else ""))
    # Every section the abstract promises must exist under its label.
    for label in (
        "cone", "blocks", "compiler", "skip", "circuit", "mul", "gadgets", "bus", "pack", "strict",
        "projection", "lattice", "leaf", "adjoint", "cascade", "terminal", "zk", "fs", "dag",
        "impl", "outer", "leancones", "fair", "stream", "metal", "sigs", "vm", "misc", "opt",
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
    check(set(keys) == cites and len(cites) == len(keys) == 57, set(keys) ^ cites)
    contains(
        bib,
        "2026/2103", "2022/284", "2022/1530", "2026/3477", "2025/294", "2025/105",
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
        "@inproceedings{bcs",
        "@inproceedings{rbr",
        "@inproceedings{cms",
        "2019/834",
        "@misc{sinter",
        r"\url{https://github.com/emberian/sinter}",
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
    strict = [list(map(str, row)) for row in measurements.profile_rows()]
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
    # Check placement too. A correct byte count in the wrong row is still a wrong table.
    streamed = [("SHA-256, 262,144 leaves", "Stream"), ("SLH-DSA, 8 signatures", "SigSlhSmall"),
                ("SLH-DSA, 64 signatures", "SigSlhLarge"), ("leanXMSS, 1,408 BLAKE3", "SigLeanBlake"),
                ("leanXMSS, 1,408 SHA-256", "SigLeanSha")]
    expected["streamed"] = [[label, *(rf"\fact{tag}{field}" for field in ("Bytes", "Prove", "Rss", "Verify"))]
                            for label, tag in streamed]
    covered = {"lean", "notation", "gap", "backends", "apps", "related"}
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
        if len(value) >= 5 and re.fullmatch(r'[\d,.]+', value) and name not in {'factBestBatch', 'factBestPublic', 'factBestK', 'factLeanBlakeRateK'}:
            # A whole number, so that 1,200 is not found inside 101,200.
            typed = re.search(r"(?<![\d,.])" + re.escape(value) + r"(?![\d,]|\.\d)", flatten(literal))
            check(not typed, ("measured number typed literally", name, value))
    claims(f"{FACTS['factWins']} of {FACTS['factComparisons']} comparisons",
           f"{FACTS['factWins']} wins, {FACTS['factTies']} ties and {FACTS['factLosses']} losses",
           f"Observed ranges overlap in {FACTS['factOverlap']} pairs",
           f"The ratio increases with arity in {FACTS['factHopWider']} of {FACTS['factHopCases']}",
           f"The fastest SHA-256 rate comes from {FACTS['factBestBatch']} instances at arity {FACTS['factBestK']}",
           f"The sweep has {FACTS['factLeanPairs']} pairs", f"SPLIFF has the lower median in {FACTS['factLeanWins']} of them",
           "The baseline is faster for the native and the weighted 16,384-instance SHA-256 batches at arity 1,024",
           f"These pairs are not part of the {FACTS['factComparisons']} comparisons counted above")
    check(int(FACTS["factLeanWins"]) + 2 == int(FACTS["factLeanPairs"]) == 28, "Lean descriptor pair count")
    pairs_ = 8 * len(measurements.RECORDS)
    check(int(FACTS["factComparisons"]) == pairs_ == 2 * int(FACTS["factHopCases"])
          == sum(int(FACTS["fact" + tag]) for tag in ("Wins", "Ties", "Losses")), "pair count")
    timed = [float(r["verify"]) for _, path in measurements.RECORDS
             for r in measurements.gpu_csv(path).values() if int(r["verify_n"])]
    check(len(timed) == int(FACTS["factVerifyCases"]), "timed verification configurations")
    # Two headline statements of earlier records must not outlive them: a rate of over one million
    # SHA-256 compressions per second, and verification under 10 ms at every median.
    rate = int(FACTS["factBestRate"].replace(",", ""))
    check(rate > 1e6 or not re.search(r"one million|10\^6 SHA", flat), "the recorded rate is below one million per second")
    bounded = len(timed) == 2*pairs_ and max(timed) < 10
    check(bounded or not re.search(r"under 10 ms at the median|verifies? (?:them |it )?in under 10 ms", flat),
          "the records do not support verification under 10 ms at every median")
    check(float(FACTS["factKiB"]) < 128, "the CUDA proofs stay under 128 KiB")
    return len(FACTS)


def readme_evidence():
    """Cross-check the published numbers with the same records as the paper."""
    readme = source("README.md")
    apps = source("apps/README.md")
    prover = source("prover/README.md")
    # The release under review is paper/. Root summaries can refer to a previous
    # wire revision. Check each primary report below and both deposit texts here.
    contains(readme, "(paper/main.pdf)", "10.5281/zenodo.25770422", "537,728", "Mul256", "0.379 s", "64.2×")
    facts = measurements.gpu_facts()
    # The root guide quotes the same records as the paper, so each number it shares must be the current one.
    for name in ("BestRate", "KiB", "Wins", "Comparisons", "Overlap", "BestMs", "BestBytes", "RxRevision",
                 "LeanShaRate", "LeanShaWideMs", "LeanShaSaving", "LeanBlakeWideMs", "LeanWins", "LeanPairs",
                 "RvLong", "RvFibMhz", "RvShaMhz", "RvMulMhz", "RvRamMhz", "RvFibWall", "RvRamWall",
                 "SigGpuSlhWall", "SigGpuBlakeWall", "SigGpuShaWall", "SigGpuBytesLo", "SigGpuBytesHi",
                 "SlotProveA", "SlotProveB", "SlotBytesA", "SlotBytesB", "SlotPmResidentA", "SlotPmResidentB",
                 "SlotPmBytesA", "SlotPmBytesB", "EvmBytesA", "EvmBytesB", "EvmProveA", "EvmProveB",
                 "EvmVerifyA", "EvmVerifyB", "NativeBlocks", "NativeBlocksOld", "NativeOpenPublic", "NativeOpenMasked",
                 "NativeBytesLo", "NativeBytesHi", "SinterElfBytes", "SinterDylibBytes", "SinterWasmBytes",
                 "SpliceUnits", "SpliceTheorems", "StreamProve", "StreamBytes", "QwenBlocks", "QwenBytes",
                 "SparkShortWasm", "SparkShortBytes"):
        check(facts[name] in readme, ("root guide lacks the recorded value", name, facts[name]))
    for name, path in (("Rtx", measurements.RTX), ("Rx", measurements.RX), ("Igpu", measurements.IGPU), ("Cpu", measurements.CPU)):
        row = measurements.gpu_csv(path)["sha64", 256, "spliff"]
        check(f"{float(row['total']):,.1f}" in readme, ("root guide SHA-256 median", name))
    contains(readme, "8,597", "does not establish 40-layer", "Full execution remains unproved",
             "no row constraints", "Equivalence of the 19 tables to the Osaka specification remains open",
             "https://github.com/emberian/sinter")
    abstract = measurements.plain_abstract(main, facts)
    check(abstract == data("paper/deposit/hexagon.json")["abstract"], "Hexagon figures")
    check(measurements.description(abstract, facts) == data("paper/deposit/meta.json")["metadata"]["description"],
          "Zenodo figures")
    for tag, path in measurements.RECORDS:
        check(len(measurements.gpu_csv(path)) == 16, ("complete comparison grid", tag))
    contains(prover, "(jax-tpu/)", "(cuda-tensorcore/)", "(linux-avx512-vulkan-xdna2/)")
    for guide, folder in ((readme, root), (apps, root / "apps"), (prover, root / "prover")):
        for url in re.findall(r"\]\(([^)]+)\)", guide):
            if "://" not in url and url != "paper/main.pdf":
                check((folder / url.split("#")[0]).exists(), ("broken local link", folder.name, url))


def repo_evidence():
    cert = data("prover/circuit-certificate/manifest.json")
    for key, counts in [("sha256", (4352, 19712, 3584)), ("simon", (0, 8704, 0)), ("blake3", (768, 18176, 0)),
                        ("rv64im", (192, 4224, 0))]:
        op = cert[key]["operator"]
        check(tuple(op[k] for k in ["diag_1", "diag_neg2", "diag_neg4"]) == counts, key)
        check(set(cert[key]["operator_sha256_by_source"].values()) == {op["sha256"]}, key)
    check(19712 + 2 * 3584 == 26880 and 4352 + 19712 + 3584 == 27648 and 768 + 18176 == 18944, "determinant")
    for cone in ("sha256.cone", "simon128.cone", "rv64im.cone", "blake3.cone"):
        check((root / "prover" / "cones" / cone).is_file(), cone)
    for app in (
        "solana-slot",
        "evm-block",
        "sparkprove-zkml",
        "sglang-tpu-prove",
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
    readme_evidence()

    def prose(path):
        """A record with its line wrapping removed, so that a quoted sentence matches wherever it breaks."""
        return " ".join(source(path).split())

    # Section 7.1: the commitment path both provers share, and the openings by which they differ.
    contains(prose(measurements.LINUX + "README.md"), "Experimental v8 profile",
             "16, 8, 6, 5 and 3 columns", "3, 2, 2 and 2 digit planes", "twelve prefix equations",
             "eleven radix-64 limbs per field component", "five masked checks", "17,280 bytes",
             "The final Q36 opening runs on the host", "Each arm retains its last proof")
    contains(prose("prover/pm60-zero-bridge/README.md"), "2^60", "pin")
    jax = " ".join(measurements.archived_source("prover/jax-tpu/README.md", "a84755e").split())
    contains(jax, "19 columns", "256-row Bin1", "16 K 127² H", "10,240 bytes", "3,072 bytes",
             "no BKZ-1326 certificate", "T^3 − 3")
    check(all(f"| V{i} |" in jax for i in range(1, 9)), "standalone PM60 checks")
    claims("19 signed-byte challenge columns", "10,240 image bytes", "3,072 evaluation bytes")

    linux = prose(measurements.LINUX + "README.md")
    contains(linux,
             "The algebraic checks and test vectors do not establish end-to-end soundness or zero knowledge",
             "| B4 | Degree 256 modulo both 2,147,483,137 and 2,147,478,017. Rank 7 at K=256 and 8 at K=1024 |",
             "| Q36 layers 1 and 2 | Degree 64, rank 20, modulus 2³⁶ − 303 | 1,024 rings each |",
             "| Q36 layer 3 | Same modulus and rank | 512 rings |", "| Q36 layer 4 | Same modulus and rank | 256 rings |",
             "| Final opening | Degree 64, rank 20, Q36 | Three columns of 185 rings each",
             "`I_B ⊗ A_blk`", "A rank-20 image contains 1,280 residues",
             "The v5 wire in `7129425` sent 22 or 23 rank-20 commitments plus their evaluations",
             "It transmits **12 blinded prefix commitments** of 1,728 bytes each",
             "The three leaf images occupy 17,280 bytes", "Proofs must be shorter than 131,072 bytes",
             "The [Golomb–Rice reader](src/q36/cap_rice.inc) checks canonicality",
             "eight host threads on a Core i9-12900", "RADV NAVI22 with Vulkan 1.3.289",
             "On Ryzen the CPU prover uses 24 hardware threads, the integrated GPU uses 12 host threads and the "
             "standalone verifier uses 12 cores", "Vulkan 1.4.335 for the 890M", "Both GPUs used wave32",
             "uses `dotPacked4x8EXT` on four rings per packed word",
             "recover the cross term from three products of split operands",
             "keeps the witness binary", "A byte transpose feeds unsigned witness bytes and balanced signed key bytes to AVX-512 VNNI",
             "shares key loads across four columns with AVX-512 IFMA",
             "The final Q36 opening runs on the host and counts toward `outer` on every backend",
             "Trial zero warms each arm",
             "The seven timed trials alternate which arm goes first and use fresh private coins",
             "The interval excludes key generation, input preparation, circuit setup, pipeline compilation and verification",
             "Each verifier sample starts a fresh CPU process", "The public file contains 32 bytes per instance",
             "It needs no private records, seed, forward trace, sampling table, device runtime or prover state",
             "25 negative probes covering framing, single and multiple bit flips, and public mutations",
             f"all {FACTS['factMutations']} mutation probes were rejected")
    for name in measurements.LINUX_RECORDS:
        check(FACTS["fact" + name + "Revision"] == "8", ("the prose describes revision 8 of the Linux wire", name))
    cuda = prose("prover/cuda-tensorcore/README.md")
    contains(cuda, "13 prefix", "23 blinding rings", "rank-27", "CUDA 13.1, an i7-10700KF",
             "alternating which arm goes first", "radix-64", FACTS["factRtxPeak"])
    check(re.search("rank[- ]five", cuda), "column keys")
    # Check all 16 arms in both the paired and the separate-row report layouts.
    summary = measurements.markdown_tables(source("prover/cuda-tensorcore/README.md"), "### Measurements")[0]
    grid = measurements.gpu_csv(measurements.RTX)
    seen = set()
    for label, k, *fields in summary:
        work = {"SHA-256 16K":"sha16", "SHA-256 64K":"sha64", "BLAKE3 64K":"blake3", "SIMON 64K":"simon"}[label]
        if fields[0].lower() in ("spliff", "fastbool"):
            entries = [(fields[0].lower(), fields[1].split()[0], fields[2].split()[0], None)]
        else:
            entries = zip(("spliff", "fastbool"), *(field.split(" / ") for field in fields[:3]), strict=True)
        for arm, size, time, verify in entries:
            key = work, int(k.replace(",", "")), arm
            seen.add(key)
            r = grid[key]
            check(size == exact(r["bytes"]) and abs(float(time)-float(r["total"])) <= 0.5 * 10**(-len(time.partition(".")[2]))+1e-8,
                  ("CUDA report vs CSV", key))
            if verify:
                check(verify == measurements.short(r["verify"]), ("CUDA verifier report vs CSV", key))
    check(seen == set(grid), "complete CUDA summary")
    # Section 7.3: the same prover on Lean-emitted descriptors, under the later opening.
    contains(cuda, "The current inner domain is `spliff/r36/p61-prefix/v3` with column widths 32, 12, 8, 6 and 3",
             "SHA-256 64K used 20 B4 blocks per column, down from 27 for standard Lean",
             "The Lean hash circuits carry all 768 input slots", "The native hash circuits specialize constant inputs at construction",
             "eight physical performance cores of a Core i9-12900", "runs both modes of [the Lean emitter](../../lean/EmitCone.lean)",
             "checks each kernel digest and dimension", "The largest groups have 34 slots for SHA and 33 for BLAKE3")
    contains(source("prover/cuda-tensorcore/ampere/lean_cones.py"), '"--emit-bitsliced"', "emitted_cones_bitsliced.hpp",
             'check(header.count(pin) == 1, f"wrong emitted kernel for {name}")')
    contains(source("lean/EmitCone.lean"), '"--emit-bitsliced"', '"--compact"')
    weighted = measurements.markdown_tables(source("prover/cuda-tensorcore/README.md"), "### Weighted-addition results")[0]
    for batch, fast, wide in (("SHA-256 64K", "factLeanShaMs", "factLeanShaWideMs"), ("BLAKE3 64K", "factLeanBlakeMs", "factLeanBlakeWideMs")):
        check([r[2].split(" / ")[0] for r in weighted if r[0] == batch] == [FACTS[fast], FACTS[wide]],
              ("weighted medians in the prover notes", batch))
    check(f"{100 * (1 - 20272 / 27648):.2f}" == FACTS["factLeanShaCut"] and f"{100 * (1 - 15472 / 18944):.2f}" == FACTS["factLeanBlakeCut"],
          "descriptor reductions")
    claims("column widths 32,12,8,6 and 3", "as each column shrinks from 27 to 20 blocks", "carry all 768 input slots",
           "eight cores of a Core i9-12900", "a bit-sliced kernel for its trace from one source",
           "pins it to the digest of its descriptor", "stores selected lanes complemented")
    contains(source("apps/evm-block/lean/ZkEvm/KeccakSponge.lean"), "theorem chi_complemented_lanes", "theorem theta_lane_flip",
             "Columns 0 and 2 now use")
    check(20 * 64 == 1280 and 6 * 64 * 36 // 8 == 1728, "image residues and prefix root bytes")
    claims("rank 7 at K=256 or rank 8 at K=1,024", "Four \\Ro layers of degree 64 and rank 20",
           "each of their images holds 1,280 residues", "a blinded rank-6 root of 1,728 bytes",
           f"Rank-5 column keys reduce the width through {FACTS['factRtxWidths']}", "Three rank-27 leaves share a Gaussian response",
           "Its revision 8 follows the schedule of \\cref{sec:closure}, with widths 16,8,6,5 and three terminal columns",
           "Rice-codes the terminal response", "Each of thirteen CUDA prefixes",
           f"rejected all {FACTS['factRtxMutations']} mutations", f"Explicit device allocations peak at {FACTS['factRtxPeak']} bytes",
           "The block commitment uses packed four-byte integer dot products",
           "each \\Ro cross term comes from three products of split operands",
           "feeds byte transposes to AVX-512 VNNI, and the \\Ro products use AVX-512 IFMA",
           "The final \\Ro opening of the Linux prover runs on the host",
           "proof bytes are warm medians")
    contains(source("prover/linux-avx512-vulkan-xdna2/src/circuit.hpp"), "17408", "18688", "27136")
    claims("27,136, 18,688 and 17,408 bits per instance")
    # Section 7.4: the arithmetic checks and the full proof have different memory costs.
    stream = prose("prover/streaming-low-ram/README.md")
    contains(stream, "writes exactly **32 public bytes**", "`public_replay=0`", "It never creates a temporary trace file",
             "walks the pinned cone backwards from the selected W or V rows", "recreates a heap from the seed",
             "up to 128 nodes per NEON vector", "retains at most one following block per side", "A nonsequential request rebuilds the required slice",
             "The large case uses 1,024 columns with 512 lanes each", "The large layout uses rank 8",
             "which has 218 blocks", "Neither check emits a proof",
             "reads every W and V block through the production callback",
             "compares each column with the full evaluator", "1,024-column signed fold", "Each of its 19 outputs",
             "retaining 18 bit planes per output gives 342 Boolean columns", "Each epoch accepts 682 fresh witnesses",
             "reuses the buffers across all 769 epochs", "The first check generates a 64-leaf proof",
             "verifies it in a separate process", "The opening still grows with the number of blocks")
    check(sig(1024 * 218 * 65536 / 1e10) == "1.46" and 512 * 27648 == 216 * 65536
          and 19 * 18 == 342 and 682 + 342 == 1024, "streaming layout")
    contains(stream, "33,046,528 bytes peak RSS", "42,467,328 bytes", "exclude proof generation",
             "The low-memory reset check does not participate in this proof", "The wall times include launch, setup and file I/O")
    claims("1,024 columns of 512 lanes and 218 blocks at rank 8", "769 epochs of up to 682 fresh witnesses each",
           "the 19 folded outputs forward as 342 Boolean columns", "up to 128 nodes per vector",
           "42,467,328 and 33,046,528 bytes respectively", "Neither check emits a proof",
           f"The full proof takes {FACTS['factStreamProve']} s", f"{FACTS['factStreamOuter']} s goes to the outer opening")
    # Sections 7.1 and 7.5: the library and its two smoke records.
    metal = prose("prover/apple-metal/README.md")
    ablation = prose("prover/ablation/README.md")
    state = re.search(r"\| sha256-16384-K256 \| ([\d,]+) bytes each, byte-identical \| accepted \|", metal)
    arms = re.search(r"\| sha256-16384-K256 \| ([\d,]+) \| ([\d,]+) \| accepted both \| B (\d+) of \3, C \3 of \3 \|", ablation)
    check(state and arms, "library smoke record")
    contains(metal, "3.50 MiB", "No timing was taken", "load average above 200",
             "under `--fixed-zk-seed` the two proofs must be byte-identical")
    contains(ablation, "No timing was taken", "load average above 200",
             "records of the removed paired harness at its earlier, smaller parameters")
    claims(f"{state[1]} bytes", f"{arms[1]} bytes against {arms[2]} for SPLIFF", "These untimed checks ran once each",
           f"rejects {arms[3]} of {arms[3]} bit and frame flips of each", "load average above 200")
    claims("covers six configurations on an M2 Max", "SPLIFF proved all six faster")
    cash = prose("docs/private-cash/PRIVATE_CASH_ARCHITECTURE.md")
    contains(cash, "| K = 256 | 256 | 7 | 18 |", "| K = 1,024 | 256 | 8 | 19 |", "six balanced base-85 digits",
             "hop ranks (22, 20, 19, 18, 18, 18), six terminal columns, terminal rank 20")
    claims("hop ranks 22,20,19,18,18,18 and six terminal columns under a rank-20 key")

    # Section 8.1: the four signature layouts, and which of them have a full-batch proof on record.
    pq = prose("apps/pq-signatures/README.md")
    contains(pq, "| slh-dsa-8 | 8 | 8 | 64 | 1 | 225 |", "| slh-dsa-64 | 64 | 8 | 256 | 2 | 450 |",
             "| leanxmss-blake3 | 1,408 | 2 | 256 | 11 | 461 |", "| leanxmss-sha256 | 1,408 | 2 | 256 | 11 | 707 |",
             "evaluate one segment per live bit of a 128-bit NEON vector",
             "The prover and checker write no trace or opening scratch files",
             "runs the same two-layer circuit on 32 signatures in 64 columns",
             "It uses 32 signatures for either leanXMSS circuit",
             "runs a leanXMSS BLAKE3 hash per segment with linked private messages",
             "A successful hash test provides no evidence that a full signature batch verified",
             "five framing changes, eight single-bit proof changes, four multi-bit proof changes and eight public-input changes",
             "Run from this directory on Apple silicon")
    contains(pq, "seven single-side traversals", "Each row is a single M2 Max run", "CPU verification is the checker timer")
    check(sig(256 * 450 * 65536 / 1e9) == "7.55" and 1408 * 2 == 256 * 11, "signature layouts")
    for tag, name in measurements.SIGNATURE_LAYOUTS:
        contains(pq, f"[{name}](results/{name}-spliff.json)")
        claims(FACTS["factSig" + tag + "Bytes"])
    contains(pq, "The trials ran under varying contention and do not establish a hardware limit")
    gpu = prose(measurements.SIG_CUDA + "README.md")
    contains(gpu, "| `leanxmss-blake3` | 1,024 | 2 | 3 | 147 | 143 |", "| `leanxmss-sha256` | 1,024 | 2 | 3 | 148 | 203 |",
             "| `slh-dsa-64` | 512 | 8 | 1 | 544 | 235 |", "one 832-bit call for every compression",
             "recomputes every compression gate by gate and compares its output with the routed digest",
             "which has 68 bytes per signature", "It starts with the batch bytes in host memory and ends after both output files are written and closed",
             "restricted to one thread on logical CPU 2", "takes more than half of each run",
             "the prover refused all nine invalid batches", "It commits to the invalid trace and completes the protocol",
             "These controls exercise one prover strategy", "No argument here establishes extraction across the folds, hiding, or a post-quantum soundness level",
             "so the last 128 places repeat the start of the batch", "CUDA 13.1")
    for tag, old in (("Slh", "SlhLarge"), ("Blake", "LeanBlake"), ("Sha", "LeanSha")):
        streamed_ms = 1000 * float(FACTS["factSig" + old + "Prove"].replace(",", ""))
        check(streamed_ms > 100 * float(FACTS["factSigGpu" + tag + "Wall"].replace(",", "")), ("streamed run over a hundred times slower", tag))
    claims("verifies every signature on the device", "one 832-bit call per hash compression",
           "Sixty-four SLH-DSA signatures fill 512 columns of 235 blocks",
           "1,024 columns with three signatures per column, of 143 blocks over BLAKE3 and 203 over SHA-256",
           "a public file of 68 bytes per signature", "The prover refused nine invalid batches",
           "more than a hundred times slower than the CUDA record", "under varying contention",
           "the last 128 of 1,536 places repeat the start of the batch")
    claims("four full batches", "64 columns of 225 blocks", "256 columns of 450 blocks with two lanes per column",
           "256 columns of eleven lanes, with 461 blocks per column over BLAKE3 and 707 over SHA-256",
           "seven traversals", "rejected all 25 mutations per proof and public file pair")
    # Section 8.2: RV64IM receipts of the CUDA prover.
    rv = [l.rstrip("\\").split(" & ") for l in (here / "data/rv.tex").read_text().splitlines()]
    check([r[0].split("]")[-1] for r in rv] == ["Fibonacci", "SHA-256", "M50", "RAM"] * 3
          and [r[1] for r in rv] == ["1M"] * 4 + ["8M"] * 4 + ["16M"] * 4, "RV64IM guests and lengths")
    guests = prose("apps/rv64im-zkvm/README.md")
    contains(guests,
             "the median and observed minimum–maximum of three warm proofs per guest and length",
             "Each of the 12 runs started in a fresh process with one additional cold proof",
             "Wall time starts before reading the program and ends after closing the serialized proof",
             "Proof lengths exclude the ELF and the 344-byte claim", "One M denotes 1,048,576 instructions",
             "`chain50` retired 8,388,600 M instructions, including 2,097,150 divisions",
             "nine fresh processes per cell and CPU", "with one logical CPU and one OpenMP thread",
             "runs of at most 64 instructions",
             "A state bus links the clock, PC, halt code and written registers between runs",
             "a batched base-2¹⁶ polynomial identity", "65,536-row byte-pair table", "Tables share 256 columns",
             "before the 18 folds", "CUDA 13.1",
             "M50 executed 524,280 M instructions",
             "selects the third 65,536-row split above 24 witness blocks", "Each split and block key has rank 20",
             "the shared R36 v3 schedule of 32 → 12 → 8 → 6 → 3 columns", "The proof therefore still contains a cross-field lift",
             "This is a large reference opening. It retains all terminal digits",
             "Neither receipt format has a complete post-quantum security or zero-knowledge proof",
             "Its theorems do not certify this Fiat–Shamir transcript, the RV compiler or the terminal response",
             "[security.py](security.py) checks the observed public dimensions and norm recurrence against the shared parameter profile",
             "There is no Binary Jolt comparison on matched hardware here", "The i9 build selects the scalar fallbacks",
             "The public run histogram reveals control-flow information", "This reveals which runs were used and roughly how often",
             "It cannot establish soundness or zero knowledge")
    reference = measurements.markdown_tables(source("apps/rv64im-zkvm/README.md"), "## Experimental PM60 v12")[0]
    check(len(reference) == 4 and all(measurements.number(r[2].split(" (")[0]) > 10**6 for r in reference),
          "PM60 reference receipts exceed one megabyte")
    claims(f"checked all {FACTS['factRvReceipts']} proof files of the sweep on both CPUs",
           f"{FACTS['factRvMutations']} and {FACTS['factRvSwaps']} rejections per CPU",
           "The block key and each split key of the cascade over \\F_p, p=2^{61}-1, have rank 20",
           "traces above 24 witness blocks take a third split", "still contains a cross-field lift",
           "its receipts exceed one megabyte", "whose build selects scalar fallbacks",
           "medians in ms over three warm proofs per guest and length", "The guests commit",
           "The rate grows with the trace for every guest", "1M is 1,048,576",
           "The opening has the largest median of any prover stage at the two shorter lengths, and commitment at the longest",
           "no comparison with another virtual-machine prover on matched hardware")
    # Section 8.2: the two Solana slot proofs.
    slot = " ".join(measurements.slot_report().split())
    contains(slot, "execution_proven = false", "Signers out of 644",
             "four-fifths stake threshold", "92,450,628 and 30,827,348", "193-byte", "1,024 lattice coordinates",
             "65,536 byte keys", "Only 482658242 has a certificate for its own block in these captures",
             "The reconstructed bank hashes equal the footer values",
             "Every data shred of the slot, 768 or 896 packets, has a private packet row",
             "ties the result to the signed FEC root of the packet's set",
             "checks 541 or 488 SHA-256 transitions", "canonical-range descriptor",
             "which excludes a child permission the parent lacks",
             "checks normalized multiply, divide and remainder identities",
             "uses a rank-20 block key over `Q = 2^36 - 303`",
             "Each column contributes the ordered list of images `C[b,k] = A[k] W[b]`",
             "the three rank-27 terminal images",
             "twelve prefixes uses a distinct rank-6 key and 23 blinding rings",
             "SLDGR v10 pairs pages in the second native reduction", "five consecutive resident trials",
             "Core i9-12900 with eight OpenMP threads", "90% idle checks",
             "Both warm-ups and all ten measured proofs passed", "rejected all 25 mutations per slot",
             "445-signer certificate for 482653432", "Slot replay, packing, private export",
             "retains private sBPF step rows, the memory interval LogUp, BLAKE3 compression rows and Edwards point equations",
             "The private shred openings do not decode transactions",
             "Signature verification still needs the signed message, challenge hash and Ed25519 group equation",
             "The step rows do not prove a continuous retired trace against authenticated program text",
             "ALU, syscall, builtin, invocation and rollback semantics",
             "The compression rows do not establish account serialization")
    claims("644 validators", "193-byte header", "gives each column an ordered list of block images",
           "terminal opens three rank-27 columns", "Core i9-12900 with eight OpenMP threads",
           f"SLDGR version {FACTS['factSlotWire']}", "Only the second slot has a certificate for its own block",
           "execution unproved", "sBPF steps, memory intervals, BLAKE3 compressions and Edwards point equations",
           "25 changes to the first measured proof of each slot")
    aggregate = prose(measurements.SLOT_PM + "README.md")
    contains(aggregate, "coalesces contiguous fetches and writes independently decodable 64 KiB LZ4 pages",
             "The first reduction happens **before** commitment", "64 CU and signature bucket totals each",
             "The same response opens 22 additional ring equations for the two count vectors, the 16 lattice delta and carry "
             "vectors and four aggregate payer limbs", "No cross-field quotient is present",
             "The private panel digest enters the transcript as an opaque value",
             "The reader cannot recompute the first signed reduction",
             "It does not check the Boolean gate adjoints, the memory or account LogUp tree, byte requests, range constraints, "
             "individual payer rows", "The direct opening has 73,728 response coordinates",
             "These results do not establish a speedup for equivalent verification",
             "The resident timer starts after parsing the compact file in host memory and includes GPU upload through receipt write",
             "Each measurement begins by asking the warm replay process to execute the slot",
             "Receipt lengths include the entire ledger prefix and exclude the header",
             "a Core i7-10700KF", "This implementation establishes no zero-knowledge or concrete post-quantum security guarantee")
    for tag in "AB":
        ratio = int(FACTS["factSlotPmBytes" + tag].replace(",", "")) / int(FACTS["factSlotBytes" + tag].replace(",", ""))
        check(2.8 < ratio < 3, ("aggregate receipt nearly three times the SLDGR proof", tag))
    claims("coalesces contiguous fetches into run spans", "folds the signed panels before any commitment",
           "64 compute-unit and 64 signature bucket totals", "four aggregate payer limbs", "with no cross-field quotient",
           "nearly three times the SLDGR proofs", "sends 73,728 response coordinates",
           "it reports that no row constraints were verified", "The panel digest enters the transcript as an opaque value",
           "establish no speedup for equivalent verification", "pairs pages in the second native reduction",
           "Receipt bytes include the signed ledger prefix")
    # Section 8.2: each Osaka statement binds the corresponding published block hash.
    evm = prose("apps/evm-block/README.md")
    contains(evm, "standalone verifier", "19 templates",
             "4,244,037 rows", "Each table splits at 2²¹ rows per column", "seven outer hops",
             "configuration digest, parent **block hash** and block hash", "do not establish equivalence",
             "The low 16 rounds combine rows", "Blocks of 65,536 rows", "Row + block rounds",
             "version 6", "contains 192,096 witness bits across 19 templates, down 26.4% from 261,104",
             "The Windows host used eight OpenMP threads on a Core i7-10700KF and an RTX 3080",
             "including replay, witness construction, proof generation, self-verification and file output",
             "The 24-thread AVX-512 build on a Ryzen AI 9 HX PRO 370 generated both saved proofs",
             "Other workloads exceeded the idle threshold during the timing attempts on that host",
             "Pure verification excludes key loading and input reads",
             "The prover keeps the blinded B4 images in a private cache until the final fold")
    check(f"{100 * (1 - 192096 / 261104):.1f}" == "26.4", "template reduction")
    check(sum(t["witness_bits"] for t in data(measurements.OSAKA + "emitted/manifest.json")["tables"]) == 192096,
          "the recorded proofs use the 192,096-bit emission")
    emission = json.loads(measurements.archived_source(measurements.OSAKA + "emitted/manifest.json", "0a13444"))
    check(len(emission["tables"]) == 19 and sum(x["witness_bits"] for x in emission["tables"]) == 192096,
          "Osaka emission at 0a13444")
    contains(measurements.archived_source(measurements.OSAKA + "README.md", "f5a769d"), "198,411 witness bits")
    check(261104 - 198411 == 62693, "template saving")
    contains(source(measurements.OSAKA + "cpp/prove.mm"), "channels=28")
    for tag, number in zip("AB", ("26651203", "26652316")):
        stem = root / measurements.OSAKA
        statement = (stem / "proofs" / (number + ".pub")).read_bytes()
        check("0x" + statement[64:].hex() == (stem / "inputs" / number).read_text().split()[1], ("block hash", number))
        check(FACTS["factEvmBlock" + tag] == exact(number), ("Osaka block", number))
        blocks = FACTS["factEvmBlocks" + tag]
        rounds = (int(blocks.replace(",", "")) - 1).bit_length()
        proof = (stem / "proofs" / (number + ".spliff")).read_bytes()
        check(proof.startswith(b"OSKZKEV2\x06"), ("proof format", number))
        contains(evm, f"| {number} | {blocks} | 16 + {rounds} | {exact(len(proof))} |")
    claims("three fresh processes per block", "replay, witness construction, proof generation, self-verification and file output",
           "writes no witness scratch file", "26.4% below the first figure", "The recorded proofs use this emission",
           "come from the 24-thread AVX-512 build on Zen 5", "excluding key loading and input reads")
    claims("26,651,203 (281 transactions) and 26,652,316 (373)", "19 cone tables linked by 28 fractional-sum channels",
           r"sixteen row rounds and \lceil\log_2 b\rceil block rounds", "seven-hop cascade", "no proof of equivalence to the Osaka specification",
           "64.2\\times the schoolbook throughput", "That receipt required replay")
    contains(prose("apps/semvm-contracts/README.md"), "proves Core 2,048 once",
             "This can reveal repeated states", "TransferChecked success path", "WETH9")
    claims("Core test covers 2,048 transfers", "SPL Token and WETH9 transfers")
    contains(source("apps/heterogeneous-dag/README.md"), "544,768 and 2,379,776", "230,016", "98,869",
             "Routed bits are public", "64 columns of 64 lanes")
    # Section 8.3: native checks, WebAssembly wall time and checkpoint diagnostics.
    committed = lambda path: " ".join(measurements.archived_source(path, measurements.INFERENCE_REV).split())
    spark = " ".join(measurements.archived_source(measurements.SPARK).split())
    contains(committed(measurements.SPARK), "9,216 → 384", "63,712 → 8,350")
    claims("9,216 to 384", "63,712 to 8,350", "5,120 to 792", "254,279,168 to 127,139,328")
    contains(spark, "It has no weight file, activation trace, router choices",
             "eight alternating dense and MoE layers, width 512", "a shared expert and top-one routing over four other experts",
             "use 18 signed-byte Freivalds rows per matrix product after the activation commitment",
             "restrict zero skipping to public structure",
             "the full end-to-end interactive-to-Fiat–Shamir reduction and cross-field limb argument still require "
             "independent cryptographic review", "Only this terminal opening retries", "two length-16 one-hot vectors",
             "The shared Apple M2 Max", "five warmups and 21 timed calls per packet",
             "accepted the originals and rejected all ten mutations per packet", "SIMD128 widening products")
    claims("eight layers of width 512", "one of four routed experts", "eighteen signed-byte Freivalds rows",
           "Only the terminal opening retries",
           f"{FACTS['factSparkLongWasm']} and {FACTS['factSparkShortWasm']} ms at the median of 21 calls",
           "excluding file reads and model preparation")
    qwen = committed("apps/sglang-tpu-prove/README.md")
    contains(qwen, "5,120 → 792", "254,279,168 → 127,139,328", "Q4TEXT02")
    native = committed(measurements.NATIVE + "README.md")
    contains(native, "**A successful public check does not establish 40-layer Qwen inference.**",
             "The circuit connecting the original weight openings, hidden activations, router probabilities and nonlinear "
             "transitions to the fold is incomplete", "The full checkpoint and private trace were unavailable for the run",
             "the complete layer 31 router, both W4 matrices and scales for all 256 experts",
             "Inputs are the 64 actual embedding rows in packet order. This bypasses the previous layers",
             "Each row selected eight experts. Across 64 rows, **119 of 256** were touched",
             "Setup uses degree 64, rank 20 and modulus `2^60 - 399`", "Decoding, norm checks and commitment occur at trusted setup",
             "a 4.16× count reduction", "Timing speedup for the full model remains unmeasured",
             "No online weight-bitness rounds run", "A 12-round quadratic sumcheck reduces its squared norm",
             "Only private replay recomputes the fold from the trace", "No GPU or CUDA kernel was used",
             "The table excludes key preparation, module compilation, IO and transfers",
             "No zero-knowledge or concrete soundness claim is made for this experimental relation")
    claims("in place of the bit-expanded blocks of the Q4TEXT02 format", "no weight-bitness rounds run online",
           "the complete router of layer 31 and all 256 of its experts",
           "A 12-round quadratic sumcheck and one PM60 opening", "A successful check does not establish 40-layer inference",
           "only private replay recomputes the fold from the trace", "the masked mode carries no zero-knowledge claim")
    contains(" ".join(measurements.archived_source("apps/sglang-tpu-prove/README.md").split()), "top-eight routing over 16 experts")
    claims("40-layer Qwen4-35B-A3B", "Q4TEXT02 checkpoint format", "There is no standalone proof for this checkpoint",
           "A separate two-layer integer fixture", f"{FACTS['factQwenWasm']} ms at the median of 31 trials")
    # Sections 6.3 and 8.2: the reader compiled by Sinter and the proof-carrying splices.
    reader = prose(measurements.SINTER)
    contains(reader, "The three binaries use `sinterVerifyPm60 pin proof` on **PM60V01** receipts",
             "If the prover supplies both files, acceptance establishes transcript consistency only",
             "these binaries do **not** check V1–V8 or replay both folds from the circuit",
             "Multiplication splits both inputs into 30-bit limbs", "4,096 decoded response coefficients",
             "Their equivalence to an external specification remains unproved",
             "`PublicPath.check_iff` proves equivalence to `PM.verify`",
             "The verifier build takes only `Init/Prelude.olean` and `Spliff/SinterVerifier.olean` as input",
             "This run does not establish a kernel proof of the emitted bytes",
             "use the compiler's operational bodies for recursion",
             "Both targets accepted all four original receipts on both machines",
             "Every cell also passed the 25 mutation checks", "ELF timing includes argument packing and process startup",
             "Wasm timing includes a fresh instance", "31d5fe953c0042f6f3c77fc7e62e0a4929ce1748",
             "These measurements include different Node versions and host adapters",
             "[Sinter](https://github.com/emberian/sinter)")
    claims("arithmetic modulo P_{60} on 64-bit words through 30-bit limbs", "4,096 decoded response coefficients",
           "with the Lean prelude as its only other input", "no dynamic section", "loads no other library", "no imports",
           "None links a C runtime", "including process startup", "includes a fresh instance", "under a different Node release",
           "nothing here proves the emitted bytes", "are not related to an external specification",
           "check neither (V1) to (V8) nor the circuit claim", "acceptance means transcript consistency only")
    splice = prose(measurements.SPLICE + "README.md")
    contains(splice, "have Lean `SbpfSpliceCert` proofs against Sinter's sBPFv3 execution model",
             "Both runtimes agreed on the status, account data and CU count in all 17 cases",
             "The executable verifies a public four-row opening with two sumcheck rounds",
             "It does **not** accept the full `PM60V01` wire format, BLAKE3 XOF transcript or lattice terminal proof",
             "The order account supplies the trusted commitment and claim",
             "Settlement changes two internal balances and a status word",
             "Testing used a local SVM without a network deployment",
             "The universal proofs cover both arithmetic splices and the native vector operation",
             "have executable parity tests", "There is no universal proof of the entire transaction or protocol security",
             "`PM60.Native.kernel` is a `NativeSpliceSpec 0 2`", "ZellicX86", "LNSym Arm",
             "The modules contain no admissions or new axioms", "including loop and call overhead",
             "It uses its own SHA-256 transcript and account format")
    check(float(FACTS["factSpliceShare"]) < 4.9 and FACTS["factSpliceUnits"] == "67,922", "settlement share of the transaction limit")
    claims("carry certificates against its model of sBPF version 3 execution", "x86-64 and ARM64 machine models",
           "a public four-row PM60 opening with two sumcheck rounds", "updates two internal balances",
           "of the limit of 1.4 million units per transaction", "in all 17 test cases", "per two-lane addition", "all three timings include loop overhead",
           "named theorems and no added axioms", "has executable parity tests only", "its own SHA-256 transcript and account format",
           "without a network deployment")
    contains(prose("apps/vfhe-blind-rotation/README.md"), "64 chained CMUX operations", "N = 1,024 or 2,048",
             "PM60 positive-cone Gram folding", "no end-to-end HVZK")
    claims("64 successive conditional multiplexers", "key encrypts valid control bits")
    contains(source("apps/certified-optimization/README.md"), "78,856", "78,736", "4,096 instances",
             "one unit below optimum", "64 fills", "32 flows, 16 signed balances")
    contains(source("apps/homomorphic-delegation/README.md"), "77,032", "88,048", "2-of-3", "3-of-5",
             "Sixteen ordered checkpoints", "4,096 instances")
    contains(cash, "**17,724**", "| 130,112 |", "about 7.3× BLAKE3", "**1,559,644**", "**1,855,532**",
             "No pool circuit, prover, verifier", "130-bit four-operand adder")
    check(round(130112 / 17724, 1) == 7.3, "Merkle node ratio")
    # Section 1: the round counts of the lead, for 16,384 instances of the 27,648-bit SHA fixture.
    check((16384 * 27648 - 1).bit_length() == 29 and (16384 * 27648 // 256 - 1).bit_length() == 21
          and 16384 * 27648 == 452984832 and 29 - 21 == 8, "round counts of the lead")
    claims("a flat Booleanity sumcheck over rows and columns has 29 rounds", "At K=256 ours has 21",
           "packed integer arithmetic replaces the eight column rounds", "452,984,832 positions and 29 rounds",
           "the product z(z-1) is nonnegative, and it vanishes exactly at 0 and 1",
           "needs no cross-field bridge", "narrower than complete execution or inference")
    # Remaining quoted facts of Sections 7 and 8, each beside the record that states it.
    contains(linux, "| `sha16`, `sha64` | 32-byte message |", "| `simon` | 16-byte key |", "| `blake3` | 64-byte message |",
             "The two SHA-256 batches have 16,384 and 65,536 instances")
    contains(source("prover/linux-avx512-vulkan-xdna2/verify_params.py"), "{256: (18, 7), 1024: (19, 8)}")
    contains(cuda, "radix-64")
    contains(stream, "from 64 to 262,144")
    contains(prose("apps/heterogeneous-dag/README.md"), "the resulting 384-bit value",
             "The `wide` profile adds sBPF ADD64 and a left shift", "a different 14-node private-edge graph")
    contains(prose("apps/certified-optimization/README.md"), "planted 15-vertex independent-set problem")
    contains(cash, "Spend circuit (2-in-2-out, BLAKE3, two asset slots)", "SHA3-256 against `hashlib`")
    claims("16,384 or 65,536 SHA-256 hashes of private 32-byte messages", "K=256 (\\tau=18) and K=1,024 (\\tau=19)",
           "A radix-64 lift ties three \\F_p components", "A forest of 262,144 leaves",
           "a 384-bit field-canonicality check", "An archived fourteen-node example",
           "A 61-token prompt with four generated tokens", "a planted 15-vertex independent-set program",
           "a two-input, two-output, two-asset spend", "paths of depth 40 to 1,855,532")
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
        "8.00 is strictly below 8",
        "5.19 certifies 5",
        "128 versus 142 ms",
        "161 versus 180 ms",
        "4,768",
        "4,608",
        "1,048,559",
        "BKZ-4,304",
        "BKZ-542 to 1,093",
        "BKZ-1275",
        "2^{-100}",
        "Native layouts store 27,136",
        "4,244,037 rows",
        "16 to 23 ms",
        "7.55\\times10^9",
        "1.46\\times10^{10}",
        "537,728",
        "0.379 s",
        "544,768 and 2,379,776",
        "230,016",
        "98,869-byte",
        "78,856 bytes",
        "78,736",
        "77,032 bytes",
        "88,048",
        "17,724",
        "130,112",
        "1,559,644",
        "1,855,532",
        "four balanced base-257 planes",
        "2^{167}",
        "36=26+10",
    )
    print(f"Repository structure, operator manifest, {count} measured facts, application records and inline claims verified.")


FORMAL_REV = "05ab8b2"


def lean_audit():
    """Replay the four cited roots at the named theory revision, independently of active Lake builds."""
    with tempfile.TemporaryDirectory(dir=here) as folder:
        snapshot = Path(folder)
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", FORMAL_REV, "--",
             "lean", "apps/evm-block/lean", "apps/solana-slot/lean", "apps/heterogeneous-dag/EmitRv.lean"],
            cwd=root, text=True).splitlines()
        for name in files:
            if name.endswith((".lean", "/lean-toolchain")):
                path = snapshot / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(subprocess.check_output(["git", "show", FORMAL_REV + ":" + name], cwd=root))
        return replay(snapshot)


def replay(snapshot):
    package = snapshot / "lean"
    entryfile = package / "PositiveConeGram.lean"
    entry = entryfile.read_text()
    modules = re.findall(r"^import PositiveConeGram\.(\w+)$", entry, re.M)
    root_text = core = (package / "SpliffCore.lean").read_text()
    # Modules the paper cites that the Spliff root does not import; the gate imports them beside it.
    beside_root = [m for m in ("CompletenessProofs", "AdaptiveQrom") if f"import Spliff.{m}\n" not in core]
    core = "".join(f"import Spliff.{m}\n" for m in beside_root) + core

    def closure(text, seen):
        for m in re.findall(r"^import Spliff\.(\w+)$", text, re.M):
            if m not in seen:
                seen.add(m)
                closure((package / "Spliff" / (m + ".lean")).read_text(), seen)
        return seen

    # The audited library is the import closure of the root and of the cited modules. A file of
    # Spliff/ outside it has no compiled object under the gate, and the paper may not cite it.
    spliff = sorted(closure(core, set()))
    outside = {p.stem for p in (package / "Spliff").glob("*.lean")} - set(spliff)
    check(not outside, ("modules outside the audit", sorted(outside)))
    lib = package / ".lake/build/lib/lean"
    version = (package / "lean-toolchain").read_text().strip()
    toolchain = version.replace("/", "--").replace(":", "---")
    exe = Path(os.environ.get("LEAN_BIN", Path.home() / ".elan/toolchains" / toolchain / "bin/lean"))
    check("v4.37.1" in version and exe.is_file(), exe)

    def lean(src, *args, cwd=here, search=str(lib)):
        with tempfile.TemporaryDirectory(dir=snapshot) as tmp:
            p = subprocess.run(
                [str(exe), "-j", "2", *args],
                text=True,
                input=src,
                cwd=cwd,
                env=dict(os.environ, LEAN_PATH=search, TMPDIR=tmp),
                capture_output=True,
            )
        return p.returncode, p.stdout + p.stderr

    def run(src):
        code, out = lean(src, "--stdin")
        check(code == 0 and not re.search(r"(?:warning|error):|sorryAx", out), out[-4000:])
        return out

    sources = {m: (package / "PositiveConeGram" / (m + ".lean")).read_text() for m in modules}
    spliff_sources = {m: (package / "Spliff" / (m + ".lean")).read_text() for m in spliff}
    built = set()

    def build(mod):
        if mod in built or mod.split(".")[0] not in ("PositiveConeGram", "Spliff"):
            return
        path = Path(*mod.split("."))
        filename = path.with_suffix(".lean")
        for dep in re.findall(r"^import ([\w.]+)", (package / filename).read_text(), re.M):
            build(dep)
        out = lib / path.with_suffix(".olean")
        out.parent.mkdir(parents=True, exist_ok=True)
        code, log = lean("", "-o", str(out), str(filename), cwd=package)
        check(code == 0 and not re.search(r"(?:warning|error):|sorryAx", log), (mod, log[-2000:]))
        built.add(mod)

    build("PositiveConeGram")
    for m in spliff:
        build("Spliff." + m)
    check(len(built) == len(modules) + len(spliff) + 1, "all library modules rebuilt")
    for text in [entry, core, *sources.values(), *spliff_sources.values()]:
        code = re.sub(r"/-.*?-/|--[^\n]*|\"(?:\\.|[^\"\\])*\"", "", text, flags=re.S)
        check(not re.search(r"\b(sorry|admit|axiom|native_decide|Mathlib|opaque)\b", code), "untrusted source")
    gated = entry.split("\n#assert_std_axioms\n", 1)[1].split("/-!", 1)[0]
    groups = re.split(r"^  -- Module \d+: (\w+)$", gated, flags=re.M)
    gate = {m: re.findall(r"^  ([\w.]+)\s*$", body, re.M) for m, body in zip(groups[1::2], groups[2::2])}
    check(set(gate) == set(modules) and len(modules) == 9 and len(spliff) == 19, "root imports/gate")
    ns = {"Reduction": "SecurityReduction"}

    def qualified(m, name):
        return f"PositiveConeGram.{ns.get(m, m)}.{name}"

    index = [qualified(m, name) for m in modules for name in gate[m]]
    check(len(index) == len(set(index)) and len(index) >= 293, "declaration index")
    cited = re.findall(r"\\decl\{(\w+)\}\{(\w+)\}\{([\w.]+)\}\{(\w+)\}\{(\d+)\}", tables["lean"])
    check(len(set(cited)) == len(cited) == 50, "principal declarations")
    named = [(m, n) for pkg, m, _, n, _ in cited if pkg == "PositiveConeGram"]
    companion = [(m, n) for pkg, m, _, n, _ in cited if pkg == "Spliff"]
    check(len(named) == 9 and len(companion) == 41, (len(named), len(companion)))
    for pkg, m, namespace, n, lineno in cited:
        line = (package / pkg / (m + ".lean")).read_text().splitlines()[int(lineno)-1]
        check(re.search(r"\btheorem " + n + r"\b", line), (pkg, m, n, line))
        if pkg == "PositiveConeGram":
            check(qualified(m, n) == f"{pkg}.{namespace}.{n}", (m, namespace, n))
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
        ("InteractiveRewinding", "concreteKeyAccount_valid"),
        ("AdaptiveQrom", "dfms_multiround_adaptive_measure_and_reprogram"),
        ("Blake3", "blake3_kat_true"),
        ("Blake3", "same_descriptor"),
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
        ("ZeroKnowledge", "hyb1_sim_exact_filter_count_eq"),
        ("OuterCascade", "general_delta_sumcheck_reduction"),
        ("OuterCascade", "q36_coprime_up_to_254"),
        ("HeterogeneousDag", "vk_binding"),
        ("HeterogeneousDag", "completeness"),
        ("HeterogeneousDag", "knowledge_soundness"),
        ("CompletenessProofs", "secret_lut4_positive_cone_iff"),
        ("CompletenessProofs", "bmma_popc_and_amx_24bit_limb_exactness"),
        ("CompletenessProofs", "positive_cone_comm_threshold_and_fault_localization"),
        ("SystemTheorems", "spliff_honest_completeness_and_liveness"),
        ("SystemTheorems", "spliff_logup_eval_rows_state_machine_soundness"),
        ("SystemTheorems", "threshold_t_of_N_input_privacy_bijection"),
        ("SystemTheorems", "accountable_t_of_N_blind_delegation"),
    ]

    companion = list(dict.fromkeys(companion))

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

    # The Spliff root: its own axiom gate over all nineteen modules, then every cited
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
    for pkg, _, namespace, n, _ in cited:
        if pkg == "Spliff":
            contains(gate_log, f"located Spliff.{namespace}.{n}\n")
    counted = dict(re.findall(r"Spliff\.(\w+) checked (\d+) theorem constants", gate_log))
    check(set(counted) == set(spliff) and all(int(v) > 0 for v in counted.values()), counted)
    check(gate_log.count("located Spliff.") == len(companion) == len(set(companion)), "cited Spliff declarations")
    if audit:
        code, out = lean(core + locate([("Circuits", "sha256_sound_over_Z_typo")]), "--stdin")
        check(code != 0 and "0 matches" in out, "negative control accepted: misspelled Spliff declaration")
    # The composed verifier pads a descriptor to M = 2^m and reads kappaOut mixtures of full height M;
    # its theorem has one threshold with the outer term tau / 2^kappaOut.
    contains(spliff_sources["SystemTheorems"], "decide (cone.n \u2264 p.M \u2227", "(witnessInputOnly cone ||",
             "allRangeBool p.M (fun i => decide ((Z_outer u i).natAbs \u2264 bOuter))",
             "Frac.ofDiv p.tau (2 ^ kappaOut) <")
    # SingleRingZeroBridge is checked separately from the four-root census.
    supplement = "SingleRingZeroBridge"
    revision = "a84755e"
    relpath = f"lean/Spliff/{supplement}.lean"
    module = measurements.archived_source(relpath, revision)
    (snapshot / relpath).write_text(module)
    build("Spliff." + supplement)
    items = re.findall(r"\\pmdecl\{([\w.]+)\}\{(\d+)\}", tables["lean"])
    check(len(set(items)) == len(items) == 4, "shared-block and PM60 supplement")
    targets = []
    for name, line in items:
        leaf = name.split(".")[-1]
        check(module.splitlines()[int(line)-1].startswith("theorem " + leaf + " "), (name, line))
        targets.append(f"Spliff.{supplement}.{name}")
    proof_check = f"import Spliff.{supplement}\nopen PositiveConeGram.AxiomAudit\n#assert_std_axioms\n"
    run(proof_check + "".join("  " + name + "\n" for name in targets))
    claims(revision, "coordinate forks", "padded commitments")
    print(f"Supplement: {len(targets)} declarations in {supplement} at {revision} checked.")
    # The reader that Sinter compiles is a second supplement. It imports the first and nothing else.
    reader, reader_rev = "SinterVerifier", "6cbf6c3"
    reader_path = f"lean/Spliff/{reader}.lean"
    reader_src = measurements.archived_source(reader_path, reader_rev)
    check(re.findall(r"^import ([\w.]+)$", reader_src, re.M) == ["Spliff." + supplement], "reader imports")
    for text in (module, reader_src):
        code = re.sub(r"/-.*?-/|--[^\n]*|\"(?:\\.|[^\"\\])*\"", "", text, flags=re.S)
        check(not re.search(r"\b(sorry|admit|axiom|native_decide|Mathlib|opaque)\b", code), "untrusted supplement source")
    (snapshot / reader_path).write_text(reader_src)
    build("Spliff." + reader)
    reader_items = re.findall(r"\\sinterdecl\{([\w.]+)\}\{(\d+)\}", tables["lean"])
    check(len(set(reader_items)) == len(reader_items) == 5, "compiled reader supplement")
    reader_targets = []
    for name, line in reader_items:
        leaf = name.split(".")[-1]
        check(reader_src.splitlines()[int(line)-1].startswith("theorem " + leaf + " "), (name, line))
        reader_targets.append(f"Spliff.{reader}.{name}")
    run(f"import Spliff.{reader}\nopen PositiveConeGram.AxiomAudit\n#assert_std_axioms\n"
        + "".join("  " + name + "\n" for name in reader_targets))
    contains(reader_src, "theorem sinterVerifyPm60_sound {pin proof : ByteArray} (h : sinterVerifyPm60 pin proof == true) :",
             "PinnedAcceptance (terminalKey Blake3.keyTag) pin proof",
             "check s u e t rs γ δ c = true ↔ PM.verify s u e t rs γ δ c")
    if audit:
        code, out = lean(f"import Spliff.{reader}\nopen PositiveConeGram.AxiomAudit\n#assert_std_axioms\n"
                         f"  Spliff.{reader}.sinterVerifyPm60_sound_typo\n", "--stdin")
        check(code != 0, "negative control accepted: misspelled reader declaration")
    claims(reader_rev, "Two supplementary modules are checked on top of this revision")
    print(f"Supplement: {len(reader_targets)} declarations in {reader} at {reader_rev} checked.")
    contains(module, "gap * gap ≤ keyAvg keys (fun A => advUniq g A S)", "Frac.ofDiv (g.B*p.K) (2^p.nProj)",
             "d := 64, kappa := 20, M := 65536, q := P60, beta0 := 256, bProj := 9216, nProj := 128")
    contains(spliff_sources["PaperProofs"], "sq n v - 2 * ip n zw.1 v", "epsGramExact s tau")
    contains(spliff_sources["AdaptiveQrom"], "plain.openingProbability 2")
    contains(spliff_sources["OuterCascade"], "cascade_verifier_extracts_valid_chain_or_msis_collision")
    # The simulation theorem counts over a box-masked response with interior acceptance; no Gaussian.
    contains(spliff_sources["ZeroKnowledge"], "CertifiedRejectionRegime 32512 390144 4194304",
             "(coins.filter (fun c => D (mkHyb1UniformPadView", "inFinBoxBool ((bMask : Int) - (bShift : Int))")
    check("Gaussian" not in re.sub(r"/-.*?-/|--[^\n]*", "", spliff_sources["ZeroKnowledge"], flags=re.S),
          "the simulation theorem models no Gaussian")
    # State restoration: the round rates and the Q-move bound stated in Section 5.7 and Appendix A.
    contains(spliff_sources["AdaptiveQrom"], "def scRate : Frac := \u27e83,p^3", "small : d \u2264 3",
             "g.prob (a.protocol fresh).escaped \u2264 (Q : Rat) * a.maxRate",
             "| .mixing => \u27e82,p^3")
    contains(spliff_sources["CompletenessProofs"], "binomial 4768 161 * 2^128 < 256^161",
             "11007360 < (2^24 : Nat)", "cost Q eps")
    contains(spliff_sources["OuterCascade"], "2 * B_c \u2264 254")
    # The conditional quantum bounds: three advantages are hypotheses, and the rate is doubled.
    contains(spliff_sources["AdaptiveQrom"],
             "dualReal.chance \u2264 mlwe + ((dual.alg.steps.length : Rat)+1)^2 * (2*a.maxRate)",
             "plainReal.chance \u2264 collapse + (msis_binding +",
             "((A.steps.length : Rat)+1)^2 * (2*e)",
             "(2*(E.alg.steps.length : Rat)+1)^(2*cut)")
    # Completeness tail, terminal units, rejection tail and the accounting of Theorem 3.
    contains(spliff_sources["PaperProofs"],
             "Frac.ofDiv (countBin1AnyColFail 256 256 M bProj W) (4 ^ (256 * M)) < Frac.twoNeg 1249",
             "(\u2200 i : Fin 64, (g i).natAbs \u2264 7)", "(\u2200 i : Fin 256, (g i).natAbs \u2264 5)",
             "IsSubGaussianDotLaw supp n v sigma \u2192", "< Frac.twoNeg 100",
             "(hValid : \u2200 i, i < nKeys \u2192 ValidKeyResamplingAccount K s tau R (acct i))")
    contains(spliff_sources["InteractiveRewinding"],
             "theorem theorem2_strict_deterministic_affine_extraction",
             "theorem concreteKeyAccount_valid",
             "theorem theorem3_complete_interactive_rewinding_knowledge_soundness")
    contains(spliff_sources["OuterCascade"], "theorem blinding_36_26 (D : RingMatrix 26 10)")
    contains(spliff_sources["Circuits"], "def shaShape (msg : String) : Shape := \u27e8768,27648,768,")
    contains((package / "EmitCone.lean").read_text(), '"input-dependent bytes"')
    spliff_total = sum(map(int, counted.values()))
    spliff_lines = sum(len(s.splitlines()) for s in [root_text, *spliff_sources.values()])
    print(f"Spliff: {len(spliff)} modules, {spliff_lines:,} lines, {spliff_total:,} theorem constants, "
          f"{len(companion)} cited declarations located; Rv64 has {counted['Rv64']}.")

    # Rebuild application modules outside the checkout. Their cached objects can predate
    # additions to the table predicates even when both library roots are up to date.
    def app_count(app, namespace, entrypoint):
        folder = snapshot / "apps" / app / "lean"
        check((folder / "lean-toolchain").read_text().strip() == version, ("Lean version", app))
        with tempfile.TemporaryDirectory(dir=snapshot) as tmp:
            search = os.pathsep.join((tmp, str(lib)))
            built = set()

            def compile_imports(src):
                for mod in re.findall(r"^import (\w+(?:\.\w+)*)$", src, re.M):
                    if mod.split(".")[0] != namespace or mod in built:
                        continue
                    path = Path(*mod.split("."))
                    file = path.with_suffix(".lean")
                    compile_imports((folder / file).read_text())
                    out = Path(tmp) / path.with_suffix(".olean")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    code, log = lean("", "-o", str(out), str(file), cwd=folder, search=search)
                    check(code == 0 and not re.search(r"(?:warning|error):|sorryAx", log), (mod, log[-2000:]))
                    built.add(mod)

            src = (folder / entrypoint).read_text()
            compile_imports(src)
            code, log = lean(src, "--stdin", cwd=folder, search=search)
            check(code == 0 and not re.search(r"(?:warning|error):|sorryAx", log), log[-2000:])
            counts = dict(re.findall(rf"^({namespace}(?:\.\w+)*) checked (\d+) theorem constants", log, re.M))
            check(set(counts) == built and built, ("application axiom gate", app, counts))
            return sum(map(int, counts.values()))

    solana = app_count("solana-slot", "SolanaSlot", "SolanaSlot.lean")
    evm = app_count("evm-block", "ZkEvm", "RealOsakaZkEvm.lean")
    combined = total + spliff_total + solana + evm
    print("Formal counts", total, spliff_total, solana, evm, combined)
    claims(rf"\textsf{{SolanaSlot}} and \textsf{{ZkEvm}} gates check {solana} and {evm} theorem constants",
           f"total across the four developments to {combined:,}")
    claims(FORMAL_REV, f"{nlines:,} lines", f"{spliff_lines:,} lines")
    contains(data("paper/deposit/meta.json")["metadata"]["description"], f"{combined:,} kernel-checked theorem constants")
    print(f"SolanaSlot: {solana} theorem constants, ZkEvm: {evm}, total: {combined:,}.")

    # Every parameter shape of the paper, decided again in the kernel.
    shapes = measurements.profiles()
    check(len(shapes) == 15, "profile count")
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
    for row, (_, modulus, rank, k, tau, m) in enumerate(shapes, 1):
        beta0 = isqrt(m - 1) + 1
        for b in sorted({isqrt(1296 * m), isqrt(1296 * m - 1) + 1}):
            tname = f"shape_{row}_{k}_{m}_{b}"
            shape_src.append(
                f"theorem {tname} : CertifiedStrictProfile "
                f"{{ profileB4_strict_M20_K256 with q := {modulus}, kappa := {rank}, M := {m}, K := {k}, tau := {tau}, beta0 := {beta0}, bProj := {b} }} := by decide +kernel"
            )
            shape_src.append(f"#print axioms {tname}")
    shape_log = run("\n".join(shape_src) + "\n")
    check(shape_log.count("does not depend on any axioms") == sum(len({isqrt(1296 * m), isqrt(1296 * m - 1) + 1}) for *_, m in shapes) == 25, "shape axioms")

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
    with tempfile.TemporaryDirectory(dir=snapshot) as tmp:
        # The emitters run in the interpreter against the freshly checked modules above,
        # so a stale native executable cannot stand in for the kernel-checked definitions.
        code, out = lean("", "--run", str(package / "EmitCone.lean"), "--out-dir", tmp, cwd=tmp)
        check(code == 0 and "sha256 KAT OK" in out and "simon128 KAT OK" in out and "blake3 KAT OK" in out, out[-2000:])
        code, out = lean("", "--run", str(snapshot / "apps/heterogeneous-dag/EmitRv.lean"), str(Path(tmp) / "rv64im.cone"), cwd=tmp)
        check(code == 0, out[-2000:])
        for name, key in (("sha256.cone", "sha256"), ("simon128.cone", "simon"), ("rv64im.cone", "rv64im"), ("blake3.cone", "blake3")):
            emitted = (Path(tmp) / name).read_bytes()
            check(emitted == (root / "prover/cones" / name).read_bytes(), "descriptor differs from Lean emission: " + name)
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
        f"{sizes['blake3.cone']:,} bytes",
        "Seven named counterexamples",
        "279-byte",
        "nineteen modules and a root",
        "across the nineteen \\textsf{Spliff} modules",
    )
    return len(set(names)) + len(companion) + len(targets) + len(reader_targets), len(mutants)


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
