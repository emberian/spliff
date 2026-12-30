"""Check the v0.3.0 manuscript, frozen measurements and live Lean proofs.

--audit also re-emits the relation files and tests rejection of an extra axiom.
"""

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import measurements as m  # noqa: E402
from measurements import check, here, root  # noqa: E402

SECTIONS = ("intro", "arith", "fold", "closure", "extensions", "formal", "related", "eval")
APPENDICES = ("statements", "secondary")
BODY_TABLES = ("width", "dispatch", "status", "laws", "compare", "standalone", "fleet", "verifier")
APP_TABLES = ("lean_core", "lean_ext", "bytes", "profiles", "b4rank", "cuda", "apps")
TABLES = BODY_TABLES + APP_TABLES
lean = root / "lean"


def manuscript():
    main = (here / "main.tex").read_text()
    names = re.findall(r"\\input\{(sections/\w+)\}", main)
    check(
        sorted(here.glob("sections/*.tex")) == [here / (n + ".tex") for n in names],
        ("missing, duplicate or unused section", sorted(here.glob("sections/*.tex"))),
    )
    text = "\n".join([main, *((here / (name + ".tex")).read_text() for name in names)])
    for kind, want in [
        ("sec", SECTIONS),
        ("app", APPENDICES),
        ("tab", TABLES),
        ("fig", ("protocol",)),
        ("lem", ("fraction",)),
        ("thm", ("gram", "lift", "knowledge")),
    ]:
        got = re.findall(r"\\label\{" + kind + r":(\w+)\}", text)
        check(tuple(got) == want, (kind, got, want))
    labels = re.findall(r"\\label\{([^}]+)\}", text)
    check(len(set(labels)) == len(labels), "duplicate labels")
    for refs in re.findall(r"\\(?:[Cc]ref|eqref|ref)\{([^}]+)\}", text):
        check(set(refs.split(",")) <= set(labels), refs)
    check(
        text.count(r"\section{") == len(SECTIONS) + len(APPENDICES)
        and r"\appendix" in main
        and m.V in main,
        "version, section or appendix count",
    )
    abstract_tex = main.split(r"\textbf{\color{sea}Abstract}\enspace", 1)[1].split(r"\end{list}", 1)[0]
    check(
        not re.search(r"first stage|stage\s*1|stops at table", abstract_tex, re.I),
        "abstract must not cite Stage-1-only numbers",
    )
    check(
        not re.search(r"PM60V01|Fp61|R_\{?36|LogUp|TODO|FIXME|v0\.2\.0|open problem", text, re.I),
        "stale text in core paper",
    )
    for claim in (
        r"\diag(G)",
        r"\Alpha\tp\DG\Alpha",
        r"2\dm\Bj+2\bc",
        r"\pi-\sum_x\pi_x^2/\pi\ge\pi-h",
        "Wald",
        "independent attempts",
        "three ties",
        "collision law",
        "2^{60}-399",
        "2^{27}",
        "4{,}096",
        "two-sided inverse",
        "2^{-179}",
        "72 base secret rings",
        "replay-bound",
        "Stage~1",
        "Lean 4.37.1",
        "co-SPLIFF",
    ):
        check(claim in text, ("missing claim", claim))
    bib = (here / "refs.bib").read_text()
    keys = re.findall(r"^@\w+\{([^,]+),", bib, re.M)
    cited = set(",".join(re.findall(r"\\cite(?:\[[^]]*\])?\{([^}]+)\}", text)).split(","))
    check(len(keys) == len(set(keys)) and set(keys) == cited, ("bibliography", set(keys) ^ cited))
    refs = {
        entry.split("{", 1)[1].split(",")[0]: entry
        for entry in re.split(r"(?m)(?=^@)", bib)
        if entry.strip()
    }
    for name, num in dict(
        fast=3264,
        hotwire=3226,
        jolt=3477,
        kestrel=3585,
        whiteout=3534,
        shuttle=1991,
        liu=3637,
        biniusplus=3591,
        zk8=3620,
        hsww=3573,
    ).items():
        check(f"https://eprint.iacr.org/2026/{num}" in refs[name], name)
    for name, num in dict(lu="03076", kosters="08110", chen="06558", odagiri="08207", pei="08797").items():
        check("https://hexagonmath.org/abs/2612." + num in refs[name], name)
    check("10.1145/3830454.3846581" in refs["small"], "CCS citation")
    return text


def measurements(text):
    data = m.render()
    check(set(data) == set(re.findall(r"\\dataset\{(\w+)\}", text)), "generated dataset list")
    for name, expected in data.items():
        check((here / "data" / (name + ".tex")).read_text() == expected, "stale table " + name)
    for file, expected in m.metadata(data).items():
        check(json.loads((here / file).read_text()) == expected, "stale " + file)
    readme = (root / "README.md").read_text()
    for path in re.findall(r"\]\(([^)]+)\)", readme):
        if "://" not in path:
            check((root / path.split("#")[0]).exists(), "broken README link " + path)
    for tag in ("CudaFullMS", "CompactVulkanMS", "CompactRyzenMS", "StandaloneShaMS", "Direct", "Native", "Wasm"):
        value = re.search(r"\\fact" + tag + r"\}\{([^}]+)", data["facts"])[1]
        check(value in readme and r"\fact" + tag in text, tag)
    check(m.V in readme and "v0.2.0" not in readme, "README release")
    pq = (root / "crates/spliff-apps/src/pq_sigs.rs").read_text()
    for per in ("7920, 64, 4352", "2468, 1408, 296", "2468, 1408, 294"):
        check(per in pq, per)
    profile = (root / "crates/spliff-core/src/codec.rs").read_text()
    check(
        re.search(r"StatisticalLhlZk\s*\|\s*Self::StatisticalLhlZk72\s*=>\s*72", profile),
        "recheck statistical profile sizes",
    )
    sumcheck = (root / "crates/spliff-verify/src/sumcheck.rs").read_text()
    check(
        re.search(r"StatisticalLhlZk\s*\|\s*TerminalProfile::StatisticalLhlZk72,\s*true\)\s*=>\s*92", sumcheck),
        "recheck 2-column statistical profile base (92)",
    )
    for path, names in {
        "spliff-prover/src/lib.rs": ["FusedTableEngine", "try_prove_relation_with_profile"],
        "spliff-verify/src/lib.rs": ["#![no_std]", "VerifierKey", "with_fold_binding"],
        "spliff-core/src/codec.rs": [r["profile"] for r in m.records("paper/bench/verification.csv")],
        "spliff-cpu/src/composite.rs": ["CompositeEngine"],
        "spliff-apps/src/rv64im.rs": ["fn carries", "retire", "byte_ops"],
    }.items():
        src = (root / "crates" / path).read_text()
        check(all(x in src for x in names), path)


def arithmetic():
    p = 2**60 - 399
    key = (root / "crates/spliff-core/src/field.rs").read_text().replace("_", "")
    for q in (2013265921, 2130706433):
        check(str(q) in key and (q - 1) % 512 == 0, "B4 primes")
        check(65536 * (q - 1) * 2048 + q - 1 + q * 2**27 < p // 2, "quotient residual")
        check(65536 * (q - 1) * 2040 < 2**58, "shared image")
    check(
        pow(155081206635847819, 8, p) == p - 1 and next(t for t in range(1, 9) if pow(p, t, 128) == 1) == 8,
        "slot degree",
    )
    check(181**8 < p < 182**8, "coeff l2 unit horizon")
    check(p**3 > 2**179 and 2 * 31 <= 63 and 4**64 == 2**128, "terminal arithmetic")
    for support in range(1, 256):
        s = support.bit_count()
        check(
            (8 * s * (72 + 24) - 12) * 18 >= 8 * s * 60 * 27 + 256 + 8
            and (8 * s * 212 - 36) * 18 >= 8 * s * 60 * 57 + 256 + 8,
            support,
        )
    s, t = 255, 18
    eps = Fraction(1, s ** (2 * t)) + Fraction(2, s**t) * sum(Fraction(1, s**i) for i in range(t))
    check(
        eps == m.gram(s, t) < Fraction(1, 2**142)
        and Fraction(2, s) ** t > Fraction(1, 2**126)
        and eps + Fraction(1025, s**t) < Fraction(1, 2**133),
        "Gram or repeat bound",
    )
    check([(20272 * rows - 1).bit_length() for rows in (65536, 64)] == [31, 21], "row rounds")
    check(65536 * 8 * 8 == 4 * 2**20 and 65536 * 5 * 8 == 5 * 2**19, "B4 block bytes")


def run(*args, stdin=None, reject=False):
    result = subprocess.run(
        args,
        cwd=lean,
        input=stdin,
        text=True,
        env={"LEAN_NUM_THREADS": "2", **os.environ},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if (result.returncode == 0) == reject:
        raise ValueError(" ".join(map(str, args)) + "\n" + result.stdout[-4000:])
    return result.stdout


def lean_audit(text, full):
    check(run("lean", "--version").startswith("Lean (version 4.37.1,"), "Lean version")
    check(not json.loads((lean / "lake-manifest.json").read_text())["packages"], "external dependency")
    log = run("lake", "build", "PositiveConeGram", "SpliffCore")
    check("uses 'sorry'" not in log and "sorryAx" not in log, "proof hole")
    counts = dict(
        re.findall(r"(PositiveConeGram\.[\w.]+): (\d+) theorem constants checked", log)
        + re.findall(r"(Spliff\.[\w.]+) checked (\d+) theorem constants", log)
    )
    modules = {
        f.relative_to(lean).with_suffix("").as_posix().replace("/", ".")
        for folder in ("PositiveConeGram", "Spliff")
        for f in (lean / folder).rglob("*.lean")
    }
    check(set(counts) == modules, ("root audit coverage", set(counts) ^ modules))
    total = sum(map(int, counts.values()))
    first = sum(int(n) for mod, n in counts.items() if mod.startswith("PositiveConeGram."))
    for n in (first, total - first, total):
        check(
            f"{n:,} theorem constants" in text
            or f"{n:,} constants" in text
            or f"{n:,} in" in text,
            ("update Lean count", n),
        )
    check(
        total >= 11142 and f"{total:,} theorem constants" in (root / "README.md").read_text(),
        ("theorem count", total),
    )
    entries = re.findall(r"\\entry\{[^\n]+\}\{([\w.]+)\}\{(\w+)\}", text)
    names = [
        ("PositiveConeGram." if i < 16 else "Spliff.") + ns + "." + decl
        for i, (ns, decl) in enumerate(entries)
    ]
    check(len(names) == len(set(names)) == 93, ("declaration index", len(names)))
    code = "import SpliffCore\n#assert_std_axioms\n  " + "\n  ".join(names) + "\n"
    code += "open Lean Elab Command\nrun_cmd do\n  let env ← getEnv\n"
    code += "  for name in [" + ",".join("`" + n for n in names) + "] do\n"
    code += '    unless (env.find? name).any (·.isTheorem) do throwError "expected theorem {name}"\n'
    run("lake", "env", "lean", "--stdin", stdin=code)
    if full:
        bad = "import SpliffCore\naxiom badAudit : False\n#assert_std_axioms badAudit\n"
        check(
            "non-standard axioms" in run("lake", "env", "lean", "--stdin", stdin=bad, reject=True),
            "axiom negative control",
        )
        with tempfile.TemporaryDirectory() as tmp:
            run("lake", "env", "lean", "--run", "Spliff/Srel.lean", tmp)
            for key in ("sha256", "blake3", "simon128", "keccak", "rv64im"):
                name = key + ".srel"
                check((Path(tmp) / name).read_bytes() == (root / "srel" / name).read_bytes(), name)
    return total, len(names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    text = manuscript()
    measurements(text)
    arithmetic()
    count, names = lean_audit(text, args.audit)
    print(
        f"PASS {m.V}, {len(SECTIONS)} sections, {len(APPENDICES)} appendices, {len(TABLES)} tables, "
        f"{names} Lean names, {count:,} theorem constants, frozen measurements, arithmetic and README links"
    )
