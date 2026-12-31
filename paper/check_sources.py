"""Check the v0.3.0 manuscript, recorded measurements, live Rust constants and Lean proofs.

--audit also re-emits relations, checks live Rust receipts in Lean and tests axiom rejection.
--audit --lean-only runs those gates and the theorem audit independently of benchmark tables.
--skip-lean skips invoking `lake` locally when validating TeX, CSVs, and Rust identifiers on a laptop.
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
BODY_TABLES = ("width", "dispatch", "status", "laws", "compare", "standalone", "fleet", "verifier", "peers")
APP_TABLES = ("lean_core", "lean_ext", "bytes", "profiles", "b4rank", "rv64im", "cuda", "apps")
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
    check("[0,255)" not in text and "[0, 255)" not in text, "half-open byte range")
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
        "two-sided",
        "2^{-179}",
        "B4_RANK = 6",
        "PCS_RANK = 12",
        "CoSpliffZk",
        "[0,255]",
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
    field_rs = (root / "crates/spliff-core/src/field.rs").read_text()
    check("pub const B4_RANK: usize = 6;" in field_rs and "pub const PM60_RANK: usize = 26;" in field_rs, "field.rs ranks")
    profile = (root / "crates/spliff-core/src/codec.rs").read_text()
    check(
        re.search(r"StatisticalLhlZk\s*\|\s*Self::StatisticalLhlZk72\s*=>\s*78", profile)
        and re.search(r"Self::CoSpliffZk\s*=>\s*109", profile),
        "recheck statistical and co-SPLIFF profile sizes",
    )
    wire_rs = (root / "crates/spliff-core/src/wire.rs").read_text()
    check(
        "matches!(self.columns, 0 | 1 | 3 | 5)" in wire_rs
        and "CO_SPLIFF_SIZE_LIMIT: usize = 112_000" in wire_rs,
        "recheck wire.rs columns and co-SPLIFF cap",
    )
    for path, names in {
        "spliff-prover/src/lib.rs": ["FusedTableEngine", "try_prove_relation_with_profile"],
        "spliff-verify/src/lib.rs": [
            "#![no_std]",
            "VerifierKey",
            "with_fold_binding",
            "verify_co_spliff",
            "matches!(tag, Some(2 | 4 | 6))",
        ],
        "spliff-verify/src/pcs.rs": ["pub const PCS_RANK: usize = 12;"],
        "spliff-verify/src/tensor_bin1.rs": ["pub const R: usize = 768;"],
        "spliff-core/src/codec.rs": [r["profile"] for r in m.records("paper/bench/verification.csv")],
        "spliff-cpu/src/composite.rs": ["CompositeEngine"],
        "spliff-apps/src/rv64im.rs": ["mod multiply;", "mod ram;", "pub mod rollup;"],
    }.items():
        src = (root / "crates" / path).read_text()
        check(all(x in src for x in names), path)


def arithmetic():
    p = 2**60 - 399
    key = (root / "crates/spliff-core/src/field.rs").read_text().replace("_", "")
    for q in (2013265921, 2130706433):
        check(str(q) in key and (q - 1) % 512 == 0 and (q - 1) % 32768 == 0, "B4 primes")
        check(65536 * (q - 1) * 2048 + q - 1 + q * 2**27 < p // 2, "quotient residual")
        check(65536 * (q - 1) * 2040 < 2**58, "shared image")
    check(
        pow(155081206635847819, 8, p) == p - 1 and next(t for t in range(1, 9) if pow(p, t, 128) == 1) == 8,
        "slot degree",
    )
    check(181**8 < p < 182**8, "coeff l2 unit bound")
    check(p**3 > 2**179 and 2 * 31 <= 63 and 4**64 == 2**128, "terminal arithmetic")
    check(8 * 15 * 49 < 8 * 12 * 60 + 264, "singleton-slot LHL shortfall witness")
    for support in range(1, 256):
        s = support.bit_count()
        check(
            (8 * s * (78 + 26) - 12) * 18 >= 8 * s * 60 * 29 + 256 + 8
            and 8 * s * 51 * 15 >= 8 * s * 12 * 60 + 264
            and 8 * s * 377 * 2 >= 8 * s * 12 * 60 + 264
            and 8 * s * (109 + 14) * 13 >= 8 * s * 60 * 26 + 264,
            support,
        )
    s, t = 255, 18
    eps = Fraction(1, s ** (2 * t)) + Fraction(2, s**t) * sum(Fraction(1, s**i) for i in range(t))
    check(
        eps == m.gram(s, t) < Fraction(1, 2**142)
        and Fraction(2, s) ** t > Fraction(1, 2**126)
        and eps + Fraction(1025, s**t) + Fraction(1024, 2**256) < Fraction(1, 2**133)
        and eps + Fraction(1025, s**t) + Fraction(1024 * 7**768, 8**768) < Fraction(1, 2**133),
        "Gram, dense, or 768-row tensor bound",
    )
    check(
        Fraction(1024, s**t) + Fraction(1023 + 16, p**4) < Fraction(1, 2**130),
        "streaming co-inference 1M-token bound",
    )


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


def extract_indexed_names(text):
    entries = re.findall(r"\\entry\{[^\n]+\}\{([\w.]+)\}\{(\w+)\}", text)
    names = [
        ("PositiveConeGram." if i < 17 else "Spliff.") + ns + "." + decl
        for i, (ns, decl) in enumerate(entries)
    ]
    check(len(names) == len(set(names)) == 116, ("declaration index", len(names)))
    return names


def lean_audit(text, full):
    names = extract_indexed_names(text)
    check(run("lean", "--version").startswith("Lean (version 4.37.1,"), "Lean version")
    check(not json.loads((lean / "lake-manifest.json").read_text())["packages"], "external dependency")
    log = run("lake", "build", "PositiveConeGram", "SpliffCore")
    check("uses 'sorry'" not in log and "sorryAx" not in log and "warning:" not in log, "Lean diagnostics")
    code = "import SpliffCore\n#assert_std_axioms\n  " + "\n  ".join(names) + "\n"
    code += "open Lean Elab Command PositiveConeGram.AxiomAudit\nrun_cmd do\n  let env ← getEnv\n"
    code += "  for name in [" + ",".join("`" + n for n in names) + "] do\n"
    code += '    unless (env.find? name).any (·.isTheorem) do throwError "expected theorem {name}"\n'
    code += "  let mut total : Nat := 0\n"
    code += "  for mod in env.header.moduleNames, data in env.header.moduleData do\n"
    code += "    if Name.isPrefixOf `PositiveConeGram mod || Name.isPrefixOf `Spliff mod then\n"
    code += "      for c in data.constants do\n"
    code += '        if let .axiomInfo _ := c then throwError "unexpected axiom {c.name}"\n'
    code += '        if let .opaqueInfo _ := c then throwError "unexpected opaque {c.name}"\n'
    code += "        if c.isTheorem then\n"
    code += "          liftCoreM <| ensureStdAxioms c.name\n"
    code += "          total := total + 1\n"
    code += '  logInfo m!"TOTAL_AUDITED={total}"\n'
    out = run("lake", "env", "lean", "--stdin", stdin=code)
    m_tot = re.search(r"TOTAL_AUDITED=(\d+)", out)
    check(m_tot is not None, out[-2000:])
    total = int(m_tot[1])
    check(total >= 16000, ("theorem count", total))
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
            run(
                "cargo", "run", "--locked", "--release", "-p", "spliff-prover",
                "--example", "receipt_audit", "--", tmp,
            )
            receipts = run("lake", "env", "lean", "--run", "ReceiptAudit.lean", tmp)
            check("warning:" not in receipts, receipts[-2000:])
            for tag in range(1, 5):
                check(f"tag {tag} accepted, 25 mutations rejected" in receipts, receipts[-2000:])
            print("PASS Rust and Lean agree on 4 direct receipts and 100 single-bit mutations")
    return total, len(names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--skip-lean", action="store_true")
    scope.add_argument("--lean-only", action="store_true", help="run the Lean checks independently of benchmark tables")
    args = parser.parse_args()
    text = manuscript()
    arithmetic()
    if not args.skip_lean:
        count, names = lean_audit(text, args.audit)
        if args.audit or args.lean_only:
            print(f"PASS {names} indexed Lean names and {count:,} audited theorem constants", flush=True)
        if args.lean_only:
            sys.exit(0)
    measurements(text)
    if args.skip_lean:
        names = extract_indexed_names(text)
        print(
            f"PASS {m.V} (TeX/CSV/Rust/arith), {len(SECTIONS)} sections, {len(APPENDICES)} appendices, "
            f"{len(TABLES)} tables, {len(names)} indexed Lean names"
        )
    else:
        print(
            f"PASS {m.V}, {len(SECTIONS)} sections, {len(APPENDICES)} appendices, {len(TABLES)} tables, "
            f"{names} Lean names, {count:,} theorem constants, recorded measurements, arithmetic and README links"
        )
