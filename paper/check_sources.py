"""Check the v0.3.0 manuscript, recorded measurements, live Rust constants and Lean proofs.

--audit also re-emits relations, checks live Rust receipts in Lean and tests axiom rejection.
--audit --lean-only runs those gates and the theorem audit independently of benchmark tables.
--skip-lean skips invoking `lake` locally when validating TeX, CSVs, and Rust identifiers on a laptop.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
import measurements as m
from measurements import check, here, root

SECTIONS = ("intro", "arith", "fold", "closure", "extensions", "formal", "related", "eval")
APPENDICES = ("statements", "secondary")
BODY_TABLES = ("width", "dispatch", "status", "graph", "standalone", "fleet", "verifier", "peers")
APP_TABLES = (
    "lean_core",
    "lean_ext",
    "lean_apps",
    "bytes",
    "profiles",
    "b4rank",
    "rv64im",
    "cuda",
    "apps",
)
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
        ("fig", ("protocol", "receipt")),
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
    check("[0,255)" not in text and "[0, 255)" not in text, "half-open byte range")
    bib = (here / "refs.bib").read_text()
    keys = re.findall(r"^@\w+\{([^,]+),", bib, re.MULTILINE)
    cited = set(",".join(re.findall(r"\\cite(?:\[[^]]*\])?\{([^}]+)\}", text)).split(","))
    check(len(keys) == len(set(keys)) and set(keys) == cited, ("bibliography", set(keys) ^ cited))
    refs = {
        entry.split("{", 1)[1].split(",")[0]: entry
        for entry in re.split(r"(?m)(?=^@)", bib)
        if entry.strip()
    }
    for name, num in {
        "fast": 3264,
        "hotwire": 3226,
        "jolt": 3477,
        "kestrel": 3585,
        "whiteout": 3534,
        "shuttle": 1991,
        "liu": 3637,
        "biniusplus": 3591,
        "zk8": 3620,
        "hsww": 3573,
    }.items():
        check(f"https://eprint.iacr.org/2026/{num}" in refs[name], name)
    for name, num in {
        "lu": "03076",
        "kosters": "08110",
        "chen": "06558",
        "odagiri": "08207",
        "pei": "08797",
    }.items():
        check("https://hexagonmath.org/abs/2612." + num in refs[name], name)
    check("10.1145/3830454.3846581" in refs["small"], "CCS citation")
    return text


def measurements(text):
    data = m.render()
    check(set(data) == set(re.findall(r"\\dataset\{(\w+)\}", text)), "generated dataset list")
    for name, expected in data.items():
        check((here / "data" / (name + ".tex")).read_text() == expected, "stale table " + name)
    metadata = m.metadata(data)
    for file, expected in metadata.items():
        check(json.loads((here / file).read_text()) == expected, "stale " + file)
    readme = (root / "README.md").read_text()
    for path in re.findall(r"\]\(([^)]+)\)", readme):
        if "://" not in path:
            check((root / path.split("#")[0]).exists(), "broken README link " + path)
    defined = set(re.findall(r"\\newcommand\{\\fact([A-Za-z]+)\}", data["facts"]))
    used = set(re.findall(r"\\fact([A-Za-z]+)\b", text))
    check(defined == used, ("unused or undefined facts", defined ^ used))
    check(150 <= len(metadata["deposit/hexagon.json"]["abstract"].split()) <= 200, "abstract length")
    check({f.stem for f in (here / "data").glob("*.tex")} == set(data), "unreferenced generated data")
    wire = (root / "crates/spliff-core/src/wire.rs").read_text()
    verifier = (root / "crates/spliff-verify/src/lib.rs").read_text()

    def modes(pattern, source):
        return tuple(map(int, m.capture(pattern, source).split("|")))

    decoded = modes(r"matches!\(self.columns,\s*([\d |]+)\)", wire)
    encoded = modes(r"mode @ \(([\d |]+)\) => mode - 1", wire)
    accepted = modes(r"matches!\(tag, Some\(([\d |]+)\)\)", verifier)
    check(
        decoded == (0, 1, 3, 5) and encoded == accepted == tuple(x + 1 for x in decoded[1:]),
        "wire dispatch",
    )
    check(
        re.search(r"if self\.columns == 0 \{ 0 \} else \{ self\.columns \+ 1 \}", wire)
        and re.search(r"let columns = match [^\n]+\{\s*0 => 0,", wire),
        "replay wire byte",
    )
    check(
        int(m.capture(r"const CO_SPLIFF_SIZE_LIMIT: usize = ([\d_]+);", wire)) == 112000, "co-SPLIFF cap"
    )


def arithmetic():
    p = 2**60 - 399
    key = (root / "crates/spliff-core/src/field.rs").read_text()
    primes = tuple(int(m.capture(rf"const B4_P{i}: u32 = ([\d_]+);", key)) for i in (1, 2))
    check(primes == (2013265921, 2130706433), "B4 moduli")
    for q in primes:
        check((q - 1) % 512 == 0 and (q - 1) % 32768 == 0, "B4 primes")
        check(65536 * (q - 1) * 2048 + q - 1 + q * 2**27 < p // 2, "quotient residual")
        check(65536 * (q - 1) * 2040 < 2**58, "shared image")
    check(
        pow(155081206635847819, 8, p) == p - 1
        and next(t for t in range(1, 9) if pow(p, t, 128) == 1) == 8,
        "slot degree",
    )
    check(p % 128 == 113 and p % 32 == 17, "PM60 residue")
    check((6 * 64 + 5) * 2**231 < p**4, "digit check with batching and rounds")
    check((2**31 - 1) * (2**14 - 1) ** 2 < p // 2, "wire product bound")
    bcol = 130 * 127 * 1024
    check(
        bcol == 16_906_240 and 260_097 * bcol == 4_397_262_305_280 and 1016 * bcol == 17_176_739_840,
        "unconditional radii",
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
    fuel = Fraction(1024, 2**146) + Fraction(1, 2**136)
    eps = Fraction(1, s ** (2 * t)) + Fraction(2, s**t) * sum(Fraction(1, s**i) for i in range(t))
    check(
        eps == m.gram(s, t) < Fraction(1, 2**142)
        and Fraction(2 * s - 1, s**2) ** t > Fraction(1, 2**126)
        and eps + fuel + Fraction(1025, s**t) + Fraction(1024, 2**256) < Fraction(1, 2**133)
        and eps + fuel + Fraction(1025, s**t) + Fraction(1024 * 7**768, 8**768) < Fraction(1, 2**133),
        "Gram, dense, or 768-row tensor bound",
    )
    check(
        Fraction(1024, s**t) + Fraction(1023 + 16, p**4) < Fraction(1, 2**130),
        "streaming co-inference 1M-token bound",
    )


def run(*args, stdin=None, reject=False, extra_env=None):
    result = subprocess.run(
        args,
        check=False,
        cwd=lean,
        input=stdin,
        text=True,
        env={"LEAN_NUM_THREADS": "2", **os.environ, **(extra_env or {})},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if (result.returncode == 0) == reject:
        raise ValueError(" ".join(map(str, args)) + "\n" + result.stdout[-4000:])
    return result.stdout


def extract_indexed_names(text):
    index = text.split(r"\label{tab:lean_core}", 1)[1]
    boundary = index.index("\n\\midrule\n")
    entries = {}
    pattern = r"^\\entry\{[^\n]+\}\{([\w.]+)\}\{([\w/]+)\}\{([\w.]+)\}$"
    for match in re.finditer(pattern, index, re.MULTILINE):
        ns, file, decl = match.groups()
        lib = "PositiveConeGram" if match.start() < boundary else "Spliff"
        check((lean / lib / (file + ".lean")).is_file(), ("Lean source", file))
        entries[f"{lib}.{ns}.{decl}"] = lib + "." + file.replace("/", ".")
    check(len(entries) == index.count(r"\entry{") > 0, "malformed or duplicate declaration")
    return entries


def parameter_checks():
    params, profiles = m.parameters()
    logup = "Spliff.WholeSystemSecurity.Radix.LogUp12"
    lines = ["open Spliff.SinterVerifier.Splf60V2"]
    for tag, rank, secret, bank, rice, op in profiles.values():
        lines += [
            (
                f"example : profileRank {tag} = {rank} ∧ profileSecretRings {tag} = {secret} ∧ "
                f"bankWidth {tag} 0 = {bank} ∧ profileRiceK {tag} = {rice} ∧ profileMaxOp {tag} = {op} := by decide"
            )
        ]
        if tag <= 4:
            for cols in (3, 5):
                lines.append(f"example : receiptRiceK {tag} {cols} = {params['FoldRice']} := by decide")
            lines.append(f"example : {logup}.encoded {tag} = {params['LeafTotal'] + bank} := by decide")
    for decl, key in [
        ("pcsRank", "PcsRank"),
        ("b4Rank", "BfourRank"),
        ("tensorRows", "TensorRows"),
    ]:
        lines.append(f"example : Spliff.V03.{decl} = {params[key]} := by decide")
    # V03.foldedLeafRings belongs to the earlier stepped schedule.
    for decl, key in [
        ("column", "LeafColumn"),
        ("leafRank", "LeafLow"),
        ("leafWidth", "LeafWidth"),
        ("leafData", "LeafTotal"),
        ("riceK", "FoldRice"),
    ]:
        lines.append(f"example : {logup}.{decl} = {params[key]} := by decide")
    for narrow in ("true", "false"):
        for decl, key in [("rings", "LeafRings"), ("columns", "LeafColumns")]:
            lines.append(
                f"example : {logup}.{decl} {params['LeafLogical']} {narrow} = {params[key]} := by decide +kernel"
            )
    lines.append(
        f"example : {logup}.encoded 2 * 64 * ({logup}.riceK + 1) / 8 = {params['FoldZeroBytes']} := by decide"
    )
    return "\n".join(lines) + "\n"


def lean_audit(text, full):
    names = extract_indexed_names(text)
    check(run("lean", "--version").startswith("Lean (version 4.37.1,"), "Lean version")
    check(not json.loads((lean / "lake-manifest.json").read_text())["packages"], "external dependency")
    log = run("lake", "build", "PositiveConeGram", "SpliffCore")
    check(
        "uses 'sorry'" not in log and "sorryAx" not in log and "warning:" not in log, "Lean diagnostics"
    )
    code = "import SpliffCore\n#assert_std_axioms\n  " + "\n  ".join(names) + "\n"
    code += "open Lean Elab Command PositiveConeGram.AxiomAudit\nrun_cmd do\n  let env ← getEnv\n"
    pairs = ",".join(f"(`{name},`{mod})" for name, mod in names.items())
    code += f"  for (name, src) in [{pairs}] do\n"
    code += '    let some idx := env.getModuleIdxFor? name | throwError "missing module for {name}"\n'
    code += '    unless env.header.moduleNames[idx.toNat]! == src do throwError "wrong file {src} for {name}"\n'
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
    code += parameter_checks()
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
            run("lake", "env", "lean", "--run", "EmitDirect.lean", tmp)
            for key in ("direct-digest", "sha256", "blake3", "simon128", "keccak", "rv64im", "osaka_evm"):
                name = key + ".srel"
                check((Path(tmp) / name).read_bytes() == (root / "srel" / name).read_bytes(), name)
            print("PASS all seven emitted SREL bundles match the distributed files")
            run(
                "cargo",
                "run",
                "--locked",
                "--release",
                "-p",
                "spliff-prover",
                "--example",
                "receipt_audit",
                "--",
                tmp,
            )
            receipts = run("lake", "env", "lean", "--run", "ReceiptAudit.lean", tmp)
            check("warning:" not in receipts, receipts[-2000:])
            for tag in range(1, 5):
                check(f"tag {tag} accepted, 25 mutations rejected" in receipts, receipts[-2000:])
            print("PASS Rust and Lean agree on 4 direct receipts and 100 single-bit mutations")
            run(
                "cargo", "run", "--locked", "--release", "-p", "spliff-prover",
                "--features", "folded-profile", "--example", "folded_audit", "--", tmp,
            )
            folded = run(
                "lake", "env", "lean", "FoldedReceiptAudit.lean",
                extra_env={"SPLIFF_FOLDED_FIXTURES": tmp},
            )
            check("warning:" not in folded, folded[-2000:])
            for case in ("simon128 columns=3 K=128", "sha256 columns=5 K=1024", "linked columns=3 K=1024"):
                check(f"{case} response=42240 match, 8 negative controls" in folded, folded[-2000:])
            for case in ("private0", "private1"):
                check(f"{case} columns=3 K=128 response=42240 match, 9 negative controls" in folded, folded[-2000:])
            print("PASS 5 folded fixtures, prefix replay, terminal response, nonce and 42 negative controls")
    return total, len(names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--skip-lean", action="store_true")
    scope.add_argument(
        "--lean-only", action="store_true", help="run the Lean checks independently of benchmark tables"
    )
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
