"""Compile SPLIFF v0.3.0 cleanly out-of-tree, verify the Hexagon bundle, and audit paper/ hygiene.

Run with `PYTHONDONTWRITEBYTECODE=1 python3 -B check_release.py` from `paper/`.

Both builds use temporary subdirectories inside paper/. Install the verified PDF, BBL, Hexagon sources and Lean supplement.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

sys.dont_write_bytecode = True
import measurements
from check_sources import (
    APP_TABLES,
    APPENDICES,
    BODY_TABLES,
    SECTIONS,
)
from check_sources import TABLES as TABLE_NAMES

base = Path(__file__).resolve().parent
root = base.parent
TABLES, FIGURES, THEOREMS, CITATIONS = len(TABLE_NAMES), 2, 3, 37


def require(ok, why):
    if not ok:
        raise ValueError(why)


def run(*args, cwd=base):
    command = subprocess.run(
        args,
        check=False,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        text=True,
    )
    require(command.returncode == 0, (args, command.stdout[-2000:]))
    return command.stdout


def logs(directory):
    log = (directory / "main.log").read_text()
    blg_path = directory / "main.blg"
    bad = re.findall(
        r"(?im)^.*(?:^!|warning:|error:|undefined|multiply defined|"
        r"missing character|overfull|underfull|rerun to get).*$",
        log,
    )
    if blg_path.exists():
        blg = blg_path.read_text()
        bad += re.findall(
            r"(?im)^.*(?:warning--|error message|was a warning|were \d+ warnings).*$",
            blg,
        )
    require(not bad, bad)
    aux = (directory / "main.aux").read_text()
    keys = set(",".join(re.findall(r"\\citation\{([^}]+)\}", aux)).split(","))
    refs = re.findall(r"\\bibitem\{([^}]+)\}", (directory / "main.bbl").read_text())
    require(
        keys == set(refs) and len(keys) == len(refs) == CITATIONS, ("bibliography", len(keys), len(refs))
    )
    return aux


def layout(directory):
    return run("pdftotext", "-layout", "main.pdf", "-", cwd=directory)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def copy_sources(dest, names):
    for name in names:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base / name, target)


def bundle(output, files):
    """Include only named inputs, with deterministic order and no host paths."""
    output.write_bytes(measurements.archive_bytes(files))
    with ZipFile(output) as archive:
        require(archive.namelist() == list(files) and archive.testzip() is None, output.name)


artifacts = ("spliff-v0.3.0-hexagon.zip", "spliff-v0.3.0-lean.zip")
main_tex = (base / "main.tex").read_text()
section_files = [name + ".tex" for name in re.findall(r"\\input\{(sections/\w+)\}", main_tex)]
require(len(section_files) == len(SECTIONS) + len(APPENDICES), section_files)
require(
    {p.name for p in (base / "sections").iterdir()} == {Path(f).name for f in section_files},
    "stray section files",
)
data_files = sorted(
    {
        "data/" + name + ".tex"
        for f in ["main.tex", *section_files]
        for name in re.findall(r"\\dataset\{(\w+)\}", (base / f).read_text())
    }
)
require(
    {p.name for p in (base / "data").iterdir()} == {Path(f).name for f in data_files}, "stray data files"
)
tex_inputs = ["main.tex", "refs.bib", *section_files, *data_files]
require(
    len(set(tex_inputs)) == len(tex_inputs)
    and data_files == sorted("data/" + k + ".tex" for k in measurements.render()),
    "source manifest",
)
sources = "\n".join((base / f).read_text() for f in ["main.tex", *section_files])
require(
    main_tex.count(r"\twocolumn[") == 1 and r"\onecolumn" not in sources and "multicols" not in sources,
    "column mode",
)

# 1. Primary clean build in an isolated temporary directory (keeps paper/ free of .fls/.log local paths).
with tempfile.TemporaryDirectory(dir=base) as tmp1:
    build_dir = Path(tmp1)
    copy_sources(build_dir, tex_inputs)
    run("latexmk", "-pdf", "-interaction=nonstopmode", "main.tex", cwd=build_dir)
    aux = logs(build_dir)
    run("qpdf", "--check", "main.pdf", cwd=build_dir).strip()
    meta = run("pdfinfo", "main.pdf", cwd=build_dir)
    n = int(re.search(r"Pages:\s+(\d+)", meta)[1])
    require(re.search(r"Page size:\s+612 x 792 pts", meta), meta)
    fonts = run("pdffonts", "main.pdf", cwd=build_dir)
    face = fonts.splitlines()[2:]
    require(face and all(row.split()[-5] == "yes" for row in face), fonts)
    text = layout(build_dir)
    pages = text.rstrip("\n\f").split("\f")
    require(
        len(pages) == n
        and n >= 12
        and all(
            p.strip().splitlines()[-1].strip() == str(i) and len(p) > 500 for i, p in enumerate(pages, 1)
        ),
        "pagination",
    )
    found = re.search(r"\?\?|\ufffd", text)
    require(not found, ("PDF text", found[0] if found else ""))
    labels = re.findall(r"\\newlabel\{((?:tab|fig|thm|sec|app|lem):\w+)\}\{\{([A-E\d.]+)\}\{(\d+)\}", aux)
    for kind, expected in (
        ("sec", len(SECTIONS)),
        ("tab", TABLES),
        ("fig", FIGURES),
        ("thm", THEOREMS),
        ("lem", 1),
    ):
        numbers = [int(x) for name, x, page in labels if name.startswith(kind + ":") and x.isdecimal()]
        require(sorted(numbers) == list(range(1, expected + 1)), (kind, numbers))
    sec_order = [(name, x) for name, x, page in labels if name.startswith("sec:") and "." not in x]
    require(sec_order == [("sec:" + key, str(i)) for i, key in enumerate(SECTIONS, 1)], sec_order)
    app_order = [(name, x) for name, x, page in labels if name.startswith("app:")]
    require(app_order == [("app:statements", "A"), ("app:secondary", "B")], app_order)
    require(
        [(name, x) for name, x, page in labels if name.startswith("thm:")]
        == [("thm:gram", "1"), ("thm:lift", "2"), ("thm:knowledge", "3")],
        "theorem order",
    )
    tables = [(name[4:], int(page)) for name, _, page in labels if name.startswith("tab:")]
    require(tuple(key for key, _ in tables) == TABLE_NAMES, tables)
    refpage = next(i for i, page in enumerate(pages, 1) if re.search(r"\bReferences\b", page))
    body_table_pages = [page for key, page in tables if key in BODY_TABLES]
    app_table_pages = [page for key, page in tables if key in APP_TABLES]
    require(refpage >= max(body_table_pages), ("body table after references", refpage, body_table_pages))
    require(
        min(app_table_pages) >= refpage, ("appendix table before references", refpage, app_table_pages)
    )
    flow = run("pdftotext", "main.pdf", "-", cwd=build_dir)
    for heading in (
        "Abstract",
        "1 Introduction",
        "2 Integer Constraints for Boolean and Arithmetic Circuits",
        "3 Short-Integer Gram Folding",
        "4 Polynomial Openings, Small-Radix Commitments, and Zero Knowledge",
        "5 Collaborative Proving, Streaming Co-Inference, and Direct-Receipt Recursion",
        "6 Formal Results and Implementation Checks",
        "7 Related Work",
        "8 Implementation and End-to-End Evaluation",
    ):
        require(re.search(re.escape(heading).replace(r"\ ", r"\s+"), flow), ("heading", heading))
    require("v0.3.0" in pages[0] and "Abstract" in pages[0], "first page")

    # Compare existing records with this independent build. Regeneration is explicit.
    rendered = measurements.render()
    for name, content in rendered.items():
        require((build_dir / "data" / f"{name}.tex").read_text() == content, "stale table " + name)
    for fname, content in measurements.metadata(rendered, pages=n, source_dir=build_dir).items():
        require(
            json.loads((base / fname).read_text()) == content,
            f"stale {fname}, refresh using measurements.py --pages {n} with the current main.bbl",
        )

    # 2. Verify Hexagon metadata and the standalone bundle rebuild using main.bbl (without running BibTeX):
    meta_json = json.loads((base / "hexagon_meta.json").read_text())
    for k, v in [
        ("version", "v0.3.0"),
        ("subject", "cs.CC"),
        ("cross_subjects", "cs.CR, cs.LO, cs.PF"),
        ("msc", "94A60, 68Q25, 03B35, 11T71"),
        ("license", "CC BY 4.0"),
        ("entrypoint", "main.tex"),
        ("texlive_engine", "pdflatex"),
        ("sections", len(SECTIONS)),
        ("appendices", len(APPENDICES)),
    ]:
        require(meta_json.get(k) == v, (k, meta_json.get(k)))
    require(meta_json.get("title", "").replace(" ", "") in re.sub(r"\\\\|\s", "", main_tex), "title")
    hexagon_bundle = ["main.tex", "main.bbl", "refs.bib", *section_files, *data_files]
    require(meta_json.get("bundle_files") == hexagon_bundle, "hexagon bundle_files mismatch")

    with tempfile.TemporaryDirectory(dir=base) as tmp2:
        hex_dir = Path(tmp2)
        copy_sources(hex_dir, [f for f in hexagon_bundle if f != "main.bbl"])
        shutil.copy2(build_dir / "main.bbl", hex_dir / "main.bbl")
        for _ in range(3):
            run("pdflatex", "-interaction=nonstopmode", "main.tex", cwd=hex_dir)
        logs(hex_dir)
        run("qpdf", "--check", "main.pdf", cwd=hex_dir)
        require(text == layout(hex_dir), "Hexagon standalone pdflatex+bbl layout mismatch")

    # 2b. Deposit metadata check.
    deposit = json.loads((base / "deposit" / "hexagon.json").read_text())
    require(deposit["title"] == meta_json["title"], "deposit title")
    facts = dict(
        re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", (base / "data/facts.tex").read_text())
    )
    require(
        deposit["abstract"] == measurements.plain_abstract(main_tex, facts),
        "deposit abstract differs from main.tex",
    )
    require(
        150 <= len(deposit["abstract"].split()) <= 200,
        ("deposit abstract length", len(deposit["abstract"].split())),
    )
    zenodo = json.loads((base / "deposit" / "meta.json").read_text())["metadata"]
    require(
        zenodo["description"] == measurements.description(deposit["abstract"]),
        "Zenodo abstract and scope",
    )
    require(
        zenodo["version"] == meta_json["version"]
        and deposit["subject"] == meta_json["subject"]
        and ", ".join(deposit["mscCodes"]) == meta_json["msc"]
        and ", ".join(deposit["crossListSubjects"]) == meta_json["cross_subjects"],
        "submission metadata",
    )
    require(
        zenodo["title"] == deposit["title"]
        and "<code>https://github.com/emberian/spliff</code>" in zenodo["description"]
        and not re.search(r"<a\b", zenodo["description"], re.IGNORECASE),
        "Zenodo title and repository markup",
    )
    require(
        deposit["tags"] == zenodo["keywords"] == meta_json["keywords"] == measurements.KEYWORDS,
        "submission keywords",
    )
    require(
        all(
            measurements.ATTRIBUTION in doc
            for doc in [deposit["provenance"], zenodo["description"], main_tex, meta_json["attribution"]]
        ),
        "submission attribution",
    )
    require(
        f"{n} pages" in deposit["comments"]
        and "Section 6" in deposit["comments"]
        and "Appendix A" in deposit["comments"],
        ("deposit page count or proof index", n),
    )

    bundle(build_dir / artifacts[0], {name: (build_dir / name).read_bytes() for name in hexagon_bundle})
    source_zip = build_dir / artifacts[0]
    require(
        meta_json["bundle_sha256"] == digest(source_zip)
        and meta_json["bundle_bytes"] == source_zip.stat().st_size,
        "source archive digest",
    )
    lean = root / "lean"
    modules = list(lean.glob("*.lean")) + [
        p for lib in ("PositiveConeGram", "Spliff") for p in (lean / lib).rglob("*.lean")
    ]
    sources_lean = [
        root / "LICENSE",
        root / "NOTICE",
        lean / "lean-toolchain",
        lean / "lakefile.toml",
        lean / "lake-manifest.json",
        *sorted(modules),
        root / "srel/direct-digest.srel",
    ]
    supplement = {f.relative_to(root).as_posix(): f.read_bytes() for f in sources_lean}
    supplement["README.txt"] = (
        b"SPLIFF v0.3.0 proof supplement, Lean 4.37.1\n\n"
        b"From the lean directory run lake build PositiveConeGram SpliffCore.\n"
        b"Appendix A indexes declarations by namespace and source module.\n"
        b"The two roots audit the transitive axioms of all theorem constants.\n"
    )
    bundle(build_dir / artifacts[1], supplement)
    for name in (*artifacts, "main.pdf", "main.bbl"):
        target = base / name
        if not target.exists() or target.read_bytes() != (build_dir / name).read_bytes():
            shutil.copy2(build_dir / name, target)

# 3. No LaTeX intermediate or bytecode may exist in paper/, then run scripts/hygiene_audit.py on it:
allowed = {
    "main.tex",
    "main.pdf",
    "main.bbl",
    "refs.bib",
    "hexagon_meta.json",
    "measurements.py",
    "check_sources.py",
    "check_release.py",
    "sections",
    "data",
    "deposit",
    "bench",
    *artifacts,
}
require(
    {p.name for p in (base / "bench").iterdir()}
    == {
        "verification.csv",
        "standalone_sha256.csv",
        "applications.csv",
        "peers_epyc48.csv",
        "profiles.rs",
        "profiles.mjs",
        "run.py",
    },
    "unexpected benchmark artifacts",
)
require(
    {p.name for p in (base / "deposit").iterdir()} == {"hexagon.json", "meta.json"}, "stray deposit files"
)
stray = sorted(p.name for p in base.iterdir() if p.name not in allowed)
require(not stray, ("stray files in paper/", stray))

sys.path.insert(0, str(root / "scripts"))
sys.dont_write_bytecode = True
import hygiene_audit

require(hygiene_audit.audit(base) == 0, "paper/ failed hygiene_audit.py")
print(
    f"PASS: {n} pages ({len(SECTIONS)} sections, {len(APPENDICES)} appendices, references from p. {refpage}), "
    f"{TABLES} tables, {FIGURES} figures, {CITATIONS} citations, Theorems 1-2-3 sequential, "
    f"0 TeX/box warnings, qpdf clean, Hexagon bundle & hygiene clean.\n"
    f"  main.pdf     sha256={digest(base / 'main.pdf')} ({(base / 'main.pdf').stat().st_size:,} B)\n"
    f"  main.bbl     sha256={digest(base / 'main.bbl')} ({(base / 'main.bbl').stat().st_size:,} B)"
)
