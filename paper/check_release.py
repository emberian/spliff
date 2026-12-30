"""Compile SPLIFF v0.2.0 cleanly out-of-tree, verify the Hexagon bundle, and audit paper/ hygiene.

Run with `PYTHONDONTWRITEBYTECODE=1 python3 -B check_release.py` from `paper/`.

Both builds use temporary subdirectories inside paper/. Only `main.pdf` and `main.bbl` are installed, after every check has passed.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import measurements

base = Path(__file__).resolve().parent
root = base.parent
SECTIONS = "intro prelim arith fold closure lean hardware apps discussion".split()
APPENDICES = "proofs tables".split()
TABLES, FIGURES, THEOREMS, CITATIONS = 25, 3, 3, 57


def require(ok, why):
    if not ok:
        raise ValueError(why)


def run(*args, cwd=base):
    return subprocess.run(
        args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        text=True,
        check=True,
    ).stdout


def banned_pdf_regex():
    parts = [
        r"\?\?",
        "\ufffd",
        "referee",
        "Cone" + "Prove",
        "ast" + "ra_",
        "pers" + "vati",
        r"whole_(?:evm|sbpf)",
        "miracle_",
        r"\.lean\b",
        r"\.md\b",
        r"\.json\b",
        "hProjSound",
        "TODO",
        "FIXME",
        "bench" + "-mode",
        "claude" + "-tmp",
        "legacy",
        "design notes",
    ]
    return re.compile("(?:" + "|".join(parts) + ")", re.I)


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
    require(keys == set(refs) and len(keys) == len(refs) == CITATIONS, ("bibliography", len(keys), len(refs)))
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


main_tex = (base / "main.tex").read_text()
section_files = [name + ".tex" for name in re.findall(r"\\input\{(sections/\w+)\}", main_tex)]
require(len(section_files) == len(SECTIONS) + len(APPENDICES), section_files)
require({p.name for p in (base / "sections").iterdir()} == {Path(f).name for f in section_files}, "stray section files")
data_files = sorted(
    {
        "data/" + name + ".tex"
        for f in ["main.tex", *section_files]
        for name in re.findall(r"\\dataset\{(\w+)\}", (base / f).read_text())
    }
)
require({p.name for p in (base / "data").iterdir()} == {Path(f).name for f in data_files}, "stray data files")
tex_inputs = ["main.tex", "refs.bib", *section_files, *data_files]
require(
    len(set(tex_inputs)) == len(tex_inputs)
    and "data/bars.tex" in tex_inputs
    and "data/strict.tex" in tex_inputs
    and "data/cuda.tex" in tex_inputs
    and "data/facts.tex" in tex_inputs,
    "source manifest",
)
# The whole paper is set in two columns: one title block, no column-mode switch after it.
sources = "\n".join((base / f).read_text() for f in ["main.tex", *section_files])
require(
    main_tex.count(r"\twocolumn[") == 1 and r"\onecolumn" not in sources and "multicols" not in sources,
    "column mode",
)

# 1. Primary clean build in an isolated temporary directory (keeps paper/ free of .fls/.log local paths).
with tempfile.TemporaryDirectory(dir=base) as tmp1:
    build_dir = Path(tmp1)
    copy_sources(build_dir, tex_inputs)
    run("/Library/TeX/texbin/latexmk", "-pdf", "-interaction=nonstopmode", "main.tex", cwd=build_dir)
    aux = logs(build_dir)
    qpdf_out = run("qpdf", "--check", "main.pdf", cwd=build_dir).strip()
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
        and all(p.strip().splitlines()[-1].strip() == str(i) and len(p) > 500 for i, p in enumerate(pages, 1)),
        "pagination",
    )
    found = banned_pdf_regex().search(text)
    require(not found, ("PDF text", found[0] if found else ""))
    labels = re.findall(r"\\newlabel\{((?:tab|fig|thm|sec):\w+)\}\{\{([A-E\d.]+)\}\{(\d+)\}", aux)
    for kind, expected in (("sec", len(SECTIONS)), ("tab", TABLES), ("fig", FIGURES), ("thm", THEOREMS)):
        numbers = [int(x) for name, x, page in labels if name.startswith(kind + ":") and x.isdecimal()]
        require(sorted(numbers) == list(range(1, expected + 1)), (kind, numbers))
    order = [(name, x) for name, x, page in labels if name.startswith("sec:") and "." not in x]
    require(
        order
        == [("sec:" + s, str(i)) for i, s in enumerate(SECTIONS, 1)]
        + [("sec:" + s, chr(65 + i)) for i, s in enumerate(APPENDICES)],
        order,
    )
    start = int(next(page for name, x, page in labels if name == "sec:" + APPENDICES[0]))
    require(18 <= start - 1 <= 28, ("body pages", start - 1))
    require(
        [(name, x) for name, x, p in labels if name.startswith("thm:")]
        == [("thm:gram", "1"), ("thm:lift", "2"), ("thm:knowledge", "3")],
        "theorem order",
    )
    refpage = next(i for i, p in enumerate(pages, 1) if re.search(r"\bReferences\b", p))
    require(refpage >= max(int(p) for name, x, p in labels if name.startswith("tab:")), "table after references")
    require(refpage > start, "references before the appendices")
    # The headline evidence leads Section 7: both succinct tables precede the raw front-end table.
    where = {name: int(x) for name, x, page in labels if name.startswith("tab:")}
    require(where["tab:cuda"] < where["tab:vulkan"] < where["tab:fair"] < where["tab:sweep"], "evaluation order")
    # Headings are matched in reading order, where a heading that wraps inside its column stays contiguous.
    flow = run("pdftotext", "main.pdf", "-", cwd=build_dir)
    for heading in ("Abstract", "1 Introduction", "9 Related work and conclusion",
                    "A Derivations of the mechanized results", "B Extended per-workload and hardware tables"):
        require(re.search(re.escape(heading).replace(r"\ ", r"\s+"), flow), ("heading", heading))

    # 2. Verify Hexagon metadata and the standalone bundle rebuild using main.bbl (without running BibTeX):
    meta_json = json.loads((base / "hexagon_meta.json").read_text())
    for k, v in [
        ("version", "v0.2.0"),
        ("subject", "cs.CR"),
        ("cross_subjects", "cs.LO, cs.PF"),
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
            run("/Library/TeX/texbin/pdflatex", "-interaction=nonstopmode", "main.tex", cwd=hex_dir)
        logs(hex_dir)
        run("qpdf", "--check", "main.pdf", cwd=hex_dir)
        require(text == layout(hex_dir), "Hexagon standalone pdflatex+bbl layout mismatch")

    # 2b. The deposit metadata describes this paper: same title, the abstract of main.tex in plain
    # text with the current measured values, and the page count of this build.
    deposit = json.loads((base / "deposit" / "hexagon.json").read_text())
    require(deposit["title"] == meta_json["title"], "deposit title")
    facts = dict(re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", (base / "data/facts.tex").read_text()))
    require(deposit["abstract"] == measurements.plain_abstract(main_tex, facts), "deposit abstract differs from main.tex")
    require(150 <= len(deposit["abstract"].split()) <= 200, "deposit abstract length")
    zenodo = json.loads((base / "deposit" / "meta.json").read_text())["metadata"]
    require(zenodo["description"] == measurements.description(deposit["abstract"], facts), "Zenodo abstract and scope")
    require(zenodo["version"] == meta_json["version"] and deposit["subject"] == meta_json["subject"]
            and ", ".join(deposit["mscCodes"]) == meta_json["msc"]
            and ", ".join(deposit["crossListSubjects"]) == meta_json["cross_subjects"], "submission metadata")
    require(zenodo["title"] == deposit["title"] and "<code>https://github.com/emberian/spliff</code>" in zenodo["description"]
            and not re.search(r"<a\b", zenodo["description"], re.I), "Zenodo title and repository markup")
    for name in ("BestRate", "KiB", "Comparisons", "EvmBytesA", "EvmBytesB", "SparkShortWasm", "QwenBlocks", "QwenBytes"):
        require(facts[name] in zenodo["description"], ("Zenodo measurement", name))
    require(f"{n} pages" in deposit["comments"], ("deposit page count", n))
    require(f"Table {where['tab:gap']}" in deposit["comments"], "deposit formal results table")

    # Install the verified main.pdf and main.bbl only now that both builds agree.
    shutil.copy2(build_dir / "main.pdf", base / "main.pdf")
    shutil.copy2(build_dir / "main.bbl", base / "main.bbl")

# 3. No LaTeX intermediate or bytecode may exist in paper/, then run scripts/hygiene_audit.py on it:
allowed = {"main.tex", "main.pdf", "main.bbl", "refs.bib", "hexagon_meta.json", "measurements.py",
           "check_sources.py", "check_release.py", "sections", "data", "deposit"}
require({p.name for p in (base / "deposit").iterdir()} == {"hexagon.json", "meta.json"}, "stray deposit files")
stray = sorted(p.name for p in base.iterdir() if p.name not in allowed)
require(not stray, ("stray files in paper/", stray))

sys.path.insert(0, str(root / "scripts"))
sys.dont_write_bytecode = True
import hygiene_audit  # noqa: E402

require(hygiene_audit.audit(base) == 0, "paper/ failed hygiene_audit.py")
print(
    f"PASS: {n} pages ({start - 1} main body in {len(SECTIONS)} sections + {len(APPENDICES)} appendices + references on p. {refpage}), "
    f"{TABLES} tables, {FIGURES} figures, {CITATIONS} citations, Theorems 1-2-3 sequential, "
    f"0 TeX/box warnings, qpdf clean, Hexagon bundle & hygiene clean.\n"
    f"  main.pdf     sha256={digest(base / 'main.pdf')} ({(base / 'main.pdf').stat().st_size:,} B)\n"
    f"  main.bbl     sha256={digest(base / 'main.bbl')} ({(base / 'main.bbl').stat().st_size:,} B)"
)
