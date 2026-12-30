"""Rebuild the v0.3.0 tables and submission metadata from frozen recorded cohorts."""

import csv
from fractions import Fraction
from html import escape
import json
from pathlib import Path
import re
from statistics import median

here = Path(__file__).resolve().parent
root = here.parent
CUDA = "crates/spliff-cuda/measurements/"
COMPOSITE = "benchmarks/composite/"
E2E = "benchmarks/e2e/"
V = "v0.3.0"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def records(path):
    with (root / path).open(newline="") as f:
        data = list(csv.DictReader(f))
    check(data and all(None not in r and None not in r.values() for r in data), path)
    return data


def rows(values):
    return "".join(" & ".join(map(str, r)) + r"\\" + "\n" for r in values)


def gram(s, t):
    return Fraction(s - 1 + 2 * s * (s**t - 1), (s - 1) * s ** (2 * t))


def width(s, k=None):
    for t in range(1, 257):
        err = Fraction(2, s) ** t if k is None else gram(s, t) + Fraction(k, s**t)
        if err <= Fraction(1, 2**128):
            return t
    raise ValueError("no width for alphabet")


def med(group, key):
    return median(float(r[key]) for r in group)


def render():
    out, facts = {}, {}
    out["width"] = rows(
        [[f"{s:,}", *(width(s, k) for k in (None, 0, 257, 1025))] for s in (3, 15, 255, 65535)]
    )

    # Appendix B diagnostic Stage-1 RTX 3080 kernel breakdown.
    cuda = records(CUDA + "rtx3080-stage1.csv")
    hrows = []
    for name, tex, wires in [
        ("Sha256", "SHA-256", 20272),
        ("Blake3", "BLAKE3", 15472),
        ("Simon128", "SIMON-128", 8832),
        ("Keccak", "Keccak", 40000),
    ]:

        def trial(k):
            (v,) = (r for r in cuda if r["hash"] == name and r["rows"] == "65536" and int(r["k"]) == k)
            check(int(v["wires"]) == wires and float(v["wall_ms"]) > 0, name)
            return v

        v = trial(1024)
        times = [float(trial(k)["wall_ms"]) for k in (128, 256, 1024)]
        hrows.append(
            [
                tex,
                f"{wires:,}",
                *(f"{t:.2f}" for t in times),
                *(
                    f"{float(v[key]):.2f}"
                    for key in ("trace_ms", "bmma_ms", "b4_ms", "fold_ms", "digest_ms")
                ),
                v["panels"],
                f"{65536 / times[-1] / 1000:.3f}",
            ]
        )
        if name == "Sha256":
            facts.update(CudaStageOneMS=hrows[-1][4], CudaStageOneRate=hrows[-1][-1])
    out["cuda"] = rows(hrows)
    mma = records(CUDA + "rtx3080-imma.csv")
    check(
        len(mma) == 4
        and len({r["digest"] for r in mma}) == 1
        and all((r["hash"], r["k"], r["rows"]) == ("Sha256", "1024", "65536") for r in mma),
        "IMMA parity",
    )
    for tag in ("tiled", "imma"):
        g = [r for r in mma if r["kernel"] == tag]
        check(len(g) == 2, tag)
        facts[tag.title()] = f"{med(g, 'b4_ms'):.2f}"

    # Frozen standalone zero-replay end-to-end table (benchmarks/e2e/).
    we2e = records(E2E + "workloads_e2e.csv")
    # Pin the five paired rows used for this table at 2a90850. The live
    # coexecution CSV now contains replacement and additional trials.
    coex = records("paper/bench/standalone_sha256.csv")
    rec_rows = records(E2E + "recursion.csv")
    cospliff = records(E2E + "co_spliff.csv")

    srows = []
    # Frozen direct + folded standalone workloads on Core i9-12900 + RX 6750 XT (22 threads, n=1).
    wl_specs = [
        ("shielded", "1", "cpu", "Shielded (1 row)"),
        ("adder19", "40", "cpu", "Adder-19 (19 tbl)"),
        ("fibonacci", "34", "cpu", "RV64IM fib (34 cyc)"),
        ("delegation", "1", "cpu", "16-of-24 deleg."),
        ("ml-dsa-44", "1", "vulkan", "ML-DSA-44 (1 sig)"),
        ("leanxmss-blake3", "1", "vulkan", "leanXMSS (1 sig)"),
        ("sha256", "16384", "vulkan", "SHA-256 (16,384)"),
        ("mul_chain50", "65536", "vulkan", "RV64IM mul50 (64K)"),
    ]
    for wl, n_val, eng, label in wl_specs:
        (r,) = (
            x
            for x in we2e
            if x["platform"] == "rx6750xt-i9-12900"
            and x["workload"] == wl
            and x["n"] == n_val
            and x["engine"] == eng
        )
        check(r["needs_replay"] == "false" and float(r["total_prove_ms"]) > 0, (wl, eng))
        prof_short = "Compact" if r["profile"] == "CompactZk" else "ZeroAbort"
        srows.append(
            [
                label,
                f"i9 / {eng} (22)",
                prof_short,
                r["columns"],
                "1",
                f"{float(r['total_prove_ms']):,.1f}",
                f"{int(r['proof_bytes']) / 1024:.2f}",
                f"{float(r['standalone_verify_ms']):.3f}",
                f"{float(r['peak_rss_mib']):,.1f}",
            ]
        )

    # Frozen standalone 65,536 SHA-256 rows.
    (rx_sha,) = (
        r
        for r in coex
        if r["platform"] == "rx6750xt-i9-12900"
        and r["workload"] == "sha256"
        and r["n"] == "65536"
        and r["engine"] == "cpu+vulkan"
    )
    check(rx_sha["needs_replay"] == "false", "standalone sha64k rx")
    facts["StandaloneShaMS"] = f"{float(rx_sha['total_prove_ms']):,.1f}"
    facts["StandaloneShaKiB"] = f"{int(rx_sha['proof_bytes']) / 1024:.2f}"
    facts["StandaloneShaVerifyMS"] = f"{float(rx_sha['standalone_verify_ms']):.1f}"
    srows.append(
        [
            "SHA-256 (65,536)",
            "i9 / cpu+vulk (22)",
            "ZeroAbort",
            rx_sha["columns"],
            "1",
            facts["StandaloneShaMS"],
            facts["StandaloneShaKiB"],
            f"{float(rx_sha['standalone_verify_ms']):.3f}",
            "---",
        ]
    )
    zen_sha = [
        r
        for r in coex
        if r["platform"] == "ryzen-ai9-zen5-890m-xdna2"
        and r["workload"] == "sha256"
        and r["n"] == "65536"
        and r["engine"] == "cpu"
    ]
    check(len(zen_sha) == 4 and all(r["needs_replay"] == "false" for r in zen_sha), "zen sha64k")
    facts["StandaloneRyzenMS"] = f"{med(zen_sha, 'total_prove_ms'):,.1f}"
    facts["StandaloneRyzenVerifyMS"] = f"{med(zen_sha, 'standalone_verify_ms'):.1f}"
    srows.append(
        [
            "SHA-256 (65,536)",
            "Ryzen 9 / cpu (3)",
            "ZeroAbort",
            zen_sha[0]["columns"],
            "4",
            facts["StandaloneRyzenMS"],
            f"{med(zen_sha, 'proof_bytes') / 1024:.2f}",
            f"{med(zen_sha, 'standalone_verify_ms'):.3f}",
            "---",
        ]
    )

    # Frozen recursive 1/4/16-child product aggregation on M2 Max (recursion.csv).
    rec_rows_s = []
    for ch in ("1", "4", "16"):
        (r,) = (
            x
            for x in rec_rows
            if x["profile"] == "CompactZk"
            and x["slot_product"] == "schoolbook"
            and x["children"] == ch
            and x["levels"] == "1"
        )
        check(r["needs_replay"] == "false" and r["child_bytes_read_by_outer_verifier"] == "0", ch)
        rec_rows_s.append(
            [
                f"Recursive ({ch} child.)",
                "M2 Max / cpu (5)",
                "Compact",
                r["outer_columns"],
                "1",
                f"{float(r['total_prove_ms']):,.1f}",
                f"{float(r['proof_kib']):.2f}",
                f"{float(r['standalone_verify_median_ms']):,.1f}",
                "---",
            ]
        )
    out["standalone"] = rows(srows) + "\\midrule\n" + rows(rec_rows_s)

    # Frozen co-SPLIFF 3-party collaborative proving facts.
    (r,) = (r for r in cospliff if r["case"] == "shielded")
    # The 14 broadcasts contain 48 images, 6 ties, 93 response
    # rings, 10 polynomials, and two final evaluations.
    payload = (48 + 6 + 93) * 512 + 10 * 192 + 128
    check(
        r["scope"] == "direct_v2_tag4" and r["receipt_bytes"] == "31302"
        and r["trials"] == "5" and r["online_rounds"] == "15"
        and int(r["online_wan_bytes_per_party"]) == 2 * payload + 80
        and float(r["verify_1core_us"]) > 0,
        r["case"],
    )
    facts["CoShieldedUS"] = f"{float(r['verify_1core_us']):.0f}"
    facts["CoShieldedMS"] = f"{float(r['wall_ms']):.2f}"
    (simon,) = (r for r in cospliff if r["case"] == "simon128")
    check(
        simon["scope"] == "rep3_trace_owner_pcs" and simon["trials"] == "5"
        and int(simon["receipt_bytes"]) > 0 and float(simon["verify_1core_us"]) > 0
        and int(simon["online_rounds"]) == int(simon["gate_rounds"]) + 1
        and int(simon["online_bytes_per_party"]) == int(simon["gate_bytes_per_party"])
        + (int(simon["n"]) + 7) // 8,
        "SIMON128/128 owner receipt",
    )
    for k, tag in [(128, "Small"), (1024, "Large")]:
        (r,) = (x for x in cospliff if x["case"] == f"gram{k}")
        check(
            r["scope"] == "gram_only" and not r["receipt_bytes"]
            and (r["n"], r["k"], r["tau"]) == ("256", str(k), "18")
            and r["online_rounds"] == "1" and int(r["online_bytes_per_party"]) == 2 * k * (k + 1)
            and float(r["wall_ms"]) > 0,
            r["case"],
        )
        facts["Co" + tag + "MS"] = f"{float(r['wall_ms']):.2f}"

    # Frozen replay-bound multi-silicon proving records (Stage 1 + PM60 opening).
    wide = records(COMPOSITE + "sha64k.csv")
    compact = records(COMPOSITE + "sha64k-compact.csv")
    npu = records(COMPOSITE + "xdna2.csv")
    metal = records("crates/spliff-metal/measurements/m2-max.csv")
    metal_compact = float(next(r["stage1_ms"] for r in metal if r["profile"] == "compact"))
    facts["MetalStageOne"] = f"{metal_compact:,.1f}"

    records_by_pair = [
        (wide, "rtx3080-i7-10700kf", "RTX 3080", "cuda", "cpu+cuda", 512, 5),
        (metal, "", "M2 Max", "metal", "cpu+metal", 512, 2),
        (wide, "core-i9-12900-rx6750xt", "i9 + RX 6750 XT", "vulkan", "cpu+vulkan", 512, 5),
        (wide, "ryzen-ai9-zen5-890m-xdna2", "Ryzen AI 9", "cpu", "cpu+vulkan+xdna2", 512, 5),
        (compact, "core-i9-12900-rx6750xt", "i9 + RX 6750 XT", "vulkan", "cpu+vulkan", 171, 5),
        (compact, "ryzen-ai9-zen5-890m-xdna2", "Ryzen AI 9", "cpu", "cpu+vulkan+xdna2", 171, 5),
        (npu, "ryzen-ai9-zen5-890m-xdna2", "Ryzen AI 9", "cpu+vulkan", "cpu+vulkan+xdna2", 171, 5),
    ]
    fleet = []
    open_medians = []
    for data, host, name, a, b, panels, count in records_by_pair:

        def series(engine):
            v = [
                r
                for r in data
                if r.get("host", "") == host and r["engine"] == engine and r.get("profile", "") != "compact"
            ]
            check(len(v) == count and len({r["trial"] for r in v}) == count, (name, engine))
            for r in v:
                total = (
                    int(r["panels"])
                    if "panels" in r
                    else sum(int(r[k]) for k in r if k.endswith("_panels"))
                )
                check(
                    total == panels
                    and 0 < float(r["stage1_ms"]) <= float(r["prover_ms"])
                    and 0 < int(r["proof_bytes"]) < 42000,
                    (name, engine, r),
                )
            return sorted(v, key=lambda r: r["trial"])

        left, right = series(a), series(b)
        check([r["trial"] for r in left] == [r["trial"] for r in right], name)
        if not host:
            check(len({r["digest"] for r in left + right}) == 1, "Metal parity")
        for grp in (left, right):
            open_medians.append(median(float(r["prover_ms"]) - float(r["stage1_ms"]) for r in grp))
        t, u = med(left, "prover_ms"), med(right, "prover_ms")
        pbytes = med(right if u <= t else left, "proof_bytes")
        fleet.append(
            [
                name,
                panels,
                count,
                a.upper(),
                b.upper(),
                f"{t:,.1f}",
                f"{u:,.1f}",
                f"{med(left, 'stage1_ms'):,.1f}",
                f"{med(right, 'stage1_ms'):,.1f}",
                f"{pbytes / 1024:.2f}",
                f"{t / u:.2f}",
            ]
        )
        if data is wide and host == "rtx3080-i7-10700kf":
            facts["CudaFullMS"] = f"{t:,.1f}"
            facts["CudaSharedFullMS"] = f"{u:,.1f}"
            facts["CudaFullKiB"] = f"{med(left, 'proof_bytes') / 1024:.2f}"
        if data is metal:
            facts["MetalFullMS"] = f"{t:,.1f}"
            facts["MetalSharedFullMS"] = f"{u:,.1f}"
        if data is compact and host == "core-i9-12900-rx6750xt":
            facts["CompactVulkanSoloMS"] = f"{t:,.1f}"
            facts["CompactVulkanMS"] = f"{u:,.1f}"
            facts["CompactVulkanKiB"] = f"{med(right, 'proof_bytes') / 1024:.2f}"
        if data is compact and host == "ryzen-ai9-zen5-890m-xdna2":
            facts["CompactRyzenCpuMS"] = f"{t:,.1f}"
            facts["CompactRyzenMS"] = f"{u:,.1f}"
            facts["CompactRyzenKiB"] = f"{med(right, 'proof_bytes') / 1024:.2f}"
        if data is npu:
            diff = [float(x["prover_ms"]) - float(y["prover_ms"]) for x, y in zip(left, right)]
            facts["NpuGain"] = f"{median(diff):.3f}"
            facts["NpuWins"] = str(sum(d > 0 for d in diff))
            facts["NpuMargDiff"] = f"{t - u:.1f}"
    facts["OpenMinMS"] = f"{min(open_medians):.1f}"
    facts["OpenMaxMS"] = f"{max(open_medians):.1f}"
    out["fleet"] = rows(fleet)

    # Appendix B diagnostic Stage-1 CPU application table reductions.
    apps = records("paper/bench/applications.csv")
    arows = []
    for suite, name, n, tables in [
        ("slh-dsa-64", "SLH-DSA-SHA2-128s", 64, 2),
        ("leanxmss-blake3", "leanXMSS, BLAKE3", 1408, 2),
        ("leanxmss-sha256", "leanXMSS, SHA-256", 1408, 2),
        ("ml-dsa-44", "ML-DSA-44", 64, 3),
        ("rv64im/fibonacci", "Fibonacci", 2**20, 1),
        ("rv64im/sha256", "SHA-256 guest", 2**20, 3),
        ("rv64im/mul_chain50", "Multiply 50\\%", 2**20, 3),
        ("rv64im/ram_pointer_chase", "RAM chase", 2**20, 3),
    ]:
        group = [r for r in apps if r["suite"] == suite]
        check(
            len(group) == tables
            and all(re.fullmatch("[0-9a-f]{64}", r["digest"]) and float(r["stage1_ms"]) > 0 for r in group),
            suite,
        )
        r = group[0]
        if suite.startswith("rv64im"):
            check(int(r["rows"]) == n and r["table"] == "retire", name)
        else:
            check(
                int(r["rows"])
                == n
                * {"slh-dsa-64": 4352, "leanxmss-blake3": 294, "leanxmss-sha256": 296, "ml-dsa-44": 192}[
                    suite
                ],
                name,
            )
        ms = sum(float(x["stage1_ms"]) for x in group)
        bits = sum(int(x["rows"]) * int(x["wires"]) for x in group)
        arows.append(
            [
                name,
                f"{n:,}",
                tables,
                f"{int(r['rows']):,}",
                f"{int(r['wires']):,}",
                f"{bits / n:,.1f}",
                sum(int(x["panels"]) for x in group),
                f"{ms:,.1f}",
                f"{1000 * n / ms:,.1f}",
            ]
        )
    out["apps"] = rows(arows[:4]) + "\\midrule\n" + rows(arows[4:])

    # Frozen standalone direct verification benchmark (M2 Max native + Wasm SIMD128).
    vr = records("paper/bench/verification.csv")
    profiles = [
        ("CompactZk", "Compact", 22, 24, 24),
        ("ZeroAbortZk", "ZeroAbort", 24, 26, 25),
        ("StatisticalLhlZk", "LHL (tag 3)", 24, 72, 26),
        ("StatisticalLhlZk72", "LHL (tag 4)", 24, 72, 26),
    ]
    vrows = []
    for r, (tag, label, rank, secret, k) in zip(vr, profiles, strict=True):
        check(
            r["profile"] == tag
            and r["imports"] == "0"
            and r["trials"] == "200"
            and r["rejected"] == "25"
            and 0 < int(r["bytes"]) < 42000
            and r["module_bytes"] == vr[0]["module_bytes"],
            tag,
        )
        t = [float(r[a + "_ms"]) for a in ("native", "native_p95", "wasm", "wasm_p95")]
        check(0 < t[0] <= t[1] and 0 < t[2] <= t[3], tag)
        vrows.append(
            [
                label,
                rank,
                secret,
                k,
                f"{int(r['bytes']):,}",
                f"{int(r['bytes']) / 1024:.2f}",
                *(f"{x:.3f}" for x in t),
            ]
        )
    facts.update(
        Direct=vrows[0][4],
        Native=vrows[0][6],
        Wasm=vrows[0][8],
        WasmBytes=f"{int(vr[0]['module_bytes']):,}",
        CompactKiB=vrows[0][5],
        SinglePassKiB=vrows[1][5],
        LhlKiB=vrows[2][5],
        LhlSeventyTwoKiB=vrows[3][5],
    )
    out["verifier"] = rows(vrows)

    # Sinter instruction-level settlement traces (Appendix B).
    def settlement(engine):
        return {
            r["case"]: (int(r["status"]), int(r[engine + "_cu"]))
            for r in records("prover/sinter-splice/bytes/" + engine + ".csv")
        }

    costs = settlement("agave")
    check(
        len(costs) == 17 and costs == settlement("trjitt") and costs["settle"] == (0, 66521 + 1401),
        "Sinter settlement",
    )
    facts["Splice"] = f"{costs['settle'][1]:,}"
    out["facts"] = "".join(r"\newcommand{\fact" + k + "}{" + v + "}\n" for k, v in sorted(facts.items()))
    return out


def plain_abstract(main, facts):
    text = main.split(r"\textbf{\color{sea}Abstract}\enspace", 1)[1].split(r"\end{list}", 1)[0]
    for k, v in facts.items():
        text = text.replace("\\fact" + k + "{}", v)
    text = text.replace("$", "").replace("^{-133}", "^(-133)")
    check("\\" not in text, ("unexpanded abstract", text))
    return " ".join(text.split())


def description(abstract, facts):
    return (
        f"<p><strong>SPLIFF {V}, 30 December 2026</strong></p><p>{escape(abstract)}</p>"
        "<p>Lean 4.37.1 proofs, Rust implementation and benchmark records are available at "
        "<code>https://github.com/emberian/spliff</code>. Predominantly AI-generated work "
        "directed by Ember Arlynx.</p>"
    )


def metadata(out, pages=None):
    main = (here / "main.tex").read_text()
    files = [x + ".tex" for x in re.findall(r"\\input\{(sections/\w+)\}", main)]
    body_files = [f for f in files if not Path(f).name.startswith(("A_", "B_"))]
    app_files = [f for f in files if Path(f).name.startswith(("A_", "B_"))]
    meta, deposit, zen = [
        json.loads((here / name).read_text())
        for name in ("hexagon_meta.json", "deposit/hexagon.json", "deposit/meta.json")
    ]
    if pages is None:
        m_pages = re.search(r"(\d+)\s+pages", deposit.get("comments", ""))
        pages = int(m_pages.group(1)) if m_pages else 22
    meta.update(
        version=V,
        sections=len(body_files),
        appendices=len(app_files),
        bundle_files=[
            "main.tex",
            "main.bbl",
            "refs.bib",
            *files,
            *sorted("data/" + k + ".tex" for k in out),
        ],
    )
    facts = dict(re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", out["facts"]))
    abstract = plain_abstract(main, facts)
    deposit.update(
        abstract=abstract,
        comments=f"{pages} pages, two columns (8 sections, 2 appendices). "
        f"Section 6 summarizes the formal results. Appendix A indexes selected declarations from the two Lean libraries. "
        f"Version {V}. All versions at https://doi.org/10.5281/zenodo.25770422",
        provenance=deposit["provenance"]
        .split("The kernel replay")[0]
        .split(" Lean 4.37.1 checks")[0]
        .strip()
        + " Lean 4.37.1 checks the 11,142 theorem constants across PositiveConeGram and SpliffCore against propext, Classical.choice and Quot.sound.",
    )
    zen["metadata"].update(version=V, description=description(abstract, facts))
    zen["metadata"]["keywords"] = [
        k for k in zen["metadata"]["keywords"] if k != "verifiable machine learning"
    ]
    return {"hexagon_meta.json": meta, "deposit/hexagon.json": deposit, "deposit/meta.json": zen}


if __name__ == "__main__":
    out = render()
    for name, content in out.items():
        (here / "data" / (name + ".tex")).write_text(content)
    for name, content in metadata(out).items():
        (here / name).write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n")
