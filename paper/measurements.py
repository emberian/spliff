"""Maintain paper/data/ fragments and verify repository-local measurement records.

Run python3 paper/measurements.py from the repository root with Git history available.
This also refreshes both deposit descriptions from the abstract and measured facts.

Three kinds of fragment live in `data/`:

* computed (`strict`, `work`): derived here from the parameter formulas alone;
* recorded (`ranges`, `cuda`, `vulkan`, `cpu`, `stagesrtx`, `stagesrx`, `metal`, `rv`, `slot`, `facts`):
  regenerated from CSV files, README tables and result files elsewhere in the repository;
* archived (`fair`, `sweep`, `bars`): front-end measurements whose harness has
  been retired from the tree. They are kept verbatim and every byte count in
  them is recomputed from the wire formula by `archived()`.
"""
from pathlib import Path
import csv
import json
import math
import subprocess
import re

here = Path(__file__).resolve().parent
root = here.parent

GENERATED = ("strict", "work", "ranges", "cuda", "vulkan", "cpu", "stagesrtx", "stagesrx", "metal", "rv", "slot", "facts")
ARCHIVED = ("fair", "sweep", "bars")
WORKS = [
    ("sha16", "SHA-256 16K"),
    ("sha64", "SHA-256 64K"),
    ("simon", "SIMON-128 64K"),
    ("blake3", "BLAKE3 64K"),
]
RTX = "prover/cuda-tensorcore/rtx3080.csv"
LINUX = "prover/linux-avx512-vulkan-xdna2/"
RX = LINUX + "rx6750xt.csv"
IGPU = LINUX + "radeon890m.csv"
CPU = LINUX + "zen5-cpu.csv"
# Macro prefix and record. The CUDA record has its own opening and no revision label;
# the three Linux records carry the revision of their wire in a `profile` column.
RECORDS = (("Rtx", RTX), ("Rx", RX), ("Igpu", IGPU), ("Cpu", CPU))
LINUX_RECORDS = ("Rx", "Igpu", "Cpu")
PAIRED = "prover/ablation/results/paired.md"
RV = "apps/rv64im-zkvm/measurements.csv"
RV_NOTES = "apps/rv64im-zkvm/README.md"
RV_GUESTS = (("fibonacci", "Fibonacci"), ("ram_pointer_chase", "RAM pointer chase"), ("chain50", "M50"),
             ("sha256_guest", "SHA-256"))
SLOT = "apps/solana-slot/README.md"
SLOT_CSV = "apps/solana-slot/rtx3080.csv"
OSAKA = "apps/evm-block/"
QWEN = "apps/sglang-tpu-prove/results/qwen4_35b_full.json"
STREAM = "prover/streaming-low-ram/results/sha-262144-spliff.json"
SPARK = "apps/sparkprove-zkml/README.md"
SIGNATURES = "apps/pq-signatures/results/{}-spliff.json"
SIGNATURE_LAYOUTS = (
    ("SlhSmall", "slh-dsa-8"),
    ("SlhLarge", "slh-dsa-64"),
    ("LeanBlake", "leanxmss-blake3"),
    ("LeanSha", "leanxmss-sha256"),
)


def archived_source(path, revision="05ab8b2"):
    """Read an explicitly versioned record when the live guide documents another experiment."""
    return subprocess.check_output(["git", "show", revision + ":" + path], cwd=root, text=True)


def source(path):
    return (root / path).read_text()


def data(path):
    return json.loads(source(path))


passed = 0


def check(test, why):
    """Raise on a failed assertion and count the ones that hold."""
    global passed
    if not test:
        raise ValueError(why)
    passed += 1


def sig(x):
    x = float(x)
    if x == 0:
        return "0"
    y = float(f"{x:.3g}")
    return f"{y:,.{max(0, 2 - math.floor(math.log10(abs(y))))}f}"


def exact(n):
    return f"{int(n):,}"


def rows(a):
    return "".join(" & ".join(map(str, r)) + r"\\" + "\n" for r in a)


def enc_bits(k):
    """Signed width of one entry of Z for B_alpha = 127."""
    return 1 + (127 * k).bit_length()


def receipt(m, k, tau, kappa, rounds):
    """Bytes of a single-stage raw receipt with M = N and R = d = 256."""
    return m * tau * enc_bits(k) // 8 + 4 * k * (512 * kappa + 256 + k) + 72 * rounds + 48


def chen_delta(b):
    return (((math.pi * b) ** (1.0 / b)) * b / (2.0 * math.pi * math.e)) ** (
        1.0 / (2.0 * (b - 1))
    )


def bkz_blocksize(n_sis, q, beta):
    check(0 < beta < q, (n_sis, q, beta))
    log_delta = (math.log(beta) ** 2) / (4.0 * n_sis * math.log(q))
    target = math.exp(log_delta)
    if chen_delta(50) <= target:
        return 50
    lo, hi = 50, 2000
    while chen_delta(hi) > target and hi < 200000:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if chen_delta(mid) <= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def profiles():
    p1, p2 = 2147483137, 2147478017
    qb3, qb4 = 2**64 - 59, p1 * p2
    return [
        ("Padded SIMON (B4)", qb4, 7, 256, 18, 1048576),
        ("SHA 16K", qb4, 7, 256, 18, 1769472),
        ("SIMON 64K", qb4, 7, 256, 18, 2228224),
        ("SHA 64K", qb4, 7, 64, 17, 28311552),
        ("SIMON 64K", qb4, 7, 64, 17, 8912896),
        ("SHA 64K", qb4, 7, 256, 18, 7077888),
        ("SIMON 64K", qb4, 7, 1024, 19, 557056),
        ("SHA 64K", qb4, 7, 1024, 19, 1769472),
        ("SHA 64K ($\\kappa{=}8$)", qb4, 8, 256, 18, 7077888),
        ("SIMON 64K ($\\kappa{=}8$)", qb4, 8, 1024, 19, 557056),
        ("SHA 64K ($\\kappa{=}8$)", qb4, 8, 1024, 19, 1769472),
        ("Shared ($H_{\\rm blk}$)", qb4, 7, 256, 18, 65536),
        ("Shared ($H_{\\rm blk}$)", qb4, 7, 1024, 19, 65536),
        ("Shared ($H_{\\rm blk}$, $\\kappa{=}8$)", qb4, 8, 1024, 19, 65536),
        ("B3-Strict ($M{=}2^{20}$)", qb3, 7, 256, 18, 1048576),
    ]

def profile_rows():
    qb4 = (p1 := 2147483137) * (p2 := 2147478017)
    out = []
    for label, q, kap, k, tau, m in profiles():
        n_sis = kap * 256
        beta0 = math.isqrt(m - 1) + 1
        bproj = math.isqrt(1296 * m - 1) + 1
        bcol = k * 127 * beta0
        bu = 4 * 254 * bcol
        bs = (1 + 2 * k * 127) * bcol
        bu_b = bkz_blocksize(n_sis, q, bu)
        bs_b = bkz_blocksize(n_sis, q, bs)
        cl_u, pq_u = round(0.292 * bu_b), round(0.265 * bu_b)
        cl_s, pq_s = round(0.292 * bs_b), round(0.265 * bs_b)
        req = math.ceil(256 + 2 * math.log2(k) + math.log2(2 * (k + 1)))
        m_cl, m_pq = cl_u - req, pq_u - req

        def sgn(v):
            return f"+{v}" if v >= 0 else f"$-${abs(v)}"

        if q == qb4:
            eu_c = (math.log2(bu / p2) ** 2) / (4.0 * n_sis * math.log2(p1))
            eu_f = (math.log2(bu) ** 2) / (4.0 * n_sis * math.log2(q))
            es_c = (math.log2(bs / p2) ** 2) / (4.0 * n_sis * math.log2(p1))
            es_f = (math.log2(bs) ** 2) / (4.0 * n_sis * math.log2(q))
            exps = f"{eu_c:.5f}/{eu_f:.4f} & {es_c:.5f}/{es_f:.4f}"
        else:
            exps = "-- & --"
        out.append(
            [
                label,
                exact(k),
                tau,
                exact(m),
                exact(beta0),
                exact(bproj),
                f"{math.log2(bu):.2f}/{math.log2(bs):.2f}",
                f"{bu_b}/{cl_u}/{pq_u}",
                f"{bs_b}/{cl_s}/{pq_s}",
                req,
                f"{sgn(m_cl)}/{sgn(m_pq)}",
                exps,
            ]
        )
    return out


def lattice():
    shape, work = [], []
    for i, (spec, cells) in enumerate(zip(profiles(), profile_rows(), strict=True), 1):
        label, q, rank, k, tau, m = spec
        key = "B3" if label.startswith("B3") else "B4"
        name = label.split(" (")[0].replace("B3-Strict", "Prime")
        if label.startswith("Shared") and (k, rank) in ((256, 7), (1024, 8)):
            name += r"$^\ast$"
        row_id = (r"\addlinespace[3pt]" if i in (9, 12, 15) else "") + str(i)
        shape.append([row_id, name, key, rank, *cells[1:6], *cells[6].split("/")])
        work.append([row_id, *cells[7].split("/"), *cells[8].split("/"), cells[9], *cells[10].split("/")])
    return {"strict": rows(shape), "work": rows(work)}


def spread_table():
    out = []
    for (name, path), device in zip(RECORDS, ("RTX 3080", "RX 6750 XT", "890M", "Zen 5"), strict=True):
        for label, k, c, b in pairs(gpu_csv(path)):
            def interval(r):
                low, mid, high = map(float, (r["total_min"], r["total"], r["total_max"]))
                check(0 < low <= mid <= high, (name, label, "trial range"))
                return f"{low:,.2f}--{high:,.2f}"
            out.append([device, label, exact(k), interval(c), interval(b), both(c, b, "bridge_outer"),
                        both(c, b, "attempts_max", lambda n: str(int(float(n)))) if "attempts_max" in c
                        else both(c, b, "attempts", lambda n: str(int(float(n)))) + r"$^\dagger$"])
    return {"ranges": rows(out)}


def gpu_csv(path):
    records = list(csv.DictReader(source(path).splitlines()))
    check(len(records) == 16, (path, "one row per configuration"))
    table = {(r["work"], int(r["K"]), r["arm"]): r for r in records}
    check(len(table) == 16, (path, len(table)))
    return table


def revision(table):
    """Revision of the Linux wire that a record carries, from its `profile` column."""
    (label,) = {r.get("profile", "") for r in table.values()}
    found = re.fullmatch(r"b4-q36-v(\d+)", label)
    check(found, ("unknown wire profile", label))
    return found[1]


def pairs(table):
    """Yield (label, K, spliff row, fastbool row) in the order of the tables."""
    for k in (256, 1024):
        for key, label in WORKS:
            yield label, k, table[key, k, "spliff"], table[key, k, "fastbool"]


def ms(x):
    """A time to four significant figures, the precision of the timing tables."""
    x = float(x)
    return f"{x:,.0f}" if x >= 1000 else f"{x:.1f}" if x >= 100 else f"{x:.2f}"


def both(c, b, key, form=ms):
    return f"{form(c[key])} / {form(b[key])}"


def short(x):
    return f"{float(x):.2f}"


def span(values, digits=1):
    values = list(values)
    return f"{min(values):,.{digits}f}", f"{max(values):,.{digits}f}"


def facts():
    """Every number the prose takes from a measurement record, as TeX macros.

    The text never states one of these numbers literally, so regenerating this
    fragment is all it takes to follow a refreshed record. The qualitative
    statements built on them are asserted here and fail loudly if a record turns.
    """
    table = {name: gpu_csv(path) for name, path in RECORDS}
    out = {}
    wider = wins = ties = overlap = 0
    margins = []
    for name, t in table.items():
        won = [float(c["total"]) < float(b["total"]) for _, _, c, b in pairs(t)]
        check(len(won) == 8, name + ": grid")
        wins += sum(won)
        for _, _, c, b in pairs(t):
            ties += float(c["total"]) == float(b["total"])
            margins.append(100 * (1 - float(c["total"]) / float(b["total"])))
            overlap += max(float(x["total_min"]) for x in (c,b)) <= min(float(x["total_max"]) for x in (c,b))
        out[name + "WallLo"], out[name + "WallHi"] = span(
            (float(c["total"]) for _, _, c, _ in pairs(t)), 2 if name == "Rtx" else 1
        )
        out[name + "LowerLo"], out[name + "LowerHi"] = span(
            100 * (1 - float(c["total"]) / float(b["total"])) for _, _, c, b in pairs(t)
        )
        ratio = {
            (label, k): float(b["bridge_outer"]) / float(c["bridge_outer"]) for label, k, c, b in pairs(t)
        }
        check(min(ratio.values()) > 0, name + ": positive opening times")
        wider += sum(ratio[label, 1024] > ratio[label, 256] for _, label in WORKS)
        out[name + "HopLo"], out[name + "HopHi"] = span(ratio.values(), 2)
        (trials,) = {r["trials"] for r in t.values()}
        (checks,) = {r["verify_n"] for r in t.values()}
        out[name + "Trials"] = trials
        out[name + "VerifyN"] = checks
        lo, hi = ("min_bytes", "max_bytes") if name == "Rtx" else ("bytes_min", "bytes_max")
        check(all(int(r[lo]) <= int(r["bytes"]) <= int(r[hi]) for r in t.values()), (name, "proof length"))
        out[name + "BytesLo"] = exact(min(int(r[lo]) for r in t.values()))
        out[name + "BytesHi"] = exact(max(int(r[hi]) for r in t.values()))
        if int(checks) == 0:
            check(name == "Rtx" and all(not (r["verify"] or r["verify_max"]) for r in t.values())
                  and "verification timings empty" in source("prover/cuda-tensorcore/README.md"), "absent verification sweep")
            out[name + "VerifyLo"] = out[name + "VerifyHi"] = "---"
        else:
            out[name + "VerifyLo"], out[name + "VerifyHi"] = span((float(r["verify"]) for r in t.values()), 2)
    out.update(Wins=str(wins), Ties=str(ties), Losses=str(len(margins)-wins-ties), Overlap=str(overlap))
    out["MarginLo"], out["MarginHi"] = span(margins)
    cpu = table["Cpu"]["sha64", 256, "spliff"]
    out.update(CpuRate=exact(round(float(cpu["records_per_s"]))), CpuShaBytes=exact(cpu["bytes"]))
    cases = len(WORKS) * len(table)
    out["HopWider"], out["HopCases"] = str(wider), str(cases)
    out["Comparisons"] = str(8 * len(table))

    # The CUDA record: commitment parameters, proof size and rate.
    rtx = table["Rtx"]
    check(all((r["b4_rank"], r["q36_rank"], r["q36_degree"], r["q36_modulus"], r["leaf_rank"])
              == ({256: "7", 1024: "8"}[k], "20", "64", str(2**36 - 303), "27") for (_, k, _), r in rtx.items()),
          "RTX 3080: block rank 7 or 8, four rank-20 layers over the 36-bit prime, rank-27 leaves")
    # A strict upper bound, including when the maximum falls on a tenth of a KiB.
    out["KiB"] = f"{(max(int(r['max_bytes']) for r in rtx.values()) * 10 // 1024 + 1) / 10:.1f}"
    out["RtxPeak"] = exact(max(int(r["device_bytes"]) for r in rtx.values()))
    timed = sum(int(r["trials"]) for r in rtx.values())
    notes = " ".join(source("prover/cuda-tensorcore/README.md").split())
    widths = re.search(r"32 → 12 → (\d+) → (\d+) → 3", notes)
    check(widths and widths.groups() in {("8", "6"), ("6", "4")}, "CUDA opening widths")
    out["RtxWidths"] = f"32, 12, {widths[1]}, {widths[2]} and 3"
    platform = re.search(r"(macOS|Linux) readers accepted (?:all )?\d+ fresh proofs", notes)
    check(platform, "CUDA cross-check platform")
    out["RtxReader"] = platform[1]
    controls = re.search(r"accepted (?:all )?(\d+) fresh proofs and (?:all )?(\d+) deterministic warm-ups.*?"
                         r"rejected all ([\d,]+) changes", notes)
    check(controls and int(controls[1]) == timed and int(controls[2]) == len(rtx)
          and number(controls[3]) == (timed + len(rtx)) * 25, "CUDA verification and mutation counts")
    out.update(RtxTimed=controls[1], RtxChecked=str(timed+len(rtx)), RtxMutations=controls[3])
    out["RtxDevice"] = exact(max(int(r["base_device_bytes"]) for r in rtx.values()))
    best = max((r for (work, _, arm), r in rtx.items() if work.startswith("sha") and arm == "spliff"),
               key=lambda r: float(r["records_per_s"]))
    batch = {"sha64": 65536, "sha16": 16384}[best["work"]]
    out.update(BestBatch=exact(batch), BestBytes=exact(best["bytes"]), BestPublic=exact(batch*32))
    check(abs(batch / float(best["total"]) * 1000 - float(best["records_per_s"])) < 0.2, "throughput")
    out["BestMs"] = short(best["total"])
    out["BestK"] = exact(best["K"])
    out["BestRate"] = exact(round(float(best["records_per_s"])))

    # The Linux records: revision, and the sampled mutations their reports count as rejected.
    linux = {name: table[name] for name in LINUX_RECORDS}
    for name, t in linux.items():
        out[name + "Revision"] = revision(t)
        check(all(r.get("rejected", "").isdigit() for r in t.values()), name + ": rejection counts")
    out["CpuThreads"] = {"7": "12", "8": "24"}[out["CpuRevision"]]
    out["MutatedProofs"] = str(sum(len(t) for t in linux.values()))
    out["Mutations"] = exact(sum(int(r["rejected"]) for t in linux.values() for r in t.values()))

    # Proof sizes: within a pair the arms differ by a few hundred bytes, and within a record by a few percent.
    out["ByteGap"] = str(max(abs(int(b["bytes"]) - int(c["bytes"])) for t in table.values() for _, _, c, b in pairs(t)))
    spread = [max(v) / min(v) - 1 for v in ([int(r["bytes"]) for r in t.values()] for t in table.values())]
    out["ByteSpread"] = f"{100 * max(spread):.1f}"

    # Verification sample count and largest individual time.
    every = [float(r["verify"]) for t in table.values() for r in t.values() if int(r["verify_n"])]
    out["VerifyCases"] = str(len(every))
    out["VerifyMax"] = f"{max(float(r['verify_max']) for t in table.values() for r in t.values() if int(r['verify_n'])):.1f}"

    paired = [l.rstrip("\\").split(" & ") for l in metal_paired()["metal"].splitlines()]
    out["MetalSpeedLo"], out["MetalSpeedHi"] = span((float(r[4]) for r in paired), 2)
    metal_sizes = [int(r[2].split(" / ")[0].replace(",", "")) for r in paired]
    out["MetalBytesLo"], out["MetalBytesHi"] = exact(min(metal_sizes)), exact(max(metal_sizes))
    metal_checks = [[float(x) for x in r[5].split(" / ")] for r in paired]
    check(any(c < b for c, b in metal_checks) and any(c > b for c, b in metal_checks),
          "archived Metal verification must favour neither arm consistently")
    out["MetalVerifyLo"], out["MetalVerifyHi"] = span((x for pair in metal_checks for x in pair), 1)

    rv = [l.rstrip("\\").split(" & ") for l in rv_guests()["rv"].splitlines()]

    def cells(*cols):
        return [number(x) for r in rv for c in cols for x in r[c].split("--") if x]

    out["RvBitsLo"], out["RvBitsHi"] = (exact(f(cells(1))) for f in (min, max))
    out["RvWallLo"], out["RvWallHi"] = span(cells(2), 2)
    out["RvMhzLo"], out["RvMhzHi"] = span(cells(3), 2)
    out["RvBytesLo"], out["RvBytesHi"] = (exact(f(cells(7))) for f in (min, max))
    verified = [number(r[9].split(" / ")[0]) for r in rv if r[9] != "---"]
    has_mac = [" / " in r[9] for r in rv]
    check(all(has_mac) or not any(has_mac), "uniform verifier platform coverage")
    out["RvHasMac"] = str(int(all(has_mac)))
    out["RvTimed"] = str(len(verified))
    out["RvVerifyLo"], out["RvVerifyHi"] = span(verified, 2) if verified else ("---", "---")

    slot_rows, slot_facts = slot_captures()
    out.update(slot_facts)
    out.update(osaka())
    out.update(qwen())
    out.update(streaming())
    out.update(rv_controls())
    out.update(spark())
    out.update(signatures())
    check(all(re.fullmatch(r"[A-Za-z]+", name) for name in out), "macro names")
    return {"slot": slot_rows, "facts": "".join(f"\\newcommand{{\\fact{name}}}{{{value}}}\n" for name, value in sorted(out.items()))}


def gpu_facts():
    """The macro values as a dictionary, for checks that reason about them."""
    return dict(re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", facts()["facts"]))


def proof_bytes(c, b):
    return f"{exact(c['bytes'])} / {exact(b['bytes'])}"


def cuda_compact():
    """The CUDA record of the RTX 3080."""
    out = []
    for label, k, c, b in pairs(gpu_csv(RTX)):
        out.append([label, exact(k), proof_bytes(c, b), both(c, b, "total", short), both(c, b, "gpu_bridge_outer", short),
                    both(c, b, "bridge_outer", short), both(c, b, "verify", short) if int(c["verify_n"]) else "---"])
    return {"cuda": rows(out)}


def vulkan_compact():
    """The Linux prover under Vulkan: the RX 6750 XT and the integrated Radeon 890M."""
    out = []
    for (label, k, rc, rb), (_, _, zc, zb) in zip(pairs(gpu_csv(RX)), pairs(gpu_csv(IGPU))):
        out.append([label, exact(k), proof_bytes(rc, rb), both(rc, rb, "total"), both(rc, rb, "bridge_outer"),
                    both(rc, rb, "verify", short), proof_bytes(zc, zb), both(zc, zb, "total"),
                    both(zc, zb, "verify", short)])
    return {"vulkan": rows(out)}


def cpu_compact():
    """The Linux prover on the Zen 5 host alone, with no GPU."""
    out = []
    for label, k, c, b in pairs(gpu_csv(CPU)):
        out.append([label, exact(k), proof_bytes(c, b), both(c, b, "total"), both(c, b, "bridge_outer"),
                    both(c, b, "verify", short)])
    return {"cpu": rows(out)}


def stage_tables():
    """Host stage intervals of both arms, one row per arm."""
    stages = ["trace", "commit", "projection", "gram", "fold", "leaf", "bridge", "outer", "total"]
    out = {}
    for name, path in (("stagesrtx", RTX), ("stagesrx", RX)):
        body = []
        for label, k, c, b in pairs(gpu_csv(path)):
            for arm, r in (("SPLIFF", c), ("FastBool", b)):
                body.append([label, exact(k), arm, *[f"{float(r[s]):,.1f}" for s in stages]])
        out[name] = rows(body)
    return out


def markdown_tables(text, heading):
    """Tables under one heading, as lists of cell rows without the header."""
    start = text.index(heading)
    tail = text[start + len(heading) :]
    stop = re.search(r"^#{1,6} ", tail, re.M)
    tables, current = [], None
    for line in tail[: stop.start() if stop else None].splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if current is None:
                current = []
                tables.append(current)
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                current.append(cells)
        else:
            current = None
    return [t[1:] for t in tables]


def number(cell):
    return float(re.sub(r"[,*`%]", "", cell))


def metal_paired():
    """The archived Apple M2 Max private-witness comparison."""
    body = source(PAIRED)
    lines = [l for l in body.splitlines() if l.startswith("|")][2:]
    out = []
    for line in lines:
        case, b, c, ratio, bb, cb, _, _, bw, cw = [x.strip() for x in line.strip("|").split("|")]
        work, n, k = re.fullmatch(r"(sha256|simon128)-(\d+)-K(\d+)", case).groups()
        check(float(c) < float(b), case)
        out.append(
            [
                f"{'SHA-256' if work == 'sha256' else 'SIMON-128'} {int(n) // 1024}K",
                exact(k),
                f"{exact(cb)} / {exact(bb)}",
                f"{number(c):,.0f} / {number(b):,.0f}",
                f"{float(ratio):.2f}",
                f"{number(cw):.1f} / {number(bw):.1f}",
            ]
        )
    check(len(out) == 6, len(out))
    return {"metal": rows(out)}


def median(values):
    values = sorted(values)
    half = len(values) // 2
    return values[half] if len(values) % 2 else (values[half - 1] + values[half]) / 2


def rv_guests():
    """Million-instruction RV64IM receipts of the CUDA prover: the warm proofs of each guest."""
    samples = [r for r in csv.DictReader(source(RV).splitlines()) if r["job"] == "cuda-warm"]
    check({r["guest"] for r in samples} == {key for key, _ in RV_GUESTS}, "RV64IM guests")
    stages = ("execute_ms", "setup_ms", "pack_ms", "commit_ms", "projection_gram_ms", "logup_ms",
              "leaf_ms", "transpose_ms", "opening_ms", "finish_ms")
    out = []
    for key, label in RV_GUESTS:
        warm = [r for r in samples if r["guest"] == key]
        check(len(warm) == 7 and {r["retired"] for r in warm} == {"1048576"}, ("seven warm proofs of 1,048,576 instructions", key))
        (checks,) = {int(r["verification_samples"]) for r in warm}
        check({int(r["sample"]) for r in warm} == set(range(1, 8))
              and (checks > 0 or (all(not r["verify_median_ms"] for r in warm) and "verification timings empty" in source(RV_NOTES))), (key, "RV sample indices and checks"))
        (bits,) = {r["bits_per_cycle"] for r in warm}
        wall = median(float(r["wall_ms"]) for r in warm)
        sizes = [int(r["bytes"]) for r in warm]
        middle = {s: median(float(r[s]) for r in warm) for s in stages}
        check(middle["opening_ms"] == max(middle.values()), ("the opening is the largest stage", key))
        if label == "M50":
            check(round(100 * int(warm[0]["m"]) / 1048576) == 50, "M50 instruction mix")
        verify = short(median(float(r["verify_median_ms"]) for r in warm)) if checks else "---"
        if "mac_verify_ms" in warm[0]:
            check(checks == 5, "Windows checks per file")
            verify += " / " + short(median(float(r["mac_verify_ms"]) for r in warm))
        out.append([label, f"{float(bits):g}", short(wall), short(1048576 / (1000 * wall)),
                    short(min(float(r["wall_ms"]) for r in warm)), short(middle["opening_ms"]),
                    exact(median(sizes)), f"{exact(min(sizes))}--{exact(max(sizes))}",
                    sum(int(r["attempts"]) for r in warm),
                    verify])
    return {"rv": rows(out)}


def rv_controls():
    """Receipts accepted and mutations rejected in the RV64IM sweep, as its notes count them."""
    text = " ".join(source(RV_NOTES).split())
    found = re.search(r"accepted all (\d+) CUDA receipts with matching transcripts.*?"
                      r"rejected all ([\d,]+) changes", text)
    check(found, "RV64IM: receipts accepted and mutations rejected")
    samples = [r for r in csv.DictReader(source(RV).splitlines())]
    check(int(found[1]) == len(samples) == len({r["transcript"] for r in samples}) == 32
          and number(found[2]) == 25 * len(samples), "RV64IM: accepted receipts and mutations")
    return {"RvReceipts": found[1], "RvMutations": found[2]}


def slot_report():
    """A change of the default prover does not change the format of earlier trial files."""
    if source(SLOT_CSV) == archived_source(SLOT_CSV, "3bcd137"):
        return archived_source(SLOT, "3bcd137")
    return source(SLOT)


def slot_captures():
    """Use capture order, since the CUDA sweep ran the two slots in reverse."""
    text = slot_report()
    header = re.search(r"^\| Metric \| (\d+) \| (\d+) \|", text, re.M)
    wire = re.search(r"^\*\*SLDGR v(\d+) ", text, re.M)
    check(header and wire and wire[1] in ("9", "10"), "SLDGR capture labels")
    observed = {r[0]: r[1:] for r in markdown_tables(text, "## Observed execution")[0]}
    report = markdown_tables(text, "### RTX 3080 measurements")
    if wire[1] == "9":
        summary = {r[0]: [r[2], *r[4:]] for r in report[0]}
        stages = {r[0]: r[5] for r in report[1]}
    trials = list(csv.DictReader(source(SLOT_CSV).splitlines()))
    check({r["slot"] for r in trials} == set(header.groups()) and len(trials) == 10
          and len({r["proof_sha256"] for r in trials}) == 10, "two independent five-proof slot runs")
    facts = {"SlotWire": wire[1]}
    out = []
    for i, slot in enumerate(header.groups()):
        run = [r for r in trials if r["slot"] == slot]
        check(sorted(int(r["trial"]) for r in run) == list(range(1, 6)), ("slot trial numbers", slot))
        check(all(r["verified"] == "signed_ledger_bls_and_packed_rows" and r["header_bytes"] == "193"
                  and r["same_slot_finality"] == str(i == 1) for r in run), ("slot verification", slot))
        check(all(0 < float(r["prove_ms"]) / 2 < float(r["opening_ms"]) < float(r["prove_ms"])
                  <= float(r["with_write_ms"]) for r in run), ("opening exceeds half of proving", slot))

        def middle(key):
            return f"{median(float(r[key]) for r in run):,.3f}"

        sizes = [int(r["proof_bytes"]) for r in run]
        prove, write, verify, opening = map(middle, ("prove_ms", "with_write_ms", "verify_ms", "opening_ms"))
        size = exact(median(sizes))
        if wire[1] == "9":
            check(summary[slot] == [prove, write, verify, size, f"{exact(min(sizes))}–{exact(max(sizes))}"]
                  and stages[slot] == opening, ("slot CSV and report", slot))
        else:
            # Match the primary trial columns even when the comparison columns move.
            matches = [s for s in text.splitlines() if s.startswith("| " + slot + " |")]
            check(all(any(val in r for r in matches) for val in (prove, write, verify, size, opening)),
                  ("slot CSV medians absent from v10 report", slot))
        row = [slot, observed["Transactions"][i], observed["Fetched instructions"][i], size, prove, opening, write, verify]
        out.append(row)
        for name, value in zip(("Slot", "SlotTx", "SlotInstr", "SlotBytes", "SlotProve"), row):
            facts[name + "AB"[i]] = value
    return rows(out), facts


def osaka():
    """Check the lengths of the distributed files against both block reports."""
    text = source(OSAKA + "README.md")
    (proofs,) = markdown_tables(text, "## Standalone proofs")
    (records,) = markdown_tables(text, "## Recorded blocks")
    check("standalone verifier" in text and "version 6" in text and "96-byte statement" in text, "Osaka v6")
    out = {}
    check(len(proofs) == len(records) == 2, "two Osaka blocks")
    for tag, proof, record in zip("AB", proofs, records):
        block, blocks, rounds, size = proof
        check(record[0] == block, ("Osaka verifier", block))
        check(rounds == f"16 + {(int(number(blocks)) - 1).bit_length()}", ("block rounds", block))
        stem = root / OSAKA / "proofs" / block
        check(stem.with_suffix(".pub").stat().st_size == 96
              and stem.with_suffix(".spliff").stat().st_size == number(size), ("Osaka files", block))
        for name, value in (("Block", exact(block)), ("Tx", record[2]), ("Blocks", blocks),
                            ("Bytes", size)):
            out["Evm" + name + tag] = value
    return out


def spark():
    """Match native and single-thread Wasm checks on the same two packets."""
    text = archived_source(SPARK)
    (native,) = markdown_tables(text, "### Native results")
    (wasm,) = markdown_tables(text, "### Single-threaded WebAssembly verifier")
    check([r[0] for r in native] == [r[0] for r in wasm] == ["`61-4`", "`8-1`"], "SparkProve packets")
    counts = re.search(r"skipped ([\d,]+) of ([\d,]+) activation rings on `61-4` and ([\d,]+) of ([\d,]+) on `8-1`", text)
    check(counts and all(0 < number(counts[i]) < number(counts[i+1]) for i in (1, 3)), "activation skips")
    out = dict(zip(("SparkLongSkipped", "SparkLongRings", "SparkShortSkipped", "SparkShortRings"), counts.groups()))
    for tag, cpu, web in zip(("Long", "Short"), native, wasm):
        check(cpu[-1] == web[-1] and 0 < float(web[2]), ("SparkProve bytes and wall median", tag))
        for name, value in (("Bytes", cpu[-1]), ("Prove", cpu[3]), ("Verify", cpu[4]), ("Wasm", web[2])):
            out["Spark" + tag + name] = value
    return out


def qwen():
    """Keep private checkpoint checks separate from the public two-layer fixture."""
    r = data(QWEN)
    fold, routing = r["private_reduction"], r["routing"]
    check(r["repo"] == "Qwen/Qwen4-35B-A3B" and r["layers"] == 40 and r["format"] == "Q4TEXT02"
          and r["status"] == "private_reductions_only" and not r["public_inference_verified"]
          and r["proof"] is None and r["proof_bytes"] is None, "checkpoint scope")
    check(r["modes_equal"] and r["private_activation_commitment"]["unselected_zero"]
          and routing["unselected_percent"] == 100 * routing["unselected"] / routing["blocks"], "expert routing")
    check(fold["blocks"] == r["offline"]["blocks"] + r["private_activation_commitment"]["blocks"]
          and fold["bitness"]["padded_bits"] == 65536 * fold["blocks"] and fold["image_matched"]
          and fold["roots_checked"] == 2 and fold["endpoints_replayed"], "shared-block private fold")
    packet = r["two_layer_fixture"]["repeat"]
    wasm = packet["wasm_single_core"]
    check(packet["standalone_verified"] and packet["layers"] == wasm["layers"] == 2 and wasm["samples"] == 31
          and packet["proof_bytes"] == wasm["proof_bytes"] and all(packet[key]["false_accepts"] == 0
          and packet[key]["probes"] == 25 for key in ("native_tamper", "wasm_tamper")), "two-layer fixture")
    return {"QwenBlocks": exact(fold["blocks"]), "QwenSkip": str(routing["unselected_percent"]),
            "QwenBytes": exact(packet["proof_bytes"]), "QwenWasm": short(wasm["median_ms"])}


def full_proof(r, name):
    """One Metal trial. Proving includes process startup, verification uses the checker timer."""
    check(r["format"] == "SPLF" and r["trace_scratch_bytes"] == r["public_replay"] == 0,
          ("diskless, zero-replay proof", name))
    check(r["false_accepts"] == 0 and r["tampers_rejected"] == r["tampers_tried"] == 25, ("probes", name))
    check(r["prove_wall_ms"] >= r["prove_ms"] >= r["outer_cap_ms"] > r["prove_wall_ms"] / 2,
          ("outer opening takes over half the wall time", name))
    return {"Bytes": exact(r["disk_bytes"]), "Prove": f"{r['prove_wall_ms'] / 1000:,.3f}",
            "Verify": f"{r['verify_ms']:,.1f}", "Rss": f"{r['prove_peak_rss_bytes'] / 2**20:,.1f}"}


def streaming():
    r = data(STREAM)
    check(r["leaves"] == 262144 and r["public_bytes"] == 32 and r["metal"], "SHA forest")
    out = full_proof(r, STREAM)
    out["Outer"] = f"{r['outer_cap_ms'] / 1000:.3f}"
    return {"Stream" + key: value for key, value in out.items()}


def signatures():
    out = {}
    for tag, name in SIGNATURE_LAYOUTS:
        r = data(SIGNATURES.format(name))
        check(r["workload"] == name and r["trace_generations"] == 7, ("seven single-side traversals", name))
        out.update({"Sig" + tag + key: value for key, value in full_proof(r, name).items()})
    return out


def archived():
    """Recompute every receipt size in the archived front-end tables."""
    shape = {"SHA": 27648, "SIMON": 8704}
    fair = [l.rstrip("\\").split(" & ") for l in (here / "data/fair.tex").read_text().splitlines()]
    for work, epochs, arm, _, _, _, size, ratio in fair:
        instances = 16384 if work == "SHA" else 65536
        m = instances * shape[work] // 256
        rounds = (m - 1).bit_length()
        one = receipt(m, 256, 18, 7, rounds)
        e = int(epochs)
        if arm == "C":
            want = e * (one - 72 * rounds - 48) + 72 * (rounds + (e - 1).bit_length()) + 48
        else:
            want = e * (one - (4 * 256**2 + 48 - 6144 - 8 * 72))
        check(int(size.replace(",", "")) == want, ("fair", work, epochs, arm, want))
        check(sig(want / (e * m * 32)) == ratio, ("fair ratio", work, epochs, arm))
    sweep = [l.rstrip("\\").split(" & ") for l in (here / "data/sweep.tex").read_text().splitlines()]
    ratios = {}
    for work, k, *_, size, ratio, _ in sweep:
        k = int(k.replace(",", ""))
        m = 65536 * shape[work] // k
        want = receipt(m, k, {64: 17, 256: 18, 1024: 19}[k], 7, (m - 1).bit_length())
        check(int(size.replace(",", "")) == want, ("sweep", work, k, want))
        check(sig(want / (m * k // 8)) == ratio, ("sweep ratio", work, k))
        ratios[work, k] = ratio
    bars = (here / "data/bars.tex").read_text()
    for i, k in enumerate((64, 256, 1024)):
        k_tex = exact(k).replace(',', '{,}')
        line = rf"\compbar{{{i}}}{{{k_tex}}}{{{ratios['SHA', k]}}}{{{ratios['SIMON', k]}}}"
        check(line in bars, line)
    medians = {(w, a): p.split(" [")[0] for w, e, a, _, p, *_ in fair if e == "1"}
    for work in shape:
        for arm in "BC":
            check(rf"{{{work} {arm}}}" in bars and f"{{{medians[work, arm]}}}" in bars, (work, arm))
    return {name: (here / "data" / (name + ".tex")).read_text() for name in ARCHIVED}


def repo_records():
    """Verify immutable repository operator and hardware manifests."""
    cert = data("prover/circuit-certificate/manifest.json")
    check({"sha256", "simon", "blake3", "rv64im"} <= cert.keys(), "circuit-certificate/manifest.json")


def render():
    result = archived()
    for part in (lattice, spread_table, cuda_compact, vulkan_compact, cpu_compact, stage_tables, metal_paired, rv_guests,
                 facts):
        result.update(part())
    repo_records()
    check(set(result) == set(GENERATED) | set(ARCHIVED), sorted(result))
    return result


def plain_abstract(main, facts):
    """The deposit uses the exact abstract with the paper's notation rendered as text."""
    body = main.split(r"\textbf{\color{sea}Abstract}\enspace", 1)[1].split(r"\end{list}", 1)[0].strip()
    body = re.sub(r"\\fact([A-Za-z]+)(?:\{\})?", lambda m: facts[m[1]], body)
    body = body.replace(r"$\Ro$", "R_36").replace("$K$", "K").replace("$K+1$", "K+1")
    body = body.replace(r"\%", "%").replace("~", " ").replace(r"\,", " ")
    check(not re.search(r"[\\{}$]|\n\s*\n", body), "untranslated TeX or multiple paragraphs in deposit abstract")
    return " ".join(body.split())


def description(abstract, values):
    from html import escape
    return (
        "<p><strong>SPLIFF v0.2.0, 29 December 2026</strong></p>"
        f"<p>{escape(abstract)}</p>"
        "<p>The four Lean roots at 05ab8b2 contain 8,597 kernel-checked theorem constants, including "
        "generated and private declarations. Table 6 lists the scope of each result. "
        "A separate supplement at a84755e checks shared-block extraction and a public-coin PM60 model. We describe both the dual-CRT cascade "
        "and the single-ring SPLIFF-PM60 design.</p>"
        f"<p>Recorded Osaka proofs occupy {values['EvmBytesA']} and {values['EvmBytesB']} bytes. "
        f"The shorter SparkProve example has a WebAssembly verification median of {values['SparkShortWasm']} ms. "
        f"The Qwen4 replay covers {values['QwenBlocks']} blocks in a {values['QwenBytes']}-byte proof.</p>"
        "<p>Predominantly AI-generated work directed by Ember Arlynx. "
        "Code and data are available at <code>https://github.com/emberian/spliff</code>.</p>"
    )


if __name__ == "__main__":
    result = render()
    (here / "data").mkdir(exist_ok=True)
    for name in GENERATED:
        (here / "data" / (name + ".tex")).write_text(result[name])
    values = dict(re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", result["facts"]))
    deposit = here / "deposit" / "hexagon.json"
    metadata = json.loads(deposit.read_text())
    metadata["abstract"] = plain_abstract((here / "main.tex").read_text(), values)
    deposit.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    zenodo = here / "deposit" / "meta.json"
    record = json.loads(zenodo.read_text())
    record["metadata"]["description"] = description(metadata["abstract"], values)
    zenodo.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    stale = {p.stem for p in (here / "data").glob("*.tex")} - set(result)
    check(not stale, ("unreferenced fragments in data/", sorted(stale)))
    print(f"{len(GENERATED)} fragments regenerated, {len(ARCHIVED)} archived fragments recomputed.")
