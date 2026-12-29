"""Maintain paper/data/ fragments and verify repository-local measurement records.

Run with `PYTHONDONTWRITEBYTECODE=1 python3 -B measurements.py` from `paper/`.

Three kinds of fragment live in `data/`:

* computed (`strict`): derived here from the parameter formulas alone;
* recorded (`cuda`, `vulkan`, `cpu`, `stagesrtx`, `stagesrx`, `metal`, `rv`, `slot`, `facts`):
  regenerated from CSV files, README tables and result files elsewhere in the repository;
* archived (`fair`, `sweep`, `bars`): front-end measurements whose harness has
  been retired from the tree. They are kept verbatim and every byte count in
  them is recomputed from the wire formula by `archived()`.
"""
from pathlib import Path
import csv
import json
import math
import re

here = Path(__file__).resolve().parent
root = here.parent

GENERATED = ("strict", "cuda", "vulkan", "cpu", "stagesrtx", "stagesrx", "metal", "rv", "slot", "facts")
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
SPARK = "apps/sparkprove-zkml/README.md"
SIGNATURES = "apps/pq-signatures/results/{}-spliff.json"
SIGNATURE_LAYOUTS = (
    ("SlhSmall", "slh-dsa-8"),
    ("SlhLarge", "slh-dsa-64"),
    ("LeanBlake", "leanxmss-blake3"),
    ("LeanSha", "leanxmss-sha256"),
)
# The layouts for which the text reports a full-batch proof. A record that appears or
# disappears changes what Section 8.1 may say, so `signatures()` fails until both agree.
SIGNATURES_PROVED = ("slh-dsa-8", "slh-dsa-64")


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


def lattice():
    p1, p2 = 2147483137, 2147478017
    qb3, qb4 = 2**64 - 59, p1 * p2
    specs = [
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
    out = []
    for label, q, kap, k, tau, m in specs:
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
    return {"strict": rows(out)}


def gpu_csv(path):
    table = {(r["work"], int(r["K"]), r["arm"]): r for r in csv.DictReader(source(path).splitlines())}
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
    wider = 0
    for name, t in table.items():
        won = [float(c["total"]) < float(b["total"]) for _, _, c, b in pairs(t)]
        check(all(won) and len(won) == 8, name + ": SPLIFF must have the lower median in all eight pairs")
        out[name + "WallLo"], out[name + "WallHi"] = span((float(c["total"]) for _, _, c, _ in pairs(t)), 0)
        out[name + "LowerLo"], out[name + "LowerHi"] = span(
            100 * (1 - float(c["total"]) / float(b["total"])) for _, _, c, b in pairs(t)
        )
        ratio = {
            (label, k): float(b["bridge_outer"]) / float(c["bridge_outer"]) for label, k, c, b in pairs(t)
        }
        check(min(ratio.values()) > 1, name + ": the baseline's bridge and outer interval must be the longer one in every pair")
        wider += sum(ratio[label, 1024] > ratio[label, 256] for _, label in WORKS)
        out[name + "HopLo"], out[name + "HopHi"] = span(ratio.values(), 2)
        for label, k, c, b in pairs(t):
            if k == 1024:
                check(float(c["leaf"]) < float(b["leaf"]), (name, label, "leaf ordering at K=1024"))
                if "64K" in label:
                    check(float(c["gram"]) > float(b["gram"]), (name, label, "Gram ordering at K=1024"))
        (trials,) = {r["trials"] for r in t.values()}
        (checks,) = {r["verify_n"] for r in t.values()}
        out[name + "Trials"] = trials
        out[name + "VerifyN"] = checks
        sizes = [int(r["bytes"]) for r in t.values()]
        out[name + "BytesLo"], out[name + "BytesHi"] = exact(min(sizes)), exact(max(sizes))
        out[name + "VerifyLo"], out[name + "VerifyHi"] = span((float(r["verify"]) for r in t.values()), 1)
    # The gap at the first outer hop exists in every pair; the text counts where it is wider at the higher arity.
    cases = len(WORKS) * len(table)
    out["HopWider"], out["HopCases"] = str(wider), str(cases)
    out["Comparisons"] = str(8 * len(table))

    # The CUDA record: commitment parameters, proof size and rate.
    rtx = table["Rtx"]
    check(all((r["b4_rank"], r["q36_rank"], r["q36_degree"], r["q36_modulus"], r["leaf_rank"])
              == ({256: "7", 1024: "8"}[k], "20", "64", str(2**36 - 303), "27") for (_, k, _), r in rtx.items()),
          "RTX 3080: block rank 7 or 8, four rank-20 layers over the 36-bit prime, rank-27 leaves")
    out["KiB"] = f"{math.ceil(max(int(r['max_bytes']) for r in rtx.values()) / 1024 * 10) / 10:.1f}"
    out["RtxDevice"] = exact(max(int(r["base_device_bytes"]) for r in rtx.values()))
    best = max((r for (work, _, arm), r in rtx.items() if work.startswith("sha") and arm == "spliff"),
               key=lambda r: float(r["records_per_s"]))
    check(best["work"] == "sha64", "the text names the 65,536-instance batch as the fastest SHA-256 case")
    check(abs(65536 / float(best["total"]) * 1000 - float(best["records_per_s"])) < 2000, "throughput")
    out["BestMs"] = f"{float(best['total']):.1f}"
    out["BestK"] = exact(best["K"])
    out["BestRate"] = exact(round(float(best["records_per_s"])))

    # The Linux records: revision, and the sampled mutations their reports count as rejected.
    linux = {name: table[name] for name in LINUX_RECORDS}
    for name, t in linux.items():
        out[name + "Revision"] = revision(t)
        check(all(r.get("rejected", "").isdigit() for r in t.values()), name + ": rejection counts")
    out["MutatedProofs"] = str(sum(len(t) for t in linux.values()))
    out["Mutations"] = exact(sum(int(r["rejected"]) for t in linux.values() for r in t.values()))

    # Proof sizes: within a pair the arms differ by a few hundred bytes, and within a record by a few percent.
    out["ByteGap"] = str(max(abs(int(b["bytes"]) - int(c["bytes"])) for t in table.values() for _, _, c, b in pairs(t)))
    spread = [max(v) / min(v) - 1 for v in ([int(r["bytes"]) for r in t.values()] for t in table.values())]
    out["ByteSpread"] = f"{100 * max(spread):.1f}"

    # Verification: the text counts the medians under 10 ms and claims no bound.
    every = [float(r["verify"]) for t in table.values() for r in t.values()]
    out["VerifyUnder"], out["VerifyCases"] = str(sum(v < 10 for v in every)), str(len(every))
    out["VerifyMax"] = f"{max(float(r['verify_max']) for t in table.values() for r in t.values()):.1f}"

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
    out["RvVerifyLo"], out["RvVerifyHi"] = span(cells(8, 9), 1)

    slot = [l.rstrip("\\").split(" & ") for l in slot_captures()["slot"].splitlines()]
    for tag, row in zip("AB", slot):
        fields = ("Slot", "SlotTx", "SlotInstr", "SlotBytes", "SlotProve", "SlotOpen", None, "SlotVerify")
        for field, value in zip(fields, row):
            if field:
                out[field + tag] = value
    out.update(slot_controls())
    out.update(rv_controls())
    out.update(spark())
    out.update(signatures())
    check(all(re.fullmatch(r"[A-Za-z]+", name) for name in out), "macro names")
    return {"facts": "".join(f"\\newcommand{{\\fact{name}}}{{{value}}}\n" for name, value in sorted(out.items()))}


def gpu_facts():
    """The macro values as a dictionary, for checks that reason about them."""
    return dict(re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", facts()["facts"]))


def proof_bytes(c, b):
    return f"{exact(c['bytes'])} / {exact(b['bytes'])}"


def cuda_compact():
    """The CUDA record of the RTX 3080."""
    out = []
    for label, k, c, b in pairs(gpu_csv(RTX)):
        out.append([label, exact(k), proof_bytes(c, b), both(c, b, "total"), both(c, b, "gpu_bridge_outer"),
                    both(c, b, "bridge_outer"), both(c, b, "verify", short)])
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
    stages = ("execute_ms", "setup_ms", "pack_ms", "commit_ms", "projection_gram_ms", "logup_ms", "opening_ms")
    out = []
    for key, label in RV_GUESTS:
        warm = [r for r in samples if r["guest"] == key]
        check(len(warm) == 7 and {r["retired"] for r in warm} == {"1048576"}, ("seven warm proofs of 1,048,576 instructions", key))
        (bits,) = {r["bits_per_cycle"] for r in warm}
        wall = median(float(r["wall_ms"]) for r in warm)
        sizes = [int(r["bytes"]) for r in warm]
        middle = {s: median(float(r[s]) for r in warm) for s in stages}
        check(middle["opening_ms"] == max(middle.values()), ("the opening is the largest stage", key))
        if label == "M50":
            check(round(100 * int(warm[0]["m"]) / 1048576) == 50, "M50 instruction mix")
        out.append([label, f"{float(bits):g}", short(wall), short(1048576 / (1000 * wall)),
                    short(min(float(r["wall_ms"]) for r in warm)), short(middle["opening_ms"]),
                    exact(median(sizes)), f"{exact(min(sizes))}--{exact(max(sizes))}",
                    f"{median(float(r['verify_median_ms']) for r in warm):.1f}",
                    f"{median(float(r['mac_verify_ms']) for r in warm):.1f}"])
    return {"rv": rows(out)}


def rv_controls():
    """Receipts accepted and mutations rejected in the RV64IM sweep, as its notes count them."""
    text = " ".join(source(RV_NOTES).split())
    found = re.search(r"accepted all (\d+) CUDA receipts with matching transcripts\. \[The mutation suite\]\([^)]*\) "
                      r"rejected all ([\d,]+) changes across those receipts", text)
    check(found, "RV64IM: receipts accepted and mutations rejected")
    samples = [r for r in csv.DictReader(source(RV).splitlines())]
    check(int(found[1]) == len(samples), "RV64IM: one accepted receipt per recorded proof")
    return {"RvReceipts": found[1], "RvMutations": found[2]}


def slot_tables():
    text = source(SLOT)
    (observed,) = markdown_tables(text, "## Observed execution")[:1]
    # The measured version of the wire is the newest one whose section records sizes with
    # rejection controls and timings; a newer section with sizes alone gives the current sizes.
    wire = re.search(r"^\*\*SLDGR v(\d+) ", text, re.M)
    headings = list(re.finditer(r"^#{3,4} (?:Historical v|V)ersion (\d+) measurements$", text, re.M))
    full = [(h, markdown_tables(text, h[0])) for h in headings]
    heading, (sizes, times) = next((h, t) for h, t in full if len(t) == 2)
    check(wire and int(heading[1]) <= int(wire[1]), "Solana: measured and current wire versions")
    versions = {"SlotMeasured": heading[1], "SlotWire": wire[1]}
    newer = [t[0] for h, t in full if int(h[1]) > int(heading[1]) and len(t) == 1]
    check(len(newer) <= 1, "Solana: one size-only section at most")
    if newer:
        # Rows are per slot and terminal-column count; the default profile is listed first.
        first = newer[0][:2]
        check([r[0] for r in first] == [r[0] for r in sizes], "Solana: slots of the newer size table")
        versions.update({"SlotWireBytesA": first[0][-1], "SlotWireBytesB": first[1][-1]})
    return {r[0]: r[1:] for r in observed}, sizes, times, versions


def slot_captures():
    seen, sizes, times, _ = slot_tables()
    out = []
    for i, (size, time) in enumerate(zip(sizes, times)):
        check(size[0] == time[0], (size[0], time[0]))
        check(number(time[1]) / 2 < number(time[2]) < number(time[1]), ("the opening is the larger part of proving", size[0]))
        out.append(
            [
                size[0],
                seen["Transactions"][i],
                seen["Fetched instructions"][i],
                size[1],
                short(number(time[1])),
                short(number(time[2])),
                f"{number(time[3]):,.0f}",
                f"{number(time[4]):,.0f}",
            ]
        )
    check(len(out) == 2, len(out))
    return {"slot": rows(out)}


def slot_controls():
    """Rejection controls of the two slot proofs: every control rejected, no malformed file accepted."""
    _, sizes, _, versions = slot_tables()
    counts = set()
    for _, _, first, second, malformed in sizes:
        (a, b), (c, d), (e, f) = (map(int, x.split("/")) for x in (first, second, malformed))
        check(a == b and c == d and e == 0, ("slot controls", first, second, malformed))
        counts.add((b + d, f))
    ((controls, files),) = counts
    return {"SlotControls": str(controls), "SlotMalformed": str(files), **versions}


def spark():
    """SparkProve: the matched 61-token, four-step case and the range over both benchmark suites."""
    text = source(SPARK)
    (bench,) = markdown_tables(text, "### Matched benchmark (`bench` & `accepted-proof`)")
    (scaling,) = markdown_tables(text, "### Top-one MoE scaling (`moe-scaling`)")
    (row,) = [r for r in bench if r[0].startswith("`61/4`")]
    skipped, rings, percent = re.fullmatch(r"`([\d,]+) / ([\d,]+)` \(`([\d.]+)%`\)", row[3]).groups()
    share = 100 * number(skipped) / number(rings)
    check(abs(share - float(percent)) < 0.001, "SparkProve skipped share")
    sizes = [int(number(r[-1])) for r in bench + scaling]
    check(len(sizes) == 7, "SparkProve: seven recorded runs")
    routed = [float(re.search(r"\(\*{0,2}`([\d.]+)%`\*{0,2}\)", r[4]).group(1)) for r in scaling]
    check([r[0] for r in scaling] == ["4", "8", "16"] and routed == sorted(routed), "SparkProve expert scaling")
    seven = re.search(r"Seven fresh standalone `verify` launches on the `([\d,]+)`-byte `61/4` proof accepted with a "
                      r"median internal `cpu_wall_ms` of \*\*([\d.]+) ms\*\* and a range of \*\*([\d.]+)\u2013([\d.]+) ms\*\*", text)
    public = re.search(r"public-schedule run skipped `([\d,]+) / ([\d,]+)` online activation rings \(`([\d.]+)%`\)", text)
    later = re.search(r"an accepted \*\*([\d,]+)-byte\*\* proof in \*\*([\d,.]+) ms\*\* \(`([\d.]+) ms` standalone CPU verification\)", text)
    check(seven and public and later, "SparkProve prose records")
    check(seven[1] == row[-1].strip("*") and public[2] == rings, "SparkProve records describe one case")
    check(number(public[1]) < number(skipped), "the public schedule must skip fewer rings than the data-dependent one")
    return {
        "SparkBytes": exact(number(row[-1])),
        "SparkBytesLo": exact(min(sizes)),
        "SparkBytesHi": exact(max(sizes)),
        "SparkSkipped": skipped,
        "SparkRings": rings,
        "SparkShare": f"{share:.1f}",
        "SparkRoutedLo": f"{min(routed):g}",
        "SparkRoutedHi": f"{max(routed):g}",
        "SparkProve": f"{number(row[5]):,.0f}",
        "SparkVerify": f"{float(seven[2]):.1f}",
        "SparkVerifyLo": f"{float(seven[3]):.1f}",
        "SparkVerifyHi": f"{float(seven[4]):.1f}",
        "SparkPublicSkipped": public[1],
        "SparkPublicShare": f"{float(public[3]):.1f}",
        "SparkPublicBytes": later[1],
        "SparkPublicProve": f"{number(later[2]):,.0f}",
    }


def signatures():
    """Full-batch signature proofs: one file-to-file trial per layout, with its mutation probes."""
    out, loads, probes, proved = {}, [], set(), []
    for tag, name in SIGNATURE_LAYOUTS:
        path = root / SIGNATURES.format(name)
        if not path.is_file():
            continue
        r = json.loads(path.read_text())
        proved.append(name)
        check(r["format"] == "SPLF" and r["workload"] == name, ("signature record", name))
        check(r["trace_scratch_bytes"] == 0 and r["public_replay"] == 0 and r["trace_generations"] == 1,
              ("one trace generation, no scratch file and no replay", name))
        check(r["false_accepts"] == 0 and r["tampers_rejected"] == r["tampers_tried"] > 0, ("probes", name))
        out["Sig" + tag + "Bytes"] = exact(r["disk_bytes"])
        out["Sig" + tag + "Prove"] = f"{r['prove_ms'] / 1000:,.0f}"
        out["Sig" + tag + "Verify"] = f"{r['verify_ms'] / 1000:.2f}"
        out["Sig" + tag + "Rss"] = f"{r['prove_peak_rss_bytes'] / 2**30:.2f}"
        loads.append(r["load_average_at_start"])
        probes.add(r["tampers_tried"])
    check(tuple(proved) == SIGNATURES_PROVED,
          ("full-batch signature records differ from the layouts Section 8.1 reports", proved))
    (tried,) = probes
    out["SigProbes"] = str(tried)
    out["SigLoad"] = str(math.floor(min(loads)))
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
        line = rf"\compbar{{{i}}}{{{exact(k)}}}{{{ratios['SHA', k]}}}{{{ratios['SIMON', k]}}}"
        check(line in bars, line)
    medians = {(w, a): p.split(" [")[0] for w, e, a, _, p, *_ in fair if e == "1"}
    for work in shape:
        for arm in "BC":
            check(rf"{{{work} {arm}}}" in bars and f"{{{medians[work, arm]}}}" in bars, (work, arm))
    return {name: (here / "data" / (name + ".tex")).read_text() for name in ARCHIVED}


def repo_records():
    """Verify immutable repository operator and hardware manifests."""
    cert = data("prover/circuit-certificate/manifest.json")
    check("sha256" in cert and "simon" in cert, "circuit-certificate/manifest.json")


def render():
    result = archived()
    for part in (lattice, cuda_compact, vulkan_compact, cpu_compact, stage_tables, metal_paired, rv_guests,
                 slot_captures, facts):
        result.update(part())
    repo_records()
    check(set(result) == set(GENERATED) | set(ARCHIVED), sorted(result))
    return result


if __name__ == "__main__":
    result = render()
    (here / "data").mkdir(exist_ok=True)
    for name in GENERATED:
        (here / "data" / (name + ".tex")).write_text(result[name])
    # The deposit abstract quotes three measured values of main.tex; keep them current.
    values = dict(re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", result["facts"]))
    deposit = here / "deposit" / "hexagon.json"
    text, count = re.subn(
        r"it proves [\d,]+ SHA-256 compressions per second in proofs under [\d.]+ KiB, and on four devices it is "
        r"faster at the median than a FastBool-style sumcheck in all \d+ configurations\.",
        f"it proves {values['BestRate']} SHA-256 compressions per second in proofs under {values['KiB']} KiB, and on "
        f"four devices it is faster at the median than a FastBool-style sumcheck in all {values['Comparisons']} "
        "configurations.",
        deposit.read_text(),
    )
    check(count == 1, "the deposit abstract no longer ends with the measured sentence of main.tex")
    deposit.write_text(text)
    stale = {p.stem for p in (here / "data").glob("*.tex")} - set(result)
    check(not stale, ("unreferenced fragments in data/", sorted(stale)))
    print(f"{len(GENERATED)} fragments regenerated, {len(ARCHIVED)} archived fragments recomputed.")
