"""Maintain paper/data/ fragments and verify repository-local measurement records.

Run with `PYTHONDONTWRITEBYTECODE=1 python3 -B measurements.py` from `paper/`.

Three kinds of fragment live in `data/`:

* computed (`strict`): derived here from the parameter formulas alone;
* recorded (`cuda`, `vulkan`, `stagesrtx`, `stagesrx`, `metal`, `rv`, `slot`):
  regenerated from CSV files and README tables elsewhere in the repository;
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
RX = "prover/linux-avx512-vulkan-xdna2/rx6750xt.csv"
Z5 = "prover/linux-avx512-vulkan-xdna2/zen5-vulkan.csv"
CPU = "prover/linux-avx512-vulkan-xdna2/zen5-cpu.csv"
DEVICES = (("Rtx", RTX), ("Rx", RX), ("Igpu", Z5), ("Cpu", CPU))
PAIRED = "prover/ablation/results/paired.md"
RV = "apps/rv64im-zkvm/README.md"
SLOT = "apps/solana-slot/README.md"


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


def pairs(table):
    """Yield (label, K, spliff row, fastbool row) in the order of the tables."""
    for k in (256, 1024):
        for key, label in WORKS:
            yield label, k, table[key, k, "spliff"], table[key, k, "fastbool"]


def span(values, digits=1):
    values = list(values)
    return f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"


def facts():
    """Every number the prose takes from a measurement record, as TeX macros.

    The text never states one of these numbers literally, so regenerating this
    fragment is all it takes to follow a refreshed record. The qualitative
    statements built on them are asserted here and fail loudly if a record turns.
    """
    table = {name: gpu_csv(path) for name, path in DEVICES}
    out = {}
    for name, t in table.items():
        won = [float(c["total"]) < float(b["total"]) for _, _, c, b in pairs(t)]
        check(all(won) and len(won) == 8, name + ": SPLIFF must have the lower median in all eight pairs")
        out[name + "WallLo"], out[name + "WallHi"] = span(float(c["total"]) for _, _, c, _ in pairs(t))
        out[name + "LowerLo"], out[name + "LowerHi"] = span(
            100 * (1 - float(c["total"]) / float(b["total"])) for _, _, c, b in pairs(t)
        )
        ratio = {
            (label, k): float(b["bridge_outer"]) / float(c["bridge_outer"]) for label, k, c, b in pairs(t)
        }
        check(all(ratio[label, 1024] > ratio[label, 256] for label, _ in ratio), name + ": outer gap must grow with K")
        out[name + "HopLo"], out[name + "HopHi"] = span(ratio.values())
        for label, k, c, b in pairs(t):
            if k == 1024:
                check(float(c["leaf"]) < float(b["leaf"]), (name, label, "leaf ordering at K=1024"))
                if "64K" in label:
                    check(float(c["gram"]) > float(b["gram"]), (name, label, "Gram ordering at K=1024"))
        (trials,) = {r["trials"] for r in t.values()}
        (checks,) = {r["verify_n"] for r in t.values()}
        out[name + "Trials"] = trials
        out[name + "VerifyN"] = checks
        check(max(float(r["verify"]) for r in t.values()) < 10, name + ": verification medians")
    for name, t in table.items():
        check(all(c["bytes"] == table["Rx"][key]["bytes"] for key, c in t.items()), name + ": proof sizes differ")
    sizes = [int(c["bytes"]) for _, _, c, _ in pairs(table["Rx"])]
    other = [int(b["bytes"]) for _, _, _, b in pairs(table["Rx"])]
    check(max(sizes) < min(other), "SPLIFF proofs must be the smaller ones")
    out["BytesLo"], out["BytesHi"] = exact(min(sizes)), exact(max(sizes))
    out["BaseBytesLo"], out["BaseBytesHi"] = exact(min(other)), exact(max(other))
    out["KiB"] = f"{math.ceil(max(sizes) / 1024 * 10) / 10:.1f}"
    spliff = [float(c["verify"]) for t in table.values() for _, _, c, _ in pairs(t)]
    base = [float(b["verify"]) for t in table.values() for _, _, _, b in pairs(t)]
    out["VerifyLo"], out["VerifyHi"] = span(spliff, 2)
    out["VerifyShortLo"], out["VerifyShortHi"] = span(spliff, 1)
    out["BaseVerifyLo"], out["BaseVerifyHi"] = span(base, 2)
    rtx = table["Rtx"]
    out["RtxChecks"] = str(sum(int(r["verify_n"]) for r in rtx.values()))
    out["RtxVerifyMax"] = f"{max(float(r['verify_max']) for r in rtx.values()):.2f}"
    rest = [r for name in ("Rx", "Igpu", "Cpu") for r in table[name].values()]
    out["OtherChecks"] = str(sum(int(r["verify_n"]) for r in rest))
    out["OtherSlow"] = str(sum(int(r["verify_ge10"]) for r in rest))
    out["RtxSlow"] = str(sum(int(r["verify_ge10"]) for r in rtx.values()))
    out["RtxDevice"] = exact(max(int(r["device_bytes"]) for r in rtx.values()))
    best = rtx["sha64", 1024, "spliff"]
    check(abs(65536 / float(best["total"]) * 1000 - float(best["records_per_s"])) < 2000, "throughput")
    check(float(best["records_per_s"]) > 1e6, "the abstract says over one million compressions per second")
    out["BestMs"] = f"{float(best['total']):.2f}"
    out["BestRate"] = exact(round(float(best["records_per_s"])))
    out["Comparisons"] = str(8 * len(table))

    paired = [l.rstrip("\\").split(" & ") for l in metal_paired()["metal"].splitlines()]
    out["MetalSpeedLo"], out["MetalSpeedHi"] = span((float(r[4]) for r in paired), 2)
    metal_sizes = [int(r[2].split(" / ")[0].replace(",", "")) for r in paired]
    out["MetalBytesLo"], out["MetalBytesHi"] = exact(min(metal_sizes)), exact(max(metal_sizes))

    rv = [l.rstrip("\\").split(" & ") for l in rv_guests()["rv"].splitlines()]

    def column(*cols):
        return [number(x) for r in rv for c in cols for x in r[c].split("--") if x]

    out["RvBitsLo"], out["RvBitsHi"] = (exact(f(column(1))) for f in (min, max))
    out["RvMetalLo"], out["RvMetalHi"] = (exact(f(column(2))) for f in (min, max))
    out["RvMhzLo"], out["RvMhzHi"] = span(column(3), 2)
    out["RvCudaLo"], out["RvCudaHi"] = (exact(f(column(6))) for f in (min, max))
    out["RvBytesLo"], out["RvBytesHi"] = (exact(f(column(4, 8))) for f in (min, max))
    out["RvVerifyLo"], out["RvVerifyHi"] = span(column(5, 9), 1)

    slot = [l.rstrip("\\").split(" & ") for l in slot_captures()["slot"].splitlines()]
    for tag, row in zip("AB", slot):
        for field, value in zip(("Slot", "SlotTx", "SlotInstr", "SlotBytes", None, None, "SlotVerify"), row):
            if field:
                out[field + tag] = value
    for name in ("IgpuWallLo", "IgpuWallHi", "CpuWallLo", "CpuWallHi", "IgpuHopLo", "IgpuHopHi"):
        del out[name]  # the tables carry these; the prose does not quote them
    check(all(re.fullmatch(r"[A-Za-z]+", name) for name in out), "macro names")
    return {"facts": "".join(f"\\newcommand{{\\fact{name}}}{{{value}}}\n" for name, value in sorted(out.items()))}


def gpu_facts():
    """The macro values as a dictionary, for checks that reason about them."""
    return dict(re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", facts()["facts"]))


def cuda_compact():
    rtx = gpu_csv(RTX)
    out = []
    for label, k, c, b in pairs(rtx):
        check(c["native_image_coefficients"] == b["native_image_coefficients"] == "128", (label, k))
        out.append(
            [
                label,
                exact(k),
                f"{exact(c['bytes'])} / {exact(b['bytes'])}",
                f"{float(c['total']):.2f} / {float(b['total']):.2f}",
                f"{float(c['gpu_bridge_outer']):.2f} / {float(b['gpu_bridge_outer']):.2f}",
                f"{float(c['bridge_outer']):.2f} / {float(b['bridge_outer']):.2f}",
                f"{float(c['verify']):.2f} / {float(b['verify']):.2f}",
            ]
        )
    return {"cuda": rows(out)}


def vulkan_compact():
    rx, z5 = gpu_csv(RX), gpu_csv(Z5)
    out = []
    for (label, k, rc, rb), (_, _, zc, zb) in zip(pairs(rx), pairs(z5)):
        out.append(
            [
                label,
                exact(k),
                f"{exact(rc['bytes'])} / {exact(rb['bytes'])}",
                f"{float(rc['total']):.1f} / {float(rb['total']):.1f}",
                f"{float(rc['bridge_outer']):.1f} / {float(rb['bridge_outer']):.1f}",
                f"{float(zc['total']):,.1f} / {float(zb['total']):,.1f}",
                f"{float(rc['verify']):.2f} / {float(rb['verify']):.2f}",
                f"{float(zc['verify']):.2f} / {float(zb['verify']):.2f}",
            ]
        )
    return {"vulkan": rows(out)}


def cpu_compact():
    """The compact wire on the Zen 5 host alone, with no GPU."""
    out = []
    for label, k, c, b in pairs(gpu_csv(CPU)):
        out.append(
            [
                label,
                exact(k),
                f"{float(c['total']):,.1f} / {float(b['total']):,.1f}",
                f"{float(c['bridge_outer']):.1f} / {float(b['bridge_outer']):.1f}",
                f"{float(c['verify']):.2f} / {float(b['verify']):.2f}",
            ]
        )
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
    return float(cell.replace(",", "").replace("*", ""))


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


def rv_guests():
    """Million-instruction RV64IM receipts on Metal and, where measured, on CUDA."""
    text = source(RV)
    (metal,) = markdown_tables(text, "### Apple M2 Max, Metal 4")
    (cuda,) = markdown_tables(text, "### GeForce RTX 3080, CUDA 13.1")
    other = {r[0]: r for r in cuda}
    out = []
    for guest, _, bits, _, warm, mhz, proof, verify in metal:
        row = [guest, bits, f"{number(warm):,.0f}", f"{number(mhz):.2f}", proof.replace("\u2013", "--"),
               f"{number(verify):.1f}"]
        if guest in other:
            _, cbits, cold, cmhz, cproof, cverify = other[guest]
            check(cbits == bits, ("bits per instruction differ between devices", guest))
            row += [f"{number(cold):,.0f}", f"{number(cmhz):.2f}", cproof, f"{number(cverify):.1f}"]
        else:
            row += ["--"] * 4
        out.append(row)
    check(len(out) == 5 and len(other) == 4, (len(out), len(other)))
    return {"rv": rows(out)}


def slot_captures():
    text = source(SLOT)
    (observed,) = markdown_tables(text, "## Observed execution")[:1]
    seen = {r[0]: r[1:] for r in observed}
    sizes, times = markdown_tables(text, "#### Pass 5 on Apple M2 Max, December 29, 2026")
    out = []
    for i, (size, time) in enumerate(zip(sizes, times)):
        check(size[0] == time[0], (size[0], time[0]))
        out.append(
            [
                size[0],
                seen["Transactions"][i],
                seen["Fetched instructions"][i],
                size[2],
                f"{number(size[5]):,.0f}",
                f"{number(time[4]):,.0f}",
                f"{number(time[6]):.0f}",
            ]
        )
    check(len(out) == 2, len(out))
    return {"slot": rows(out)}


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
    stale = {p.stem for p in (here / "data").glob("*.tex")} - set(result)
    check(not stale, ("unreferenced fragments in data/", sorted(stale)))
    print(f"{len(GENERATED)} fragments regenerated, {len(ARCHIVED)} archived fragments recomputed.")
