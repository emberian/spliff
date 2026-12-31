"""Rebuild the v0.3.0 tables and submission metadata from recorded benchmark CSVs."""

import csv
import hashlib
import json
import re
import subprocess
from fractions import Fraction
from html import escape
from io import BytesIO
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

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


def capture(pattern, text):
    matches = re.findall(pattern, text, re.MULTILINE)
    check(len(matches) == 1, ("expected exactly one match", pattern, len(matches)))
    return matches[0]


def one(data, **fields):
    hits = [r for r in data if all(r[k] == str(v) for k, v in fields.items())]
    check(len(hits) == 1, ("ambiguous or missing measurement", fields, len(hits)))
    return hits[0]


def parameters():
    """Read the dimensions from the verifier, rejecting unfamiliar packing expressions."""
    core = root / "crates/spliff-core/src"
    verifier = root / "crates/spliff-verify/src"

    def constants(file):
        source = re.sub(r"//.*", "", file.read_text())
        return {
            name: re.sub(r"\s+", "", expr)
            for name, expr in re.findall(r"\bconst (\w+): (?:usize|u32|u8|i128) =\s*([^;]+);", source)
        }

    layer = constants(verifier / "pcs/layers.rs")
    pcs = constants(verifier / "pcs.rs")
    codec = (core / "codec.rs").read_text()
    masks = (verifier / "hiding/masks.rs").read_text()
    terminal = (verifier / "terminal.rs").read_text()
    column = int(layer["COLUMN"])
    stripe, rank = int(pcs["PCS_BLOCK"]), int(pcs["PCS_RANK"])
    wide = int(capture(r"^(\d+)\*PCS_BLOCK$", layer["MAX_WIDTH"])) * stripe
    count = int(capture(r"^(\d+)\*COLUMN$", layer["LEAF_MAX"]))
    blind = int(capture(r"^BLIND_START\+(\d+)\+MASK_CAP$", layer["LEAF_WIDTH"]))
    check(
        layer["PARTIAL_RINGS"] == "PadCodec::PARTIAL.coords()"
        and layer["BLIND_START"] == "COLUMN+PARTIAL_RINGS"
        and layer["LEAF_LOW_RINGS"] == "PCS_RANK",
        "leaf packing changed",
    )

    def coords(name):
        return 4 * int(capture(r"const " + name + r": Self = Self \{[^}]*digits: (\d+)", masks))

    partial = coords("PARTIAL")
    per_ring = 64 // coords("WIDE")
    factor, extra = map(
        int,
        capture(
            r"^PadCodec::WIDE.rings\((\d+)\*\((\d+)\+LEAF_MAX.next_power_of_two\(\).ilog2\(\)asusize\)\)$",
            layer["MASK_CAP"],
        ),
    )
    pads = factor * (extra + (count * column - 1).bit_length())
    mask = (pads + per_ring - 1) // per_ring
    leaf = column + partial + blind + mask
    folded_k = int(capture(r"if matches!\(columns, 3 \| 5\) \{\s*return (\d+);", codec))
    params = {
        "PcsRank": rank,
        "PcsStripe": stripe,
        "PcsWidth": wide,
        "LeafColumn": column,
        "LeafPartial": partial,
        "LeafBlind": blind,
        "LeafMasks": mask,
        "LeafWidth": leaf,
        "LeafLow": rank,
        "LeafTotal": leaf + rank,
        "FoldRice": folded_k,
        "BfourRank": int(constants(core / "field.rs")["B4_RANK"]),
        "TensorRows": int(constants(verifier / "tensor_bin1.rs")["R"]),
    }
    check(
        "pcs::layers::LEAF_WIDTH + pcs::layers::LEAF_LOW_RINGS" in (verifier / "lib.rs").read_text(),
        "terminal column bound",
    )
    sumcheck = constants(verifier / "sumcheck.rs")
    check(sumcheck["MASK_RINGS"] == "TIES*LIMBS", "mask allocation")
    tie_rings = int(constants(core / "wire.rs")["TIES"]) * int(sumcheck["LIMBS"])
    check(tie_rings == 12, "direct mask count")
    profiles = {}

    def lookup(body, name):
        for arm, value in re.findall(r"([^,{}]+)=>\s*(\w+),", re.sub(r"//.*", "", body)):
            if arm.strip() == "_" or name in re.findall(r"::(\w+)", arm):
                if value == "CO_SPLIFF_OPERATOR":
                    return int(constants(verifier / "terminal.rs")[value])
                return int(value)
        raise ValueError(("unknown profile", name, body))

    ops = capture(r"fn profile_operator_bound[^{]+\{[^}]*match profile \{([^}]*)", terminal)
    for name, tag in re.findall(r"^    (\w+Zk\w*) = (\d+),", codec, re.MULTILINE):
        rank, secret, rice = (
            lookup(capture(r"pub const fn " + fn + r"\(self[\s\S]*?match self \{([^}]*)", codec), name)
            for fn in ("rank", "secret_rings", "rice")
        )
        bank = secret + (0 if int(tag) in (3, 4) else tie_rings)
        profiles[name] = (int(tag), rank, secret, bank, rice, lookup(ops, name))
    check([r[0] for r in profiles.values()] == [1, 2, 3, 4, 5], "terminal tags")
    return params, profiles


def paired(data, arm, time, trial):
    sets = {}
    for r in data:
        check(r[arm] in ("A", "B"), r[arm])
        key = (r[trial], r[arm])
        check(key not in sets and float(r[time]) > 0, key)
        sets[key] = float(r[time])
    ids = sorted({t for t, _ in sets})
    a, b = ([sets[t, side] for t in ids] for side in ("A", "B"))
    diff = [y - x for x, y in zip(a, b, strict=True)]
    return [
        len(ids),
        f"{median(a):,.3f}",
        f"{median(b):,.3f}",
        f"{median(diff):+,.3f}",
        f"{sum(d < 0 for d in diff)}/{len(ids)}",
    ]


def scheduling(min_response_bytes):
    replay = records(COMPOSITE + "sha64k-replay-v2.csv")
    fleet = []
    for platform, a, b in [
        ("RX 6750 XT", "vulkan", "cpu+vulkan"),
        ("Ryzen AI 9", "cpu", "cpu+vulkan"),
        ("Ryzen AI 9", "cpu+vulkan", "cpu+vulkan+xdna2"),
    ]:
        group = [r for r in replay if (r["baseline"], r["candidate"]) == (a, b)]
        check(len(group) == 10 and len({r["panel_digest"] for r in group}) == 1, (a, b))
        for r in group:
            check(
                r["engine"] in (a, b)
                and r["needs_replay"] == r["verified_against_cpu"] == "true"
                and (r["rows"], r["wires"]) == ("65536", "20562")
                and sum(int(x) for k, x in r.items() if k.endswith("_panels")) == 171,
                "replay pair",
            )
            r["arm"] = "A" if r["engine"] == a else "B"
        fleet.append(
            [
                "Replay",
                platform,
                a.upper(),
                b.upper(),
                *paired(group, "arm", "replay_bound_prove_ms", "trial"),
            ]
        )
    resident = records(E2E + "rtx3080_resident.csv")
    for scheme, mode in [("b4", "5"), ("pm60", "3")]:
        group = [
            r
            for r in resident
            if r["phase"] == "resident"
            and r["scheme"] == scheme
            and r["workload"] == "sha256"
            and r["n"] == "65536"
        ]
        check(len(group) == 8, scheme)
        for r in group:
            check(
                int(r["proof_bytes"]) >= min_response_bytes, "resident record below folded response floor"
            )
            check(
                r["columns"] == mode
                and r["needs_replay"] == "0"
                and r["resident"] == "true"
                and r["changed_statement_rejected"] == "1"
                and r["bit_rejections"] == "25",
                scheme,
            )
            r["arm"] = {"cuda": "A", "cpu+cuda": "B"}[r["engine"]]
        fleet.append(
            [scheme.upper(), "RTX 3080", "CUDA", "CPU+CUDA", *paired(group, "arm", "prove_ms", "pass")]
        )
    return rows(fleet)


def render():
    out, facts = {}, {}

    # Lean module counts from live source tree.
    pcg_mods = len(list((root / "lean" / "PositiveConeGram").rglob("*.lean")))
    spl_mods = len(list((root / "lean" / "Spliff").rglob("*.lean")))
    check(pcg_mods == 9 and spl_mods >= 38, ("Lean modules", pcg_mods, spl_mods))
    facts.update(
        LeanPcgMods=str(pcg_mods),
        LeanSpliffMods=str(spl_mods),
    )

    # 1. Theorem 1 folding width table.
    out["width"] = rows(
        [[f"{s:,}", *(width(s, k) for k in (None, 0, 257, 1025))] for s in (3, 15, 255, 65535)]
    )

    # 2. Appendix B diagnostic Stage-1 RTX 3080 kernel breakdown.
    cuda = records(CUDA + "rtx3080-stage1.csv")
    hrows = []
    for name, tex, wires in [
        ("Sha256", "SHA-256", 20272),
        ("Blake3", "BLAKE3", 15472),
        ("Simon128", "SIMON-128", 8832),
        ("Keccak", "Keccak-$f[1600]$", 40000),
    ]:

        def trial(k, name=name, wires=wires):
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
    out["cuda"] = rows(hrows)

    params, profiles = parameters()
    # A folded Rice word has k low bits and at least one unary stop bit.
    params["FoldZeroRings"] = params["LeafTotal"] + profiles["ZeroAbortZk"][3]
    params["FoldZeroBytes"] = params["FoldZeroRings"] * 64 * (params["FoldRice"] + 1) // 8
    facts.update({k: f"{v:,}" for k, v in params.items()})
    out["profiles"] = rows(
        [[rf"{tag} \texttt{{{name}}}", *values] for name, (tag, *values) in profiles.items()]
    )
    out["fleet"] = scheduling(params["FoldZeroBytes"])

    # Generation and proof, distinct from sealing a trace or checking it locally.
    graph = records(E2E + "qwen4_35b_full_graph.csv")
    results = []
    for t in (1, 16):
        r = one(graph, T=t)
        wall = float(r["generation_and_proof_ms"]) / 1000
        if t == 1:
            facts["GraphOneS"] = f"{wall:,.2f}"
        check(
            r["status"] == "native_and_wasm_verified"
            and r["tamper_rejections"] == "25"
            and all(float(r[k]) > 0 for k in ("native_1core_ms", "wasm_simd128_1core_ms"))
            and int(r["resident_segments"]) == 40 + t
            and int(r["statement_bytes"]) == 40 + 4 * (1 + t)
            and len(r["generated_ids"].split()) == t
            and abs(t / wall - float(r["proved_tok_s"])) < 1e-9
            and abs(1000 * wall - float(r["prove_ms"]) - float(r["forward_ms"])) < 1.0,
            t,
        )

        def sec(field, r=r):
            return f"{float(r[field]) / 1000:,.2f}" if r[field] else "---"

        results.append(
            [
                t,
                r["resident_segments"],
                r["statement_bytes"],
                f"{int(r['receipt_bytes']):,}",
                sec("forward_ms"),
                sec("prove_ms"),
                f"{wall:,.2f}",
                f"{t / wall:.6f}",
                sec("self_verify_ms"),
                sec("native_1core_ms"),
                sec("wasm_simd128_1core_ms"),
            ]
        )
    out["graph"] = rows(results)
    templates = (root / E2E / "qwen4_35b_templates.md").read_text()
    facts["SharedTotal"], facts["SharedNative"], facts["SharedWasm"], facts["SharedBytes"] = capture(
        r"took \*\*([\d.]+) s\*\* including generation.*?\*\*([\d.]+) s\*\* with native Rust and "
        r"\*\*([\d.]+) s\*\* with Wasm32 SIMD128.*?([\d,]+)-byte receipt",
        templates,
    )
    check("48-byte statement" in templates and "[9419] → [11]" in templates, "shared layout statement")
    cpu = (root / E2E / "qwen4_proof.md").read_text().split("## Measured two-token packet")[1]
    for key, label, unit in [
        ("GraphCpuStatement", "Statement", "bytes"),
        ("GraphCpuBytes", "Receipt", "bytes"),
        ("GraphCpuProve", "Proving wall time", "s"),
        ("GraphCpuVerify", "Native verification", "s"),
    ]:
        facts[key] = capture(r"^\| " + label + r" \| ([\d,.]+) " + unit + r" \|", cpu)
    ref = (root / E2E / "qwen4_full_reference.md").read_text()
    facts["GraphTensors"] = capture(r"declare \*\*(\d+) tensors", ref)
    facts["GraphMain"] = capture(r"and vocabulary head use (\d+)", ref)
    check(
        "| 9419, 1814 | 1 | 0 | 0 | 0 |" in ref and int(facts["GraphCpuStatement"]) == 40 + 4 * 3,
        "Q20 reference",
    )
    (gpu_path,) = (root / E2E).glob("*_gpu_qwen4_35b.csv")
    moe = records(gpu_path)

    def trials(work, series, tokens=1):
        data = [
            r
            for r in moe
            if r["workload"] == work
            and r["series"] == series
            and int(r["tokens"]) == tokens
            and int(r["trial"]) > 0
        ]
        check(len(data) == 5 and len({r["trial"] for r in data}) == 5, (work, series))
        return data

    a100 = trials("folded_prover", "linked")
    local = trials("integer_moe_local", "per-rollout-cleanup", 4096)
    m2 = [r for r in records(E2E + "co_inference_m2.csv") if r["run"] == "real4"]
    check(sorted(int(r["layer"]) for r in m2) == list(range(40)), "M2 layer coverage")
    m2_rec = one(records(E2E + "co_inference_m2_receipts.csv"), trace="real4_prefix")
    l0 = one(records(E2E + "unsloth_qwen4_35b_q4km.csv"), run="direct", case="layer0")
    facts.update(
        LayerZeroS=f"{float(l0['prove_ms']) / 1000:.2f}",
        LayerZeroKiB=f"{int(l0['proof_bytes']) / 1024:.2f}",
        MoEMetalS=f"{float(m2_rec['seal_incl_self_verify_ms']) / 1000:.2f}",
        MoEMetalBytes=f"{int(m2_rec['proof_bytes']):,}",
        MoECudaS=f"{med(a100, 'wall_ms') / 1000:.2f}",
        MoECudaBytes=f"{med(a100, 'proof_bytes'):,.0f}",
        MoECudaVerify=f"{med(trials('verify', 'native'), 'wall_ms') / 1000:.2f}",
        MoEMetalRate=f"{4096000 / sum(float(r['local_ms']) for r in m2):.2f}",
        MoECudaRate=f"{med(local, 'tok_s'):.2f}",
        MoEVram=f"{med(local, 'sweep_peak_vram_mib') / 1024:.1f}",
    )
    fixture = one(records(E2E + "co_inference_4096.csv"), tokens=4096)
    check(fixture["prove_trials"] == "5" and fixture["full_epochs"] == "4", "fixture")
    facts.update(
        FixtureSetup=f"{float(fixture['session_new_ms']):.2f}",
        FixtureOverhead=f"{float(fixture['total_sidecar_ms']) + float(fixture['seal_ms']):.2f}",
        FixtureBuf=f"{int(fixture['witness_buffer_bytes']) / 1024:.0f}",
        FixtureKiB=f"{int(fixture['receipt_bytes']) / 1024:.2f}",
    )

    # One source record supplies every clock and size in a standalone row.
    ws = records(E2E + "workloads_e2e.csv")
    standalone = []
    for name, label in [("shielded", "Shielded transfer"), ("delegation", "16-of-24 delegation")]:
        r = one(ws, workload=name, n=1, engine="cpu", threads=22)
        direct = name == "shielded"
        check(
            r["needs_replay"] == "false"
            and r["profile"] == "CompactZk"
            and (r["columns"], r["trace_k"]) == (("1", "") if direct else ("4", "128")),
            name,
        )
        standalone.append(
            [
                label,
                "Core i9, 22 threads",
                "Direct" if direct else r"PM60 folded$^*$",
                "1" if direct else r["trace_k"],
                f"{float(r['total_prove_ms']):,.1f}",
                f"{int(r['proof_bytes']) / 1024:.2f}",
                f"{float(r['standalone_verify_ms']):.3f}",
            ]
        )
    turbo = records(E2E + "rtx3080_standalone_turbo.csv")
    for key, label in [
        ("sha256", "SHA-256"),
        ("blake3", "BLAKE3"),
        ("simon128", "SIMON-128"),
        ("keccak", "Keccak-$f[1600]$"),
    ]:
        r = one(turbo, hash=key, version="wide", count=65536)
        check(
            r["engine"] == "cpu+cuda"
            and r["scheme"] == "b4"
            and r["tamper_rejected"] == r["tamper_total"] == "25",
            key,
        )
        min_size = params["FoldZeroBytes"]
        check(int(r["receipt_bytes"]) >= min_size, ("B4 record below response floor", key, min_size))
        standalone.append(
            [
                label,
                "RTX 3080, CPU + CUDA",
                "B4",
                f"{int(r['stage1_k']):,}",
                f"{float(r['prove_ms']):,.1f}",
                f"{int(r['receipt_bytes']) / 1024:,.2f}",
                f"{float(r['verify_ms']):.2f}",
            ]
        )
        if key == "sha256":
            narrow = one(turbo, hash=key, version="turbo", count=r["count"])
            check(
                all(narrow[k] == r[k] for k in ("statement_blake3", "relation_blake3", "stage1_k")),
                "block comparison",
            )
            facts.update(
                RtxNarrowMS=f"{float(narrow['prove_ms']):,.1f}",
                RtxNarrowKiB=f"{int(narrow['receipt_bytes']) / 1024:,.1f}",
                RtxWideRate=f"{float(r['standalone_hash_s']):,.0f}",
            )
        if key == "keccak":
            facts["KeccakStandalone"] = f"{int(r['standalone_wires']):,}"
    out["standalone"] = rows(standalone)
    rx = (root / "crates/spliff-vulkan/RX6750XT.md").read_text()
    for key, driver, layout in [
        ("RxHost", "AMDVLK", "Before"),
        ("RxDevice", "AMDVLK", "After"),
        ("RxRadv", "RADV", "After"),
    ]:
        facts[key] = capture(r"^\| " + driver + r" \| B4 · 65,536 \| " + layout + r" \| ([\d,.]+) \|", rx)

    pairs = records(E2E + "recursion_v03.csv")
    fast = one(pairs, workload="direct", rayon_threads=16)
    other = one(pairs, workload="direct", rayon_threads=48)
    check(
        fast["children"] == other["children"] == "2" and fast["verify_trials"] == "3", "recursive product"
    )
    for tag, field in [
        ("Prove", "prove_ms"),
        ("Native", "native_1core_ms"),
        ("Wasm", "wasm_1core_ms"),
        ("First", "native_first_ms"),
        ("FirstWasm", "wasm_first_ms"),
    ]:
        facts["Parent" + tag] = f"{float(fast[field]):,.1f}"
    facts.update(
        ParentMany=f"{float(other['prove_ms']):,.1f}",
        ParentKey=fast["srel_bytes"],
        ParentExpanded=f"{int(fast['expanded_srel_bytes']) / 1e6:.1f}",
    )
    sol = one(records(E2E + "solana_fullstack_v03.csv"), slot=482658242)
    facts.update(
        Slot=f"{int(sol['slot']):,}",
        SlotLoad=sol["load_1m"],
        SlotProve=f"{float(sol['prove_ms']) / 1000:.2f}",
        SlotVerify=f"{float(sol['native_1core_ms']) / 1000:.2f}",
        SlotBytes=f"{int(sol['proof_bytes']):,}",
        SlotRSS=f"{int(sol['peak_rss_kib']) / 2**20:.1f}",
        SlotRelation=f"{int(sol['srel_bytes']) / 1e6:.1f}",
    )
    cospliff = records(E2E + "co_spliff.csv")
    simon = one(cospliff, case="simon128", scope="rep3_trace_owner_pcs")
    facts["OwnerMS"] = f"{float(simon['wall_ms']):.1f}"
    facts["GramMS"] = f"{float(one(cospliff, case='gram1024', scope='gram_only')['wall_ms']):.1f}"

    rv_notes = (root / E2E / "rv64im_ssa.md").read_text()
    facts["RvGeneral"] = capture(
        r"general image interface gave\s+([\d.]+) active bits per instruction", rv_notes
    )
    rv_compact = records(E2E + "rv64im_ssa.csv")
    loads = []
    rv_table_rows = []
    for guest_key, disp_guest, insns, fk in [
        ("fibonacci", "\\texttt{fibonacci} (loop)", "65536", "128"),
        ("sha256", "\\texttt{sha256} (trace)", "65536", "128"),
        ("chacha20", "\\texttt{chacha20} (trace)", "65536", "128"),
        ("ipv4", "\\texttt{ipv4} (trace)", "65536", "128"),
        ("mul_chain50", "\\texttt{mul\\_chain50} (trace)", "65536", "128"),
        ("mul_chain88", "\\texttt{mul\\_chain88} (trace)", "65536", "128"),
        ("ram_pointer_chase", "\\texttt{ram\\_pointer\\_chase}", "131072", "128"),
        ("state_rollup", "\\texttt{state\\_rollup} (1,024 blk)", "15138816", "128"),
        ("state_rollup", "\\texttt{state\\_rollup} (1,024 blk)", "15138816", "1024"),
    ]:
        (r,) = (
            x
            for x in rv_compact
            if x["guest"] == guest_key and x["instructions"] == insns and x["fold_k"] == fk
        )
        check(r["tamper_rejections"] == "25", guest_key)
        loads.append(float(r["load1"]))
        sizes = list(zip(map(int, r["rows"].split("+")), map(int, r["wires"].split("+")), strict=True))
        active = sum(n * w for n, w in sizes) / int(insns)
        padded = sum(((n + int(fk) - 1) // int(fk)) * int(fk) * w for n, w in sizes) / int(insns)
        check(abs(active - float(r["committed_bits_per_instruction"])) < 0.0001, guest_key)
        if guest_key == "state_rollup":
            facts["RollupWires"] = f"{int(r['wires']):,}"
        rv_table_rows.append(
            [
                disp_guest,
                f"{int(r['instructions']):,}",
                f"{int(r['fold_k']):,}",
                f"{active:.2f}",
                f"{padded:.2f}",
                f"{float(r['prove_ms']):,.1f}",
                f"{float(r['prove_mhz']):.3f}",
                f"{int(r['proof_bytes']) / 1024:,.2f}",
                f"{float(r['verify_1core_ms']):.2f}",
                f"{int(r['peak_rss_kib']) / 1024:,.1f}",
            ]
        )
    out["rv64im"] = rows(rv_table_rows)

    facts.update(LoadMin=f"{min(loads):.2f}", LoadMax=f"{max(loads):.2f}")
    apps = records("paper/bench/applications.csv")
    arows = []
    for suite, name, n, tables in [
        ("slh-dsa-64", "SLH-DSA-SHA2-128s", 64, 2),
        ("leanxmss-blake3", "leanXMSS, BLAKE3", 1408, 2),
        ("leanxmss-sha256", "leanXMSS, SHA-256", 1408, 2),
        ("ml-dsa-44", "ML-DSA-44", 64, 3),
    ]:
        group = [r for r in apps if r["suite"] == suite]
        check(
            len(group) == tables
            and all(
                re.fullmatch("[0-9a-f]{64}", r["digest"]) and float(r["stage1_ms"]) > 0 for r in group
            ),
            suite,
        )
        r = group[0]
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
                f"{sum(int(x['panels']) for x in group):,}",
                f"{ms:,.1f}",
                f"{1000 * n / ms:,.1f}",
            ]
        )
    out["apps"] = rows(arows)

    vr = records("paper/bench/verification.csv")
    check(
        [r["tag"] for r in vr] == list("1234")
        and all(
            len({r[key] for r in vr}) == 1
            for key in ("wasm_sha256", "module_bytes", "native_load1", "node")
        )
        and re.fullmatch(r"[0-9a-f]{64}", vr[0]["wasm_sha256"]),
        "release verification",
    )
    vrows = []
    for r in vr:
        tag, rank, secret, _, rice, _ = profiles[r["profile"]]
        check(
            (tag, rank, secret, rice) == tuple(int(r[k]) for k in ("tag", "rank", "secret_rings", "rice"))
            and r["imports"] == "0"
            and r["columns"] == "1"
            and r["trials"] == "200"
            and r["native_rejected"] == r["rejected"] == "25"
            and re.fullmatch(r"[0-9a-f]{64}", r["proof_sha256"]),
            r["profile"],
        )
        values = [float(r[k + "_ms"]) for k in ("native", "native_p95", "wasm", "wasm_p95")]
        check(0 < values[0] <= values[1] and 0 < values[2] <= values[3], r["profile"])
        vrows.append(
            [tag, r["profile"], rank, secret, f"{int(r['bytes']):,}", *(f"{v:.3f}" for v in values)]
        )
    out["verifier"] = rows(vrows)
    facts.update(
        VerifyLoad=vr[0]["native_load1"],
        VerifyNode=vr[0]["node"],
        VerifyModule=f"{int(vr[0]['module_bytes']):,}",
    )
    costs = []
    for engine in ("agave", "trjitt"):
        data = records("prover/sinter-splice/bytes/" + engine + ".csv")
        costs.append({r["case"]: (int(r["status"]), int(r[engine + "_cu"])) for r in data})
    check(costs[0] == costs[1] and len(costs[0]) == 17 and costs[0]["settle"][0] == 0, "local execution")
    facts["Splice"] = f"{costs[0]['settle'][1]:,}"
    out["facts"] = "".join(r"\newcommand{\fact" + k + "}{" + v + "}\n" for k, v in sorted(facts.items()))
    return out


def plain_abstract(main, facts):
    text = main.split(r"\textbf{\color{sea}Abstract}\enspace", 1)[1].split(r"\end{list}", 1)[0]
    for k, v in facts.items():
        text = text.replace("\\fact" + k + "{}", v)
    text = re.sub(r"\^\{(-?\d+)\}", r"^(\1)", text.replace("$", "").replace("~", " "))
    text = text.replace("--", "–").replace(r"\,", ",")
    check("\\" not in text, ("unexpanded abstract", text))
    return " ".join(text.split())


DOI = "10.5281/zenodo.25770422"
ATTRIBUTION = "Predominantly AI-generated work directed and co-authored by Ember Arlynx."
KEYWORDS = [
    "interactive proofs",
    "folding schemes",
    "lattice-based cryptography",
    "Module-SIS",
    "Module-LWE",
    "zero-knowledge proofs",
    "post-quantum cryptography",
    "Boolean circuits",
    "Lean 4",
    "machine-checked proof",
    "zkVM",
    "verifiable computation",
]
REPO = "https://github.com/emberian/spliff"


def description(abstract):
    return (
        f"<p><strong>SPLIFF {V}, 30 December 2026</strong></p><p>{escape(abstract)}</p>"
        f"<p>Project repository at <code>{REPO}</code>. All versions at https://doi.org/{DOI}.</p>"
        f"<p>{ATTRIBUTION}</p>"
    )


def archive_bytes(files):
    """Stable source archives without local paths or modification times."""
    result = BytesIO()
    with ZipFile(result, "w") as archive:
        for name, content in files.items():
            archive.writestr(
                ZipInfo(name, date_time=(2026, 12, 30, 0, 0, 0)), content, compress_type=ZIP_DEFLATED
            )
    return result.getvalue()


def metadata(out, pages=None, source_dir=here):
    main = (here / "main.tex").read_text()
    files = [x + ".tex" for x in re.findall(r"\\input\{(sections/\w+)\}", main)]
    if pages is None:
        info = subprocess.check_output(["pdfinfo", here / "main.pdf"], text=True)
        pages = int(capture(r"^Pages:\s+(\d+)", info))
    title = capture(r"pdftitle=\{([^}]+)\}", main)
    check(capture(r"pdfkeywords=\{([^}]+)\}", main).split(", ") == KEYWORDS, "PDF keywords")
    check(ATTRIBUTION in main and DOI in main and V in main, "title block")
    facts = dict(re.findall(r"\\newcommand\{\\fact(\w+)\}\{([^}]*)\}", out["facts"]))
    abstract = plain_abstract(main, facts)
    meta = {
        "title": title,
        "version": V,
        "date": "2026-12-30",
        "subject": "cs.CC",
        "cross_subjects": "cs.CR, cs.LO, cs.PF",
        "msc": "94A60, 68Q25, 03B35, 11T71",
        "license": "CC BY 4.0",
        "entrypoint": "main.tex",
        "texlive_engine": "pdflatex",
        "sections": 8,
        "appendices": 2,
        "pages": pages,
        "keywords": KEYWORDS,
        "attribution": ATTRIBUTION,
        "concept_doi": DOI,
        "bundle_files": [
            "main.tex",
            "main.bbl",
            "refs.bib",
            *files,
            *sorted("data/" + k + ".tex" for k in out),
        ],
    }
    inputs = {f"data/{key}.tex": value.encode() for key, value in out.items()}
    packed = archive_bytes(
        {
            name: inputs[name] if name in inputs else (source_dir / name).read_bytes()
            for name in meta["bundle_files"]
        }
    )
    meta.update(bundle_bytes=len(packed), bundle_sha256=hashlib.sha256(packed).hexdigest())
    # Retain the author's submission choices and disclosures. Neither check rewrites them.
    deposit = json.loads((here / "deposit/hexagon.json").read_text())
    deposit.update(
        title=title,
        subject=meta["subject"],
        crossListSubjects=meta["cross_subjects"].split(", "),
        mscCodes=meta["msc"].split(", "),
        license=meta["license"],
        tags=KEYWORDS,
        abstract=abstract,
        comments=f"{pages} pages, two columns (8 sections, 2 appendices). "
        f"Section 6 states the proof assumptions. Appendix A indexes Lean declarations. "
        f"Version {V}. All versions at https://doi.org/{DOI}",
        provenance=ATTRIBUTION + " The author guided the protocol architecture, implementation, "
        "hardware experiments and validation. AI systems contributed to the proofs, "
        "software, analysis and manuscript.",
    )
    zen = json.loads((here / "deposit/meta.json").read_text())
    zen["metadata"].update(
        title=title,
        version=V,
        publication_date=meta["date"],
        keywords=KEYWORDS,
        description=description(abstract),
        related_identifiers=[
            {
                "identifier": REPO,
                "relation": "isSupplementTo",
                "resource_type": "software",
                "scheme": "url",
            },
            {
                "identifier": DOI,
                "relation": "isVersionOf",
                "resource_type": "publication-preprint",
                "scheme": "doi",
            },
        ],
    )
    return {"hexagon_meta.json": meta, "deposit/hexagon.json": deposit, "deposit/meta.json": zen}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, help="page count of a fresh out-of-tree TeX build")
    args = parser.parse_args()
    out = render()
    generated = {f"data/{name}.tex": value for name, value in out.items()}
    generated.update(
        {
            name: json.dumps(value, indent=2, ensure_ascii=False) + "\n"
            for name, value in metadata(out, args.pages).items()
        }
    )
    for name, content in generated.items():
        target = here / name
        if not target.exists() or target.read_text() != content:
            target.write_text(content)
