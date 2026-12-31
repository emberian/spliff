"""Rebuild the v0.3.1 tables and submission metadata from recorded benchmark CSVs."""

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
V = "v0.3.1"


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
    logup = verifier / "pcs/layers/logup.rs"
    field = constants(core / "field.rs")
    pcs = constants(verifier / "pcs.rs")
    codec = (core / "codec.rs").read_text()
    masks = (verifier / "hiding/masks.rs").read_text()
    terminal = (verifier / "terminal.rs").read_text()
    column = int(layer["COLUMN"])
    stripe, rank = int(pcs["PCS_BLOCK"]), int(pcs["PCS_RANK"])
    wide = int(capture(r"^(\d+)\*PCS_BLOCK$", layer["MAX_WIDTH"])) * stripe
    degree = int(field["PM60_D"])
    blind = int(layer["BLIND_CAP"])
    check(
        layer["PARTIAL_RINGS"] == "PadCodec::PARTIAL.coords()"
        and layer["BLIND_START"] == "COLUMN+PARTIAL_RINGS"
        and layer["LEAF_WIDTH"] == "BLIND_START+BLIND_CAP+MASK_CAP"
        and layer["MASK_START"] == "LEAF_WIDTH-MASK_CAP"
        and layer["LEAF_LOW_RINGS"] == "PCS_RANK",
        "leaf packing changed",
    )

    def coords(name):
        return 4 * int(capture(r"const " + name + r": Self = Self \{[^}]*digits: (\d+)", masks))

    partial = coords("PARTIAL")
    per_ring = degree // coords("WIDE")
    rounds = int(capture(r"^PadCodec::WIDE\.rings\(2\*(\d+)\)$", layer["MASK_CAP"]))
    mask = (2 * rounds + per_ring - 1) // per_ring
    leaf = column + partial + blind + mask

    # LogUp12. Shape.size counts eight planes, while the leaf stores two
    # adjacent digits per logical coefficient plus histograms and cubic pads.
    logical, rem = divmod(int(layer["LEAF_MAX"]), int(layer["PLANES"]))
    radix = int(constants(logup)["RADIX"])
    check(
        (degree, int(layer["PLANES"]), logical, rem, radix) == (64, 8, 3072, 0, 4096),
        "LogUp12 input dimensions",
    )
    layout = re.sub(r"\s+", "", re.sub(r"//.*", "", logup.read_text()))
    for expression in (
        "CODEC: PadCodec = PadCodec { bits: 12, digits: 5,",
        "let digits = 2 * (shape.data + PadCodec::WIDE.rings(2 * vars(shape.data)));",
        "let bins = RADIX + if shape.narrow { 8 } else { 16 };",
        "let counts = (2 * bins).div_ceil(PM60_D);",
        "let depth = (digits * PM60_D + bins).next_power_of_two().ilog2() as usize;",
        "let pads = CODEC.rings(8 * depth + 3 * depth * (depth - 1) / 2);",
        "self.digits + self.counts + self.pads",
        "self.rings().div_ceil(COLUMN)",
        "if self.columns() == 1 { self.rings() + BLIND_CAP + PadCodec::WIDE.rings(2 * self.rounds()) }"
        " else { LEAF_WIDTH }",
    ):
        check(expression.replace(" ", "") in layout, ("LogUp12 layout changed", expression))
    bins = radix + 16
    depth = (2 * logical * degree + bins - 1).bit_length()
    pads = 8 * depth + 3 * depth * (depth - 1) // 2
    rings = 2 * logical + (2 * bins + degree - 1) // degree + (pads + 2) // 3
    columns = (rings + column - 1) // column
    check(
        (column, partial, blind, mask, rank) == (512, 24, 64, 10, 12)
        and (depth, rings, columns) == (19, 6495, 13)
        and rounds == (degree * rings - 1).bit_length() + 1,
        "LogUp12 leaf capacity",
    )
    # The global allocation also covers the compact, short and direct schedules.
    check(
        pcs["PCS_ULO_RINGS"] == "PCS_RANK*2"
        and constants(verifier / "lib.rs")["TERMINAL_DATA_RINGS"]
        == "larger(larger(pcs::PCS_LEAF_MAX+pcs::PCS_ULO_RINGS,pcs::SHORT_WIDTH+pcs::PCS_ULO_RINGS,),"
        "larger(hop::MULTI/PM60_D,pcs::layers::LEAF_WIDTH+pcs::layers::LEAF_LOW_RINGS,),)",
        "terminal column bound changed",
    )
    terminal_data = max(
        max(int(pcs["PCS_LEAF_MAX"]), int(pcs["SHORT_WIDTH"])) + 2 * rank,
        int(constants(verifier / "hop.rs")["MULTI"]) // degree,
        leaf + rank,
    )
    check(terminal_data == 1048, "terminal data capacity")
    folded_k = int(capture(r"if matches!\(columns, 3 \| 5\) \{\s*return (\d+);", codec))
    params = {
        "PcsRank": rank,
        "PcsStripe": stripe,
        "PcsWidth": wide,
        "LeafLogical": logical,
        "LeafRings": rings,
        "LeafColumns": columns,
        "LeafColumn": column,
        "LeafPartial": partial,
        "LeafBlind": blind,
        "LeafMasks": mask,
        "LeafWidth": leaf,
        "LeafLow": rank,
        "LeafTotal": leaf + rank,
        "TerminalData": terminal_data,
        "FoldRice": folded_k,
        "BfourRank": int(field["B4_RANK"]),
        "TensorRows": int(constants(verifier / "tensor_bin1.rs")["R"]),
    }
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
    # Only the multi-column path uses the entire folded leaf width.
    params["FoldZeroRings"] = params["LeafTotal"] + profiles["ZeroAbortZk"][3]
    params["FoldZeroBytes"] = params["FoldZeroRings"] * degree * (folded_k + 1) // 8
    check(
        (folded_k, params["FoldZeroRings"], params["FoldZeroBytes"]) == (26, 660, 142_560),
        "LogUp12 tag-2 full-width response",
    )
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


def scheduling():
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
        # Historical proofs predate LogUp12. Check the recorded size range
        # independently of the current terminal codec.
        sizes = [int(r["proof_bytes"]) for r in group]
        extent = {"b4": (335_776, 335_928), "pm60": (308_293, 308_393)}
        check((min(sizes), max(sizes)) == extent[scheme], ("resident proof sizes", scheme))
        for r in group:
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
    facts.update({k: f"{v:,}" for k, v in params.items()})
    out["profiles"] = rows(
        [[rf"{tag} \texttt{{{name}}}", *values] for name, (tag, *values) in profiles.items()]
    )
    out["fleet"] = scheduling()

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

    # Standalone receipts. Each row is the median of three fresh processes.
    rx = records(E2E + "rx6750xt_standalone.csv")
    contracts = records(E2E + "i9_12900_contracts.csv")
    check(len(rx) == 45 and len(contracts) == 6, "standalone sample counts")

    def fresh(data, name, engine, profile, columns):
        group = [r for r in data if r["workload"] == name]
        check(
            [r["trial"] for r in group] == ["1", "2", "3"]
            and len({(r["table_rows"], r["command"]) for r in group}) == 1
            and all(
                (r["engine"], r["threads"], r["profile"], r["columns"]) == (engine, "6", profile, columns)
                and float(r["prove_ms"]) > 0
                and int(r["proof_bytes"]) > 0
                and int(r["peak_rss_kib"]) > 0
                and 0 <= float(r["load1"]) < 3.5
                for r in group
            ),
            ("standalone samples", name),
        )
        return group

    def verify_ms(group):
        times = [float(r["verify_ms"]) for r in group if r["verify_ms"]]
        check(len(times) in (0, 3) and all(x > 0 for x in times), "driver verification")
        return f"{median(times):,.2f}" if times else "---"

    path = {"1": "Direct", "3": "PM60", "5": "B4"}
    standalone = []
    for data, name, label, platform, engine, profile, columns in [
        (contracts, "spl-transfer-1", "SPL transfer", "Core i9", "spliff-cpu-avx2-vnni", "zero-abort", "1"),
        (
            contracts,
            "shielded-transfer-1",
            "Shielded transfer",
            "Core i9",
            "spliff-cpu-avx2-vnni",
            "compact",
            "3",
        ),
        *(
            (rx, key + "-65536", label, "RX 6750 XT", "spliff-vulkan-rdna", "zero-abort", "5")
            for key, label in [
                ("sha256", "SHA-256"),
                ("blake3", "BLAKE3"),
                ("simon128", "SIMON-128"),
                ("keccak", "Keccak-$f[1600]$"),
            ]
        ),
    ]:
        group = fresh(data, name, engine, profile, columns)
        check(group[0]["table_rows"] == ("1" if data is contracts else "65536"), name)
        standalone.append(
            [
                label,
                platform,
                path[columns],
                f"{med(group, 'prove_ms'):,.1f}",
                f"{med(group, 'proof_bytes') / 1024:,.2f}",
                verify_ms(group),
                f"{med(group, 'peak_rss_kib') / 1024:,.0f}",
            ]
        )
        if name == "sha256-65536":
            facts["RxShaRate"] = f"{65536000 / med(group, 'prove_ms'):,.0f}"
    out["standalone"] = rows(standalone)
    # The Keccak relation is the one of the earlier RTX 3080 record, which lists its width.
    wide = one(records(E2E + "rtx3080_standalone_turbo.csv"), hash="keccak", version="wide", count=65536)
    facts["KeccakStandalone"] = f"{int(wide['standalone_wires']):,}"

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
    check(all(r["trials"] == "5" for r in cospliff), "co-SPLIFF trials")
    facts["CoSimonMS"] = f"{float(one(cospliff, case='simon128', scope='direct_v2_tag5')['wall_ms']):.1f}"
    owner = one(cospliff, case="shielded", scope="rep3_trace_owner_pcs")
    facts["OwnerMS"] = f"{float(owner['wall_ms']):,.1f}"
    facts["GramMS"] = f"{float(one(cospliff, case='gram1024', scope='gram_only')['wall_ms']):.1f}"

    rv_notes = (root / E2E / "rv64im_ssa.md").read_text()
    facts["RvGeneral"] = capture(
        r"general image interface gave\s+([\d.]+) active bits per instruction", rv_notes
    )
    rv = records(E2E + "rx6750xt_rv64im.csv")
    check(len(rv) == 24, "RV64IM sample count")

    def guest(name, instructions):
        group = [x for x in rv if x["guest"] == name]
        r = group[0]
        check(
            [x["trial"] for x in group] == ["1", "2", "3"]
            and len({(x["rows"], x["wires"], x["fold_k"], x["instructions"]) for x in group}) == 1
            and r["instructions"] == instructions
            and all(
                (x["tamper_rejections"], x["resident"], x["columns"], x["threads"]) == ("25", "true", "5", "6")
                and 0 <= float(x["load1"]) < 3.5
                and abs(int(instructions) / (1000 * float(x["prove_ms"])) - float(x["prove_mhz"])) < 1e-5
                and float(x["verify_1core_ms"]) > 0
                for x in group
            ),
            ("RV64IM samples", name),
        )
        return group

    loads = []
    rv_table_rows = []
    for guest_key, disp_guest, insns in [
        ("fibonacci", "\\texttt{fibonacci} (loop)", "65536"),
        ("sha256", "\\texttt{sha256} (trace)", "65536"),
        ("chacha20", "\\texttt{chacha20} (trace)", "65536"),
        ("ipv4", "\\texttt{ipv4} (trace)", "65536"),
        ("mul_chain50", "\\texttt{mul\\_chain50} (trace)", "65536"),
        ("mul_chain88", "\\texttt{mul\\_chain88} (trace)", "65536"),
        ("ram_pointer_chase", "\\texttt{ram\\_pointer\\_chase}", "131072"),
    ]:
        group = guest(guest_key, insns)
        r = group[0]
        k = int(r["fold_k"])
        loads.extend(float(x["load1"]) for x in group)
        sizes = list(zip(map(int, r["rows"].split("+")), map(int, r["wires"].split("+")), strict=True))
        active = sum(n * w for n, w in sizes) / int(insns)
        padded = sum(((n + k - 1) // k) * k * w for n, w in sizes) / int(insns)
        check(abs(active - float(r["committed_bits_per_instruction"])) < 0.0001, guest_key)
        prove = med(group, "prove_ms")
        rv_table_rows.append(
            [
                disp_guest,
                f"{int(insns):,}",
                f"{k:,}",
                f"{active:.2f}",
                f"{padded:.2f}",
                f"{prove:,.1f}",
                f"{int(insns) / (1000 * prove):.3f}",
                f"{med(group, 'proof_bytes') / 1024:,.2f}",
                f"{med(group, 'verify_1core_ms'):.2f}",
                f"{med(group, 'peak_rss_kib') / 1024:,.1f}",
            ]
        )
    out["rv64im"] = rows(rv_table_rows)
    facts.update(LoadMin=f"{min(loads):.2f}", LoadMax=f"{max(loads):.2f}")

    # Application receipts from the samples behind the README tables. The driver
    # run of the rollup supplies its width and instruction count.
    rollup = guest("state_rollup", "15138816")
    check((rollup[0]["blocks"], rollup[0]["rows"]) == ("1024", "1024"), "rollup shape")
    facts.update(
        RollupWires=f"{int(rollup[0]['wires']):,}",
        RollupInstructions=f"{int(rollup[0]['instructions']):,}",
    )
    arows = []
    for name, label, units, profile in [
        ("ml-dsa-44-256", "ML-DSA-44 signatures", 256, "ZeroAbortZk"),
        ("leanxmss-blake3-1408", "leanXMSS signatures, BLAKE3", 1408, "ZeroAbortZk"),
        ("slh-dsa-sha2-128s-64", "SLH-DSA-SHA2-128s signatures", 64, "ZeroAbortZk"),
        ("ed25519-256", "Ed25519 signatures", 256, "zero-abort"),
        ("secp256k1-8", "secp256k1 ECDSA signatures", 8, "zero-abort"),
        ("p256-passkey-1", "WebAuthn P-256 assertion", 1, "zero-abort"),
        ("bls12-381-quorum-644", "BLS12-381 quorum certificate", 1, "zero-abort"),
        ("rv64im-rollup-1024", "RV64IM rollup blocks", 1024, "ZeroAbortZk"),
        ("rv64im-sha2-chain-1173", "RV64IM SHA-256 chain steps", 1173, "zero-abort"),
        ("rv64im-sha3-chain-256", "RV64IM SHA-3 chain steps", 256, "zero-abort"),
        ("rv64im-btreemap-512", "RV64IM B-tree insertions", 512, "zero-abort"),
    ]:
        group = fresh(rx, name, "spliff-vulkan-rdna", profile, "5")
        check(units == 1 or str(units) in group[0]["command"].split(), ("unit count", name))
        tables = list(map(int, group[0]["table_rows"].split("+")))
        prove = med(group, "prove_ms")
        if name == "rv64im-rollup-1024":
            size = med(group, "proof_bytes")
            check(
                tables == [int(rollup[0]["rows"])]
                and abs(med(rollup, "proof_bytes") - size) < size / 100
                and abs(med(rollup, "prove_ms") - prove) < prove / 4,
                "the two rollup records disagree",
            )
            facts["RollupMHz"] = f"{int(rollup[0]['instructions']) / (1000 * prove):.1f}"
        arows.append(
            [
                label,
                f"{units:,}",
                len(tables),
                f"{sum(tables):,}",
                f"{prove:,.1f}",
                f"{1000 * units / prove:,.1f}" if units > 1 else "---",
                f"{med(group, 'proof_bytes') / 1024:,.2f}",
                verify_ms(group),
                f"{med(group, 'peak_rss_kib') / 1024:,.0f}",
            ]
        )
    out["apps"] = rows(arows)

    vr = records("paper/bench/verification.csv")
    run = vr[0]
    cpu, affinity = run["cpu_model"], run["launch_affinity"]
    common = (
        "wasm_sha256", "module_bytes", "native_load1", "wasm_load1", "node", "cpu_model", "launch_affinity"
    )
    check(
        [r["tag"] for r in vr] == list("1234")
        and all(len({r[key] for r in vr}) == 1 for key in common)
        and re.fullmatch(r"[0-9a-f]{64}", run["wasm_sha256"])
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .,+()/@-]*", cpu)
        and re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", run["node"])
        and all(re.fullmatch(r"[0-9]+\.[0-9]+", run[k]) for k in ("native_load1", "wasm_load1")),
        "release verification",
    )
    # The 03078c7 CSV predates host capture. Match its original columns,
    # including timings, before applying the recovered label.
    fields = [key for key in run if key not in ("cpu_model", "launch_affinity")]
    original = ",".join(fields) + "\n" + "".join(",".join(r[k] for k in fields) + "\n" for r in vr)
    archived = "af2b59869a969c0bf2028bbc849ef5d354d63ab701c5dc25c3795893325007ba"
    if hashlib.sha256(original.encode()).hexdigest() == archived:
        check(
            cpu == "AMD Ryzen AI 9 HX PRO 370 (Zen 5 family)" and affinity == "unrecorded",
            "incorrect host or affinity for the 03078c7 verifier run",
        )
        placement = "The launcher in the 03078c7 run requested no pinning. The inherited CPU mask is unknown."
    elif affinity == "unavailable":
        placement = "The launcher could not read a CPU mask on this platform."
    else:
        check(re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", affinity), "CPU mask")
        placement = f"Both drivers inherited the CPU list {affinity} at launch."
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
        VerifyCPU=cpu,
        VerifyAffinity=placement,
        VerifyLoad=f"{run['native_load1']} and {run['wasm_load1']}",
        VerifyNode=run["node"],
        VerifyModule=f"{int(run['module_bytes']):,}",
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
        f"<p><strong>SPLIFF {V}, 31 December 2026</strong></p><p>{escape(abstract)}</p>"
        f"<p>Project repository at <code>{REPO}</code>. All versions at https://doi.org/{DOI}.</p>"
        f"<p>{ATTRIBUTION}</p>"
    )


def archive_bytes(files):
    """Stable source archives without local paths or modification times."""
    result = BytesIO()
    with ZipFile(result, "w") as archive:
        for name, content in files.items():
            archive.writestr(
                ZipInfo(name, date_time=(2026, 12, 31, 0, 0, 0)), content, compress_type=ZIP_DEFLATED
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
        "date": "2026-12-31",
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
