"""Rebuild the v0.3.0 tables and submission metadata from recorded benchmark CSVs."""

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

    # Lean module counts from live source tree.
    pcg_mods = len(list((root / "lean" / "PositiveConeGram").rglob("*.lean")))
    spl_mods = len(list((root / "lean" / "Spliff").rglob("*.lean")))
    check(pcg_mods == 9 and spl_mods >= 38, ("Lean modules", pcg_mods, spl_mods))
    facts.update(
        LeanPcgMods=str(pcg_mods),
        LeanSpliffMods=str(spl_mods),
        LeanTotalMods=str(pcg_mods + spl_mods),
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

    # 3. Standalone zero-replay end-to-end proving & verification across hardware and workloads.
    we2e = records(E2E + "workloads_e2e.csv")
    coex = records("paper/bench/standalone_sha256.csv")
    rtx_res = [r for r in records(E2E + "rtx3080_resident.csv") if r["phase"] == "resident"]
    rtx_wide = [r for r in records(E2E + "rtx3080_standalone_turbo.csv") if r["version"] == "wide"]
    rtx_v03 = records(E2E + "rtx3080_v03.csv")
    tpu_rows = records(E2E + "tpu_v5e_roofline.csv")
    rv_compact = records(E2E + "rv64im_ssa.csv")
    rec_v03 = records(E2E + "recursion_v03.csv")
    cospliff = records(E2E + "co_spliff.csv")
    coinf4k = records(E2E + "co_inference_4096.csv")
    coinf_m2 = records(E2E + "co_inference_m2.csv")
    coinf_m2_rec = records(E2E + "co_inference_m2_receipts.csv")
    (a100_path,) = sorted((root / E2E).glob("*_gpu_qwen4_35b.csv"))
    a100_qwen = records(a100_path.relative_to(root).as_posix())
    unsloth_rows = records(E2E + "unsloth_qwen4_35b_q4km.csv")
    solana_rows = records(E2E + "solana_fullstack_v03.csv")

    s_direct = []
    for wl, n_val, eng, label in [
        ("shielded", "1", "cpu", "Shielded (1 row)"),
        ("delegation", "1", "cpu", "16-of-24 delegation"),
    ]:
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
        s_direct.append(
            [
                label,
                "Core i9 / cpu (22)",
                f"Direct / {prof_short}",
                r["columns"],
                "1",
                "1",
                f"{float(r['total_prove_ms']):,.1f}",
                f"{int(r['proof_bytes']) / 1024:.2f}",
                f"{float(r['standalone_verify_ms']):.3f}",
                f"{float(r['peak_rss_mib']):,.1f}",
            ]
        )

    # Streaming 4,096-token co-inference direct receipt (O(1) witness RAM).
    (ci4,) = (r for r in coinf4k if r["tokens"] == "4096")
    ci4_total = float(ci4["total_sidecar_ms"]) + float(ci4["seal_ms"])
    facts.update(
        CoInfSidecarMS=f"{float(ci4['total_sidecar_ms']):.2f}",
        CoInfSealMS=f"{float(ci4['seal_ms']):.2f}",
        CoInfTotalMS=f"{ci4_total:.2f}",
        CoInfTokPerSec=f"{int(round(float(ci4['proved_tok_s']))):,}",
        CoInfBufKiB=f"{int(ci4['witness_buffer_bytes']) // 1024}",
        CoInfKiB=f"{int(ci4['receipt_bytes']) / 1024:.2f}",
        CoInfNativeMS=f"{float(ci4['native_1core_ms']):.3f}",
        CoInfWasmMS=f"{float(ci4['wasm_1core_ms']):.3f}",
    )
    s_direct.append(
        [
            "Co-inf.\\ stream (4,096 tok)",
            "Core i9 / cpu (1)",
            "Direct / Compact",
            "1",
            "1,024",
            ci4["prove_trials"],
            f"{ci4_total:,.1f}",
            facts["CoInfKiB"],
            facts["CoInfNativeMS"],
            f"{float(ci4['stream_peak_rss_mib']):,.1f}",
        ]
    )

    # Standalone GPU/TPU/CPU hash & signature rows.
    s_folded = []
    for hash_key, label, fact_prefix in [
        ("sha256", "SHA-256 (65,536)", "RtxWideSha"),
        ("blake3", "BLAKE3 (65,536)", "RtxWideBlake"),
        ("simon128", "SIMON-128 (65,536)", "RtxWideSimon"),
        ("keccak", "Keccak-$f[1600]$ (65,536)", "RtxWideKeccak"),
    ]:
        (rw,) = (r for r in rtx_wide if r["hash"] == hash_key and r["count"] == "65536")
        check(
            rw["scheme"] == "b4"
            and rw["stage1_k"] == "1024"
            and rw["tamper_rejected"] == "25"
            and rw["tamper_total"] == "25",
            hash_key,
        )
        p_ms = float(rw["prove_ms"])
        p_kib = int(rw["receipt_bytes"]) / 1024
        v_ms = float(rw["verify_ms"])
        facts[fact_prefix + "MS"] = f"{p_ms:,.1f}"
        facts[fact_prefix + "KiB"] = f"{p_kib:.2f}"
        facts[fact_prefix + "VerifyMS"] = f"{v_ms:.1f}"
        facts[fact_prefix + "Rate"] = f"{int(round(float(rw['standalone_hash_s']))):,}"
        s_folded.append(
            [
                label,
                "RTX 3080 / cpu+cuda (8)",
                "B4 / ZeroAbort",
                "5",
                "1,024",
                "1",
                f"{p_ms:,.1f}",
                f"{p_kib:.2f}",
                f"{v_ms:.1f}",
                f"{float(rw['peak_host_mib']):,.1f}",
            ]
        )

    for scheme, eng, disp_eng, k_str, fact_prefix in [
        ("b4", "cuda", "RTX 3080 / cuda (8)", "1,024", "RtxResBfour"),
        ("pm60", "cpu+cuda", "RTX 3080 / cpu+cuda (8)", "128", "RtxResPmsixty"),
    ]:
        grp = [r for r in rtx_res if r["scheme"] == scheme and r["engine"] == eng and r["n"] == "65536"]
        check(
            len(grp) >= 1 and all(r["needs_replay"].lower() in ("false", "0") for r in grp),
            (scheme, eng, len(grp)),
        )
        p_ms = med(grp, "prove_ms")
        p_kib = med(grp, "proof_bytes") / 1024
        v_ms = med(grp, "verify_median_ms")
        facts[fact_prefix + "MS"] = f"{p_ms:,.1f}"
        facts[fact_prefix + "KiB"] = f"{p_kib:.2f}"
        facts[fact_prefix + "VerifyMS"] = f"{v_ms:.1f}"
        if scheme == "pm60":
            s_folded.append(
                [
                    "SHA-256 (65,536)",
                    disp_eng,
                    "PM60 / ZeroAbort",
                    grp[0]["columns"],
                    k_str,
                    "4",
                    f"{p_ms:,.1f}",
                    f"{p_kib:.2f}",
                    f"{v_ms:.1f}",
                    "---",
                ]
            )

    for wl, n_val, sch, k_str, label in [
        ("slh-dsa-64", "1", "pm60", "128", "SLH-DSA-128s (1 sig)"),
        ("leanxmss-blake3", "1", "pm60", "128", "leanXMSS-BLAKE3 (1 sig)"),
        ("ml-dsa-44", "1", "pm60", "128", "ML-DSA-44 (1 sig)"),
    ]:
        (r,) = (
            x
            for x in rtx_v03
            if x["workload"] == wl and x["n"] == n_val and x["scheme"] == sch and x["engine"] == "cuda"
        )
        check(r["needs_replay"].lower() in ("false", "0"), wl)
        col_disp = r["columns"] + ("$^*$" if r["columns"] in ("4", "6") else "")
        s_folded.append(
            [
                label,
                "RTX 3080 / cuda (8)",
                f"{sch.upper()} / ZeroAbort",
                col_disp,
                k_str,
                "1",
                f"{float(r['prove_ms']):,.1f}",
                f"{int(r['proof_bytes']) / 1024:.2f}",
                f"{float(r['verify_median_ms']):.1f}",
                f"{float(r['peak_rss_mib']):,.1f}",
            ]
        )

    # TPU v5e standalone B4 + replay facts.
    (tpu_b4,) = (
        r for r in tpu_rows if r["workload"] == "sha256" and r["instances"] == "65536" and r["path"] == "b4"
    )
    (tpu_rep16,) = (
        r
        for r in tpu_rows
        if r["workload"] == "sha256" and r["instances"] == "16384" and r["path"] == "replay" and r["k"] == "256"
    )
    (tpu_rep64,) = (
        r
        for r in tpu_rows
        if r["workload"] == "sha256" and r["instances"] == "65536" and r["path"] == "replay" and r["k"] == "256"
    )
    facts.update(
        TpuStandaloneShaMS=f"{float(tpu_b4['prove_ms']):,.1f}",
        TpuReplaySixteenDeviceMS=f"{float(tpu_rep16['total_tpu_stage1_ms']):.2f}",
        TpuReplaySixteenWallMS=f"{float(tpu_rep16['replay_wall_ms']):.2f}",
        TpuReplaySixtyFourWallMS=f"{float(tpu_rep64['replay_wall_ms']):.2f}",
        TpuMxuTops=f"{float(tpu_rep16['measured_mxu_tops']):.2f}",
        TpuHbmGBs=f"{float(tpu_rep16['measured_hbm_gb_s']):.2f}",
    )
    col_tpu = tpu_b4["columns"] + ("$^*$" if tpu_b4["columns"] in ("4", "6") else "")
    s_folded.append(
        [
            "SHA-256 (65,536)",
            "TPU v5e / jax+cpu (24)",
            "B4 / ZeroAbort",
            col_tpu,
            tpu_b4["k"],
            tpu_b4["proof_trials"],
            facts["TpuStandaloneShaMS"],
            f"{int(tpu_b4['proof_bytes']) / 1024:.2f}",
            f"{float(tpu_b4['verify_ms']):.1f}",
            f"{float(tpu_b4['process_peak_mib']):,.1f}",
        ]
    )

    # Frozen standalone 65,536 SHA-256 rows (Core i9 + RX 6750 XT and Ryzen AI 9).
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
    s_folded.append(
        [
            "SHA-256 (65,536)",
            "Core i9 + RX 6750 XT (22)",
            "PM60 / ZeroAbort",
            rx_sha["columns"] + "$^*$",
            "128",
            "1",
            facts["StandaloneShaMS"],
            facts["StandaloneShaKiB"],
            facts["StandaloneShaVerifyMS"],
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
    s_folded.append(
        [
            "SHA-256 (65,536)",
            "Ryzen AI 9 / cpu (3)",
            "PM60 / ZeroAbort",
            zen_sha[0]["columns"] + "$^*$",
            "128",
            "4",
            facts["StandaloneRyzenMS"],
            f"{med(zen_sha, 'proof_bytes') / 1024:.2f}",
            facts["StandaloneRyzenVerifyMS"],
            "---",
        ]
    )

    # Standalone RV64IM, Recursive PCD, Qwen4-35B-A3B & Solana Slot rows.
    s_apps = []
    (rv_sha,) = (
        r for r in rv_compact if r["guest"] == "sha256" and r["instructions"] == "65536" and r["fold_k"] == "128"
    )
    (rv_rol,) = (
        r
        for r in rv_compact
        if r["guest"] == "state_rollup" and r["instructions"] == "15138816" and r["fold_k"] == "1024"
    )
    rv_max_bi = max(float(r["committed_bits_per_instruction"]) for r in rv_compact)
    rv_min_bi = min(float(r["committed_bits_per_instruction"]) for r in rv_compact)
    check(rv_max_bi < 100.0, ("RV64IM bits/insn ceiling", rv_max_bi))
    facts.update(
        RvThreads=rv_sha["threads"],
        RvMaxBitsInsn=f"{rv_max_bi:.2f}",
        RvMinBitsInsn=f"{rv_min_bi:.2f}",
        RvShaBitsInsn=f"{float(rv_sha['committed_bits_per_instruction']):.2f}",
        RvShaProveMS=f"{float(rv_sha['prove_ms']):,.1f}",
        RvShaKiB=f"{int(rv_sha['proof_bytes']) / 1024:,.2f}",
        RvShaVerifyMS=f"{float(rv_sha['verify_1core_ms']):.1f}",
        RvRollupProveMS=f"{float(rv_rol['prove_ms']):,.1f}",
        RvRollupKiB=f"{int(rv_rol['proof_bytes']) / 1024:,.2f}",
        RvRollupMHz=f"{float(rv_rol['prove_mhz']):.2f}",
    )
    for r, label in [
        (rv_sha, "RV64IM SHA-256 (65,536)"),
        (rv_rol, "RV64IM rollup (15.1M)"),
    ]:
        s_apps.append(
            [
                label,
                f"AMD EPYC / cpu ({r['threads']})",
                "PM60 / ZeroAbort",
                "3",
                f"{int(r['fold_k']):,}",
                "1",
                f"{float(r['prove_ms']):,.1f}",
                f"{int(r['proof_bytes']) / 1024:,.2f}",
                f"{float(r['verify_1core_ms']):.1f}",
                f"{int(r['peak_rss_kib']) / 1024:,.1f}",
            ]
        )

    # Recursive v0.3 direct & split 2-child product verification (16 threads).
    for wl, label, prefix in [
        ("direct", "Recursive direct (2 child.)", "RecDirectTwo"),
        ("split", "Recursive split (2 child.)", "RecSplitTwo"),
    ]:
        (r,) = (x for x in rec_v03 if x["workload"] == wl and x["rayon_threads"] == "16")
        facts[prefix + "MS"] = f"{float(r['prove_ms']):,.1f}"
        facts[prefix + "KiB"] = f"{int(r['proof_bytes']) / 1024:.2f}"
        facts[prefix + "NativeMS"] = f"{float(r['native_1core_ms']):.1f}"
        facts[prefix + "WasmMS"] = f"{float(r['wasm_1core_ms']):.1f}"
        s_apps.append(
            [
                label,
                "AMD EPYC / cpu (16)",
                "PM60 / Compact",
                "3",
                "128",
                "1",
                facts[prefix + "MS"],
                facts[prefix + "KiB"],
                facts[prefix + "NativeMS"],
                "---",
            ]
        )

    # Qwen4-35B-A3B Unsloth GGUF layer 0 + M2 Max 40-layer 1-token MoE receipt + 4,096-token local check.
    (u_l0,) = (r for r in unsloth_rows if r["run"] == "direct" and r["case"] == "layer0")
    facts.update(
        UnslothLayerZeroMS=f"{float(u_l0['prove_ms']):,.1f}",
        UnslothLayerZeroS=f"{float(u_l0['prove_ms']) / 1000:.2f}",
        UnslothLayerZeroKiB=f"{int(u_l0['proof_bytes']) / 1024:.2f}",
        UnslothLayerZeroNativeMS=f"{float(u_l0['native_ms']):,.1f}",
    )
    s_apps.append(
        [
            "Qwen4-35B L0 (1 tok)",
            "AMD EPYC / cpu (16)",
            "PM60 / Compact",
            "3",
            "128",
            "1",
            facts["UnslothLayerZeroMS"],
            facts["UnslothLayerZeroKiB"],
            facts["UnslothLayerZeroNativeMS"],
            f"{int(u_l0['peak_rss_kib']) / 1024:,.1f}",
        ]
    )
    (qm2_rec,) = (r for r in coinf_m2_rec if r["trace"] == "real4_prefix")
    qm2_real4 = [r for r in coinf_m2 if r.get("run") == "real4" or r.get("case") == "real4"]
    if not qm2_real4:
        # First column in co_inference_m2.csv is run name.
        first_key = next(iter(coinf_m2[0].keys()))
        qm2_real4 = [r for r in coinf_m2 if r[first_key] == "real4"]
    check(len(qm2_real4) == 40, ("co_inference_m2 real4 layers", len(qm2_real4)))
    qm2_local_s = sum(float(r["local_ms"]) for r in qm2_real4) / 1000.0
    facts.update(
        QwenMtwoLocalS=f"{qm2_local_s:.2f}",
        QwenMtwoTokS=f"{4096.0 / qm2_local_s:.2f}",
        QwenOneTokSealMS=f"{float(qm2_rec['seal_incl_self_verify_ms']):,.1f}",
        QwenOneTokKiB=f"{int(qm2_rec['proof_bytes']) / 1024:,.2f}",
        QwenOneTokVerifyMS=f"{float(qm2_rec['standalone_verify_ms']):,.1f}",
    )
    s_apps.append(
        [
            "Qwen4-35B 40L (1 tok)$^\\ddagger$",
            "M2 Max / cpu+metal (12)",
            "PM60 / Compact",
            "3",
            "128",
            "1",
            facts["QwenOneTokSealMS"],
            facts["QwenOneTokKiB"],
            facts["QwenOneTokVerifyMS"],
            "---",
        ]
    )
    a100_local_all = [
        r
        for r in a100_qwen
        if r["workload"] == "integer_moe_local" and r["tokens"] == "4096" and int(r["trial"]) >= 1
    ]
    check(bool(a100_local_all), "A100 Qwen4 local 4096")
    latest_series = a100_local_all[-1]["series"]
    a100_loc4k = [r for r in a100_local_all if r["series"] == latest_series]
    a100_rec = [
        r
        for r in a100_qwen
        if r["workload"] == "folded_prover"
        and r["series"] == "linked"
        and r["tokens"] == "1"
        and int(r["trial"]) >= 1
    ]
    a100_v_nat = [
        r
        for r in a100_qwen
        if r["workload"] == "verify" and r["series"] == "native" and r["tokens"] == "1" and int(r["trial"]) >= 1
    ]
    a100_v_wasm = [
        r
        for r in a100_qwen
        if r["workload"] == "verify" and r["series"] == "simd128" and r["tokens"] == "1" and int(r["trial"]) >= 1
    ]
    check(
        len(a100_loc4k) >= 1 and len(a100_rec) >= 1 and len(a100_v_nat) >= 1 and len(a100_v_wasm) >= 1,
        "A100 Qwen4 trials",
    )
    a100_rss = (
        f"{med(a100_rec, 'sweep_peak_rss_kib') / 1024:,.1f}"
        if all(r.get("sweep_peak_rss_kib") for r in a100_rec)
        else "---"
    )
    facts.update(
        AonehundredLocalS=f"{med(a100_loc4k, 'wall_ms') / 1000:.2f}",
        AonehundredTokS=f"{med(a100_loc4k, 'tok_s'):.1f}",
        AonehundredCheckTokS=f"{med(a100_loc4k, 'local_checks_tok_s'):.1f}",
        AonehundredReceiptMS=f"{med(a100_rec, 'wall_ms'):,.1f}",
        AonehundredReceiptKiB=f"{med(a100_rec, 'proof_bytes') / 1024:,.2f}",
        AonehundredVerifyMS=f"{med(a100_v_nat, 'wall_ms'):,.1f}",
        AonehundredWasmMS=f"{med(a100_v_wasm, 'wall_ms'):,.1f}",
    )
    s_apps.append(
        [
            "Qwen4-35B 40L (1 tok)$^\\ddagger$",
            "NVIDIA A100 / cuda (8)",
            "PM60 / Compact",
            "3",
            "1,024",
            str(len(a100_rec)),
            facts["AonehundredReceiptMS"],
            facts["AonehundredReceiptKiB"],
            facts["AonehundredVerifyMS"],
            a100_rss,
        ]
    )

    # 48-table Solana slot receipt.
    (sol0,) = (r for r in solana_rows if r["slot"] == "482658242")
    facts.update(
        SolanaSlotProveS=f"{float(sol0['prove_ms']) / 1000:.1f}",
        SolanaSlotKiB=f"{int(sol0['proof_bytes']) / 1024:.2f}",
        SolanaSlotNativeMS=f"{float(sol0['native_1core_ms']):,.1f}",
    )
    s_apps.append(
        [
            "Solana slot (48 tables)",
            "AMD EPYC / cpu (16)",
            "PM60 / ZeroAbort",
            "3",
            "128",
            "1",
            f"{float(sol0['prove_ms']):,.1f}",
            facts["SolanaSlotKiB"],
            facts["SolanaSlotNativeMS"],
            f"{int(sol0['peak_rss_kib']) / 1024:,.1f}",
        ]
    )

    out["standalone"] = (
        rows(s_direct) + "\\midrule\n" + rows(s_folded) + "\\midrule\n" + rows(s_apps)
    )

    # 4. Appendix B shared-SSA < 100 bits/insn RV64IM table.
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
        rv_table_rows.append(
            [
                disp_guest,
                f"{int(r['instructions']):,}",
                f"{int(r['fold_k']):,}",
                f"{float(r['committed_bits_per_instruction']):.2f}",
                f"{float(r['prove_ms']):,.1f}",
                f"{float(r['prove_mhz']):.3f}",
                f"{int(r['proof_bytes']) / 1024:,.2f}",
                f"{float(r['verify_1core_ms']):.2f}",
                f"{int(r['peak_rss_kib']) / 1024:,.1f}",
            ]
        )
    out["rv64im"] = rows(rv_table_rows)

    # 5. Same-silicon 48-vCPU AMD EPYC Milan peer comparison table.
    peer_csv = records("paper/bench/peers_epyc48.csv")
    peer_groups = []
    last_fam = None
    cur_grp = []
    for r in peer_csv:
        if last_fam is not None and r["family"] != last_fam:
            peer_groups.append(rows(cur_grp))
            cur_grp = []
        last_fam = r["family"]
        flag = "$^\\dagger$" if r["high_activity_48t"] == "yes" else ""
        cur_grp.append(
            [
                r["label"],
                r["system"] + flag,
                r["pq"],
                r["zk"],
                r["scope"],
                f"{float(r['prove_16t_ms']):,.1f}",
                f"{float(r['prove_48t_ms']):,.1f}",
                f"{int(r['proof_bytes']) / 1024:,.2f}",
                f"{float(r['verify_1core_ms']):.2f}",
            ]
        )
        if r["family"] == "PCS" and "SPLIFF" in r["system"]:
            facts["PeerPcsSpliffMS"] = f"{float(r['prove_48t_ms']):.1f}"
            facts["PeerPcsSpliffKiB"] = f"{int(r['proof_bytes']) / 1024:.2f}"
        if r["family"] == "PCS" and "Akita" in r["system"]:
            facts["PeerPcsAkitaMS"] = f"{float(r['prove_48t_ms']):.1f}"
            facts["PeerPcsAkitaKiB"] = f"{int(r['proof_bytes']) / 1024:.2f}"
    if cur_grp:
        peer_groups.append(rows(cur_grp))
    out["peers"] = "\\midrule\n".join(peer_groups)

    # 6. Frozen co-SPLIFF 3-party collaborative proving facts.
    (r,) = (r for r in cospliff if r["case"] == "shielded")
    payload = (48 + 6 + 93) * 512 + 10 * 192 + 128
    check(
        r["scope"] == "direct_v2_tag4"
        and r["receipt_bytes"] == "31302"
        and r["trials"] == "5"
        and r["online_rounds"] == "15"
        and int(r["online_wan_bytes_per_party"]) == 2 * payload + 80
        and float(r["verify_1core_us"]) > 0,
        r["case"],
    )
    facts["CoShieldedUS"] = f"{float(r['verify_1core_us']):.0f}"
    facts["CoShieldedMS"] = f"{float(r['wall_ms']):.2f}"
    (simon,) = (r for r in cospliff if r["case"] == "simon128")
    check(
        simon["scope"] == "rep3_trace_owner_pcs"
        and simon["trials"] == "5"
        and int(simon["receipt_bytes"]) > 0
        and float(simon["verify_1core_us"]) > 0,
        "SIMON128/128 owner receipt",
    )
    facts["CoSimonMS"] = f"{float(simon['wall_ms']):.1f}"
    facts["CoSimonKiB"] = f"{int(simon['receipt_bytes']) / 1024:.2f}"
    for k, tag in [(128, "Small"), (1024, "Large")]:
        (r,) = (x for x in cospliff if x["case"] == f"gram{k}")
        check(
            r["scope"] == "gram_only"
            and not r["receipt_bytes"]
            and (r["n"], r["k"], r["tau"]) == ("256", str(k), "18")
            and r["online_rounds"] == "1"
            and int(r["online_bytes_per_party"]) == 2 * k * (k + 1)
            and float(r["wall_ms"]) > 0,
            r["case"],
        )
        facts["Co" + tag + "MS"] = f"{float(r['wall_ms']):.2f}"

    # 7. Frozen replay-bound multi-silicon proving records (Stage 1 + PM60 opening).
    wide = records(COMPOSITE + "sha64k.csv")
    compact = records(COMPOSITE + "sha64k-compact.csv")
    npu = records(COMPOSITE + "xdna2.csv")
    metal = records("crates/spliff-metal/measurements/m2-max.csv")
    metal_compact = float(next(r["stage1_ms"] for r in metal if r["profile"] == "compact"))
    facts["MetalStageOne"] = f"{metal_compact:,.1f}"

    records_by_pair = [
        (wide, "rtx3080-i7-10700kf", "RTX 3080", "cuda", "cpu+cuda", 512, 5),
        (metal, "", "M2 Max", "metal", "cpu+metal", 512, 2),
        (wide, "core-i9-12900-rx6750xt", "Core i9 + RX 6750 XT", "vulkan", "cpu+vulkan", 512, 5),
        (wide, "ryzen-ai9-zen5-890m-xdna2", "Ryzen AI 9", "cpu", "cpu+vulkan+xdna2", 512, 5),
        (compact, "core-i9-12900-rx6750xt", "Core i9 + RX 6750 XT", "vulkan", "cpu+vulkan", 171, 5),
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
        paired_diffs = [float(x["prover_ms"]) - float(y["prover_ms"]) for x, y in zip(left, right)]
        paired_med = median(paired_diffs)
        pbytes = med(right if u <= t else left, "proof_bytes")
        disp_a = a.upper().replace("VULKAN", "VK")
        disp_b = b.upper().replace("VULKAN", "VK")
        fleet.append(
            [
                name,
                panels,
                count,
                disp_a,
                disp_b,
                f"{t:,.1f}",
                f"{u:,.1f}",
                f"{med(left, 'stage1_ms'):,.1f}",
                f"{med(right, 'stage1_ms'):,.1f}",
                f"{pbytes / 1024:.2f}",
                f"{t / u:.2f}",
                f"{paired_med:+,.1f}",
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
            facts["NpuGain"] = f"{paired_med:.3f}"
            facts["NpuGainOneDec"] = f"{paired_med:.1f}"
            facts["NpuWins"] = str(sum(d > 0 for d in paired_diffs))
            facts["NpuMargA"] = f"{t:,.1f}"
            facts["NpuMargB"] = f"{u:,.1f}"
            facts["NpuMargDiff"] = f"{t - u:.1f}"
    facts["OpenMinMS"] = f"{min(open_medians):.1f}"
    facts["OpenMaxMS"] = f"{max(open_medians):.1f}"
    out["fleet"] = rows(fleet)

    # 8. Appendix B diagnostic Stage-1 CPU application table reductions.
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

    # 9. Frozen standalone direct verification benchmark (M2 Max native + Wasm SIMD128).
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

    # 10. Sinter instruction-level settlement traces (Appendix B).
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
    text = (
        text.replace("$", "")
        .replace("^{-133}", "^(-133)")
        .replace("^{-128}", "^(-128)")
        .replace(r"\le ", "<= ")
        .replace(r"\times ", "x")
        .replace("~", " ")
    )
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
        pages = int(m_pages.group(1)) if m_pages else 24
    meta.update(
        version=V,
        subject="cs.CC",
        cross_subjects="cs.CR, cs.LO, cs.PF",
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
        subject="cs.CC",
        crossListSubjects=["cs.CR", "cs.LO", "cs.PF"],
        abstract=abstract,
        comments=f"{pages} pages, two columns (8 sections, 2 appendices). "
        f"Section 6 summarizes the formal results. Appendix A indexes selected declarations from the two Lean libraries. "
        f"Version {V}. All versions at https://doi.org/10.5281/zenodo.25770422",
        provenance=deposit["provenance"]
        .split("The kernel replay")[0]
        .split(" Lean 4.37.1 checks")[0]
        .strip()
        + f" Lean 4.37.1 checks all theorem constants across PositiveConeGram ({facts['LeanPcgMods']} modules) and SpliffCore ({facts['LeanSpliffMods']} modules) against propext, Classical.choice and Quot.sound.",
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
