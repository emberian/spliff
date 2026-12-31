#!/usr/bin/env python3
"""Collect a native decode sweep, CUDA receipts and independent one-core checks."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys

LENGTHS = (1, 16, 64, 256, 1024)
HERE = Path(__file__).resolve().parent
FIELDS = (
    "T", "native_mean_tok_s", "native_sd_tok_s", "native_trial_ns",
    "status", "generated_ids", "proved_tok_s", "generation_and_proof_ms",
    "matvec_calls", "cached_calls", "causal_calls",
    "init_ms", "forward_ms", "embedding_ms", "ple_ms", "hc_ms", "gdn_ms",
    "gqa_ms", "moe_ms", "head_ms", "prove_ms", "folded_openings_ms",
    "resident_segments", "first_segment_packed_bits", "receipt_bytes", "statement_bytes",
    "self_verify_ms", "native_1core_ms", "wasm_simd128_1core_ms", "tamper_rejections",
)


def invoke(cmd, stdout, stderr, *, env=None):
    print("running", *cmd, file=sys.stderr, flush=True)
    with stdout.open("x") as out, stderr.open("x") as err:
        return subprocess.run(cmd, stdout=out, stderr=err, env=env, check=False).returncode


def collect(args):
    folder = args.results
    folder.mkdir(parents=True, exist_ok=True)
    if args.mode == "native":
        model = args.model / "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        return invoke([args.llama, "-m", model, "-ngl", "999", "-b", "2048", "-ub", "512",
                       "-t", "6", "-fa", "1", "-p", "0", "-n", ",".join(map(str, LENGTHS)),
                       "-r", "3", "-o", "jsonl"], folder / "native.jsonl", folder / "native.err")
    failed = False
    for t in args.lengths:
        d = folder / str(t)
        d.mkdir(exist_ok=True)
        common = [args.spliff, "zkml", "qwen4-full", "--input", args.model,
                  "--prompt", "9419", "--statement", d / "statement", "--profile", "compact"]
        if args.mode == "prove":
            cmd = [*common, "--engine", "cuda", "--tokens", str(t), "--out", d / "proof"]
            env = dict(os.environ, SPLIFF_QWEN_LOG="1", SPLIFF_FOLDED_TIMINGS="1",
                       RAYON_NUM_THREADS=str(args.threads))
            failed |= bool(invoke(cmd, d / "prove.json", d / "prove.log", env=env))
        else:
            env = dict(os.environ, RAYON_NUM_THREADS="1")
            pin = ["taskset", "-c", str(args.core)]
            command = [*pin, *common, "--verify", d / "proof", "--tamper"]
            if invoke(command, d / "verify.json", d / "verify.log", env=env):
                failed = True
                continue
            loader = ([sys.executable, HERE / "qwen4_proof_memory64.py"] if args.wasmtime
                      else ["node", "--single-threaded", HERE / "qwen4_proof.mjs"])
            wasm = [*pin, *loader, args.wasm, args.model, d]
            failed |= bool(invoke(wasm, d / "wasm.txt", d / "wasm.log", env=env))
    return int(failed)


def report(folder):
    writer = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    writer.writeheader()
    native = {r["n_gen"]: r for r in map(json.loads, (folder / "native.jsonl").read_text().splitlines())}
    for t in LENGTHS:
        ref = native[t]
        assert ref["n_prompt"] == 0 and len(ref["samples_ns"]) == 3 and "A100" in ref["gpu_info"]
        row = dict(T=t, native_mean_tok_s=ref["avg_ts"], native_sd_tok_s=ref["stddev_ts"],
                   native_trial_ns=" ".join(map(str, ref["samples_ns"])), status="unmeasured")
        d = folder / str(t)
        p = d / "prove.json"
        log = (d / "prove.log").read_text() if (d / "prove.log").exists() else ""
        if first := re.search(r"Qwen4 segment 0: (\d+) packed bits", log):
            row["first_segment_packed_bits"] = first[1]
        if p.is_file() and p.stat().st_size:
            run = json.loads(p.read_text())
            assert run["mode"] == "prove" and run["engine"] == "cuda" and run["profile"] == "compact"
            assert run["prompt"] == [9419] and len(run["generated"]) == t
            assert run["statement_bytes"] == 40 + 4 * (1 + t)
            assert abs(run["proved_tok_s"] * run["generation_and_proof_ms"] - 1000*t) < 1e-6
            assert (d / "proof").stat().st_size == run["receipt_bytes"]
            assert (d / "statement").stat().st_size == run["statement_bytes"]
            times = re.findall(r"^folded terminal ms=[0-9.]+ elapsed_ms=([0-9.]+)", log, re.M)
            count = log.count("folded resident=true")
            assert count == len(times) == 40 + t and "folded resident=false" not in log
            row.update(status="self_verified", resident_segments=count,
                       generated_ids=" ".join(map(str, run["generated"])),
                       folded_openings_ms=round(sum(map(float, times)), 3), self_verify_ms=run["verify_ms"])
            row["causal_calls"] = run.get("causal_calls", 0)
            for key in ("matvec_calls", "cached_calls", "proved_tok_s", "generation_and_proof_ms", "init_ms", "forward_ms",
                        "prove_ms", "statement_bytes", "receipt_bytes"):
                row[key] = run[key]
            for name in ("embedding", "ple", "hc", "gdn", "gqa", "moe", "head"):
                row[name + "_ms"] = round(run["forward_components_ms"][name], 6)
            if (d / "verify.json").is_file() and (d / "verify.json").stat().st_size:
                v = json.loads((d / "verify.json").read_text())
                assert v["mode"] == "verify" and v["tamper_rejections"] == 25
                for key in ("prompt", "generated", "profile", "receipt_bytes", "statement_bytes"):
                    assert v[key] == run[key]
                row.update(native_1core_ms=v["verify_ms"], tamper_rejections=25, status="native_verified")
                if (d / "wasm.txt").is_file():
                    text = (d / "wasm.txt").read_text()
                    matched = re.search(r"Wasm accepted in ([0-9.]+)s", text)
                    if matched and "25/25" in text:
                        row.update(wasm_simd128_1core_ms=round(float(matched[1]) * 1000, 6),
                                   status="native_and_wasm_verified")
        elif (d / "prove.log").is_file():
            errors = [s for s in log.splitlines() if s.startswith("spliff: ")]
            row["status"] = errors[-1][8:] if errors else "incomplete"
            if "packed trace exceeds CUDA resident" in log:
                row["status"] = "resident_limit"
            elif "Qwen4 statement needs" in log or ("invalid Qwen4 token strings" in log and t + 1 > 245):
                row["status"] = "statement_limit"
        writer.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("native", "prove", "verify", "report"))
    ap.add_argument("results", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--spliff", default="target/release/spliff")
    ap.add_argument("--llama", default="llama-bench")
    ap.add_argument("--wasm", default="target/wasm32-unknown-unknown/release/examples/qwen4_proof.wasm")
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6, help="Rayon workers during generation and proof")
    ap.add_argument("--wasmtime", action="store_true", help="use Wasmtime with a memory64 reader")
    ap.add_argument("--lengths", nargs="+", type=int, choices=LENGTHS, default=LENGTHS)
    opt = ap.parse_args()
    if opt.mode == "report":
        report(opt.results)
    elif opt.model is None:
        ap.error("--model is required for collection")
    else:
        sys.exit(collect(opt))
