#!/usr/bin/env python3
"""Run one GPU workload at a time and save raw samples next to its output."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def report(root):
    """Normalize raw results. Trial zero denotes a recorded warm-up."""
    phases = ("trace images commit_c links project commit_yg fold commit_z commit_w0 "
              "gram_sumcheck linear_sumcheck layers terminal").split()
    counters = ["sweep_peak_rss_kib", "sweep_peak_vram_mib", "sm_peak_mhz", "mem_peak_mhz"]
    cols = ("workload series tokens sequences trial wall_ms tok_s forward_ms stage_ms "
            "pack_ms b4_ms gram_bin1_ms fold_ms check_ms rw_ms collapse_ms "
            "stage_upload_bytes stage_download_bytes local_checks_tok_s "
            "proof_bytes statement_bytes tamper_rejections capture_ms seal_selfcheck_ms").split()
    cols += [f"proof_{name}_ms" for name in phases] + counters + ["root"]
    output = csv.DictWriter(sys.stdout, cols, lineterminator="\n")
    output.writeheader()

    def emit(workload, series, tokens, sequences, trial, ms, **extra):
        output.writerow(dict(workload=workload, series=series, tokens=tokens,
                             sequences=sequences, trial=trial, wall_ms=f"{ms:.6f}",
                             tok_s=f"{1000*tokens/ms:.6f}", **extra))

    def peaks(path, mode=None):
        with path.open() as f:
            stats = [r for r in csv.DictReader(f) if not mode or r["mode"] == mode]
        if not stats:
            return {}
        return {key: max(int(s[column]) for s in stats) for key, column in zip(
            counters, ["rss_kib", "vram_mib", "sm_mhz", "mem_mhz"])}

    for series in ["reference", "reference-warm"]:
        folder = root / series
        if not folder.exists():
            continue
        for mode in ["native", "parallel"]:
            stats = peaks(folder / f"{mode}.samples")
            counts = {}
            for line in (folder / f"{mode}.stdout").read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if mode == "native":
                    workload = "prefill" if row["n_prompt"] else "decode"
                    n = row["n_prompt"] or row["n_gen"]
                    for trial, ns in enumerate(row["samples_ns"], 1):
                        emit(workload, series, n, 1, trial, ns / 1e6, **stats)
                else:
                    b = row["pl"]
                    trial = counts.get(b, 0)
                    counts[b] = trial + 1
                    emit("decode", series, b * row["tg"], b, trial, row["t_tg"] * 1000, **stats)

    for folder, series in [("dense", "per-table-cleanup"), ("final-dense", "per-rollout-cleanup")]:
        if not (root / folder).exists():
            continue
        stats = peaks(root / folder / "stage.samples")
        with (root / folder / "stage.stdout").open() as f:
            for row in csv.DictReader(f):
                n = int(row.pop("tokens"))
                ms = float(row.pop("wall_ms"))
                checks = float(row["stage_ms"]) + float(row["check_ms"])
                emit("integer_moe_local", series, n, "", row.pop("trial"), ms,
                     local_checks_tok_s=f"{1000*n/checks:.6f}", **row, **stats)

    for n, folder, log, mode, readers in [
        (1, "receipt-final", "sweep.log", "sweep", [("native", "verifyfinal.log"),
                                                    ("simd128", "wasmfinal.log")]),
        (64, "receipt-64", "seal64.log", "prove", [("native", "verify64.log"),
                                                   ("simd128-memory64", "wasm64.log")]),
    ]:
        if not (root / folder / "proof").exists():
            continue
        sizes = {key + "_bytes": (root / folder / key).stat().st_size
                 for key in ["statement", "proof"]}
        proof = (root / log).read_text()
        wall = re.findall(r"trial=(\d+) capture_ms=([.0-9]+) seal_with_self_check_ms=([.0-9]+) "
                          r"wall_ms=([.0-9]+) bytes=(\d+)", proof)
        folded = re.findall(r"folded terminal ms=\S+ elapsed_ms=([.0-9]+)", proof)
        assert wall and len(wall) == len(folded)
        assert int(wall[-1][-1]) == sizes["proof_bytes"]
        parts = [dict(re.findall(r"folded (\w+) ms=([.0-9]+)", part))
                 for part in proof.split("folded resident=")[1:]]
        assert len(parts) == len(wall) and all(set(p) == set(phases) for p in parts)
        stats = peaks(root / "linked.samples", mode) if (root / "linked.samples").exists() else {}
        for (trial, capture, seal, total, size), duration, part in zip(wall, folded, parts):
            trial = int(trial) if mode == "sweep" else 1
            shape = dict(sizes, proof_bytes=size)
            intervals = {f"proof_{key}_ms": val for key, val in part.items()}
            emit("folded_prover", "linked", n, "", trial, float(duration),
                 **intervals, **shape, **stats)
            emit("capture_seal_selfcheck", "linked", n, "", trial, float(total),
                 capture_ms=capture, seal_selfcheck_ms=seal, **shape, **stats)
        for platform, filename in readers:
            if not (root / filename).exists():
                continue
            text = (root / filename).read_text()
            audit = root / f"audit{n}.log"
            if platform == "native" and audit.exists():
                text += audit.read_text()
            times = re.findall(r"verify_ms[=: ]+([.0-9]+)", text)
            for i, ms in enumerate(times):
                emit("verify", platform, n, "", i, float(ms),
                     tamper_rejections=25 if "25/25" in text else "", **sizes)

    graph = root / "graph"
    if graph.exists():
        # Keep the separate Q20 generation packet paired with its own readers.
        proof = graph / "proof"
        assert hashlib.sha256(proof.read_bytes()).hexdigest() == (
            "e06138f393100e11fb6fe4a871c755843c48b9646630b325db6959189e0b1d2a")
        gen = json.loads((graph / "prove.json").read_text())
        reader = json.loads((graph / "graph-native.json").read_text())
        wasm = (graph / "graph-wasm.txt").read_text()
        assert reader["prompt"] == gen["prompt"] == [9419]
        assert reader["generated"] == gen["generated"] == [11]
        assert reader["tamper_rejections"] == 25 and "25/25" in wasm
        assert reader["receipt_bytes"] == gen["receipt_bytes"] == proof.stat().st_size
        sizes = dict(proof_bytes=proof.stat().st_size, statement_bytes=(graph / "statement").stat().st_size)
        emit("graph_generation_and_proof", "q20", 1, 1, 1, gen["generation_and_proof_ms"],
             forward_ms=gen["forward_ms"], **sizes)
        emit("graph_prover", "q20", 1, 1, 1, gen["prove_ms"], **sizes)
        emit("graph_verify", "native", 1, 1, 1, reader["verify_ms"], tamper_rejections=25, **sizes)
        seconds = float(re.search(r"Wasm accepted in ([.0-9]+)s", wasm)[1])
        emit("graph_verify", "simd128-paged", 1, 1, 1, seconds * 1000, tamper_rejections=25, **sizes)


def run(root, name, command, env):
    import pynvml as nv
    nv.nvmlInit()
    print(name, *command, flush=True)
    device = nv.nvmlDeviceGetHandleByIndex(0)
    with ((root / f"{name}.stdout").open("x") as out,
          (root / f"{name}.stderr").open("x") as err,
          (root / f"{name}.samples").open("x") as log):
        samples = csv.writer(log)
        samples.writerow(["monotonic_s", "rss_kib", "vram_mib", "sm_mhz", "mem_mhz", "gpu_pct"])
        with subprocess.Popen(command, stdout=out, stderr=err, env=env) as child:
            while child.poll() is None:
                try:
                    status = Path(f"/proc/{child.pid}/status").read_text()
                except FileNotFoundError:
                    break
                rss = next((int(s.split()[1]) for s in status.splitlines()
                            if s.startswith("VmHWM:")), 0)
                samples.writerow([f"{time.monotonic():.3f}", rss,
                                  nv.nvmlDeviceGetMemoryInfo(device).used >> 20,
                                  nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM),
                                  nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_MEM),
                                  nv.nvmlDeviceGetUtilizationRates(device).gpu])
                time.sleep(0.2)
            if child.wait():
                raise RuntimeError(f"see {err.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=["native", "parallel", "stage", "report"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", type=Path, default=Path("model"))
    parser.add_argument("--cache", default="cache.bin")
    parser.add_argument("--llama", type=Path, default=Path("llama.cpp/build/bin"))
    parser.add_argument("--examples", type=Path, default=Path("target/release/examples"))
    parser.add_argument("--sizes", default="64,256,1024,4096")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    root = args.directory
    if args.workload == "report":
        return report(root)
    root.mkdir(parents=True, exist_ok=True)
    name = args.workload
    env = dict(os.environ)
    if name == "stage":
        env.update(SPLIFF_CUDA_TIMINGS="1", SPLIFF_CUDA_B4="imma", RAYON_NUM_THREADS="8")
        command = [str(args.examples / "co_inference_cuda"), args.cache, str(args.trials), args.sizes]
    else:
        path = args.model / "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
        common = ["-m", str(path), "-ngl", "999", "-b", "2048", "-ub", "512", "-t", "8"]
        if name == "native":
            command = [str(args.llama / "llama-bench"), *common, "-fa", "1",
                       "-p", "512,1024,4096", "-n", "128", "-r", str(args.trials), "-o", "jsonl"]
        else:
            # Active sequences, one independent token and logit per sequence per step.
            command = [str(args.llama / "llama-batched-bench"), *common, "-fa", "on",
                       "-c", "16384", "-npp", ",".join(["1"] * (args.trials + 1)),
                       "-ntg", "128", "-npl", "8,32,64", "--output-format", "jsonl"]
    (root / f"{name}.json").write_text(json.dumps(command) + "\n")
    run(root, name, command, env)


if __name__ == "__main__":
    main()
