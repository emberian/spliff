#!/usr/bin/env python3
"""Measure standalone RV64IM receipts on Linux. Run with the release CLI path."""
import argparse
import csv
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

GUESTS = ("fibonacci", "sha256", "chacha20", "ipv4", "mul_chain50", "mul_chain88", "ram_pointer_chase")
HEADER = ("guest", "relation", "blocks", "instructions", "fold_k", "threads", "verify_cpu",
          "rows", "wires", "hints", "committed_bits_per_instruction", "prepare_ms",
          "prove_ms", "prove_mhz", "effective_mhz", "proof_bytes", "peak_rss_kib",
          "verify_1core_ms", "verify_process_1core_ms", "load1")


def run(cmd, threads):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=1800)
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:])
    return result.stdout


def tamper_sweep(cmd, proof, receipt):
    # Change one bit at a time, including the first and last receipt bytes.
    # A process crash or an I/O error is not a successful rejection.
    rejected = {"spliff: receipt rejected", "spliff: malformed SPLF60 receipt",
                "spliff: invalid rollup proof"}
    with proof.open("r+b", buffering=0) as f:
        for i in range(25):
            pos = i * (len(receipt) - 1) // 24
            f.seek(pos)
            f.write(bytes([receipt[pos] ^ (1 << (i % 8))]))
            result = subprocess.run(cmd, env=dict(os.environ, RAYON_NUM_THREADS="1"),
                                    text=True, capture_output=True, timeout=1800)
            f.seek(pos)
            f.write(receipt[pos:pos + 1])
            if result.returncode != 1 or result.stderr.strip() not in rejected:
                raise RuntimeError(f"unexpected verification result at byte {pos}: {result}")
    return 25


def measure(cli, guest, n, k, threads, cpu, tamper=False, engine="cpu", allow_host_fold=False):
    blocks = n if guest == "state_rollup" else 0
    kind = "compiled" if blocks else "loop" if guest == "fibonacci" else "trace"
    with tempfile.TemporaryDirectory(dir=".") as directory:
        root = Path(directory)
        proof, public, key = [root / x for x in ("receipt", "public", "relation")]
        workload = (["rollup-chain", "--blocks", str(n)] if blocks > 1 else
                    ["rollup-block"] if blocks else [guest, "--rows", str(n)])
        options = ["--engine", engine, "--profile", "zero-abort",
                   "--out", proof, "--statement", public]
        if not blocks:
            options.extend(["--srel", key])
        if k == 1024:
            options.extend(["--fold-k", "1024"])
        load = os.getloadavg()[0]
        cmd = [cli, "rv64im", *workload, *options]
        if engine != "cpu":
            cmd = ["env", "SPLIFF_FOLDED_TIMINGS=1", *cmd]
        out = run(["/usr/bin/time", "-f", "RSS=%M", *cmd], threads)
        residency = ()
        if engine != "cpu":
            flag = re.search(r"folded resident=(true|false) ", out)
            if not flag or (flag[1] != "true" and not allow_host_fold):
                raise RuntimeError(f"{engine} did not run a resident fold: {out[-1500:]}")
            residency = (flag[1],)
        if "standalone verify" not in out or (k == 1024 and "Fold K=1024" not in out):
            raise RuntimeError(out[-1000:])
        cols = re.findall(r"rows=(\d+) wires=(\d+) hints=(\d+)", out)
        rows, widths, hints = zip(*cols)
        instructions = int(re.search(r"(\d+) retirements", out)[1]) if blocks else n
        bits = sum(int(r) * int(w) for r, w in zip(rows, widths))
        prep = float(re.search(r"prepared in ([.\d]+) ms", out)[1])
        prove = float(re.search(r"prove ([.\d]+) ms", out)[1])
        rss = int(re.search(r"RSS=(\d+)", out)[1])
        if k != min(1 << (max(map(int, rows)) - 1).bit_length(), 1024 if k == 1024 else 128):
            raise ValueError("unexpected fold arity")
        # Validate the actual folded table summaries in the SPLF60 v2 header.
        receipt = proof.read_bytes()
        count = struct.unpack_from("<H", receipt, 74)[0]
        if receipt[:8] != b"SPLF60\x02\x00" or receipt[73] not in (4, 5) or count != len(rows):
            raise ValueError("expected a standalone folded receipt")
        for i, r in enumerate(rows):
            summary = struct.unpack_from("<HQIH", receipt, 76 + i * 48)
            if summary != (i, int(r), (int(r) + k - 1) // k, 1):
                raise ValueError("unexpected fold panel count")
        verify = (["rv64im", "verify-rollup", str(blocks)] if blocks else ["verify", key])
        durations, elapsed = [], []
        cmd = ["taskset", "-c", str(cpu), cli, *verify, public, proof]
        for _ in range(3):
            start = perf_counter()
            report = run(cmd, 1)
            elapsed.append(1000 * (perf_counter() - start))
            m = re.search(r"standalone verify ([.\d]+) (ms|µs)", report)
            durations.append(float(m[1]) / (1000 if m[2] == "µs" else 1))
        extra = (tamper_sweep(cmd, proof, receipt),) if tamper else ()
        return (guest, kind, blocks, instructions, k, threads, cpu, "+".join(rows),
                "+".join(widths), "+".join(hints), f"{bits/instructions:.4f}", prep,
                prove, f"{instructions/(1000*prove):.6f}",
                f"{instructions/(1000*(prep+prove)):.6f}", proof.stat().st_size,
                rss, f"{median(durations):.4f}", f"{median(elapsed):.3f}", f"{load:.2f}",
                *extra, *residency)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cli", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--engine", choices=("cpu", "vulkan", "cuda"), default="cpu",
                   help="GPU runs require a resident fold")
    p.add_argument("--allow-host-fold", action="store_true",
                   help="record GPU fallback when measuring an older baseline")
    p.add_argument("--guest", choices=(*GUESTS, "state_rollup"), action="append")
    p.add_argument("--fold-k", type=int, choices=(1, 4, 128, 1024), help="only measure this arity")
    p.add_argument("--tamper", action="store_true", help="require 25 single-bit rejections per proof")
    allowed = sorted(os.sched_getaffinity(0))
    p.add_argument("--verify-cpu", type=int, default=allowed[len(allowed) // 2])
    args = p.parse_args()
    if args.engine != "cpu" and args.fold_k != 128:
        p.error("use --fold-k 128 for resident GPU measurements")
    if args.verify_cpu not in allowed or args.threads < 1:
        p.error("use an allowed verification CPU and a positive thread count")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER + (("tamper_rejections",) if args.tamper else ())
                    + (("resident",) if args.engine != "cpu" else ()))
    # The chase first builds 8192 nodes at ten retirements per node.
    # Compact Fibonacci and the longer multiply loop have fewer than
    # 513 active rows at 8192 instructions, too few for K=1024.
    jobs = [(g, n, 128) for g in GUESTS
            for n in ((131072,) if g == "ram_pointer_chase" else (8192, 65536))]
    wide_rows = {"ram_pointer_chase": 131072, "fibonacci": 65536, "mul_chain88": 65536,
                 "chacha20": 65536, "ipv4": 65536}
    jobs.extend((g, wide_rows.get(g, 8192), 1024) for g in GUESTS)
    jobs.extend([("state_rollup", 1, 1), ("state_rollup", 3, 4),
                 ("state_rollup", 1024, 128), ("state_rollup", 1024, 1024)])
    for guest, n, k in jobs:
        if args.guest and guest not in args.guest:
            continue
        if args.fold_k is not None and args.fold_k != k:
            continue
        writer.writerow(measure(args.cli.resolve(), guest, n, k, args.threads, args.verify_cpu,
                                args.tamper, args.engine, args.allow_host_fold))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
