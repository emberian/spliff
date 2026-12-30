#!/usr/bin/env python3
"""Run a warm-up and seven fresh proofs in a separate process per case."""
import argparse
import csv
import itertools
import os
from pathlib import Path
import subprocess
import time

parser = argparse.ArgumentParser()
parser.add_argument("engine")
parser.add_argument("device")
parser.add_argument("out", type=Path)
parser.add_argument("--gpu-busy", type=Path)
parser.add_argument("--nvidia-smi", help="path to nvidia-smi for idle checks")
parser.add_argument("--resident", action="store_true")
parser.add_argument("--cases", nargs="+", help="e.g. sha256:16384:256")
parser.add_argument("--max-busy", default=2.5, type=float, help="background CPU cores")
args = parser.parse_args()
args.out.mkdir(exist_ok=True)
fields = "trial commit_ms project_gram_ms fold_mix_ms leaf_ms outer_ms prove_ms verify_ms rss_kib bytes attempts rejected".split()
cases = list(itertools.product(["simon128", "sha256", "blake3"], [16384, 65536], [256, 1024]))
cases.sort(key=lambda x: x[1])
if args.cases:
    cases = [(c, int(n), int(k)) for c,n,k in (case.split(":") for case in args.cases)]

def ticks():
    v = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(v) - v[3] - v[4]

def wait_idle():
    while True:
        a = ticks()
        start = time.monotonic()
        time.sleep(1)
        busy = (ticks() - a) / os.sysconf("SC_CLK_TCK") / (time.monotonic()-start)
        if busy < args.max_busy and (not args.gpu_busy or int(args.gpu_busy.read_text()) < 5):
            if not args.nvidia_smi:
                return busy
            value = subprocess.check_output([args.nvidia_smi, "--query-gpu=utilization.gpu",
                                             "--format=csv,noheader,nounits"], text=True)
            print("pre-run GPU utilization", value.strip(), flush=True)
            if int(value.strip()) <= 5:
                return busy
        print(f"waiting for quiet window ({busy:.1f} active cores)", flush=True)
        time.sleep(4)

def process_cpu(pid):
    # The driver runs a single multi-threaded process with no children.
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(stat[11]) + int(stat[12])


def measure(stem, cone, n, k):
    cmd = [args.engine, "../cones/"+cone+".cone", str(n), str(k), "7", str(stem)]
    if args.resident:
        cmd.append("resident")
    rows = []
    hz = os.sysconf("SC_CLK_TCK")
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          env=dict(os.environ, PM60_CONTROL="1")) as proc:
        trial = 0
        warm = False
        while trial <= 7:
            if not warm:
                busy = wait_idle()
                load = os.getloadavg()[0]
                print(stem, load, flush=True)
            requested = trial if warm else 0
            before, own = ticks(), process_cpu(proc.pid)
            start = time.monotonic()
            print(requested, file=proc.stdin, flush=True)
            line = proc.stdout.readline().rstrip()
            elapsed = time.monotonic()-start
            total = (ticks()-before) / (hz*elapsed)
            external = total - (process_cpu(proc.pid)-own) / (hz*elapsed)
            print(line, f"background={external:.2f}", flush=True)
            values = line.split(",")
            if len(values)!=len(fields) or values[-1]!="25" or int(values[0])!=requested:
                raise RuntimeError("incomplete trial")
            if external > args.max_busy:
                print("discard trial and warm up again", flush=True)
                warm = False
                continue
            if requested:
                rows.append([args.device,cone,n,k,f"{load:.2f}",f"{busy:.2f}",f"{total:.2f}"]+values)
                trial += 1
            else:
                warm = True
                trial = max(trial, 1)
        print(-1, file=proc.stdin, flush=True)
        if proc.wait() or len(rows)!=7:
            raise RuntimeError("incomplete")
    with stem.with_suffix(".csv").open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["device","circuit","instances","k","load1","pre_active_cores","total_active_cores"]+fields)
        writer.writerows(rows)


for cone, n, k in cases:
    stem = args.out / f"{cone}-{n}-{k}"
    if not stem.with_suffix(".csv").exists():
        measure(stem, cone, n, k)
