"""Check a real SHA forest proof with a fresh standalone CPU verifier."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def file_bytes(path):
    flag = "-f%z" if sys.platform == "darwin" else "-c%s"
    return int(subprocess.check_output(["stat", flag, str(path)]))


def measure(name, cmd, timeout):
    time_flag = "-l" if sys.platform == "darwin" else "-v"
    start = time.perf_counter_ns()
    proc = subprocess.run(["/usr/bin/time", time_flag, *cmd], capture_output=True, text=True, timeout=timeout)
    wall = round((time.perf_counter_ns() - start) / 1e6, 3)
    print(proc.stdout, end="", flush=True)
    if proc.returncode:
        sys.stderr.write(proc.stderr)
        proc.check_returncode()
    if sys.platform == "darwin":
        rss = int(re.search(r"(\d+)\s+maximum resident set size", proc.stderr)[1])
        footprint = int(re.search(r"(\d+)\s+peak memory footprint", proc.stderr)[1])
    else:
        rss = int(re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", proc.stderr)[1]) * 1024
        footprint = rss
    stats = {
        name + "_ms": float(re.search(rf"\b{name}_ms=([\d.]+)", proc.stdout)[1]),
        name + "_wall_ms": wall,
        name + "_peak_rss_bytes": rss,
        name + "_peak_footprint_bytes": footprint,
    }
    print(json.dumps(stats), flush=True)
    return proc.stdout, stats


parser = argparse.ArgumentParser()
parser.add_argument("--large", action="store_true")
parser.add_argument("--tamper", action="store_true")
parser.add_argument("--probes25", action="store_true", help="5 framing, 8 single, 4 multi and 8 public probes")
parser.add_argument("--keep", action="store_true", help="retain the proof and public root under tmp")
args = parser.parse_args()
count = "262144" if args.large else "64"
os.environ["TMPDIR"] = str(Path("tmp").resolve())
with (nullcontext(tempfile.mkdtemp(dir="tmp")) if args.keep else tempfile.TemporaryDirectory(dir="tmp")) as directory:
    if args.keep:
        print("Keeping proof and statement in", os.path.relpath(directory), flush=True)
    public, proof = (Path(directory) / name for name in ("root", "proof"))
    verifier = ["./stream-verify", "verify-zk", "sha", count]
    timeout = None if args.large else 300
    load = os.getloadavg()[0]
    prover, stats = measure("prove", ["./stream", "prove-zk", "sha", count, public, proof], timeout)
    length = file_bytes(proof)
    stats["load_average_at_start"] = round(load, 1)
    stats["metal"] = "metal=1" in prover
    for name in ("trace", "commit", "proj", "gram", "fold", "sumcheck", "tie", "outer_cap"):
        stats[name + "_ms"] = float(re.search(rf"\b{name}_ms=([\d.]+)", prover)[1])
    if ("trace_scratch_bytes=0" not in prover or os.path.getsize(public) != 32
            or not proof.read_bytes().startswith(b"SPLF")):
        raise ValueError("invalid trace, public input or proof")
    result, verify_stats = measure("verify", [*verifier, public, proof], timeout)
    if "public_replay=0" not in result:
        raise ValueError("verifier replay")
    stats.update(verify_stats, format="SPLF", leaves=int(count), trace_scratch_bytes=0, public_replay=0,
                 disk_bytes=length, public_bytes=os.path.getsize(public))
    if args.tamper or args.probes25:
        start = time.perf_counter_ns()
        line = subprocess.check_output(["python3", "-B", "../../scripts/test_proof_tampering.py",
                                        "--public", public, "--proof", proof, "--samples",
                                        "8" if args.probes25 else "20", "--multi", "4",
                                        "--tamper-public", "--timeout", "3600",
                                        "--", *verifier], text=True)
        stats["tamper_wall_ms"] = round((time.perf_counter_ns() - start) / 1e6, 3)
        counts = re.search(r"(\d+)/(\d+) bit/frame tampers REJECTED \(0 false accepts\)", line)
        if (not counts or counts[1] != counts[2] or os.path.getsize(proof) != length
                or int(counts[2]) != (25 if args.probes25 else 37)):
            raise ValueError("tampering or proof length")
        print(line, end="")
        stats.update(tampers_rejected=int(counts[1]), tampers_tried=int(counts[2]), false_accepts=0)
        if args.large:
            Path("results").mkdir(exist_ok=True)
            Path("results/sha-262144-spliff.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)
