"""Join the measured CUDA runs to independent CPU verifier invocations."""
import argparse
import csv
import hashlib
import math
import os
import subprocess
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def crosscheck(root, readers):
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    files = sorted(root.glob("*.proof"))
    for proof in files:
        prefix, arm, _ = proof.name.rsplit(".", 2)
        k, work, trial = prefix.split("-")
        kat = trial == "kat"
        public = root / ((prefix if kat else f"{k}-{work}") + ".public")
        cmd = [readers.resolve() / f"verify{k}", "check-kat" if kat else "check",
               work, arm, "0", proof, public]
        result = subprocess.check_output(cmd, env=env, text=True).strip().split(",")
        if len(result) != 5 or result[:4] != ["ACCEPT", work, k, arm]:
            raise ValueError(f"standalone verification failed for {proof.name}")
    print(f"Standalone readers accepted {len(files)} files", file=sys.stderr)


def report(root):
    # This report describes the compact profile only. A successful
    # unmodified v5 sweep is a separate interoperability measurement.
    vectors = Path(__file__).with_name("cap.sha256").read_text().splitlines()
    if len(vectors) != 16:
        raise ValueError("incomplete R36 known-answer vectors")
    for v in vectors:
        digest, name = v.split()
        path = root / name.replace(".", "-kat.", 1)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"known-answer mismatch for {name}")
    groups, checks = defaultdict(list), defaultdict(list)
    metrics = None
    allocation = None
    with (root / "runs.csv").open(newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if row[0] == "DEVICE":
                base, allocated = map(int, row[1:])
                if not 0 < base <= allocated <= 5_800_000_000:
                    raise ValueError("invalid allocation counters")
                allocation = base, allocated
            elif row[0] == "FIELDS":
                fields = row
            elif row[0] == "RUN":
                if allocation is None:
                    raise ValueError("missing per-proof allocation counters")
                base, allocated = allocation
                allocation = None
                if int(row[4]) == 0:
                    continue
                data = dict(zip(fields, row, strict=True))
                key = tuple(row[1:4])
                work, k, arm = key
                path = root / f"{k}-{work}-{row[4]}.{arm}.proof"
                size = path.stat().st_size
                if not 0 < size == int(data["bytes"]) <= 115_000:
                    raise ValueError(f"wire size mismatch for {key}")
                if not 1 <= int(data["attempts"]) <= 65536:
                    raise ValueError(f"invalid attempt count for {key}")
                data["digest"] = hashlib.sha256(path.read_bytes()).digest()
                data["base_device_bytes"] = base
                data["device_bytes"] = allocated
                data["bridge_outer"] = float(data["bridge"]) + float(data["outer"])
                data["gpu_bridge_outer"] = float(data["gpu_bridge"]) + float(data["gpu_outer"])
                data["gpu_total"] = sum(float(data[n]) for n in fields if n.startswith("gpu_"))
                data["wall_minus_gpu"] = float(data["total"]) - data["gpu_total"]
                metrics = fields[6:] + ["bridge_outer", "gpu_bridge_outer", "gpu_total",
                                        "wall_minus_gpu"]
                if not all(math.isfinite(float(data[m])) and float(data[m]) >= 0 for m in metrics):
                    raise ValueError(f"invalid timing for {key}")
                groups[key].append(data)
    with (root / "verify.csv").open(newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            if len(row) != 5 or row[0] != "ACCEPT" or not 0 < float(row[4]) < math.inf:
                raise ValueError(f"invalid verification {row}")
            checks[tuple(row[1:4])].append(float(row[4]))
    expected = [(w, k, arm) for k in ("256", "1024")
                for w in ("sha16", "sha64", "simon", "blake3") for arm in ("spliff", "fastbool")]
    if groups.keys() != set(expected) or checks.keys() != set(expected):
        raise ValueError("incomplete or unexpected benchmark matrix")
    if len({len(rows) for rows in groups.values()}) != 1 or len({len(v) for v in checks.values()}) != 1:
        raise ValueError("unbalanced trial counts")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["work", "K", "arm", "b4_rank", "q36_rank", "q36_degree", "q36_modulus",
                     "leaf_rank", "bytes", "min_bytes", "max_bytes",
                     "base_device_bytes", "device_bytes", "trials", "verify_n", "verify", "verify_max", "verify_ge10",
                     *metrics, "attempts_sum", "attempts_max", "total_min", "total_max", "records_per_s",
                     "live_gbit_s", "padded_gbit_s"])
    for key in expected:
        rows, times = groups[key], checks[key]
        if [int(r["trial"]) for r in rows] != list(range(1, len(rows)+1)):
            raise ValueError(f"trial sequence for {key}")
        if len({r["digest"] for r in rows}) != len(rows):
            raise ValueError(f"repeated proof for {key}")
        sizes = [int(r["bytes"]) for r in rows]
        work, arity, _ = key
        records = 16384 if work == "sha16" else 65536
        gates = {"sha16": 27136, "sha64": 27136, "simon": 17408, "blake3": 18688}[work]
        live = gates * records
        unit = int(arity) * 65536
        padded = ((live + unit - 1) // unit) * unit
        totals = [float(r["total"]) for r in rows]
        attempts = [int(r["attempts"]) for r in rows]
        median = statistics.median(totals)
        writer.writerow([*key, 7 if key[1] == "256" else 8, 20, 64, 2**36 - 303,
                         27, statistics.median(sizes), min(sizes), max(sizes),
                         max(r["base_device_bytes"] for r in rows),
                         max(r["device_bytes"] for r in rows), len(rows), len(times),
                         f"{statistics.median(times):.4f}", f"{max(times):.4f}",
                         sum(t >= 10 for t in times),
                         *(f"{statistics.median(float(r[m]) for r in rows):.6f}" for m in metrics),
                         sum(attempts), max(attempts),
                         f"{min(totals):.6f}", f"{max(totals):.6f}", f"{records * 1000 / median:.1f}",
                         f"{live / (median * 1e6):.4f}", f"{padded / (median * 1e6):.4f}"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--readers", type=Path, help="cross-check every proof with the host readers")
    args = cli.parse_args()
    if args.readers:
        crosscheck(args.directory, args.readers)
    report(args.directory)
