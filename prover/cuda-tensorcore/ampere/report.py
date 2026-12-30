"""Join the measured CUDA runs to independent CPU verifier invocations."""
import argparse
import csv
import hashlib
import math
import os
import subprocess
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
import lean_cones


def background():
    # Measure other work on the selected CPUs (include SMT siblings in
    # the affinity mask). Subtract this process and its verifier children.
    import resource
    selected = {f"cpu{i}" for i in os.sched_getaffinity(0)}
    busy = 0
    for line in Path("/proc/stat").read_text().splitlines():
        name, *values = line.split()
        if name in selected:
            ticks = list(map(int, values[:8]))
            busy += sum(ticks) - ticks[3]
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (busy / os.sysconf("SC_CLK_TCK") - time.process_time()
            - usage.ru_utime - usage.ru_stime, time.monotonic())


def check_load(start):
    busy, now = background()
    load = (busy - start[0]) / (now - start[1])
    print(f"Background CPU {load:.2f} cores", file=sys.stderr)
    if load > 0.5:
        raise RuntimeError("discarding contended verification run")


def crosscheck(root, readers, quiet=False):
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    files = sorted(root.glob("*.proof"), key=lambda p: ("-kat." not in p.name, p.name))
    if quiet:
        before = background()
        time.sleep(2)
        check_load(before)
        before = background()
    times = defaultdict(list)
    for proof in files:
        prefix, arm, _ = proof.name.rsplit(".", 2)
        k, work, trial = prefix.split("-")
        kat = trial == "kat"
        public = root / ((prefix if kat else f"{k}-{work}") + ".public")
        cmd = [readers.resolve() / f"verify{k}", "check-kat" if kat else "check",
               work, arm, "0", proof, public]
        result = subprocess.check_output(cmd, env=env, text=True, timeout=5).strip().split(",")
        if (len(result) != 5 or result[:4] != ["ACCEPT", work, k, arm]
                or not 0 < float(result[4]) < math.inf):
            raise ValueError(f"standalone verification failed for {proof.name}")
        if not kat:
            times[work, k, arm].append(float(result[4]))
    if quiet:
        check_load(before)
    print(f"Standalone readers accepted {len(files)} files", file=sys.stderr)
    return times


def report(root, measured=None, lean=False, extended=False):
    # This report describes the compact profile only. A successful
    # unmodified v5 sweep is a separate interoperability measurement.
    vectors = Path(__file__).with_name("cap.sha256").read_text().splitlines()
    works = list(lean_cones.NATIVE)
    if lean:
        works.extend(lean_cones.LEAN)
        vectors.extend(Path(__file__).with_name("lean.sha256").read_text().splitlines())
    expected = [(w, k, arm) for k in ("256", "1024")
                for w in works for arm in ("spliff", "fastbool")]
    names = {f"{k}-{w}.{arm}.proof" for w, k, arm in expected}
    if len(vectors) != len(expected) or {line.split()[1] for line in vectors} != names:
        raise ValueError("incomplete R36 known-answer vectors")
    for v in vectors:
        digest, name = v.split()
        path = root / name.replace(".", "-kat.", 1)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"known-answer mismatch for {name}")
    groups, checks = defaultdict(list), defaultdict(list)
    warm = set()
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
                data = dict(zip(fields, row, strict=True))
                key = tuple(row[1:4])
                work, k, arm = key
                if int(row[4]) == 0:
                    path = root / f"{k}-{work}-kat.{arm}.proof"
                    if key in warm or path.stat().st_size != int(data["bytes"]):
                        raise ValueError(f"invalid warm-up for {key}")
                    warm.add(key)
                    continue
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
    if measured is not None:
        checks = measured
    else:
        with (root / "verify.csv").open(newline="") as f:
            for row in csv.reader(f):
                if not row:
                    continue
                if len(row) != 5 or row[0] != "ACCEPT" or not 0 < float(row[4]) < math.inf:
                    raise ValueError(f"invalid verification {row}")
                checks[tuple(row[1:4])].append(float(row[4]))
    if warm != set(expected):
        raise ValueError("missing deterministic warm-up")
    if groups.keys() != set(expected) or checks.keys() != set(expected):
        raise ValueError("incomplete or unexpected benchmark matrix")
    if len({len(rows) for rows in groups.values()}) != 1 or len({len(v) for v in checks.values()}) != 1:
        raise ValueError("unbalanced trial counts")
    if lean and any(len(values) != 7 for values in (*groups.values(), *checks.values())):
        raise ValueError("the Lean comparison requires seven paired trials and checks")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    # Preserve the paper's exact header. Optional ranges stay available for
    # profiling without changing the published format.
    ranges = [(m, fn) for m in metrics for fn in ("min", "max")] if extended else [
        ("attempts", "max"), ("total", "min"), ("total", "max")]
    writer.writerow(["work", "K", "arm", "b4_rank", "q36_rank", "q36_degree", "q36_modulus",
                     "leaf_rank", "bytes", "min_bytes", "max_bytes",
                     "base_device_bytes", "device_bytes", "trials", "verify_n", "verify", *(["verify_min"] if extended else []), "verify_max", "verify_ge10",
                     *metrics, "attempts_sum",
                     *(m + "_" + end for m, end in ranges), "records_per_s",
                     "live_gbit_s", "padded_gbit_s"])
    for key in expected:
        rows, times = groups[key], checks[key]
        if measured is not None and len(times) != len(rows):
            raise ValueError(f"wrong number of fresh proofs for {key}")
        if [int(r["trial"]) for r in rows] != list(range(1, len(rows)+1)):
            raise ValueError(f"trial sequence for {key}")
        if len({r["digest"] for r in rows}) != len(rows):
            raise ValueError(f"repeated proof for {key}")
        sizes = [int(r["bytes"]) for r in rows]
        work, arity, _ = key
        records = lean_cones.records(work)
        gates = lean_cones.gates(work)
        live = gates * records
        unit = int(arity) * 65536
        padded = ((live + unit - 1) // unit) * unit
        def extreme(metric, end):
            fn = min if end == "min" else max
            if metric == "attempts":
                return fn(attempts)
            return f"{fn(float(r[metric]) for r in rows):.6f}"
        totals = [float(r["total"]) for r in rows]
        attempts = [int(r["attempts"]) for r in rows]
        median = statistics.median(totals)
        writer.writerow([*key, 7 if key[1] == "256" else 8, 20, 64, 2**36 - 303,
                         27, statistics.median(sizes), min(sizes), max(sizes),
                         max(r["base_device_bytes"] for r in rows),
                         max(r["device_bytes"] for r in rows), len(rows), len(times),
                         f"{statistics.median(times):.4f}", *([f"{min(times):.4f}"] if extended else []), f"{max(times):.4f}",
                         sum(t >= 10 for t in times),
                         *(f"{statistics.median(float(r[m]) for r in rows):.6f}" for m in metrics),
                         sum(attempts),
                         *(extreme(*pair) for pair in ranges),
                         f"{records * 1000 / median:.1f}",
                         f"{live / (median * 1e6):.4f}", f"{padded / (median * 1e6):.4f}"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--readers", type=Path, help="cross-check all proofs and time each fresh proof on this host")
    cli.add_argument("--lean", action="store_true", help="include all emitted circuits")
    cli.add_argument("--extended", action="store_true", help="also print per-stage extrema")
    cli.add_argument("--quiet", action="store_true", help="reject contended Linux reader timings")
    args = cli.parse_args()
    if args.quiet and not args.readers:
        cli.error("--quiet requires --readers")
    report(args.directory, crosscheck(args.directory, args.readers, args.quiet) if args.readers else None,
           args.lean, args.extended)
