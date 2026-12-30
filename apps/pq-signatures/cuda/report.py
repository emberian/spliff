"""Join one measured CUDA sweep to standalone CPU verifier timings."""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Arity, signatures, segments per signature, compressions per segment.
PROFILES = {
    "leanxmss-blake3": (1024, 1408, 2, 147),
    "leanxmss-sha256": (1024, 1408, 2, 148),
    "slh-dsa-64": (512, 64, 8, 544),
}
STAGES = ["trace", "commit", "projection", "gram", "leaf", "bridge", "outer"]
WARM = 5
CHECKS = 9


def runs(root):
    rows = defaultdict(dict)
    with (root / "runs.csv").open(newline="") as f:
        for row in csv.reader(f):
            if not row or row[0] == "IDLE":
                continue
            if row[0] != "RUN" or len(row) != 10 + 2 * len(STAGES) or row[1] not in PROFILES:
                raise ValueError(f"unexpected record {row}")
            profile, trial = row[1], int(row[2])
            values = list(map(float, row[3:]))
            if trial in rows[profile] or not all(math.isfinite(x) and x >= 0 for x in values):
                raise ValueError(f"invalid trial {profile} {trial}")
            data = dict(zip(["wall", "gpu", "bytes", "host", "device", "batch", "attempts"], values))
            data.update(zip(STAGES, values[7::2]))
            data.update(zip(["gpu_" + s for s in STAGES], values[8::2]))
            proof = root / f"{profile}-{trial}.proof"
            public = root / f"{profile}-{trial}.public"
            if not 0 < proof.stat().st_size == data["bytes"] < 115_000:
                raise ValueError(f"wire size of {proof.name}")
            if public.stat().st_size != 68 * PROFILES[profile][1]:
                raise ValueError(f"public size of {public.name}")
            if not data["gpu"] <= data["wall"] or not 1 <= data["attempts"] <= 65536:
                raise ValueError(f"invalid counters {profile} {trial}")
            rows[profile][trial] = data
    for profile in PROFILES:
        if sorted(rows[profile]) != list(range(WARM + 1)):
            raise ValueError(f"incomplete trials for {profile}")
    return rows


def checks(path):
    times, peaks = defaultdict(list), defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.reader(f):
            if len(row) != 3 or row[1] not in PROFILES:
                raise ValueError(f"unexpected record {row}")
            if row[0] == "ACCEPT" and 0 < float(row[2]) < math.inf:
                times[row[1]].append(float(row[2]))
            elif row[0] == "PEAK" and int(row[2]) > 0:
                peaks[row[1]].append(int(row[2]))
            else:
                raise ValueError(f"unexpected record {row}")
    for profile in PROFILES:
        if len(times[profile]) != CHECKS or len(peaks[profile]) != CHECKS:
            raise ValueError(f"incomplete verification of {profile} in {path}")
    return times, peaks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("verify", nargs="+", help="LABEL=verify.csv for each CPU")
    args = cli.parse_args()
    rows = runs(args.results)
    hosts = {}
    for item in args.verify:
        label, _, path = item.partition("=")
        if not label.isidentifier() or label in hosts:
            raise ValueError("invalid verifier label")
        hosts[label] = checks(Path(path))
    fields = ["profile", "arity", "signatures", "compressions", "padded_compressions", "warm_trials",
              "prove_wall_ms", "prove_wall_min_ms", "prove_wall_max_ms", "cold_wall_ms",
              "prove_gpu_ms", "prove_gpu_min_ms", "prove_gpu_max_ms",
              "proof_bytes", "proof_min_bytes", "proof_max_bytes", "public_bytes", "batch_bytes",
              "host_peak_bytes", "device_bytes", "attempts_max"]
    fields += [s + "_ms" for s in STAGES] + ["gpu_" + s + "_ms" for s in STAGES]
    for label in hosts:
        fields += [f"verify_{label}_ms", f"verify_{label}_min_ms", f"verify_{label}_max_ms",
                   f"verify_{label}_peak_kb", f"verify_{label}_n"]
    out = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
    out.writeheader()
    for profile, (arity, count, segments, calls) in PROFILES.items():
        warm = [rows[profile][t] for t in range(1, WARM + 1)]
        every = list(rows[profile].values())

        def spread(key, data=warm):
            values = [x[key] for x in data]
            return statistics.median(values), min(values), max(values)

        wall, gpu, size = spread("wall"), spread("gpu"), spread("bytes")
        if len({x["device"] for x in every}) != 1 or len({x["batch"] for x in every}) != 1:
            raise ValueError("allocation changed between trials")
        record = {
            "profile": profile, "arity": arity, "signatures": count,
            "compressions": count * segments * calls,
            "padded_compressions": arity * (1 if segments == 8 else 3) * calls,
            "warm_trials": WARM,
            "prove_wall_ms": f"{wall[0]:.3f}", "prove_wall_min_ms": f"{wall[1]:.3f}",
            "prove_wall_max_ms": f"{wall[2]:.3f}", "cold_wall_ms": f"{rows[profile][0]['wall']:.3f}",
            "prove_gpu_ms": f"{gpu[0]:.3f}", "prove_gpu_min_ms": f"{gpu[1]:.3f}",
            "prove_gpu_max_ms": f"{gpu[2]:.3f}",
            "proof_bytes": int(size[0]), "proof_min_bytes": int(size[1]), "proof_max_bytes": int(size[2]),
            "public_bytes": 68 * count, "batch_bytes": int(every[0]["batch"]),
            "host_peak_bytes": int(max(x["host"] for x in every)),
            "device_bytes": int(every[0]["device"]),
            "attempts_max": int(max(x["attempts"] for x in warm)),
        }
        for stage in STAGES:
            record[stage + "_ms"] = f"{spread(stage)[0]:.3f}"
            record["gpu_" + stage + "_ms"] = f"{spread('gpu_' + stage)[0]:.3f}"
        for label, (times, peaks) in hosts.items():
            t = times[profile]
            record.update({
                f"verify_{label}_ms": f"{statistics.median(t):.3f}",
                f"verify_{label}_min_ms": f"{min(t):.3f}", f"verify_{label}_max_ms": f"{max(t):.3f}",
                f"verify_{label}_peak_kb": max(peaks[profile]), f"verify_{label}_n": len(t)})
        out.writerow(record)


if __name__ == "__main__":
    main()
