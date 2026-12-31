#!/usr/bin/env python3
"""Compare verified whole proofs across engines and host thread counts.

cargo build --locked --release -p spliff-cli --features folded-profile --example fleet_profile
python3 benchmarks/e2e/folded_sweep.py --engines cpu metal --threads 4 8 --pitch auto 8 \
    --case sha256:1024:b4 --case rv64im:1024:pm60 --output samples.jsonl
python3 benchmarks/e2e/folded_sweep.py --report samples.jsonl --rss-mib 512 --bytes 102400

Each sample gets fresh processes for proving and one-worker verification.
First ms combines the prover process wall time with verifier initialization
and cold verification. Verify ms uses a prepared key and fresh projections.
RSS is the process high-water mark. Device allocations are separate. Measured
limits filter completed runs; they do not constrain the allocator. Times
inside a span can overlap other spans. Never add arbitrary spans together.
Pitch 8 delays materializing bound row values until eight remain. Auto
uses the original schedule of each engine. Both keep the wire format.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

LEAF = ("logup_commit", "logup", "leaf_linear", "open_columns")


def positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def fields(line):
    return dict(kv.split("=", 1) for kv in line.split() if "=" in kv)


def record(text, key):
    [line] = (line for line in text.splitlines() if line.startswith(key + "="))
    return fields(line)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def invoke(cmd, env):
    start = time.monotonic()
    p = subprocess.run(cmd, check=False, env=env, capture_output=True, text=True)
    wall = 1000 * (time.monotonic() - start)
    out = p.stdout + "\n" + p.stderr
    if p.returncode:
        raise RuntimeError(out.strip().splitlines()[-1] if out.strip() else f"exit {p.returncode}")
    return out, wall


def sample(binary, directory, cfg):
    env = dict(
        os.environ,
        SPLIFF_ENGINE=cfg["engine"],
        SPLIFF_RANGE_PITCH=cfg["pitch"],
        SPLIFF_FOLDED_ROUTES="1",
        RAYON_NUM_THREADS=str(cfg["threads"]),
        SPLIFF_FRESH_POINTS="1",
    )
    env.pop("SPLIFF_FOLDED_TIMINGS", None)
    cmd = [binary, cfg["job"], cfg["count"], cfg["mode"], str(cfg["tag"]), directory]
    if sys.platform == "darwin":
        cmd = ["/usr/bin/time", "-l", *cmd]
    out, wall = invoke(cmd, env)
    verify, _ = invoke([binary, "verify", directory], dict(env, RAYON_NUM_THREADS="1"))
    if "verify_hiding=true rejected=25/25" not in verify:
        raise ValueError("missing verification or tamper checks")
    job = record(out, "job")
    if (
        int(job["threads"]) != cfg["threads"]
        or job["mode"] != cfg["mode"]
        or int(job["profile"]) != cfg["tag"]
    ):
        raise ValueError("profile, mode or worker count mismatch")
    selected = record(out, "selected")["selected"]
    if cfg["pitch"] != "auto" and f"range_policy={cfg['pitch']}" not in out.splitlines():
        raise ValueError("this proof did not enter the requested range schedule")
    times = record(out, "prove_ms")
    routes = [fields(s) for s in out.splitlines() if s.startswith("folded_route ")]
    if not routes or not all(r["requested"] == selected for r in routes):
        raise ValueError("missing or inconsistent route trace")
    wire = record(out, "columns")
    proof = directory / "proof.bin"
    if int(times["bytes"]) != proof.stat().st_size:
        raise ValueError("wrong serialized proof length")
    rss = int(times["rss_kib"]) * 1024
    if sys.platform == "darwin":
        rss = int(re.search(r"(\d+)\s+maximum resident set size", out)[1])
    if rss <= 0:
        raise ValueError("no process RSS measurement on this platform")
    spans = {k: float(v) for k, v in times.items() if k not in ("prove_ms", "bytes", "rss_kib")}
    if not all(k in spans for k in LEAF[:3]) or not any(r["stage"] == "logup_open" for r in routes):
        raise ValueError("missing LogUp profile")
    return dict(
        cfg,
        selected=selected,
        columns=wire["columns"],
        k=record(out, "k")["k"],
        srel=digest(directory / "relation.srel"),
        statement=digest(directory / "statement.bin"),
        proof=digest(proof),
        bytes=proof.stat().st_size,
        response=int(wire["response_bytes"]),
        rss=rss,
        wall_ms=wall,
        prove_ms=float(times["prove_ms"]),
        verify_ms=float(record(verify, "verify_ms")["verify_ms"]),
        init_ms=float(record(verify, "init_vk_ms")["init_vk_ms"]),
        cold_ms=float(record(verify, "cold_ms")["cold_ms"]),
        spans=spans,
        routes=routes,
    )


def run(args):
    binary = args.binary.resolve(strict=True)
    configs = list(itertools.product(args.engines, args.threads, args.pitch))
    if len(configs) != len(set(configs)):
        raise ValueError("duplicate schedule")
    cases = args.case or ["sha256:1024:b4"]
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate case")
    common = {
        "binary": digest(binary),
        "host": platform.node(),
        "machine": platform.machine(),
        "tag": args.tag,
        "repeats": args.repeats,
    }
    with args.output.open("x") as f:
        for case in cases:
            job, count, mode = case.split(":")
            for i in range(args.repeats):
                for engine, threads, pitch in configs if i % 2 == 0 else reversed(configs):
                    cfg = dict(
                        common,
                        job=job,
                        count=count,
                        mode=mode,
                        engine=engine,
                        threads=threads,
                        pitch=pitch,
                        trial=i,
                    )
                    print(job, count, mode, engine, threads, pitch, i + 1, file=sys.stderr, flush=True)
                    with tempfile.TemporaryDirectory() as d:
                        try:
                            row = sample(binary, Path(d), cfg)
                        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as e:
                            row = dict(cfg, error=str(e))
                    print(json.dumps(row), file=f, flush=True)


def summarize(rows):
    """Keep schedule decisions separate from overlapping diagnostic timers."""
    if {r["trial"] for r in rows} != set(range(rows[0]["repeats"])) or len(rows) != rows[0]["repeats"]:
        raise ValueError("duplicate or missing schedule samples")
    if len({r["proof"] for r in rows}) != len(rows):
        raise ValueError("receipt reused between repeats")
    if len({r["selected"] for r in rows}) != 1:
        raise ValueError("selected engine changed between repeats")
    for r in rows:
        for k in ("prove_ms", "wall_ms", "init_ms", "cold_ms", "verify_ms", "rss", "bytes"):
            if not math.isfinite(r[k]) or r[k] <= 0:
                raise ValueError(f"invalid {k}")
    diagnostic = defaultdict(list)
    fallback = set()
    for r in rows:
        spans = r["spans"]
        share = 100 / r["prove_ms"]
        diagnostic["logup_leaf"].append(sum(spans.get(k, 0) for k in LEAF) * share)
        for name, ms in spans.items():
            if name not in LEAF:
                diagnostic[name].append(ms * share)
        if not r["selected"].startswith("spliff-cpu"):
            for route in r["routes"]:
                if route["path"].startswith("host") and route["reason"] != "leaf":
                    fallback.add(f"{route['stage']}@{route['layer']}({route['reason']})")
    shares = sorted(((median(v), k) for k, v in diagnostic.items() if len(v) == len(rows)), reverse=True)

    def med(key):
        return median(r[key] for r in rows)

    return {
        "prove": med("prove_ms"),
        "verify": med("verify_ms"),
        # A fresh prove process, verifier key init and first verification.
        # Exclude warmup, subsequent verification and negative controls.
        "first": median(r["wall_ms"] + r["init_ms"] + r["cold_ms"] for r in rows),
        "peak": max(r["rss"] for r in rows) / 2**20,
        "size": max(r["bytes"] for r in rows),
        "leaf": median(diagnostic["logup_leaf"]),
        "hot": shares[:3],
        "fallback": ",".join(sorted(fallback)) or "-",
    }


def report(args, paths):
    cases = defaultdict(lambda: defaultdict(list))
    failed = False
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            label = f"{r['engine']}/{r['threads']}/{r.get('pitch', 'auto')}"
            if "error" in r:
                print(r["host"], r["job"], label, r["error"], file=sys.stderr)
                failed = True
                continue
            key = tuple(r[k] for k in ("host", "binary", "job", "count", "mode", "tag", "columns", "k"))
            cases[key][label].append(r)
    if not cases:
        raise SystemExit("No verified measurements")
    for key, groups in cases.items():
        host, binary, job, count, mode, tag, cols, k = key
        print(f"\n{host} {binary[:10]}  {job} × {count}  {mode} tag={tag} columns={cols} K={k}")
        inputs = {(r["srel"], r["statement"]) for group in groups.values() for r in group}
        if len(inputs) != 1:
            raise ValueError("cannot compare different relation or statement digests")
        stats = {}
        for label, rows in groups.items():
            try:
                stats[label] = summarize(rows)
            except ValueError as e:
                print(label, e, file=sys.stderr)
                failed = True
        print(
            "Engine/jobs/pitch   Prove ms  First ms  Verify ms  Max MiB  Max bytes  Leaf %   Largest spans (% prove)   Host routes outside leaf"
        )
        eligible = []
        for label, s in sorted(stats.items(), key=lambda item: item[1][args.goal]):
            hot = " ".join(f"{name}={pct:.1f}" for pct, name in s["hot"])
            print(
                f"{label:<19} {s['prove']:8.1f} {s['first']:9.1f} {s['verify']:10.2f} "
                f"{s['peak']:8.1f} {s['size']:10} {s['leaf']:7.1f}   {hot}   {s['fallback']}"
            )
            if (args.rss_mib is None or s["peak"] <= args.rss_mib) and (
                args.bytes is None or s["size"] <= args.bytes
            ):
                eligible.append(label)
        if eligible:
            print(f"Lowest measured {args.goal} time within limits: {eligible[0]}")
        else:
            print("No schedule within limits")
            failed = True
    return int(failed)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="new JSONL file to create")
    action.add_argument("--report", type=Path, nargs="+", help="analyze existing runs without rebuilding")
    p.add_argument(
        "--binary",
        type=Path,
        default=Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "release/examples/fleet_profile",
    )
    p.add_argument("--engines", nargs="+", default=["cpu"])
    p.add_argument("--threads", type=positive, nargs="+", default=[4])
    p.add_argument("--pitch", nargs="+", choices=("auto", "8"), default=["auto"])
    p.add_argument("--case", action="append", help="JOB:COUNT:b4|pm60|wide, repeat for multiple workloads")
    p.add_argument("--repeats", type=positive, default=3)
    p.add_argument("--tag", type=int, choices=range(1, 5), default=2)
    p.add_argument("--rss-mib", type=positive)
    p.add_argument("--bytes", type=positive)
    p.add_argument("--goal", choices=("prove", "first", "verify"), default="first")
    args = p.parse_args()
    if args.output:
        if any(not re.fullmatch(r"[\w-]+:[1-9]\d*:(b4|pm60|wide)", case) for case in args.case or []):
            p.error("expected JOB:COUNT:b4|pm60|wide")
        run(args)
    return report(args, args.report or [args.output])


if __name__ == "__main__":
    sys.exit(main())
