#!/usr/bin/env python3
"""Measure complete Linux receipt processes. Run after building the selected apps."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

APPS = Path(__file__).resolve().parent.parent
CASES = {
    "core8": ("semvm-contracts", "./wordcone cpu core 8 0", "./check verify core 8 0"),
    "ilp": ("certified-optimization", "./bench ilp", "./verify"),
    "seed-simon": ("homomorphic-delegation", "./suite seed simon", "./verify"),
    "small": ("heterogeneous-dag", "./prove", "./verify"),
    "spl256": ("semvm-contracts", "./wordcone cpu spl 256 0", "./check verify spl 256 0"),
    "core256": ("semvm-contracts", "./wordcone cpu core 256 0", "./check verify core 256 0"),
    "evm256": ("semvm-contracts", "./wordcone cpu evm 256 0", "./check verify evm 256 0"),
    "evm8": ("semvm-contracts", "./wordcone cpu evm 8 0", "./check verify evm 8 0"),
    "sem64": ("semvm-contracts", "./wordcone cpu sem 64 0", "./check verify sem 64 0"),
    "auction": ("certified-optimization", "./bench auction", "./verify"),
    "flow": ("certified-optimization", "./bench flow", "./verify"),
    "wide": ("heterogeneous-dag", "./prove", "./verify"),
}
for circuit in ("sha", "simon"):
    for mode in ("seed", "tape", "delta", "stream"):
        CASES[f"{mode}-{circuit}"] = ("homomorphic-delegation", f"./suite {mode} {circuit}", "./verify")


def busy():
    # Host CPU seconds, excluding idle, iowait and duplicated guest time.
    with open("/proc/stat") as f:
        ticks = list(map(int, f.readline().split()[1:9]))
    return (sum(ticks) - ticks[3] - ticks[4]) / os.sysconf("SC_CLK_TCK")


def quiet(lock):
    while True:
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
        # Never hold up the shared queue while waiting for other work.
        for _ in range(3):
            start, before = time.monotonic(), busy()
            time.sleep(1)
            if busy() - before < time.monotonic() - start:
                return
        if lock:
            fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(1)


def measure(cmd, cwd, lock):
    while True:
        quiet(lock)
        before = busy()
        start = time.monotonic()
        # wait4 returns this child's own peak RSS in KiB, independent of
        # previous trials and of the Python harness's high water mark.
        with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL) as p:
            _, status, usage = os.wait4(p.pid, 0)
            elapsed = time.monotonic() - start
            p.returncode = os.waitstatus_to_exitcode(status)
            if p.returncode:
                raise subprocess.CalledProcessError(p.returncode, cmd)
        other = busy() - before - usage.ru_utime - usage.ru_stime
        # Allow one background core and two ticks of accounting jitter.
        if other <= elapsed + 2 / os.sysconf("SC_CLK_TCK"):
            return round(1000 * elapsed, 3), usage.ru_maxrss, round(other / elapsed, 3)
        print(f"Retrying {cmd[0]} after concurrent load ({other / elapsed:.2f} cores)", file=sys.stderr)


def run(name, cpu, trials, lock):
    app, prover, checker = CASES[name]
    cwd = APPS / app
    tmp = cwd / "tmp"
    tmp.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as work:
        prefix = Path(work) / "job"
        public, proof = prefix.with_suffix(".public"), prefix.with_suffix(".proof")
        prove = prover.split() + ([public, proof] if app == "semvm-contracts" else [prefix])
        if name == "wide":
            prove.append("wide")
        verify = ["taskset", "-c", str(cpu)] + checker.split()
        samples = []
        for i in range(trials):
            print(f"{name} {i + 1}/{trials}", file=sys.stderr, flush=True)
            pt, rss, bg = measure(prove, cwd, lock)
            vt, vrss, vbg = measure([*verify, public, proof], cwd, lock)
            samples.append(dict(prove_ms=pt, verify_ms=vt, prove_KiB=rss, verify_KiB=vrss,
                                proof_B=proof.stat().st_size, other_cores=[bg, vbg]))
            print(samples[-1], file=sys.stderr, flush=True)
        tamper = subprocess.check_output(
            [sys.executable, "-B", APPS.parent / "scripts/test_proof_tampering.py",
             "--public", public, "--proof", proof, "--samples", "16", "--multi", "4",
             "--timeout", "600", "--", *verify], cwd=cwd, text=True)
        if "25/25" not in tamper:
            raise RuntimeError(tamper)
        if app != "semvm-contracts":
            subprocess.run([*verify, public, proof, "controls"], cwd=cwd, check=True,
                           stdout=subprocess.DEVNULL)
        times = [s["prove_ms"] for s in samples]
        print(json.dumps(dict(case=name, samples=samples, prove_ms=median(times),
                              range_ms=[min(times), max(times)],
                              verify_ms=median(s["verify_ms"] for s in samples),
                              peak_KiB=max(s["prove_KiB"] for s in samples),
                              tamper=tamper.strip())), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, help="existing advisory lock shared with other jobs")
    parser.add_argument("--cpu", type=int, default=2, help="logical CPU for the verifier")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0) or args.trials < 1:
        parser.error("choose an available CPU and at least one trial")
    if "spl256" in args.cases:
        os.environ["SPL_TOKEN_ELF"] = str(Path(os.environ["SPL_TOKEN_ELF"]).resolve(strict=True))
    with Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name in args.cases:
            with args.lock.open() if args.lock else nullcontext() as shared:
                run(name, args.cpu, args.trials, shared)


if __name__ == "__main__":
    main()
