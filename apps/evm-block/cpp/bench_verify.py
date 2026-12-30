"""Benchmark standalone verification in fresh processes on a quiet Linux host."""
import argparse
import os
from pathlib import Path
import resource
import statistics
import subprocess
import time


def busy_seconds():
    # Do not add guest ticks a second time. Count iowait and steal as load.
    with open("/proc/stat", encoding="ascii") as stat:
        ticks = [int(v) for v in stat.readline().split()[1:9]]
    return (sum(ticks) - ticks[3]) / os.sysconf("SC_CLK_TCK")


def child_seconds():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def check_idle():
    start = time.monotonic()
    baseline = busy_seconds()
    time.sleep(2)
    load = (busy_seconds() - baseline) / (time.monotonic() - start)
    print(f"Background CPU before batch {load:.2f} cores", flush=True)
    if load > 0.5:
        raise SystemExit("Busy host")


def run(args):
    records = {26651203: [], 26652316: []}
    env = {"OMP_NUM_THREADS": str(args.threads), "OMP_PROC_BIND": "close",
           "OMP_PLACES": "cores", "OMP_WAIT_POLICY": "passive"}
    print(subprocess.check_output(["uptime"], text=True).strip(), env, flush=True)
    check_idle()
    loads = []
    for _ in range(5):
        for block, rows in records.items():
            base = Path("proofs") / str(block)
            background = busy_seconds() - child_seconds()
            start = time.perf_counter_ns()
            with subprocess.Popen(
                    [args.verifier, "emitted", base.with_suffix(".pub"), base.with_suffix(".spliff")],
                    env=env, stdout=subprocess.PIPE, text=True) as proc:
                report = proc.stdout.read()
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                if proc.returncode:
                    raise SystemExit("Positive control failed")
            elapsed = (time.perf_counter_ns() - start) / 1e9
            other = busy_seconds() - child_seconds() - background
            loads.append(other / elapsed)
            if loads[-1] > 0.5:
                raise SystemExit("Contention during verification, discarding batch")
            status, *metrics = report.split()
            if status != "ACCEPT":
                raise SystemExit("Positive control failed")
            rows.append(dict((item.split("=") for item in metrics),
                             wall_ms=elapsed*1000, rss_kib=usage.ru_maxrss))
    print(subprocess.check_output(["uptime"], text=True).strip())
    print(f"Peak background CPU {max(loads):.2f} cores")
    for block, rows in records.items():
        for name in ("pure_verify_ms", "total_ms", "wall_ms", "rss_kib"):
            samples = [float(row[name]) for row in rows]
            print(block, name, f"median={statistics.median(samples):.3f}",
                  f"min={min(samples):.3f}", f"max={max(samples):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verifier")
    parser.add_argument("--threads", type=int, default=1)
    run(parser.parse_args())
