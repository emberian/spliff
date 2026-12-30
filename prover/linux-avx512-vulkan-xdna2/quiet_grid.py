"""Collect a seven-trial Linux grid between other jobs on a shared machine.

Decide whether to keep an entire pair of arms from outside CPU activity.
Never use proof lengths, stage times or retry counts as selection criteria.
"""

import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict, deque
from pathlib import Path

import benchmark


def note(*args):
    print(*args, file=sys.stderr, flush=True)


def cpu():
    """Return aggregate busy and user CPU seconds, excluding guest double counting."""
    with open("/proc/stat") as stream:
        ticks = list(map(int, stream.readline().split()[1:]))
    rate = os.sysconf("SC_CLK_TCK")
    return sum(ticks[i] for i in (0, 1, 2, 5, 6, 7)) / rate, sum(ticks[:2]) / rate


def idle(first):
    # The one-minute average includes our own most recent prover process.
    # Check recent idle time between successive uncontended blocks.
    window = deque(maxlen=10 if first else 4)
    counters = list(Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"))
    busy, user = cpu()
    start = time.monotonic()
    while True:
        time.sleep(1)
        b, u = cpu()
        now = time.monotonic()
        dt = now - start
        cores = (b - busy) / dt
        gpu = max((int(p.read_text()) for p in counters), default=0)
        window.append(cores)
        if gpu > 2 or cores > 1.8 or (u - user) / dt > 0.75:
            window.clear()
        busy, user, start = b, u, now
        if len(window) == window.maxlen and sum(window) / len(window) < 1.25:
            if not first or os.getloadavg()[0] <= 4:
                note(subprocess.check_output(["uptime"], text=True).strip())
                return


def peaks(log):
    total, user = defaultdict(float), defaultdict(float)
    for line in log:
        fields = line.split()
        if len(fields) < 10 or not fields[0][0].isdigit() or fields[9].startswith("cone-"):
            continue
        total[fields[0]] += float(fields[7]) / 100
        user[fields[0]] += float(fields[3]) / 100
    return max(total.values(), default=0), max(user.values(), default=0)


def measure(fn):
    with tempfile.TemporaryFile(mode="w+") as log:
        monitor = subprocess.Popen(
            ["stdbuf", "-oL", "pidstat", "-h", "-u", "1"],
            stdout=log,
            env=dict(os.environ, LC_ALL="C"),
        )
        try:
            start = time.monotonic()
            b0, u0 = cpu()
            before = os.times()
            result = fn()
            after = os.times()
            b1, u1 = cpu()
            elapsed = time.monotonic() - start
            if monitor.poll() is not None:
                raise RuntimeError("pidstat stopped during measurement")
        finally:
            monitor.terminate()
            monitor.wait()
        log.seek(0)
        peak, user_peak = peaks(log)
    child = after.children_user - before.children_user
    other = (b1 - b0 - child - after.children_system + before.children_system) / elapsed
    user = (u1 - u0 - child) / elapsed
    note(f"Other CPU mean/peak {other:.2f}/{peak:.2f}, user {user:.2f}/{user_peak:.2f}")
    if other < 1.5 and peak <= 2 and user < 0.55 and user_peak < 0.9:
        return result
    note("Retrying the entire block after competing activity")
    return None


def grid(out, backend):
    out.mkdir(parents=True, exist_ok=False)
    first = True
    with (out / "runs.csv").open("w") as log:
        for k in benchmark.arities:
            for work in benchmark.workloads:
                while True:
                    idle(first)
                    with tempfile.TemporaryDirectory(dir=out) as folder:
                        path = Path(folder) / "pair"

                        def prove():
                            benchmark.collect(
                                path, 7, False, False, backend, ks=(k,), jobs=(work,)
                            )
                            return (path / "runs.csv").read_text()

                        data = measure(prove)
                        if data is None:
                            first = True
                            continue
                        for f in path.iterdir():
                            if f.name != "runs.csv":
                                f.replace(out / f.name)
                        log.write(data)
                        log.flush()
                        first = False
                        break

        def verify():
            stream = io.StringIO()
            benchmark.verify_files(out, False, stream)
            benchmark.validate_files(out, False, stream)
            return stream.getvalue()

        os.environ.pop("GOMP_SPINCOUNT", None)
        while True:
            idle(first)
            data = measure(verify)
            if data is not None:
                log.write(data)
                break
            first = True
    benchmark.report(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--backend", choices=("gpu", "host"), required=True)
    args = parser.parse_args()
    for utility in ("pidstat", "stdbuf", "uptime"):
        if not shutil.which(utility):
            parser.error(f"missing {utility}")
    grid(args.out, args.backend)
