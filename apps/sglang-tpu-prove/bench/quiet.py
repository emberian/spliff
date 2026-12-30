"""Run one Linux benchmark on an idle core under the repository lock."""
import argparse
from pathlib import Path
import subprocess
import sys
import time


def counters():
    rows = {}
    for line in Path("/proc/stat").read_text().splitlines():
        key, *fields = line.split()
        if key.startswith("cpu") and key[3:].isdigit():
            ticks = list(map(int, fields[:8]))
            rows[int(key[3:])] = (sum(ticks), ticks[3])
    return rows


def usage(start, end):
    return {i: 1 - (idle - start[i][1]) / max(1, total - start[i][0])
            for i, (total, idle) in end.items()}


def siblings(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    result = set()
    for item in path.read_text().strip().split(","):
        lo, *hi = map(int, item.split("-"))
        result.update(range(lo, (hi or [lo])[0] + 1))
    return result - {cpu}


def run(cpus, seconds, command):
    lock = Path(__file__).resolve().parents[3] / "scripts/locked.py"
    deadline = time.monotonic() + seconds
    pairs = {cpu: siblings(cpu) for cpu in cpus}
    while time.monotonic() < deadline:
        start = counters()
        time.sleep(1)
        before = counters()
        load = usage(start, before)
        if sum(load.values()) > 0.1 * len(load):
            continue
        cpu = next((c for c in cpus if all(load[i] <= 0.05 for i in pairs[c] | {c})), None)
        if cpu is None:
            continue
        # Do not hold the lock while waiting for a quiet interval.
        proc = subprocess.run([sys.executable, "-B", lock, "taskset", "-c", str(cpu), *command],
                              stdout=subprocess.PIPE)
        during = usage(before, counters())
        other = sum(during.values()) - during[cpu]
        sibling = max((during[i] for i in pairs[cpu]), default=0)
        # Never turn an assertion or a CLI failure into a timing retry.
        threshold = (proc.returncode == 1 and proc.stdout.count(b"verify_packet trials=21") == 2
                     and b"target_lt_8_ms=false" in proc.stdout)
        if proc.returncode and not threshold:
            sys.stdout.buffer.write(proc.stdout)
            return proc.returncode
        if sibling > 0.1 or other > 0.1 * (len(during) - 1):
            continue
        print(f"cpu={cpu} sibling_busy={sibling:.1%} other_busy_cpus={other:.2f}", flush=True)
        sys.stdout.buffer.write(proc.stdout)
        return proc.returncode
    sys.exit("No quiet interval. No timing reported.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", required=True, help="comma-separated logical CPUs to choose from")
    parser.add_argument("--wait", type=int, default=300, help="maximum wait in seconds")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("supply the benchmark command")
    sys.exit(run([int(c) for c in args.cpus.split(",")], args.wait, args.command))
