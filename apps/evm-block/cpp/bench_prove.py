"""Cold-process capture-to-proof measurements on a dedicated Linux host."""
import argparse
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

from bench_verify import busy_seconds, check_idle, child_seconds


def sample(args, number, index):
    base = args.output / f"{number}-{index}"
    command = [args.prover, "emitted", args.captures / str(number),
               base.with_suffix(".pub"), base.with_suffix(".spliff")]
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_WAIT_POLICY="passive",
               OMP_PROC_BIND="close", OMP_PLACES="threads")
    background = busy_seconds() - child_seconds()
    start = time.perf_counter_ns()
    with base.with_suffix(".log").open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
    elapsed = (time.perf_counter_ns() - start) / 1e9
    other = (busy_seconds() - child_seconds() - background) / elapsed
    report = base.with_suffix(".log").read_text()
    print(report, flush=True)
    if proc.returncode or "PROVED_AND_VERIFIED" not in report:
        sys.exit("Failed proof")
    public = base.with_suffix(".pub").read_bytes()
    expected = (Path("inputs") / str(number)).read_text().split()[1]
    if (len(public) != 96 or "0x" + public[64:].hex() != expected
            or public != (Path("proofs") / f"{number}.pub").read_bytes()):
        sys.exit("Statement mismatch")
    size = base.with_suffix(".spliff").stat().st_size
    if size != int(re.search(r"proof_bytes=(\d+)", report)[1]):
        sys.exit("Proof size mismatch")
    print(number, index, f"wall_s={elapsed:.6f} rss_kib={usage.ru_maxrss}",
          f"bytes={size} fs_out={usage.ru_oublock} background={other:.3f}", flush=True)
    if other > 0.5:
        sys.exit("Contention during proof, discard sample")
    return elapsed, usage.ru_maxrss, size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prover")
    parser.add_argument("captures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--block", type=int, choices=[26651203, 26652316])
    opt = parser.parse_args()
    if opt.runs < 1 or opt.threads < 1:
        parser.error("Use positive run and thread counts")
    opt.output.mkdir(parents=True, exist_ok=True)
    samples = {opt.block: []} if opt.block else {26651203: [], 26652316: []}
    check_idle()
    for i in range(opt.runs):
        for number, rows in samples.items():
            rows.append(sample(opt, number, i))
    for number, rows in samples.items():
        for name, values in zip(("wall_s", "rss_kib", "bytes"), zip(*rows)):
            print(number, name, f"median={statistics.median(values):.6f}",
                  f"min={min(values):.6f}", f"max={max(values):.6f}")
