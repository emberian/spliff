"""Rebuild the public keys and check the full stack in native and SIMD128 Wasm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
HEADER = 344
COMPARISONS = 263 * 12


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("stack", type=Path)
    ap.add_argument("tokens", nargs="+", type=int)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--wait", type=int, default=0, help="seconds to wait for concurrently generated receipts")
    args = ap.parse_args()
    target = Path(os.environ["CARGO_TARGET_DIR"])
    native = target / "release/examples/unsloth"
    wasm = target / "wasm32-unknown-unknown/release/spliff_verify.wasm"
    cpus = sorted(os.sched_getaffinity(0))
    if not 1 <= args.jobs <= len(cpus):
        raise ValueError("invalid job count")
    total = 40 * len(args.tokens)
    deadline = time.monotonic() + args.wait
    router = (args.stack / "routers/statement.bin").read_bytes()

    def check(index, cpu):
        p, layer = divmod(index, 40)
        name = "routers" if index < 0 else f"p{p}-l{layer}"
        dest = args.stack / name
        stmt = (dest / "statement.bin").read_bytes()
        scope = ["routers"] if index < 0 else [str(p), str(layer)]
        if index >= 0:
            start = total * HEADER + index * COMPARISONS
            if (stmt[:HEADER] != router[index * HEADER:(index+1) * HEADER] or
                stmt[HEADER:HEADER+COMPARISONS] != router[start:start+COMPARISONS]):
                raise ValueError(f"{name} has different decision or scores")
        pin = ["taskset", "-c", str(cpu)]
        cmd = [native, "check", args.root, dest, *scope, *map(str, args.tokens)]
        native_ms = float(subprocess.check_output(pin + cmd, env=dict(os.environ, RAYON_NUM_THREADS="1")))
        web = ["node", "--single-threaded", HERE / "unsloth_verify.mjs", wasm, dest, "--once"]
        wasm_ms = float(subprocess.check_output(pin + web))
        proof = (dest / "proof.bin").read_bytes()
        rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", (dest / "rss").read_text())
        elapsed = re.search(r"prove ([\d.]+) ms  standalone verify", (dest / "prove.log").read_text())
        if not elapsed or not rss:
            raise ValueError(f"incomplete benchmark log {dest}")
        print(name, native_ms, wasm_ms, flush=True)
        return dict(case=name, prove_ms=elapsed[1], peak_rss_kib=rss[1], proof_bytes=len(proof),
                    srel_bytes=(dest / "relation.srel").stat().st_size, statement_bytes=len(stmt),
                    native_ms=f"{native_ms:.3f}", wasm_ms=f"{wasm_ms:.3f}", needs_replay="false",
                    proof_sha256=hashlib.sha256(proof).hexdigest())

    def pending(worker):
        indices = list(range(worker, total, args.jobs))
        out = {}
        while indices:
            for index in indices:
                path = args.stack / f"p{index//40}-l{index%40}"
                if (path / "rss").exists() and "Exit status: 0" in (path / "rss").read_text():
                    out[index] = check(index, cpus[worker])
                    indices.remove(index)
                    break
            else:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"missing completed receipts for {indices}")
                time.sleep(3)
        return out

    results = {-1: check(-1, cpus[0])}
    with ThreadPoolExecutor(args.jobs) as pool:
        for rows in pool.map(pending, range(args.jobs)):
            results.update(rows)
    with (args.stack / "measurements.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=results[-1].keys(), lineterminator="\n")
        writer.writeheader()
        for index in range(-1, total):
            writer.writerow(results[index])


if __name__ == "__main__":
    main()
