"""Create one standalone receipt per active layer, plus one routing receipt."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--privacy", choices=("structural", "constant-time"), default="structural",
                    help="proving policy, structural allows witness-dependent memory accesses")
    args = ap.parse_args()
    positions = (args.root / "trace/0-tokens").stat().st_size // 4
    release = Path(os.environ["CARGO_TARGET_DIR"]) / "release"
    cpus = sorted(os.sched_getaffinity(0))
    if min(args.jobs, args.threads) <= 0 or args.jobs * args.threads > len(cpus):
        raise ValueError("insufficient distinct CPUs for requested parallelism")
    first = time.monotonic()

    def prove(index, worker):
        position, layer = divmod(index, 40)
        name = "routers" if index < 0 else f"p{position}-l{layer}"
        dest = args.out / name
        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
        if (dest / "proof.bin").exists():
            raise FileExistsError(dest)
        workload = ["unsloth-q4km-routers"] if index < 0 else [
            "unsloth-q4km", "--layer", str(layer), "--position", str(position)]
        start = worker * args.threads
        mask = ",".join(map(str, cpus[start:start+args.threads]))
        command = ["taskset", "-c", mask, "/usr/bin/time", "-v", "-o", dest / "rss", release / "spliff", "zkml",
                   *workload, "--input", args.root, "--engine", "cpu", "--profile", "compact",
                   "--privacy", args.privacy, "--statement", dest / "statement.bin",
                   "--srel", dest / "relation.srel", "--out", dest / "proof.bin"]
        with (dest / "prove.log").open("w") as log:
            subprocess.run(command, env=dict(os.environ, RAYON_NUM_THREADS=str(args.threads)),
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        print(name, f"{time.monotonic() - first:.3f}", flush=True)

    def run(worker):
        for index in range(worker, 40 * positions, args.jobs):
            prove(index, worker)

    prove(-1, 0)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, range(args.jobs)))
    print("elapsed_s", time.monotonic() - first)


if __name__ == "__main__":
    main()
