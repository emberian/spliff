"""Compare a CUDA sweep with standalone reader processes before publishing CSV."""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
GUESTS = ("fibonacci", "ram_pointer_chase", "chain50", "sha256_guest")
FIELDS = ("retired m load store runs ram_cells boundary_rows byte_rows bus_leaves raw_bits "
          "committed_bits bits_per_cycle bytes attempts wall_ms MHz device_ms rss").split()
STAGES = "execute setup pack commit projection_gram logup leaf transpose opening finish".split()


def capture(path, trials):
    guests = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("GUEST "):
            name = line.split()[1]
            if name not in GUESTS or name in guests:
                raise ValueError(line)
            guests[name] = []
        elif line.startswith("{"):
            guests[name].append(json.loads(line))
    for guest in GUESTS:
        jobs = guests[guest]
        if len(jobs) != (trials+1)*6:
            raise ValueError(f"incomplete capture for {guest}")
        for i in range(trials+1):
            yield guest, i, jobs[i], jobs[trials+1+i*5:trials+1+(i+1)*5]


def verify(folder, log, trials, checker, repeats):
    records, seen, claims = [], set(), {}
    for guest, i, proof, checks in capture(log, trials):
        pub = folder / f"{guest}.claim-{i}"
        blob = folder / f"{guest}.proof-{i}"
        size = os.path.getsize(blob)
        claim = pub.read_bytes()
        rom = (APP / "build" / f"{guest}.bin").read_bytes()
        if (len(claim) != 344 or claim != claims.setdefault(guest, claim)
                or blob.read_bytes()[16:16+len(rom)] != rom or proof["job"] != "cuda"
                or proof["retired"] != 1048576 or proof["bytes"] != size or size >= 112000
                or not 1 <= proof["attempts"] <= 65536
                or proof["transcript"] in seen):
            raise ValueError(f"unexpected proof or statement for {blob}")
        seen.add(proof["transcript"])
        standalone = [json.loads(subprocess.check_output([checker, pub, blob], cwd=APP))
                      for _ in range(repeats)]
        for v in [*standalone, *checks]:
            if v["job"] != "verify" or not 0 < v["wall_ms"] < math.inf or any(v[k] != proof[k] for k in
                    ("bytes", "transcript", "image", "retired", "raw_bits", "committed_bits")):
                raise ValueError(f"verifier mismatch for {blob}")
        row = dict(guest=guest, job="cuda-warm" if i else "cuda-cold", sample=i)
        row.update({k: proof[k] for k in FIELDS})
        row["bytes"] = size
        row.update({k+"_ms": proof["ms"][k] for k in STAGES})
        times = [v["wall_ms"] for v in standalone]
        row.update(verification_samples=len(times), verify_median_ms=statistics.median(times),
                   verify_min_ms=min(times), verify_max_ms=max(times), transcript=proof["transcript"])
        records.append((pub, blob, row))
    print(f"Accepted {len(records)} distinct receipts on both platforms", flush=True)
    return records


def tamper(record, timeout, probes, checker):
    pub, blob, row = record
    cmd = [sys.executable, "-B", APP.parents[1] / "scripts/test_proof_tampering.py",
           "--samples", str(probes - 17), "--multi", "4", "--tamper-public", "--timeout", str(timeout),
           "--public", pub, "--proof", blob, "--", checker]
    out = subprocess.check_output(cmd, cwd=APP, text=True)
    if "0 false accepts" not in out or os.path.getsize(blob) != row["bytes"]:
        raise ValueError(f"tampering checks failed for {blob}")
    print(out.strip(), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder containing the claim and receipt files")
    parser.add_argument("capture", type=Path, help="UTF-8 stdout of run.ps1 bench")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--checker", type=Path, default=APP / "build/check")
    parser.add_argument("--checks", type=int, default=5, help="new reader processes per receipt")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=1, help="seconds per mutation check")
    parser.add_argument("--probes", type=int, choices=(25, 37), default=37,
                        help="frame, proof and public-claim mutations per control")
    args = parser.parse_args()
    if min(args.timeout, args.checks, args.trials, args.workers) <= 0:
        parser.error("counts and timeout must be positive")
    checker = args.checker.resolve()
    records = verify(args.folder.resolve(), args.capture, args.trials, checker, args.checks)
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda record: tamper(record, args.timeout, args.probes, checker), records))
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
