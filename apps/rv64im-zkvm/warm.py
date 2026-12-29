"""Measure one cold and N resident proofs, checking every receipt in fresh CPU processes."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

guests = ("fibonacci", "sha256_guest", "chain50", "chain88", "ram_pointer_chase")
parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int, default=3, choices=range(1, 31))
parser.add_argument("--verify-samples", type=int, default=7, choices=range(1, 31))
parser.add_argument("--engine", choices=("cpu", "metal"), default="metal")
parser.add_argument("--cycles", type=int, nargs="+", default=[262144, 1048576])
parser.add_argument("--guests", nargs="+", choices=guests, default=guests)
parser.add_argument("--save", type=Path, help="keep the last claim and proof for each case")
args = parser.parse_args()
if args.save:
    args.save.mkdir(parents=True, exist_ok=True)
fds = (int(os.environ["BENCH_LOCK_FD"]),) if "BENCH_LOCK_FD" in os.environ else ()


def measure(guest, cycles):
    with tempfile.TemporaryDirectory(dir="tmp") as directory:
        claim, proof = (Path(directory) / s for s in ("guest.claim", "guest.receipt"))
        cmd = ["build/warm", args.engine, f"build/{guest}.bin", claim, proof, str(cycles), str(args.samples)]
        with subprocess.Popen(cmd, pass_fds=fds, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              text=True) as loop:
            times, checks, seen, lengths = [], [], set(), []
            for i in range(args.samples + 1):
                line = loop.stdout.readline()
                if not line:
                    raise RuntimeError(f"{guest} {cycles} sample {i} failed with status {loop.wait()}")
                p = json.loads(line)
                length = int(subprocess.check_output(["stat", "-f%z", proof]))
                assert p["bytes"] == length and p["retired"] == cycles
                assert p["committed_bits"] == 256 * p["iw"]
                assert abs(p["MHz"] - cycles / (1000 * p["wall_ms"])) < 1e-6
                if guest == "ram_pointer_chase" and cycles >= 98304:
                    assert p["load"] and p["store"]
                if guest == "fibonacci":
                    assert p["ram_rows"] == p["byte_rows"] == 0
                assert p["m"] == p["mul_rows"] and p["ram_rows"] == p["load"] + p["store"]
                if not i:
                    public = claim.read_bytes()
                assert p["transcript"] not in seen and claim.read_bytes() == public
                lengths.append(length)
                seen.add(p["transcript"])
                verify = []
                for _ in range(args.verify_samples):
                    v = json.loads(subprocess.check_output(["build/check", claim, proof], pass_fds=fds))
                    assert v["bytes"] == length and v["retired"] == cycles
                    assert v["transcript"] == p["transcript"] and not v["device_ms"]
                    assert v["committed_bits"] == p["committed_bits"]
                    verify.append(v["wall_ms"])
                times.append(p["wall_ms"])
                checks.extend(verify)
                print(json.dumps(dict(guest=guest, sample=i, prover=p, verifier=v, verify_ms=verify)), flush=True)
                loop.stdin.write("Y")
                loop.stdin.flush()
            assert loop.wait() == 0
        if args.save:
            for file, suffix in [(claim, "claim"), (proof, "proof")]:
                (args.save / f"{guest}-{cycles}.{suffix}").write_bytes(file.read_bytes())
        cold, warm, verify = times[0], median(times[1:]), median(checks)
        print(json.dumps(dict(guest=guest, cycles=cycles, samples=args.samples, bytes=lengths[-1],
                              min_bytes=min(lengths), max_bytes=max(lengths),
                              claim_bytes=len(public), raw_bits=p["raw_bits"],
                              mul_rows=p["mul_rows"], ram_rows=p["ram_rows"], m=p["m"],
                              committed_bits=p["committed_bits"], bits_per_cycle=p["committed_bits"]/cycles,
                              cold_ms=cold, cold_MHz=cycles/(1000*cold),
                              warm_ms=warm, warm_MHz=cycles/(1000*warm),
                              verify_samples=len(checks), verify_ms=verify,
                              size_target=max(lengths) < 105000, verify_target=verify < 12,
                              throughput_target=warm < 100 and cycles/(1000*warm) > 10,
                              width_target=p["bits_per_cycle"] <= 384)), flush=True)


for count in args.cycles:
    for name in args.guests:
        measure(name, count)
