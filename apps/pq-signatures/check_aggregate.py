"""One file-to-file trial per profile. Run directly from pq-signatures."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

PROFILES = ("slh-dsa-8", "slh-dsa-64", "leanxmss-blake3", "leanxmss-sha256")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TMPDIR"] = str(Path("tmp").resolve())


def file_bytes(path):
    flag = "-f%z" if sys.platform == "darwin" else "-c%s"
    return int(subprocess.check_output(["stat", flag, str(path)]))


def run(*args):
    """Measure the full process, including setup, input and output."""
    time_flag = "-l" if sys.platform == "darwin" else "-v"
    start = time.perf_counter_ns()
    proc = subprocess.run(["/usr/bin/time", time_flag, *map(str, args)], capture_output=True, text=True)
    elapsed = time.perf_counter_ns() - start
    print(proc.stdout, end="", flush=True)
    if proc.returncode:
        sys.stderr.write(proc.stderr)
        raise subprocess.CalledProcessError(proc.returncode, args)
    if sys.platform == "darwin":
        rss = int(re.search(r"(\d+)\s+maximum resident set size", proc.stderr).group(1))
        footprint = int(re.search(r"(\d+)\s+peak memory footprint", proc.stderr).group(1))
    else:
        rss = int(re.search(r"Maximum resident set size \(kbytes\):\s+(\d+)", proc.stderr).group(1)) * 1024
        footprint = rss
    return proc.stdout, rss, footprint, round(elapsed / 1e6, 3)


def value(log, label):
    return float(re.search(rf"\b{label}=([\d.]+)", log).group(1))


def trial(profile, tamper, keep=False, probes25=False):
    directory = nullcontext(tempfile.mkdtemp(dir="tmp")) if keep else tempfile.TemporaryDirectory(dir="tmp")
    with directory as work:
        proof = Path(work, profile.lstrip("-") + ".proof")
        public = Path(str(proof) + ".public")
        if keep:
            print("Keeping proof and statement in", os.path.relpath(work), flush=True)
        load = os.getloadavg()[0]
        prover, prove_rss, prove_footprint, prove_wall = run("./tmp/pq_prove", profile, proof)
        length = file_bytes(proof)
        flag = ["--hash-test"] if profile == "--hash-test" else []
        verifier, verify_rss, verify_footprint, verify_wall = run("./tmp/pq_verify", *flag, public, proof)
        if proof.read_bytes()[:4] != b"SPLF" or length != os.path.getsize(proof):
            raise ValueError("proof format or length")
        gens = int(value(prover, "trace_generations"))
        if (not (5 <= gens <= 10) or value(prover, "trace_scratch_bytes") != 0
                or value(verifier, "public_replay") != 0):
            raise ValueError("trace generation, scratch, or verifier replay regression")
        result = dict(format="SPLF", workload=profile,
                      trace_ms=value(prover, "trace_ms"), packed_bytes=int(value(prover, "packed_bytes")),
                      trace_scratch_bytes=0, public_replay=0,
                      public_bytes=public.stat().st_size, prove_ms=value(prover, "prove_ms"),
                      verify_ms=value(verifier, "verify_ms"),
                      prove_wall_ms=prove_wall, verify_wall_ms=verify_wall,
                      prove_peak_footprint_bytes=prove_footprint, verify_peak_footprint_bytes=verify_footprint,
                      prove_peak_rss_bytes=prove_rss, verify_peak_rss_bytes=verify_rss,
                      trace_generations=int(value(prover, "trace_generations")),
                      load_average_at_start=round(load, 1))
        for key in ("commit_ms", "proj_ms", "gram_ms", "fold_ms", "sumcheck_ms", "tie_ms", "outer_cap_ms"):
            result[key] = value(prover, key)
        if tamper:
            start = time.perf_counter_ns()
            line = subprocess.check_output(
                ["python3", "-B", "../../scripts/test_proof_tampering.py",
                 "--public", public, "--proof", proof, "--samples", "8" if probes25 else "20", "--multi", "4",
                 "--tamper-public", "--timeout", "3600", "--", "./tmp/pq_verify", *flag], text=True).strip()
            counts = re.search(r"(\d+)/(\d+) bit/frame tampers REJECTED \((\d+) false accepts\)", line)
            result["tamper_wall_ms"] = round((time.perf_counter_ns() - start) / 1e6, 3)
            if (not counts or counts[1] != counts[2] or int(counts[3]) or os.path.getsize(proof) != length
                    or int(counts[2]) != (25 if probes25 else 37)):
                raise ValueError("tampering or proof length")
            print(line, flush=True)
            result.update(disk_bytes=length, tampering=line, tampers_rejected=int(counts.group(1)),
                          tampers_tried=int(counts.group(2)), false_accepts=int(counts.group(3)))
        if tamper and not flag:
            Path("results").mkdir(exist_ok=True)
            Path("results", profile + "-spliff.json").write_text(json.dumps(result, indent=2) + "\n")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", nargs="?", choices=PROFILES)
    parser.add_argument("--hash-test", action="store_true")
    parser.add_argument("--tamper", action="store_true")
    parser.add_argument("--probes25", action="store_true", help="run 5 framing, 8 single, 4 multi and 8 public probes")
    parser.add_argument("--keep", action="store_true", help="preserve the files even if tamper testing stops")
    args = parser.parse_args()
    for mode in (["--hash-test"] if args.hash_test else [args.profile] if args.profile else PROFILES):
        print(json.dumps(trial(mode, args.tamper or args.probes25, args.keep, args.probes25)), flush=True)
