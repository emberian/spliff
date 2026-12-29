"""One file-to-file trial per profile. Run directly from pq-signatures."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PROFILES = ("slh-dsa-8", "slh-dsa-64", "leanxmss-blake3", "leanxmss-sha256")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TMPDIR"] = str(Path("tmp").resolve())


def run(*args):
    """Run under /usr/bin/time -l. Return the output and the peak resident set size in bytes."""
    proc = subprocess.run(["/usr/bin/time", "-l", *map(str, args)], capture_output=True, text=True)
    print(proc.stdout, end="", flush=True)
    if proc.returncode:
        sys.stderr.write(proc.stderr)
        raise subprocess.CalledProcessError(proc.returncode, args)
    return proc.stdout, int(re.search(r"(\d+)\s+maximum resident set size", proc.stderr).group(1))


def value(log, label):
    return float(re.search(rf"\b{label}=([\d.]+)", log).group(1))


def trial(profile, tamper):
    with tempfile.TemporaryDirectory(dir="tmp") as work:
        proof = Path(work, profile.lstrip("-") + ".proof")
        public = Path(str(proof) + ".public")
        load = os.getloadavg()[0]
        prover, prove_rss = run("./tmp/pq_prove", profile, proof)
        length = int(subprocess.check_output(["stat", "-f%z", proof]))
        flag = ["--hash-test"] if profile == "--hash-test" else []
        verifier, verify_rss = run("./tmp/pq_verify", *flag, public, proof)
        if (proof.read_bytes()[:4] != b"SPLF"
                or length != value(prover, "bytes") or length != value(verifier, "bytes")):
            raise ValueError("proof format or length")
        result = dict(format="SPLF", workload=profile, disk_bytes=length,
                      public_bytes=public.stat().st_size, prove_ms=value(prover, "prove_ms"),
                      verify_ms=value(verifier, "verify_ms"),
                      prove_peak_rss_bytes=prove_rss, verify_peak_rss_bytes=verify_rss,
                      trace_generations=int(value(prover, "trace_generations")),
                      load_average_at_start=round(load, 1))
        if tamper:
            line = subprocess.check_output(
                ["python3", "-B", "../../scripts/test_proof_tampering.py",
                 "--public", public, "--proof", proof, "--samples", "64", "--multi", "16",
                 "--tamper-public", "--timeout", "3600", "--", "./tmp/pq_verify", *flag], text=True).strip()
            print(line, flush=True)
            counts = re.search(r"(\d+)/(\d+) bit/frame tampers REJECTED \((\d+) false accepts\)", line)
            result.update(tampering=line, tampers_rejected=int(counts.group(1)),
                          tampers_tried=int(counts.group(2)), false_accepts=int(counts.group(3)))
        if not flag:
            Path("results").mkdir(exist_ok=True)
            Path("results", profile + "-spliff.json").write_text(json.dumps(result, indent=2) + "\n")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", nargs="?", choices=PROFILES)
    parser.add_argument("--hash-test", action="store_true")
    parser.add_argument("--tamper", action="store_true")
    args = parser.parse_args()
    for mode in (["--hash-test"] if args.hash_test else [args.profile] if args.profile else PROFILES):
        print(json.dumps(trial(mode, args.tamper)), flush=True)
