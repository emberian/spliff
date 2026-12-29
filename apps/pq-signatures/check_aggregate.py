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


def trial(profile, tamper, keep=False):
    directory = nullcontext(tempfile.mkdtemp(dir="tmp")) if keep else tempfile.TemporaryDirectory(dir="tmp")
    with directory as work:
        proof = Path(work, profile.lstrip("-") + ".proof")
        public = Path(str(proof) + ".public")
        if keep:
            print("Keeping proof and statement in", os.path.relpath(work), flush=True)
        load = os.getloadavg()[0]
        prover, prove_rss = run("./tmp/pq_prove", profile, proof)
        length = os.path.getsize(proof)
        flag = ["--hash-test"] if profile == "--hash-test" else []
        verifier, verify_rss = run("./tmp/pq_verify", *flag, public, proof)
        if proof.read_bytes()[:4] != b"SPLF" or length != os.path.getsize(proof):
            raise ValueError("proof format or length")
        if (value(prover, "trace_generations") != 1 or value(prover, "trace_scratch_bytes") != 0
                or value(verifier, "public_replay") != 0):
            raise ValueError("trace generation, scratch, or verifier replay regression")
        result = dict(format="SPLF", workload=profile,
                      trace_ms=value(prover, "trace_ms"), packed_bytes=int(value(prover, "packed_bytes")),
                      trace_scratch_bytes=0, public_replay=0,
                      public_bytes=public.stat().st_size, prove_ms=value(prover, "prove_ms"),
                      verify_ms=value(verifier, "verify_ms"),
                      prove_peak_rss_bytes=prove_rss, verify_peak_rss_bytes=verify_rss,
                      trace_generations=int(value(prover, "trace_generations")),
                      load_average_at_start=round(load, 1))
        for key in ("commit_ms", "proj_ms", "gram_ms", "fold_ms", "sumcheck_ms", "tie_ms", "outer_cap_ms"):
            result[key] = value(prover, key)
        if tamper:
            line = subprocess.check_output(
                ["python3", "-B", "../../scripts/test_proof_tampering.py",
                 "--public", public, "--proof", proof, "--samples", "64", "--multi", "16",
                 "--tamper-public", "--timeout", "3600", "--", "./tmp/pq_verify", *flag], text=True).strip()
            counts = re.search(r"(\d+)/(\d+) bit/frame tampers REJECTED \((\d+) false accepts\)", line)
            if not counts or counts[1] != counts[2] or int(counts[3]) or os.path.getsize(proof) != length:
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
    parser.add_argument("--keep", action="store_true", help="preserve the files even if tamper testing stops")
    args = parser.parse_args()
    for mode in (["--hash-test"] if args.hash_test else [args.profile] if args.profile else PROFILES):
        print(json.dumps(trial(mode, args.tamper, args.keep)), flush=True)
