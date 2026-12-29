"""One file-to-file smoke trial per profile. Run directly from pq-signatures."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

PROFILES = ("slh-dsa-8", "slh-dsa-64", "leanxmss-blake3", "leanxmss-sha256")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["TMPDIR"] = str(Path("tmp").resolve())


def check(*args):
    out = subprocess.check_output(args, text=True, timeout=24 if "--hash-test" in args and "python3" not in args else None)
    print(out, end="", flush=True)
    return out


def value(log, label):
    return float(re.search(rf"\b{label}=([\d.]+)", log).group(1))


def trial(profile, tamper):
    with tempfile.TemporaryDirectory(dir="tmp") as work:
        proof = Path(work, profile + ".proof")
        public = Path(str(proof) + ".public")
        prover = check("./tmp/pq_prove", profile, proof)
        length = int(check("stat", "-f%z", proof))
        flag = ["--hash-test"] if profile == "--hash-test" else []
        verifier = check("./tmp/pq_verify", *flag, public, proof)
        if (proof.read_bytes()[:4] != b"SPLF"
                or length != value(prover, "bytes") or length != value(verifier, "bytes")):
            raise ValueError("proof format or length")
        result = dict(format="SPLF", workload=profile, disk_bytes=length,
                      public_bytes=public.stat().st_size, prove_ms=value(prover, "prove_ms"),
                      verify_ms=value(verifier, "verify_ms"),
                      prove_peak_MiB=value(prover, "peak_MiB"),
                      verify_peak_MiB=value(verifier, "peak_MiB"))
        if tamper:
            result["tampering"] = check(
                "python3", "-B", "../../scripts/test_proof_tampering.py",
                "--public", public, "--proof", proof, "--samples", "128", "--multi", "32",
                "--tamper-public", "--", "./tmp/pq_verify", *flag).strip()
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
        trial(mode, args.tamper)
