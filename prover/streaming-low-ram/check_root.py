"""One SHA forest proof, checked by the standalone CPU binary."""
import argparse
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("--large", action="store_true")
parser.add_argument("--tamper", action="store_true")
args = parser.parse_args()
count = "262144" if args.large else "64"
with tempfile.TemporaryDirectory() as directory:
    public, proof = (Path(directory) / name for name in ("root", "proof"))
    verifier = ["./stream-verify", "verify-zk", "sha", count]
    timeout = None if args.large else 24
    subprocess.run(["./stream", "prove-zk", "sha", count, public, proof], check=True, timeout=timeout)
    assert public.stat().st_size == 32 and proof.read_bytes().startswith(b"SPLF")
    subprocess.run([*verifier, public, proof], check=True, timeout=timeout)
    if args.tamper:
        subprocess.run(["python3", "-B", "../../scripts/test_proof_tampering.py",
                        "--public", public, "--proof", proof, "--samples", "128",
                        "--multi", "32", "--tamper-public", "--", *verifier], check=True)
