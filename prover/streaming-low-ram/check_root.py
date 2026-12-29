"""Check a real SHA forest proof with a fresh standalone CPU verifier."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("--large", action="store_true")
parser.add_argument("--tamper", action="store_true")
args = parser.parse_args()
count = "262144" if args.large else "64"
with tempfile.TemporaryDirectory(dir="tmp") as directory:
    public, proof = (Path(directory) / name for name in ("root", "proof"))
    verifier = ["./stream-verify", "verify-zk", "sha", count]
    timeout = None if args.large else 300
    prover = subprocess.check_output(["./stream", "prove-zk", "sha", count, public, proof],
                                     text=True, timeout=timeout)
    print(prover, end="", flush=True)
    length = os.path.getsize(proof)
    if ("trace_scratch_bytes=0" not in prover or os.path.getsize(public) != 32
            or not proof.read_bytes().startswith(b"SPLF")):
        raise ValueError("invalid trace, public input or proof")
    result = subprocess.check_output([*verifier, public, proof], text=True, timeout=timeout)
    if "public_replay=0" not in result:
        raise ValueError("verifier replay")
    print(result, end="", flush=True)
    if args.tamper:
        line = subprocess.check_output(["python3", "-B", "../../scripts/test_proof_tampering.py",
                                        "--public", public, "--proof", proof, "--samples", "128",
                                        "--multi", "32", "--tamper-public", "--timeout", "3600",
                                        "--", *verifier], text=True)
        counts = re.search(r"(\d+)/(\d+) bit/frame tampers REJECTED \(0 false accepts\)", line)
        if not counts or counts[1] != counts[2] or os.path.getsize(proof) != length:
            raise ValueError("tampering or proof length")
        print(line, end="")
        print(f"disk_bytes={length}")
