"""Exercise the installed application CLIs in a new temporary directory."""
from pathlib import Path
import subprocess
import sys
import tempfile

TAMPER = Path(__file__).resolve().parents[2] / "scripts/test_proof_tampering.py"


def check(args, tamper=False, controls=False):
    with tempfile.TemporaryDirectory(prefix="spliff-receipt-") as tmp:
        prefix = Path(tmp) / "job"
        public = prefix.with_suffix(".public")
        proof = prefix.with_suffix(".proof")
        subprocess.run([prefix if a == "{}" else a for a in args], check=True)
        if not proof.read_bytes().startswith(b"SPLF"):
            raise ValueError("expected a libspliff proof")
        extra = ["controls"] if controls else []
        subprocess.run(["./verify", public, proof, *extra], check=True)
        if tamper:
            subprocess.run([sys.executable, "-B", TAMPER, "--samples", "128", "--multi", "32",
                            "--tamper-public", "--public", public, "--proof", proof,
                            "--", "./verify"], check=True)
