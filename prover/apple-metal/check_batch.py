"""Run one native prover per batch and a fresh CPU verifier per receipt."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

TAMPER = Path(__file__).resolve().parents[2] / "scripts/test_proof_tampering.py"


def check_batch(command, names, *, controls, tamper):
    with tempfile.TemporaryDirectory(prefix="spliff-receipts-") as tmp:
        prefix = Path(tmp) / "job"
        subprocess.run([prefix if arg == "{}" else arg for arg in command], check=True)
        for name in names:
            stem = prefix.name + ("." + name if name else "")
            public = prefix.parent / (stem + ".public")
            proof = prefix.parent / (stem + ".proof")
            with proof.open("rb") as f:
                if f.read(4) != b"SPLF":
                    raise ValueError("expected a libspliff proof")
            subprocess.run(["./verify", public, proof, *(["controls"] if controls else [])], check=True)
            if tamper:
                subprocess.run([sys.executable, "-B", TAMPER, "--samples", "128", "--multi", "32",
                                "--timeout", "180", "--tamper-public", "--public", public,
                                "--proof", proof, "--", "./verify"], check=True)
                print(f"{stem} verified proof bytes {os.path.getsize(proof)}", flush=True)
