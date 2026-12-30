"""Run the repository rejection suite on every proof in a results directory."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("directory", type=Path)
cli.add_argument("--bin", type=Path, default=Path("."))
selection = cli.add_mutually_exclusive_group()
selection.add_argument("--kat", action="store_true", help="only the deterministic warm-ups")
selection.add_argument("--trial", type=int, help="only the selected measured trial")
cli.add_argument("--arity", choices=["256", "1024"])
cli.add_argument("--timeout", type=float, default=1, help="seconds per verifier process")
cli.add_argument("--probes", type=int, choices=(25, 37), default=37,
                 help="frame, proof and public-record mutations per control")
args = cli.parse_args()
root = Path(__file__).resolve().parents[3]
proofs = sorted(args.directory.glob((args.arity or "*") + "-*.proof"))
if args.kat or args.trial is not None:
    suffix = "-kat" if args.kat else f"-{args.trial}"
    proofs = [p for p in proofs if p.name.rsplit(".", 2)[0].endswith(suffix)]
if not proofs:
    raise ValueError("no proofs")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
for proof in proofs:
    prefix, arm, _ = proof.name.rsplit(".", 2)
    k, work = prefix.split("-")[:2]
    kat = prefix.endswith("-kat")
    public = proof.parent / ((prefix if kat else f"{k}-{work}") + ".public")
    subprocess.run([
        sys.executable, "-B", root / "scripts/test_proof_tampering.py",
        "--samples", str(args.probes - 17), "--multi", "4", "--tamper-public",
        "--timeout", str(args.timeout),
        "--public", public, "--proof", proof, "--", args.bin.resolve() / f"verify{k}",
        "check-kat" if kat else "check", work, arm, "0", "{proof}", "{public}",
    ], check=True)
