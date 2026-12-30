"""Negative controls for the CUDA signature batch prover and its CPU verifier."""
import argparse
import subprocess
import sys
from pathlib import Path

# Records, record bytes, then offsets inside a record of one WOTS chain
# value and one authentication path node. A record starts with the seed,
# root and message.
PROFILES = {
    "leanxmss-blake3": (1408, 2468, 84, 1012),
    "leanxmss-sha256": (1408, 2468, 84, 1012),
    "slh-dsa-64": (64, 7920, 2992, 3552),
}
INVALID = ("forged", "sibling", "swapped")


def invalid(profile, name, data):
    """Return a batch that differs from a valid one in one signature bit or two messages."""
    count, pitch, chain, path = PROFILES[profile]
    if len(data) != count * pitch:
        raise ValueError("wrong batch length")
    data = bytearray(data)
    if name == "forged":
        data[(count - 1) * pitch + chain] ^= 1
    elif name == "sibling":
        data[5 * pitch + path] ^= 0x80
    else:
        a, b = (count // 2) * pitch + 32, (count // 2 + 1) * pitch + 32
        data[a:a + 32], data[b:b + 32] = data[b:b + 32], data[a:a + 32]
    return bytes(data)


def swapped(profile, records):
    """Apply the message exchange of the invalid batch to the 68-byte public records."""
    count = PROFILES[profile][0]
    a, b = (count // 2) * 68 + 32, (count // 2 + 1) * 68 + 32
    return records[:a] + records[b:b + 32] + records[a + 32:b] + records[a:a + 32] + records[b + 32:]


def verify(binary, profile, public, proof, timeout):
    """Return None for acceptance, or the reason given with an orderly rejection."""
    result = subprocess.run([binary, profile, public, proof], capture_output=True, text=True,
                            timeout=timeout)
    if result.returncode == 0 and result.stdout.startswith(f"ACCEPT,{profile},"):
        return None
    if result.returncode == 1 and result.stderr.startswith("REJECT ") and not result.stdout:
        return result.stderr.strip()
    raise RuntimeError(f"verifier ended abnormally with status {result.returncode}: {result.stderr}")


def check(args):
    profile, root = args.profile, args.directory
    binary = args.bin.resolve() / "pq_cuda_verify"
    count = PROFILES[profile][0]
    honest = sorted(root.glob(f"{profile}-[0-9].proof"))
    if not honest:
        raise ValueError("no proofs")
    statement = honest[0].with_suffix(".public")
    records = statement.read_bytes()
    if len(records) != 68 * count:
        raise ValueError("wrong public length")
    for proof in honest:
        if proof.with_suffix(".public").read_bytes() != records:
            raise ValueError("public files differ between trials")
        if verify(binary, profile, proof.with_suffix(".public"), proof, args.timeout):
            raise ValueError(f"rejected {proof.name}")
    print(f"PASS {profile}: accepted {len(honest)} of {len(honest)} valid proofs", flush=True)
    rejected = 0

    def reject(label, name, public, proof):
        nonlocal rejected
        reason = verify(binary, name, public, proof, args.timeout)
        if not reason:
            raise ValueError(f"FALSE ACCEPT {profile} {label}")
        print(f"{reason}: {profile}, {label}")
        rejected += 1

    # Proofs written by the control build from invalid batches. A changed
    # signature leaves every public record as it was.
    exchanged = swapped(profile, records)
    for name in INVALID:
        stem = root / f"{profile}-{name}-0"
        expected = exchanged if name == "swapped" else records
        if stem.with_suffix(".public").read_bytes() != expected:
            raise ValueError(f"unexpected public file for {name}")
        reject(f"{name} proof", profile, stem.with_suffix(".public"), stem.with_suffix(".proof"))
    reject("swapped proof, original public file", profile, statement,
           root / f"{profile}-swapped-0.proof")
    # A valid proof against other statements.
    changes = {"swapped messages": exchanged, "rotated records": records[68:] + records[:68]}
    places = [("seed", 0), ("root", 16), ("message", 32), ("last message", 68 * count - 5)]
    if profile != "slh-dsa-64":
        places.append(("slot", 68 * 9 + 64))
    for label, offset in places:
        data = bytearray(records)
        data[offset] ^= 1
        changes[label] = bytes(data)
    scratch = root / f"{profile}-wrong.public"
    try:
        for label, data in changes.items():
            scratch.write_bytes(data)
            reject(f"public {label}", profile, scratch, honest[0])
    finally:
        scratch.unlink(missing_ok=True)
    for other in PROFILES:
        if other != profile and PROFILES[other][0] == count:
            reject("profile name", other, statement, honest[0])
            path = root / f"{other}-0.public"
            if path.exists():
                reject("public file of the other hash", profile, path, honest[0])
    print(f"PASS {profile}: rejected {rejected} of {rejected} invalid proofs and statements", flush=True)
    # The shared suite counts any nonzero status as a rejection. Route it
    # through this file so that a crash or signal fails the run instead.
    tamper = Path(__file__).resolve().parents[3] / "scripts/test_proof_tampering.py"
    subprocess.run([sys.executable, "-B", tamper, "--samples", "8", "--multi", "4", "--tamper-public",
                    "--timeout", str(args.timeout), "--public", statement, "--proof", honest[0], "--",
                    sys.executable, "-B", Path(__file__).resolve(), "strict", binary, profile,
                    "{public}", "{proof}"], check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    a = sub.add_parser("batches", help="write the three invalid batches next to a valid one")
    a.add_argument("profile", choices=PROFILES)
    a.add_argument("directory", type=Path)
    a = sub.add_parser("check", help="run every verifier control on a results directory")
    a.add_argument("profile", choices=PROFILES)
    a.add_argument("directory", type=Path)
    a.add_argument("--bin", type=Path, default=Path("."))
    a.add_argument("--timeout", type=float, default=30)
    a = sub.add_parser("strict")
    a.add_argument("binary")
    a.add_argument("profile")
    a.add_argument("public")
    a.add_argument("proof")
    args = cli.parse_args()
    if args.action == "batches":
        data = (args.directory / f"{args.profile}.batch").read_bytes()
        for name in INVALID:
            with (args.directory / f"{args.profile}-{name}.batch").open("xb") as f:
                f.write(invalid(args.profile, name, data))
    elif args.action == "check":
        check(args)
    else:
        try:
            return 1 if verify(args.binary, args.profile, args.public, args.proof, None) else 0
        except RuntimeError as error:
            # Status 0 makes the calling suite report a false accept.
            print(f"ABNORMAL {error}")
            return 0


if __name__ == "__main__":
    sys.exit(main())
