"""Exercise external records, independent verification and malformed private wires."""

import hashlib
import subprocess
import tempfile
from pathlib import Path


def call(*args, reject=False):
    result = subprocess.run(
        args, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )
    if reject:
        if result.returncode != 1 or "REJECT " not in result.stderr:
            raise RuntimeError((args, result.returncode, result.stderr))
    else:
        result.check_returncode()


def exercise(k, root):
    exe = f"./cone-host{k}"
    verify = f"./cone-verify{k}"
    prefix = root / str(k)
    public = prefix.with_suffix(".public")
    witness = prefix.with_suffix(".witness")
    call(exe, "fixture", "sha16", "both", "0", prefix)
    if witness.stat().st_mode & 0o077:
        raise ValueError("witness permissions")
    secret = witness.read_bytes()
    expected = b"".join(
        hashlib.sha256(secret[i : i + 32]).digest() for i in range(0, len(secret), 32)
    )
    if len(expected) != 16384 * 32 or public.read_bytes() != expected:
        raise ValueError("unexpected public statement")
    prove = [exe, "prove", "sha16", "both", "0", prefix, public, witness]
    witness.write_bytes(secret[:-1])
    call(*prove, reject=True)
    witness.write_bytes(bytes([secret[0] ^ 1]) + secret[1:])
    call(*prove, reject=True)
    witness.write_bytes(secret)
    call(*prove)
    first = [
        prefix.with_suffix(f".{a}.proof").read_bytes() for a in ("spliff", "fastbool")
    ]
    call(*prove)
    witness.unlink()
    call(verify, "verify", "sha16", "both", "0", prefix)
    call(verify, "verify-kat", "sha16", "both", "0", prefix, reject=True)
    for i, arm in enumerate(("spliff", "fastbool")):
        path = prefix.with_suffix(f".{arm}.proof")
        blob = path.read_bytes()
        if (
            not 0 < len(blob) < 524288
            or blob[:32] != first[i][:32]
            or blob[32:1056] == first[i][32:1056]
        ):
            raise ValueError("wire size, statement binding or repeated blind")
        check = [verify, "check", "sha16", arm, "0", path, public]
        call(*check)
        for j in (0, 32, 1056, len(blob) // 2, len(blob) - 1):
            mutation = bytearray(blob)
            mutation[j] ^= 1
            path.write_bytes(mutation)
            call(*check, reject=True)
        # The first two residues occupy nine bytes directly after the
        # statement digest. Exercise the exact boundary in both positions.
        pair = int.from_bytes(blob[32:41], "little")
        for shift in (0, 36):
            mask = ((1 << 36) - 1) << shift
            value = (pair & ~mask) | (((1 << 36) - 303) << shift)
            path.write_bytes(blob[:32] + value.to_bytes(9, "little") + blob[41:])
            result = subprocess.run(check, check=False, capture_output=True)
            if result.returncode != 1 or b"noncanonical image" not in result.stderr:
                raise ValueError("Q36 residue at the modulus")
        for malformed in (blob[:-1], blob + b"\0", bytes(524288)):
            path.write_bytes(malformed)
            call(*check, reject=True)
        path.write_bytes(blob)
        for malformed in (
            expected[:-1],
            expected + b"\0",
            expected[:-1] + bytes([expected[-1] ^ 1]),
        ):
            public.write_bytes(malformed)
            call(*check, reject=True)
        public.write_bytes(expected)
        call(*check)
    print(
        f"PASS K={k} private records, fresh blinds, both standalone checks and mutations"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        for k in (256, 1024):
            exercise(k, Path(tmp))
