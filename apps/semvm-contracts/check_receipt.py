"""One Core receipt, independently packed balance commitments and CPU verification."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile


def run(*args, **kwargs):
    return subprocess.run(args, timeout=240, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tamper", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        statement = Path(directory, "core.public")
        proof = Path(directory, "core.proof")
        run("./wordcone", "cpu", "core", "8", "0", statement, proof)
        receipt = statement.read_bytes()
        assert proof.read_bytes().startswith(b"SPLF")
        records = run("./test", "records", "core", "2048", stdout=subprocess.PIPE).stdout
        balances = b"".join(struct.pack("<16Q", *row[28:44])
                            for row in struct.iter_unpack("<72Q", records))
        prefix = run("./test", "roots", "core", "2048", input=balances, stdout=subprocess.PIPE).stdout
        assert len(prefix) > 64 and receipt.startswith(prefix)
        verifier = ["./check", "verify", "core", "8", "0"]
        run(*verifier, statement, proof)
        for offset in (0, 32, 64):
            edited = bytearray(receipt)
            edited[offset] ^= 1
            statement.write_bytes(edited)
            result = subprocess.run([*verifier, statement, proof], timeout=240, capture_output=True)
            assert result.returncode == 2 and b"balance roots" in result.stderr
        statement.write_bytes(receipt)
        print("PASS Core pre-state, post-state and B4 images", flush=True)
        if args.tamper:
            subprocess.run(["python3", "-B", "../../scripts/test_proof_tampering.py",
                            "--samples", "128", "--multi", "32", "--tamper-public", "--timeout", "240",
                            "--proof", proof, "--public", statement, "--", *verifier], check=True)


if __name__ == "__main__":
    main()
