#!/usr/bin/env python3
"""Check VM products, opening, packaging, CU parity and the native records."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from struct import pack, unpack
import csv
import subprocess
import sys
import tempfile

from pack import pack as elf

HERE = Path(__file__).resolve().parent
P = 2**60 - 399


def check(folder):
    account = (folder / "order.bin").read_bytes()
    proof = (folder / "opening.bin").read_bytes()
    assert len(account) == 144 and len(proof) == 832
    assert account[48:80] == sha256(proof[:576]).digest()
    assert (folder / "expected.bin").read_bytes() == (
        account[:8] + pack("<QQQ", 2, 375000, 625319) + account[32:])
    points = bytearray()
    for j in range(4):
        msg = pack("<Q", j) + account + proof[576:704 + 128 * (j // 2)]
        points += pack("<4Q", *(n % P for n in unpack("<4Q", sha256(msg).digest())))
    with tempfile.TemporaryDirectory() as tmp:
        oracle = Path(tmp) / "oracle"
        subprocess.run(["cc", "-std=c11", "-O2", "-I", HERE.parent / "pm60-zero-bridge",
                        "-I", HERE.parents[1] / "third_party/blake3",
                        HERE / "reference.c", "-o", oracle], check=True)
        subprocess.run([oracle], cwd=folder, input=points, check=True)
    text = (folder / "settle.bin").read_bytes()
    assert len(text) == 7995 * 8 and elf(text) == (folder / "settle.elf").read_bytes()
    assert text[2114*8:-8] == (folder / "pm60_slot8_mul.bin").read_bytes()
    assert text.count((folder / "pm60_mul.bin").read_bytes()) == 1
    measured = []
    for name in ["trjitt", "agave"]:
        with (folder / f"{name}.csv").open() as f:
            measured.append(list(csv.reader(f))[1:])
    assert measured[0] == measured[1] and len(measured[0]) == 17
    assert measured[0][0] == ["settle", "0", "67922"]
    with (folder / "bodies.csv").open() as f:
        assert list(csv.reader(f))[1:] == [
            ["pm60_mul.bin", "12", "91", "79"],
            ["pm60_slot8_mul.bin", "12", "5892", "5880"],
        ]
    assert len((folder / "probe.bin").read_bytes()) == 96
    assert (folder / "x64.bin").read_bytes() == bytes.fromhex("66400fd4c8")
    assert (folder / "arm64.bin").read_bytes() == bytes.fromhex("2184e04e")
    print("PASS  ELF, native bytes, isolated bodies and 17 matching CU totals")
    for cpu in ("arm64", "x64-i9", "x64-zen5"):
        report = HERE / f"{cpu}.csv"
        with report.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 11
        ns = [int(row["elapsed_ns"]) / int(row["vector_adds"]) for row in rows]
        print(f"{report.stem}  {median(ns):.6f} ns/vector")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O")
    check(Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else HERE / "bytes")
