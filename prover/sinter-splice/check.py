#!/usr/bin/env python3
"""Check VM products, opening, packaging, CU parity and the native records."""
from hashlib import sha256
from pathlib import Path
from statistics import median
from struct import pack, unpack
import csv
import sys

from pack import pack as elf

HERE = Path(__file__).resolve().parent
P = 2**60 - 399
ZETA16 = 155_081_206_635_847_819


def mulp(x: int, y: int) -> int:
    return (x * y) % P


def plus8(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple((x + y) % P for x, y in zip(a, b))


def minus8(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple((x - y) % P for x, y in zip(a, b))


def product8(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    acc = [0] * 15
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            acc[i + j] += x * y
    return tuple(
        (acc[k] + (ZETA16 * acc[k + 8] if k < 7 else 0)) % P for k in range(8)
    )


def fold_pair(a: tuple[int, ...], b: tuple[int, ...], pt: tuple[int, ...]) -> tuple[int, ...]:
    return plus8(a, product8(pt, minus8(b, a)))


def open_table(t: list[tuple[int, ...]], r: list[tuple[int, ...]]) -> tuple[int, ...]:
    return fold_pair(fold_pair(t[0], t[1], r[0]), fold_pair(t[2], t[3], r[0]), r[1])


def next_claim(
    claim: tuple[int, ...],
    q0: tuple[int, ...],
    q2: tuple[int, ...],
    pt: tuple[int, ...],
) -> tuple[int, ...]:
    one = (1, 0, 0, 0, 0, 0, 0, 0)
    slope = plus8(minus8(minus8(claim, q0), q0), product8(minus8(pt, one), q2))
    return plus8(q0, product8(pt, slope))


def check_vectors(folder: Path, slot: bool) -> None:
    raw = (folder / ("pm60_slot8_mul.vectors" if slot else "pm60_mul.vectors")).read_bytes()
    stride = 64 if slot else 8
    assert len(raw) == 36 * 3 * stride
    fmt = "<8Q" if slot else "<Q"
    for i in range(36):
        off = i * 3 * stride
        x = unpack(fmt, raw[off : off + stride])
        y = unpack(fmt, raw[off + stride : off + 2 * stride])
        z = unpack(fmt, raw[off + 2 * stride : off + 3 * stride])
        expected = product8(x, y) if slot else (mulp(x[0], y[0]),)
        assert z == expected, f"vector mismatch at slot={slot} idx={i}"


def check_opening_oracle(folder: Path, points: bytes) -> None:
    check_vectors(folder, False)
    check_vectors(folder, True)
    account = (folder / "order.bin").read_bytes()
    proof = (folder / "opening.bin").read_bytes()
    assert len(account) == 144 and len(proof) == 832 and len(points) == 128
    table = [unpack("<8Q", proof[i * 64 : (i + 1) * 64]) for i in range(9)]
    rounds = [
        (
            unpack("<8Q", proof[576 + i * 128 : 640 + i * 128]),
            unpack("<8Q", proof[640 + i * 128 : 704 + i * 128]),
        )
        for i in range(2)
    ]
    r = [unpack("<8Q", points[i * 64 : (i + 1) * 64]) for i in range(2)]
    claim = unpack("<8Q", account[80:144])
    direct = (0,) * 8
    for i in range(4):
        direct = plus8(direct, plus8(product8(table[i], table[i + 4]), table[8]))
    assert claim == direct, "direct four-row sum mismatch"
    for (q0, q2), pt in zip(rounds, r):
        claim = next_claim(claim, q0, q2, pt)
    final = plus8(product8(open_table(table[:4], r), open_table(table[4:8], r)), table[8])
    assert claim == final, "final opening mismatch"
    print("PASS  72 VM products, direct four-row sum and both next_claim rounds")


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
    check_opening_oracle(folder, bytes(points))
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
