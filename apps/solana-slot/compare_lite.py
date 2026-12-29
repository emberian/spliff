"""Require per-transaction and final data agreement with LiteSVM."""

import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

path = Path("results") / (sys.argv[1] if len(sys.argv) > 1 else "final")


def rows(file):
    with (path / file).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def to_key(s):
    n = 0
    for c in s:
        n = n * 58 + "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz".index(c)
    return n.to_bytes(32, "big")


def num(f):
    return struct.unpack("<I", f.read(4))[0]


def state(f, genesis=False):
    owner = f.read(32)
    lam = struct.unpack("<Q", f.read(8))[0]
    flag = f.read(1) if genesis else bytes(1)
    data = f.read(num(f))
    return (owner, lam, hashlib.sha256(data).hexdigest()), data, flag


def h(*v):
    return hashlib.sha256(b"".join(v)).digest()


def encode(x):
    return x.to_bytes(8, "little")


def lattice(bank):
    data = bytearray()
    for key, (lam, body, flag, owner) in bank.items():
        if lam:
            leaf = encode(lam) + body + flag + owner + key
            data += len(leaf).to_bytes(4, "little") + leaf
    return subprocess.check_output(["build/lattice"], input=data + bytes(4))


transactions = rows("transactions.tsv")
lite = (path / "lite.tsv").read_text().splitlines()
assert len(transactions) == len(lite) == 512
issues = []
for tx, row in zip(transactions, lite):
    status = "" if tx["error"] == "0" else f"InstructionError({tx['instruction']}, Custom({tx['custom']}))"
    expected = [tx[k] for k in ("index", "cu", "fee", "cpi")] + [status]
    if expected != row.split("\t"):
        issues.append([expected, row])
with open("build/full.slot", "rb") as f:
    assert f.read(8) == b"SBPFGEN2"
    ids = {f.read(32) for _ in range(num(f))}
    bh = f.read(32)
    leader = f.read(32)
    skip = ids | {leader, bytes(32)}
    expected = {}
    bank = {}
    for _ in range(num(f)):
        k = f.read(32)
        expected[k], data, flag = state(f, True)
        bank[k] = (expected[k][1], data, flag, expected[k][0])
        if k in ids:
            skip.add(data[4:36])
    for k in skip:
        del expected[k]
    count = num(f)
    assert count == len(transactions)
    txs = [f.read(num(f)) for _ in range(count)]
    assert not f.read(1)
    signatures = sum(w[0] for w in txs)
    v = [h(bytes(1), len(w).to_bytes(4, "little"), h(w)) for w in txs]
    while len(v) > 1:
        if len(v) % 2:
            v.append(v[-1])
        v = [h(bytes([1]), a, b) for a, b in zip(v[::2], v[1::2])]
    root = h(bytes([2]), count.to_bytes(4, "little"), v[0])
    pre = h(h(bytes(40), bh), lattice(bank))
seen = 0
for a in rows("accounts.tsv"):
    k = to_key(a["key"])
    if k != leader:
        assert expected[k][1:] == (int(a["pre_lamports"]), a["pre_data_sha256"])
        expected[k] = (to_key(a["owner"]), int(a["post_lamports"]), a["post_data_sha256"])
        seen += 1
n = len(expected)
differences = []
with (path / "lite-accounts.bin").open("rb") as f:
    while k := f.read(32):
        actual, data, flag = state(f)
        bank[k] = (actual[1], data, flag, actual[0])
        desired = expected.pop(k)
        if desired != actual:
            differences.append([k.hex(), str(desired), str(actual)])
assert not expected
fees = sum(int(s.split("\t")[2]) for s in lite)
lam, data, flag, owner = bank[leader]
bank[leader] = (lam + fees - fees // 2, data, flag, owner)
post = h(h(pre, encode(signatures), h(bh, root, encode(483840001))), lattice(bank))
stats = json.loads((path / "metal.json").read_text())
report = dict(
    bank_size=len(bank),
    signatures=signatures,
    pre=pre.hex(),
    root=root.hex(),
    post=post.hex(),
    transactions=len(lite),
    mismatched_transactions=len(issues),
    user_accounts=n,
    net_changed_user_accounts=seen,
    mismatched_accounts=len(differences),
    cus=sum(int(s.split("\t")[1]) for s in lite),
    fees=sum(int(s.split("\t")[2]) for s in lite),
    inner_instructions=sum(int(s.split("\t")[3]) for s in lite),
    first_account_differences=differences[:2],
    first_tx_differences=issues[:3],
)
s = json.dumps(report, indent=2) + "\n"
print(s)
(path / "lite.json").write_text(s)
assert not issues and not differences

for key in ("pre", "root", "post", "fees", "cus", "signatures"):
    assert report[key] == stats[key], key
