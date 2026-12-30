"""Verify both sets of CUDA proofs with the standalone CPU reader and emit trial CSV."""
import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

SLOTS = (482658242, 482653434)
FIELDS = ("slot", "trial", "local_ms", "bridge_ms", "opening_ms", "gpu_ms",
          "prove_ms", "with_write_ms", "attempts", "proof_bytes")
CHECKS = ("bls_proven", "poh_transitions_proven", "muldiv_arithmetic_proven",
          "memory_intervals_proven", "sbpf_step_rows_proven", "edwards_membership_proven",
          "blake3_compressions_proven")


def verify(verifier, header, proof, slot):
    env = os.environ.copy()
    env.pop("SOLCAP_DIR", None)
    with tempfile.TemporaryDirectory() as empty:
        output = subprocess.check_output([verifier, header, proof], cwd=empty, env=env, timeout=60)
    result = json.loads(output, parse_float=Decimal)
    if (result["slot"] != slot or result["terminal_columns"] != 3
            or result["verified"] != "signed_ledger_bls_and_packed_rows"
            or result["execution_proven"] or result["transaction_signatures_proven"]
            or not all(result[k] for k in CHECKS)
            or result["same_slot_finality"] != (slot == 482658242)):
        raise ValueError(f"unexpected verifier report for {proof.name}")
    certs = result["finality"]
    for kind, expected in (("carried", 482653432 if slot == 482653434 else 482658241), ("same_slot", slot)):
        cert = certs[kind]
        if kind == "same_slot" and slot == 482653434:
            if cert is not None:
                raise ValueError("unexpected successor certificate")
        elif (cert["validators"] != 644 or cert["slot"] != expected
              or not 0 < cert["signers"] <= cert["validators"]
              or 5 * cert["stake"] < 4 * cert["total"]):
            raise ValueError(f"unexpected {kind} quorum for {proof.name}")
    return result


def idle_fraction(interval):
    """Sample aggregate Linux CPU idle time, excluding time waiting on I/O."""
    def sample():
        with open("/proc/stat") as f:
            fields = list(map(int, f.readline().split()[1:9]))
        return fields[3], sum(fields)
    idle, total = sample()
    time.sleep(interval)
    now, ticks = sample()
    return (now - idle) / max(1, ticks - total)


def quiet_verify(verifier, header, proof, slot, min_idle, timeout):
    if not min_idle:
        return verify(verifier, header, proof, slot)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if idle_fraction(1) * 100 < min_idle:
            continue
        result = verify(verifier, header, proof, slot)
        if idle_fraction(0.5) * 100 >= min_idle:
            return result
        print(f"discarding busy CPU sample for {proof.name}", file=sys.stderr)
    raise TimeoutError(f"no quiet interval for {proof.name}")


def trials(directory, verifier, slot, min_idle=0, timeout=600):
    with (directory / f"{slot}.csv").open(newline="") as stream:
        raw = list(csv.reader(stream))
    if len(raw) != 6:
        raise ValueError(f"expected warm-up and five trials for {slot}")
    seen = set()
    reference = (directory / f"{slot}-0.header").read_bytes()
    for trial, values in enumerate(raw):
        row = dict(zip(FIELDS, values, strict=True))
        if row["slot"] != str(slot) or row["trial"] != str(trial):
            raise ValueError(f"unexpected trial order for {slot}")
        local, bridge, opening, gpu, prove, written = map(Decimal, values[2:8])
        if (min(local, bridge, opening, gpu) <= 0 or not gpu <= prove <= written
                or abs(local + bridge + opening - prove) > Decimal("0.000002")
                or not 1 <= int(row["attempts"]) <= 65536):
            raise ValueError(f"inconsistent measurement for {slot} trial {trial}")
        header = directory / f"{slot}-{trial}.header"
        proof = directory / f"{slot}-{trial}.spliff"
        header_bytes, size = os.path.getsize(header), os.path.getsize(proof)
        if header_bytes != 193 or header.read_bytes() != reference or size != int(row["proof_bytes"]):
            raise ValueError(f"header or file length mismatch for {proof.name}")
        body = proof.read_bytes()
        if not body.startswith(b"SLDGR\x0a\0\0"):
            raise ValueError(f"expected SLDGR v10 for {proof.name}")
        digest = sha256(body).hexdigest()
        if digest in seen:
            raise ValueError(f"repeated proof for {proof.name}")
        seen.add(digest)
        result = quiet_verify(verifier, header, proof, slot, min_idle, timeout)
        if trial:
            yield dict(row, proof_bytes=size, header_bytes=header_bytes, verify_ms=result["verify_ms"],
                       verified=result["verified"], same_slot_finality=result["same_slot_finality"],
                       proof_sha256=digest)
    print(f"{slot} accepted warm-up and five trials", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("verifier", type=Path)
    parser.add_argument("--min-idle", type=int, default=0, metavar="PERCENT",
                        help="require Linux CPU idle percentage before and after each run")
    parser.add_argument("--idle-timeout", type=int, default=600, metavar="SECONDS")
    args = parser.parse_args()
    if not 0 <= args.min_idle <= 100 or args.idle_timeout <= 0:
        parser.error("expected idle percentage 0..100 and positive timeout")
    rows = []
    for slot in SLOTS:
        series = list(trials(args.directory.resolve(), args.verifier.resolve(), slot,
                             args.min_idle, args.idle_timeout))
        for field in ("local_ms", "bridge_ms", "opening_ms", "gpu_ms", "prove_ms",
                      "with_write_ms", "verify_ms", "proof_bytes"):
            value = median(Decimal(row[field]) for row in series)
            print(f"{slot} median {field} = {value}", file=sys.stderr)
        rows.extend(series)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
