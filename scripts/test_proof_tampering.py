#!/usr/bin/env python3
"""Universal proof & statement bit-tampering rejection gauntlet for SPLIFF verifiers.

Given a standalone verifier command using `{public}` and `{proof}` placeholders
(or `<verifier_bin> <public_file> <proof_file>`), verifies:
  1. Positive control: unmodified proof exits 0.
  2. Frame integrity: empty proof, 1-byte truncated proof, half-truncated proof,
     +1 trailing 0x00 byte, and +1 trailing 0xff byte all exit non-zero.
  3. Dense 1-bit flips across the entire proof file (including byte 0, last byte,
     every high bit 7 / 31 / 61..63 where padding slack hides, and stratified
     offsets across every section of the file) all exit non-zero.
  4. Multi-bit flips (2, 3, 4, 8, and 32 corrupted bits across distinct offsets)
     all exit non-zero.
  5. Public statement 1-bit flips (when `--tamper-public` is set) exit non-zero.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run_verifier(cmd_template: list[str], pub_path: Path, proof_path: Path, timeout_s: float) -> tuple[int, str]:
    cmd = [
        part.replace("{public}", str(pub_path)).replace("{proof}", str(proof_path))
        for part in cmd_template
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    out = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, out


def choose_single_bit_targets(n_bytes: int, samples: int, rng: random.Random) -> list[tuple[int, int, str]]:
    targets: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int]] = set()

    def add(byte_idx: int, bit_idx: int, tag: str) -> None:
        if 0 <= byte_idx < n_bytes and 0 <= bit_idx < 8 and (byte_idx, bit_idx) not in seen:
            seen.add((byte_idx, bit_idx))
            targets.append((byte_idx, bit_idx, tag))

    # Critical boundary bytes (first 16 bytes, last 16 bytes — catches magic/header & tail slack bits)
    for b in range(min(16, n_bytes)):
        for bit in (0, 5, 6, 7):
            add(b, bit, f"head[{b}]:b{bit}")
    for b in range(max(0, n_bytes - 16), n_bytes):
        for bit in range(8):
            add(b, bit, f"tail[{b}]:b{bit}")

    # High-bit / unused-msb probes at 4-byte and 8-byte word boundaries across the file
    step = max(1, (n_bytes // 8) // max(1, samples // 3))
    for word_idx in range(0, n_bytes // 8, step):
        base = word_idx * 8
        # Bit 61, 62, 63 of 64-bit little-endian words (catches unchecked 61-bit Fp top bits)
        for bit in (5, 6, 7):
            add(base + 7, bit, f"u64_msb[{base+7}]:b{bit}")
        # Bit 31 of 32-bit little-endian words (catches unchecked 31-bit prime P0/P1 top bit)
        add(base + 3, 7, f"u32_msb[{base+3}]:b7")

    # Uniform stratified coverage across every segment of the proof
    while len(targets) < samples and len(seen) < n_bytes * 8:
        b = rng.randrange(n_bytes)
        bit = rng.randrange(8)
        add(b, bit, f"rand[{b}]:b{bit}")

    return targets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", type=Path, required=True, help="Path to valid public statement file")
    ap.add_argument("--proof", type=Path, required=True, help="Path to valid serialized proof file")
    ap.add_argument("--samples", type=int, default=256, help="Single-bit tamper trials (default: 256)")
    ap.add_argument("--multi", type=int, default=64, help="Multi-bit (2..32 bit) tamper trials (default: 64)")
    ap.add_argument("--seed", type=int, default=20261229, help="Deterministic RNG seed")
    ap.add_argument("--tamper-public", action="store_true", help="Also test 1-bit flips in public statement")
    ap.add_argument("--timeout", type=float, default=30.0, help="Per-invocation timeout in seconds")
    ap.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Verifier command after '--', using {public} and {proof} (or binary followed by defaults)",
    )
    args = ap.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Provide verifier command after '--'")
    if not any("{proof}" in c for c in cmd):
        cmd.extend(["{public}", "{proof}"])

    raw_pub = args.public.read_bytes()
    raw_proof = args.proof.read_bytes()
    if not raw_proof:
        print("FAIL: proof file is empty", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)

    with tempfile.TemporaryDirectory(prefix="spliff-tamper-") as tmp:
        tdir = Path(tmp)
        pub_work = tdir / args.public.name
        proof_work = tdir / args.proof.name
        pub_work.write_bytes(raw_pub)
        proof_work.write_bytes(raw_proof)

        # 1. Positive control
        rc, out = run_verifier(cmd, pub_work, proof_work, args.timeout)
        if rc != 0:
            print(f"FAIL positive control (rc={rc}):\n{out}", file=sys.stderr)
            return 1

        total_trials = 0
        # 2. Framing mutations
        framing_cases = [
            ("empty", b""),
            ("truncate_1B", raw_proof[:-1]),
            ("truncate_half", raw_proof[: len(raw_proof) // 2]),
            ("append_0x00", raw_proof + b"\x00"),
            ("append_0xff", raw_proof + b"\xff"),
        ]
        for label, mutated in framing_cases:
            proof_work.write_bytes(mutated)
            rc, out = run_verifier(cmd, pub_work, proof_work, args.timeout)
            total_trials += 1
            if rc == 0:
                print(f"FAIL framing mutation '{label}' ACCEPTED! out={out[:200]}", file=sys.stderr)
                return 1

        # 3. Single-bit flips (including MSB padding probes and head/tail bytes)
        buf = bytearray(raw_proof)
        single_targets = choose_single_bit_targets(len(raw_proof), args.samples, rng)
        for byte_idx, bit_idx, tag in single_targets:
            mask = 1 << bit_idx
            buf[byte_idx] ^= mask
            proof_work.write_bytes(buf)
            buf[byte_idx] ^= mask
            rc, out = run_verifier(cmd, pub_work, proof_work, args.timeout)
            total_trials += 1
            if rc == 0:
                print(
                    f"FAIL 1-bit proof tamper ACCEPTED at {tag} (byte {byte_idx}/{len(raw_proof)}, bit {bit_idx})!",
                    file=sys.stderr,
                )
                return 1

        # 4. Multi-bit (2, 3, 4, 8, 32 bits) flips
        weights = (2, 3, 4, 8, 32)
        for trial in range(args.multi):
            k = weights[trial % len(weights)]
            coords = rng.sample(range(len(raw_proof) * 8), min(k, len(raw_proof) * 8))
            for c in coords:
                buf[c >> 3] ^= 1 << (c & 7)
            proof_work.write_bytes(buf)
            for c in coords:
                buf[c >> 3] ^= 1 << (c & 7)
            rc, out = run_verifier(cmd, pub_work, proof_work, args.timeout)
            total_trials += 1
            if rc == 0:
                print(f"FAIL {k}-bit proof tamper ACCEPTED on trial {trial} (coords={coords[:8]})!", file=sys.stderr)
                return 1

        # 5. Optional public-statement 1-bit flips
        proof_work.write_bytes(raw_proof)
        if args.tamper_public and len(raw_pub) > 0:
            pbuf = bytearray(raw_pub)
            pub_targets = choose_single_bit_targets(len(raw_pub), min(64, len(raw_pub) * 8), rng)
            for byte_idx, bit_idx, tag in pub_targets:
                pbuf[byte_idx] ^= 1 << bit_idx
                pub_work.write_bytes(pbuf)
                pbuf[byte_idx] ^= 1 << bit_idx
                rc, out = run_verifier(cmd, pub_work, proof_work, args.timeout)
                total_trials += 1
                if rc == 0:
                    print(f"FAIL 1-bit public tamper ACCEPTED at {tag}!", file=sys.stderr)
                    return 1

    print(
        f"PASS {args.proof.name} ({len(raw_proof)} B): positive control ACCEPT + "
        f"{total_trials}/{total_trials} bit/frame tampers REJECTED (0 false accepts)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
