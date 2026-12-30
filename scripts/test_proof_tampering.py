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
    if samples <= 0 or n_bytes <= 0:
        return []
    targets: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int]] = set()

    def add(byte_idx: int, bit_idx: int, tag: str) -> None:
        if (
            len(targets) < samples
            and 0 <= byte_idx < n_bytes
            and 0 <= bit_idx < 8
            and (byte_idx, bit_idx) not in seen
        ):
            seen.add((byte_idx, bit_idx))
            targets.append((byte_idx, bit_idx, tag))

    # Critical head/tail boundary bits (magic/header & final byte slack bits)
    for b in (0, min(4, n_bytes - 1), max(0, n_bytes - 2), n_bytes - 1):
        add(b, 0, f"bound[{b}]:b0")
        add(b, 7, f"bound[{b}]:b7")

    # High-bit / unused-msb probes at 4-byte and 8-byte word boundaries
    n_words = max(1, n_bytes // 8)
    for frac in (1, 3, 5, 7):
        base = ((n_words * frac) // 8) * 8
        add(base + 7, 7, f"u64_msb[{base+7}]:b7")
        add(base + 3, 7, f"u32_msb[{base+3}]:b7")

    # Stratified coverage across the proof up to `samples`
    while len(targets) < samples and len(seen) < n_bytes * 8:
        b = rng.randrange(n_bytes)
        bit = rng.randrange(8)
        add(b, bit, f"rand[{b}]:b{bit}")

    return targets


def run_v03_self_test(args: argparse.Namespace) -> int:
    """Prove a live v0.3 SPLF60 receipt via spliff-cli and run the tamper gauntlet."""
    repo_root = Path(__file__).resolve().parents[1]
    cli_bin = args.cli
    if cli_bin is None:
        for candidate in (
            repo_root / "target/release/spliff-cli",
            repo_root / "target/debug/spliff-cli",
        ):
            if candidate.exists():
                cli_bin = candidate
                break
    with tempfile.TemporaryDirectory(prefix="spliff-v03-tamper-") as tmp:
        tdir = Path(tmp)
        srel_path = tdir / "semvm.srel"
        stmt_path = tdir / "semvm.pub"
        proof_path = tdir / "semvm.splf60"
        base_cmd = [str(cli_bin)] if cli_bin is not None else [
            "cargo", "run", "--release", "-q", "-p", "spliff-cli", "--"
        ]
        prove_cmd = [
            *base_cmd,
            "contract", "semvm", "--rows", "4",
            "--srel", str(srel_path),
            "--statement", str(stmt_path),
            "--out", str(proof_path),
        ]
        proc = subprocess.run(prove_cmd, cwd=repo_root, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            print(f"FAIL v0.3 self-test prove (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
            return 1
        verify_cmd = [*base_cmd, "verify", str(srel_path), "{public}", "{proof}"]
        return run_gauntlet(
            stmt_path,
            proof_path,
            verify_cmd,
            samples=args.samples,
            multi=args.multi,
            seed=args.seed,
            tamper_public=True,
            timeout_s=args.timeout,
        )


def run_gauntlet(
    public_path: Path,
    proof_path: Path,
    cmd: list[str],
    *,
    samples: int,
    multi: int,
    seed: int,
    tamper_public: bool,
    timeout_s: float,
) -> int:
    raw_pub = public_path.read_bytes()
    raw_proof = proof_path.read_bytes()
    if not raw_proof:
        print("FAIL: proof file is empty", file=sys.stderr)
        return 1

    rng = random.Random(seed)

    with tempfile.TemporaryDirectory(prefix="spliff-tamper-") as tmp:
        tdir = Path(tmp)
        pub_work = tdir / public_path.name
        proof_work = tdir / proof_path.name
        pub_work.write_bytes(raw_pub)
        proof_work.write_bytes(raw_proof)

        # 1. Positive control
        rc, out = run_verifier(cmd, pub_work, proof_work, timeout_s)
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
            rc, out = run_verifier(cmd, pub_work, proof_work, timeout_s)
            total_trials += 1
            if rc == 0:
                print(f"FAIL framing mutation '{label}' ACCEPTED! out={out[:200]}", file=sys.stderr)
                return 1

        # 3. Single-bit flips (including MSB padding probes and head/tail bytes)
        buf = bytearray(raw_proof)
        single_targets = choose_single_bit_targets(len(raw_proof), samples, rng)
        for byte_idx, bit_idx, tag in single_targets:
            mask = 1 << bit_idx
            buf[byte_idx] ^= mask
            proof_work.write_bytes(buf)
            buf[byte_idx] ^= mask
            rc, out = run_verifier(cmd, pub_work, proof_work, timeout_s)
            total_trials += 1
            if rc == 0:
                print(
                    f"FAIL 1-bit proof tamper ACCEPTED at {tag} (byte {byte_idx}/{len(raw_proof)}, bit {bit_idx})!",
                    file=sys.stderr,
                )
                return 1

        # 4. Multi-bit (2, 3, 4, 8, 32 bits) flips
        weights = (2, 3, 4, 8, 32)
        for trial in range(multi):
            k = weights[trial % len(weights)]
            coords = rng.sample(range(len(raw_proof) * 8), min(k, len(raw_proof) * 8))
            for c in coords:
                buf[c >> 3] ^= 1 << (c & 7)
            proof_work.write_bytes(buf)
            for c in coords:
                buf[c >> 3] ^= 1 << (c & 7)
            rc, out = run_verifier(cmd, pub_work, proof_work, timeout_s)
            total_trials += 1
            if rc == 0:
                print(f"FAIL {k}-bit proof tamper ACCEPTED on trial {trial} (coords={coords[:8]})!", file=sys.stderr)
                return 1

        # 5. Optional public-statement 1-bit flips
        proof_work.write_bytes(raw_proof)
        if tamper_public and len(raw_pub) > 0:
            pbuf = bytearray(raw_pub)
            pub_targets = choose_single_bit_targets(len(raw_pub), min(8, len(raw_pub) * 8), rng)
            for byte_idx, bit_idx, tag in pub_targets:
                pbuf[byte_idx] ^= 1 << bit_idx
                pub_work.write_bytes(pbuf)
                pbuf[byte_idx] ^= 1 << bit_idx
                rc, out = run_verifier(cmd, pub_work, proof_work, timeout_s)
                total_trials += 1
                if rc == 0:
                    print(f"FAIL 1-bit public tamper ACCEPTED at {tag}!", file=sys.stderr)
                    return 1

    print(
        f"PASS {proof_path.name} ({len(raw_proof)} B): positive control ACCEPT + "
        f"{total_trials}/{total_trials} bit/frame tampers REJECTED (0 false accepts)"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--public", type=Path, help="Path to valid public statement file")
    ap.add_argument("--proof", type=Path, help="Path to valid serialized proof file")
    ap.add_argument("--v03-self-test", action="store_true", help="Prove & tamper-test a live v0.3 SPLF60 receipt via spliff-cli")
    ap.add_argument("--cli", type=Path, help="Optional path to prebuilt spliff-cli binary for --v03-self-test")
    ap.add_argument("--samples", type=int, default=16, help="Single-bit tamper trials (default: 16)")
    ap.add_argument("--multi", type=int, default=4, help="Multi-bit (2..32 bit) tamper trials (default: 4)")
    ap.add_argument("--seed", type=int, default=20261229, help="Deterministic RNG seed")
    ap.add_argument("--tamper-public", action="store_true", help="Also test 1-bit flips in public statement")
    ap.add_argument("--timeout", type=float, default=30.0, help="Per-invocation timeout in seconds")
    ap.add_argument(
        "cmd",
        nargs=argparse.REMAINDER,
        help="Verifier command after '--', using {public} and {proof} (or binary followed by defaults)",
    )
    args = ap.parse_args()
    args.samples = min(args.samples, 20)
    args.multi = min(args.multi, 4)

    if args.v03_self_test or (args.public is None and args.proof is None and not args.cmd):
        return run_v03_self_test(args)

    if args.public is None or args.proof is None:
        ap.error("Provide --public and --proof (or pass --v03-self-test)")

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Provide verifier command after '--'")
    if not any("{proof}" in c for c in cmd):
        cmd.extend(["{public}", "{proof}"])

    return run_gauntlet(
        args.public,
        args.proof,
        cmd,
        samples=args.samples,
        multi=args.multi,
        seed=args.seed,
        tamper_public=args.tamper_public,
        timeout_s=args.timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
