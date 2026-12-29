#!/usr/bin/env python3
"""Prove, bit-tamper-audit, fault-test, and header-only verify an Ethereum Osaka block."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

NEGATIVE_CONTROLS = [
    "S1_untouched_mpt_sibling",
    "S2_untouched_account_field",
    "S3_unbacked_balance_mint",
    "S4_duplicate_rw_key",
    "S5_spoofed_caller",
    "S6_keccak256_memory_disconnect",
    "S7_addmod_257bit_overflow",
    "S8_substituted_rom_bytecode",
    "S9_sstore_zero_gas",
    "S10_eip150_gas_overgrant",
    "S11_staticcall_storage_write",
    "S12_revert_incomplete",
    "S12_oog_partial_state_commit",
    "S13_fake_kzg_point_eval",
    "S14_high_s_tx_signature",
    "S15_undeclared_extra_tx",
    "S16_forged_receipt_bloom",
    "V6_minus_one",
    "P1_B1_nonboolean",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("number", help="Osaka mainnet block directory name (e.g. 26651203 or 26652316)")
    ap.add_argument("--capture-dir", type=Path, required=True, help="Parent directory containing ethcap block folders")
    ap.add_argument("--build-dir", type=Path, default=Path(os.environ.get("BUILD_DIR", "/tmp/spliff-evm-block-build")))
    ap.add_argument("--warm", type=int, default=1, help="Warm proving iterations after cold run")
    ap.add_argument("--prove-only", action="store_true", help="Skip bit-tampering and 19-fault negative-control sweep")
    ap.add_argument("--cpu", action="store_true", help="Use CPU-NEON backend instead of Metal 4 + NEON")
    args = ap.parse_args()

    ethcap_dir = args.capture_dir.resolve() / args.number
    for req_file in ("block.json", "codes.bin", "pre.nodes", "post.nodes"):
        if not (ethcap_dir / req_file).is_file():
            ap.error(f"missing capture file: {ethcap_dir / req_file}")

    bdir = args.build_dir.resolve()
    bin_dir = bdir / "bin"
    out_dir = bdir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    vk_dir = HERE / "emitted"
    prove_bin = bin_dir / "prove_evm_block"
    verify_bin = bin_dir / "verify_evm_block"
    forgery_bin = bin_dir / "test_forgery"

    for exe in (prove_bin, verify_bin, forgery_bin):
        if not exe.is_file():
            ap.error(f"missing binary {exe}; run `make` in apps/evm-block first")

    # 1. Witness-free outer opening forgery unit test
    subprocess.run([str(forgery_bin), str(vk_dir)], check=True)

    # 2. Honest proving + standalone 96-byte-public-statement verification
    pub_path = out_dir / f"{args.number}.pub"
    proof_path = out_dir / f"{args.number}.spliff"
    prove_cmd = [
        str(prove_bin),
        str(vk_dir),
        str(ethcap_dir),
        str(pub_path),
        str(proof_path),
        "--warm",
        str(args.warm),
    ]
    if args.cpu:
        prove_cmd.append("--cpu")
    subprocess.run(prove_cmd, check=True)

    subprocess.run([str(verify_bin), str(vk_dir), str(pub_path), str(proof_path)], check=True)

    if args.prove_only:
        return 0

    # 3. Universal wire non-malleability & bit-tampering gauntlet
    tamper_script = REPO_ROOT / "scripts" / "test_proof_tampering.py"
    subprocess.run(
        [
            sys.executable,
            str(tamper_script),
            "--public",
            str(pub_path),
            "--proof",
            str(proof_path),
            "--samples",
            "256",
            "--multi",
            "64",
            "--tamper-public",
            "--",
            str(verify_bin),
            str(vk_dir),
            "{public}",
            "{proof}",
        ],
        check=True,
    )

    # 4. Dishonest-prover negative controls (all 19 fault modes must be rejected by standalone verifier)
    for fault in NEGATIVE_CONTROLS:
        f_pub = out_dir / f"{args.number}.{fault}.pub"
        f_proof = out_dir / f"{args.number}.{fault}.spliff"
        f_cmd = [
            str(prove_bin),
            str(vk_dir),
            str(ethcap_dir),
            str(f_pub),
            str(f_proof),
            "--fault",
            fault,
        ]
        if args.cpu:
            f_cmd.append("--cpu")
        subprocess.run(f_cmd, check=True)
        res = subprocess.run(
            [str(verify_bin), str(vk_dir), str(f_pub), str(f_proof)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            raise RuntimeError(f"FATAL: standalone verifier accepted dishonest proof for {fault}!")
        print(f"STANDALONE_VERIFY_REJECT [{fault}]: {res.stderr.strip()}")
        f_pub.unlink(missing_ok=True)
        f_proof.unlink(missing_ok=True)

    print(f"ALL CHECKS PASSED FOR BLOCK {args.number} ({proof_path.stat().st_size} B).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
