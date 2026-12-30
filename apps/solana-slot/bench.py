"""Run the capture witness and check targeted private-witness mutations."""
import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
BINARY = Path(os.environ.get("CARGO_TARGET_DIR", HERE / "target")).resolve() / "release/prove_slot"
# Positive regression checks apply to the two target slots. The ledger parser
# determines all lengths independently, including the optional successor.
EXPECTED = {
    482653434: (557, 456, 101, 949, 30752086, 872, 541, 768, 24, 106, 2960, 482653432),
    482658242: (533, 225, 308, 554, 10498547, 651, 488, 896, 28, 106, 1297, 482658241),
}
SLOTS = tuple(EXPECTED)
# Require the intended diagnostic, not just a nonzero exit code. An I/O error,
# timeout, signal, or an undetected mutation must never count as a rejection.
CONTROLS = {
    "alu": "slot checks: ALU cone",
    "shift": "slot checks: shift cone",
    "stale_read": "stale memory read",
    "rollback": "rollback payer",
    "fee_wrap": "slot checks: fee cone",
    "untouched": "untouched account",
    "rom": "slot checks: ROM decode cone",
    "poh": "PoH step",
    "shred_sibling": "FEC Merkle opening",
    "sub_quorum": "sub-quorum stake",
    "noncanonical": "slot checks: noncanonical BLS remainder",
    "bank_join": "footer bank hash",
    "v6": "slot checks: V6/V7 sumcheck",
    "truncated_wire": "truncated capture",
}
EXTRA = {
    "success_after": "slot checks: fee cone",
    "failed_fee_wrap": "slot checks: fee cone",
    "muldiv": "slot checks: MulDiv limb cone",
    "cpi": "slot checks: CPI privilege cone",
    "mul384_carry": "slot checks: Mul384 carry opening",
    "b4_last": "slot checks: B4 folded commitment",
    "v7": "slot checks: V6/V7 sumcheck",
    "eval": "slot checks: evaluation row",
    "blake3": "BLAKE3 G cone",
    "step": "slot checks: step meter cone",
    "gkr": "slot checks: account GKR round",
    "port_eval": "slot checks: account GKR evaluation",
    "account_bus": "slot checks: account LogUp",
    "ed25519": "Ed25519",
    "bls_message": "Votor signature",
    "account_delta": "account lattice delta",
    "registry": "epoch stake",
    "fec_chain": "FEC link",
    "pda": "slot checks: Edwards curve membership",
    "leader": "inconsistent FEC signature",
}


BRIDGE = {
    "bridge_residue": "slot checks: sumcheck endpoints",
    "bridge_quotient": "slot checks: sumcheck endpoints",
}

OPENING = {
    "cpi_opening": "slot checks: sumcheck endpoints",
    "ed_opening": "slot checks: sumcheck endpoints",
    "shred_payload": "slot checks: sumcheck endpoints",
    "path_swap": "slot checks: sumcheck endpoints",
    "ed_product": "slot checks: sumcheck endpoints",
    "memory_link": "slot checks: LogUp root numerator",
    "memory_opening": "slot checks: sumcheck endpoints",
    "step_opening": "slot checks: sumcheck endpoints",
    "blake3_message": "slot checks: sumcheck endpoints",
    "blake3_opening": "slot checks: sumcheck endpoints",
    "muldiv_opening": "slot checks: sumcheck endpoints",
    "poh_link": "slot checks: sumcheck endpoints",
}

BYTE = {
    "byte_count": "slot checks: byte LogUp",
    "byte_gkr": "slot checks: byte GKR round",
    "byte_eval": "slot checks: byte GKR evaluation",
}


def controls(cmd, cases):
    for fault, marker in cases.items():
        p = subprocess.run(cmd + ["--mutate", fault], cwd=HERE, text=True, capture_output=True, timeout=180)
        if p.returncode != 101 or p.stdout or marker not in p.stderr or "escaped rejection" in p.stderr:
            raise RuntimeError(f"{fault} did not reach its intended rejection ({p.returncode})\n{p.stderr[:1400]}")
        print(f"  {fault:18} REJECT  {marker}", flush=True)
    print(f"  {len(cases)}/{len(cases)} witness controls rejected", flush=True)


def check_capture(row, strict):
    slot = row["slot"]
    observed = (
        row["transactions"], row["ok"], row["failed"], row["signatures"],
        row["cu"], row["cpi"], row["entries_with_txs"], row["shreds"],
        row["fec_sets"], row["invoked_texts"], sum(row["vm_calls"]),
        row["finality"]["carried"]["slot"],
    )
    if row["stage"] != "private_witness" or observed != EXPECTED[slot]:
        raise ValueError(f"unexpected execution counts for {slot}: {observed}")
    same = row["finality"]["same_slot"]
    if strict and same is None:
        raise ValueError("missing requested finality")
    if same and (same["slot"], same["block_id"]) != (slot, row["block_id"]):
        raise ValueError("wrong finality target")
    native = row["native"]
    if native["byte_lookups"] <= 0 or not 0 < native["byte_pairs"] <= 65536:
        raise ValueError("byte lookup dimensions")
    if native["quorum_rows"] != 13 * 644 * (1 + (same is not None)):
        raise ValueError("quorum selection dimensions")
    if native["packed_bits"] != {482653434: 2382364672, 482658242: 1627389952}[slot]:
        raise ValueError("packed witness bit budget")
    if native["shred_path_steps"] < row["shreds"] * 6:
        raise ValueError("missing shred openings")
    if native["fee_rows"] < 2 * row["transactions"] or native["lt_delta"] != 256 * row["bank_changes"]:
        raise ValueError("incomplete account checks")
    if any(native[k] <= 0 for k in ("blake3_quarter_rounds", "sha_compressions",
                                    "privilege_checks", "account_ports", "sumcheck_rounds")):
        raise ValueError("empty native check")


def standalone(args, row):
    slot = row["slot"]
    base = args.out.resolve() / str(slot)
    header, proof = base.with_suffix(".header"), base.with_suffix(".spliff")
    if header.stat().st_size != row["header_bytes"] or row["header_bytes"] != 193:
        raise ValueError("header size")
    size = os.path.getsize(proof)
    if size != row["ledger_proof_bytes"] or not 0 < size <= 250000:
        raise ValueError("ledger proof size")
    original = (header.read_bytes(), proof.read_bytes())
    verifier = BINARY.with_name("verify_slot")
    env = os.environ.copy()
    env.pop("SOLCAP_DIR", None)
    env["TMPDIR"] = str(HERE / "build")
    inside, wall = [], []
    with tempfile.TemporaryDirectory(dir=HERE / "build") as work:
        for _ in range(args.verify_runs):
            start = time.perf_counter()
            result = subprocess.check_output([verifier, header, proof], cwd=work, env=env, timeout=30)
            wall.append(1000 * (time.perf_counter() - start))
            checked = json.loads(result)
            if (checked["slot"] != slot or checked["verified"] != "signed_ledger_bls_and_packed_rows"
                    or checked["execution_proven"] or not checked["bls_proven"]
                    or not checked["poh_transitions_proven"] or checked["transaction_signatures_proven"]
                    or checked["terminal_columns"] != int(os.environ.get("SLOT_LEAF_COLUMNS", "3"))
                    or not all(checked[k] for k in ("memory_intervals_proven", "sbpf_step_rows_proven",
                                                     "blake3_compressions_proven", "edwards_membership_proven"))
                    or not checked["muldiv_arithmetic_proven"]
                    or checked["same_slot_finality"] != (row["finality"]["same_slot"] is not None)
                    or any(checked["finality"][k] != row["finality"][k] for k in ("carried", "same_slot"))):
                raise ValueError("unexpected verifier scope")
            inside.append(checked["verify_ms"])
        print(f"{slot}  standalone verification {inside} ms  median {statistics.median(inside):.2f} ms"
              f"  including process launch {statistics.median(wall):.2f} ms", flush=True)
        limit = 22 if slot == 482658242 else 25
        if statistics.median(inside) >= limit:
            print(f"{slot}  VERIFY TARGET MISSED  {statistics.median(inside):.2f} >= {limit} ms", flush=True)
        if args.tamper:
            subprocess.run(["python3", HERE / "../../scripts/test_proof_tampering.py",
                            "--samples", "256", "--multi", "64", "--tamper-public",
                            "--public", header, "--proof", proof, "--", verifier],
                           check=True, cwd=work, env=env)
            if (header.read_bytes(), proof.read_bytes()) != original or os.path.getsize(proof) != size:
                raise ValueError("files changed during verification")
        if size > 115000:
            print(f"{slot}  SIZE TARGET MISSED  {size} > 115000 bytes", flush=True)
    return size


def run(args, slot):
    cmd = [str(BINARY), "--solcap-dir", str(args.solcap_dir.resolve()), "--slot", str(slot)]
    if args.require_finality:
        cmd.append("--require-finality")
    positive = cmd + ["--warm", str(args.warm)]
    if args.self_check:
        positive.append("--self-check")
    if args.out:
        positive.extend(["--out", str(args.out.resolve())])
    series = subprocess.check_output(positive, text=True, cwd=HERE)
    rows = [json.loads(line) for line in series.splitlines()]
    if len(rows) != args.warm + 1:
        raise ValueError("incomplete witness series")
    stable = ["slot", "block_id", "post_bank_hash", "poh_hash", "finality", "agave_sha256",
              "signatures", "transactions", "ok", "failed", "cu", "cpi", "steps", "vm_calls"]
    for i, row in enumerate(rows):
        if row["iteration"] != i or row["slot"] != slot or any(row[k] != rows[0][k] for k in stable):
            raise ValueError("inconsistent resident trials")
        if args.self_check and not row["native"]["self_check"]:
            raise ValueError("CPU parity checks skipped")
        check_capture(row, args.require_finality)
    # Resident iterations overwrite the same file. Only the final file
    # can be measured and passed through both standalone checks.
    measured = standalone(args, rows[-1]) if args.out else None
    for row in rows:
        row["ledger_proof_bytes"] = measured if row is rows[-1] else None
        print(json.dumps(row, sort_keys=True), flush=True)
    times = [x["total_ms"] for x in rows[1:]]
    if times:
        samples = [round(t, 2) for t in times]
        label = "checks and opening" if args.out else "private checks"
        print(f"{slot}  warm {label} {samples} ms  median {statistics.median(times):.2f} ms", flush=True)
    if args.controls or args.extended:
        controls(cmd, CONTROLS)
    if args.extended:
        controls(cmd, EXTRA)
        controls(cmd, BYTE)
        controls(cmd, BRIDGE)
        controls(cmd, OPENING)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solcap-dir", type=Path, default=os.environ.get("SOLCAP_DIR"))
    parser.add_argument("--slot", action="append", type=int, choices=SLOTS)
    parser.add_argument("--warm", type=int, default=1)
    parser.add_argument("--out", type=Path, help="write the two files and run the standalone ledger checks")
    parser.add_argument("--verify-runs", type=int, default=5)
    parser.add_argument("--tamper", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--require-finality", action="store_true")
    parser.add_argument("--lock", type=Path, default=os.environ.get("BENCH_LOCK"))
    args = parser.parse_args()
    if not args.solcap_dir or not args.solcap_dir.is_dir():
        parser.error("set SOLCAP_DIR or pass --solcap-dir with a capture directory")
    if args.warm < 0:
        parser.error("--warm must be nonnegative")
    if args.tamper and not args.out:
        parser.error("--tamper requires --out")
    if args.verify_runs < 1:
        parser.error("--verify-runs must be positive")
    if not BINARY.is_file():
        parser.error("run make first")
    with contextlib.ExitStack() as stack:
        if args.lock:
            lock = stack.enter_context(args.lock.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        for slot in args.slot or SLOTS:
            run(args, slot)


if __name__ == "__main__":
    main()
