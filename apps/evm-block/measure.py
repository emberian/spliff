"""Prove, fault-test (all 8 negative controls!), and freshly verify one ethcap block under .benchmark.lock."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import struct
import subprocess
import time

HERE = Path(__file__).resolve().parent

os.environ.update(TMPDIR=str(HERE / "tmp"), CLANG_MODULE_CACHE_PATH=str(HERE / "tmp/clang"),
                  PYTHONDONTWRITEBYTECODE="1", GOMAXPROCS="8")
p = argparse.ArgumentParser()
p.add_argument("number", choices=["26651203", "26652316"])
p.add_argument("--results", type=Path, default=HERE / "results")
p.add_argument("--sync", action="store_true", help="run ablation without async CPU/GPU overlap")
p.add_argument("--prove-only", action="store_true", help="run prove + verify without fault sweep")
p.add_argument("--capture-dir", type=Path, required=True, help="parent of the numbered ethcap directories")
opts = p.parse_args()
SOURCE = opts.capture_dir.resolve()
for filename in ("block.json", "codes.bin", "pre.nodes", "post.nodes"):
    item = SOURCE / opts.number / filename
    if not item.is_file():
        p.error(f"missing capture file {item}")
opts.results = opts.results.resolve()
os.chdir(HERE)

block = opts.number
path = HERE / "tmp" / (block + (".sync.proof" if opts.sync else ".proof"))
opts.results.mkdir(exist_ok=True, parents=True)


def log(mode):
    return opts.results / (block + "." + mode + ".log")


public = (HERE / "inputs" / block).read_text().strip().split()


def run(args, mode, why=None, extra_env=None):
    dest = log(mode)
    if dest.exists():
        dest.unlink()
    print("starting", block, mode, flush=True)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    with dest.open("w") as f:
        start = time.monotonic()
        rc = subprocess.run(["./block", *args], pass_fds=(lock.fileno(),), stdout=f,
                            stderr=subprocess.STDOUT, env=env).returncode
        print("PROCESS_WALL_S %.6f" % (time.monotonic() - start), file=f)
    data = dest.read_text()
    if why:
        if rc != 2 or why not in data:
            raise RuntimeError((mode, rc, data[-600:]))
    elif rc != 0 or ("PROVED " if mode.startswith("prove") else "ACCEPT ") not in data:
        raise RuntimeError((mode, rc, data[-600:]))
    print(block, mode, data.splitlines()[-2], flush=True)


def faults():
    native = log("prove").read_text()
    # Control 1: Flip 1 post-root bit in public tuple
    wrong = public.copy()
    wrong[2] = "0x%064x" % (int(public[2], 16) ^ 1)
    run(["verify", str(path), *wrong], "wrong_post", "REJECT public tuple")

    with path.open("r+b", buffering=0) as fd:
        def get(off, n):
            b = os.pread(fd.fileno(), n, off)
            assert len(b) == n
            return b

        def num(off):
            return struct.unpack("<Q", get(off, 8))[0]

        def flip(off):
            return bytes([get(off, 1)[0] ^ 1])

        def test(mode, off, replacement, reason):
            old = get(off, len(replacement))
            assert old != replacement
            try:
                assert os.pwrite(fd.fileno(), replacement, off) == len(old)
                run(["verify", str(path), *public], mode, reason)
            finally:
                assert os.pwrite(fd.fileno(), old, off) == len(old)
                assert get(off, len(old)) == old

        # Control 2: Alter child pointer in pre-state root branch, re-encode and sort again
        cap = 16
        pre = cap
        for _ in range(2):
            pre += 8 + num(pre)
        raw = get(pre + 8, num(pre))
        changed = subprocess.check_output(["./mutate", public[0]], input=raw)
        assert len(changed) == len(raw)
        test("mpt", pre + 8, changed, "missing trie node")

        changes = cap + num(8)
        alu = changes + 8 + num(changes)
        sig = alu + 8 + num(alu)
        leaf = sig + 8 + num(sig) + 24
        assert leaf == int(re.search(r"first_leaf=(\d+)", native)[1])

        # Control 3: Keep a reverted child's SSTORE value in the inverse row
        event = int(re.search(r"STORAGE_UNDO event=(\d+) .*?depth=1 reason=execution reverted", native)[1])
        start = changes + 8 + event * 80
        assert get(start + 12, 4) == struct.pack("<I", 2)
        test("rollback", start + 48, get(start + 16, 32), "REJECT world undo bus")

        # Controls 4 & 5: Flip first ADD result's low bit, and first MUL result's low bit
        for opcode, name in [(1, "alu"), (2, "mul")]:
            row = next(i for i in range(alu + 8, sig, 136) if get(i + 4, 1) == bytes([opcode]))
            test(name, row + 135, flip(row + 135), "REJECT opcode operands/results vs execution")

        # Control 6: Flip a recovered ecrecover public-key bit
        recovery = next(i for i in range(sig + 8, leaf - 24, 168) if get(i + 161, 1) == b"\x03")
        test("ecrecover", recovery + 127, flip(recovery + 127), "REJECT ECDSA witness vs recovered key")

        # First TableProof is MUL256 (1 shard):
        # Layout after `leaf`:
        #   ShardCommit[0]: C_31bit (256*2048//32 * 31 * 4 = 2,031,616) + Y (256*256*4 = 262,144) + G_tri (256*257//2 * 4 = 131,584) = 2,425,344 B
        #   rounds (21 * 72 = 1,512 B)
        #   endV (1 * 18 * 24 = 432 B)
        #   nWords (8 B, count of u16 payload words)
        #   hdr (2^21 * 18 // 16 = 2,359,296 B -> packed 2x4-bit? currently 1 byte/16 ints)
        #   payload (nWords * 2 B)
        #   poly (20 * 72 + 3 * 24 = 1,512 B)
        shard_commit_bytes = (256 * 2048 // 32) * 31 * 4 + 256 * 256 * 4 + (256 * 257 // 2) * 4
        nwords_off = leaf + shard_commit_bytes + 21 * 72 + 18 * 24
        nwords = num(nwords_off)
        hdr_bytes = (1 << 21) * 18 // 16
        w2_payload_off = nwords_off + 8 + hdr_bytes
        poly_off = w2_payload_off + nwords * 2

        # Control 7: Flip 1 bit in cross-shard folded witness W'' payload of MUL256 leaf
        test("fold", w2_payload_off, flip(w2_payload_off), "REJECT mul256 transpose")

        # Control 8: Flip carry kappa_k / polynomial carry-cone sumcheck round in MUL256 PolyCarryProof!
        test("poly_carry", poly_off, flip(poly_off), "REJECT mul256 polynomial carry")


with (HERE.parents[1] / ".benchmark.lock").open("ab") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    os.environ["BENCH_LOCK_FD"] = str(lock.fileno())
    if os.path.lexists(path):
        raise FileExistsError(path)
    try:
        extra = {"TURBO_SYNC": "1"} if opts.sync else None
        mode_name = "prove_sync" if opts.sync else "prove"
        run(["prove", str(SOURCE / block), str(path)], mode_name, extra_env=extra)
        if not opts.prove_only and not opts.sync:
            faults()
        ver_name = "verify_sync" if opts.sync else "verify"
        run(["verify", str(path), *public], ver_name)
    finally:
        if path.exists():
            path.unlink()
            print("removed", path, flush=True)
