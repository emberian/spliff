"""Independent integer reference for the reduced Q4TEXT02 packet test."""

import argparse
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile

APP = Path(__file__).resolve().parents[1]
MODEL = "qwen4_35b.model"
REQUEST = "qwen4_35b_64tok.req"
PROOF = "qwen4_35b_64tok.bin"


def generate(root):
    rng = random.Random(71)
    weights = root / "weights"
    weights.mkdir()

    def matrix(name, n, w4=False):
        raw = rng.randbytes(n if w4 else 2*n)
        (weights / name).write_bytes(raw)
        if w4:
            return [[((b & 15) ^ 8) - 8, ((b >> 4) ^ 8) - 8] for b in raw]
        return list(struct.iter_unpack("bb", raw))

    embed = matrix("embed_tokens.weight", 16)
    layers = [(matrix(f"layers.{i}.mlp.gate.weight", 16),
               matrix(f"layers.{i}.mlp.experts.down_proj", 32, True)) for i in range(2)]
    head = matrix("lm_head.weight", 16)
    ids = [rng.randrange(16) for _ in range(48)]
    prev = [0, 0]
    total = [0, 0]

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    for t in range(63):
        x = embed[ids[t]]
        for layer, (gate, experts) in enumerate(layers):
            if layer == 0:
                prev = x = [(a+b)//2 for a, b in zip(x, prev)]
            else:
                total = [a+b for a, b in zip(total, x)]
                x = [a//(t+1) for a in total]
            active = sorted(range(16), key=lambda i: -dot(gate[i], x))[:8]
            x = [(128*x[j] + sum(dot(experts[2*i+j], x) for i in active))//256 for j in range(2)]
        if t >= 47:
            ids.append(max(range(16), key=lambda i: dot(head[i], x)))
    request = struct.pack("<8sI48II16I", b"SPREQ001", 48, *ids[:48], 16, *ids[48:])
    (root / REQUEST).write_bytes(request)
    return weights


def mutations(model, request, proof):
    """The same 25 input changes as the Wasm packet test, in the same order."""
    raw = proof.read_bytes()
    for bad in (b"", raw[:-1], raw[:len(raw)//2], raw + b"\x00", raw + b"\xff"):
        yield 2, bad
    for i in range(16):
        changed = bytearray(raw)
        changed[(len(raw) - 1) * i // 15] ^= 1 << (i % 8)
        yield 2, changed
    for slot, source in [(1, request), (0, model)]:
        for offset in ([12, 268] if slot else [68, 8]):
            changed = bytearray(source.read_bytes())
            changed[offset] ^= 1
            yield slot, changed


def exercise(binary, root):
    key = root / "opening"
    public = root / "packet"
    public.mkdir()
    env = dict(os.environ, RAYON_NUM_THREADS="4")

    def run(*cmd, accept=True):
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True, check=False)
        if proc.returncode != (0 if accept else 1):
            raise AssertionError((cmd[1], proc.returncode, proc.stdout, proc.stderr))
        return proc.stdout

    weights = generate(root)
    run(binary, "qwen4-commit", "--fixture", weights, key)
    model, req, proof = (public / f for f in (MODEL, REQUEST, PROOF))
    model.write_bytes((key / MODEL).read_bytes())
    (root / REQUEST).rename(req)
    prove = [binary, "qwen4" + "-prove", weights, key, req]
    stats = json.loads(run(*prove, proof))
    if stats["proof_bytes"] != proof.stat().st_size:
        raise AssertionError("inconsistent proof size")
    if {f.name for f in public.iterdir()} != {MODEL, REQUEST, PROOF}:
        raise AssertionError("unexpected public file")
    run(binary, "verify-qwen4", model, req, proof)
    wasm = run("node", APP / "bench_qwen4_wasm.mjs", public, "--test")
    # A valid packet for the reduced shape cannot prove the checkpoint.
    full = APP / "results/qwen4_35b_packet"
    run(binary, "verify-qwen4", full / MODEL, full / REQUEST, proof, accept=False)
    # A masked Q4FOLD01 vector opening also cannot prove inference.
    run(binary, "verify-qwen4", full / MODEL, full / REQUEST,
        full / "pm60-fold/masked.spliff", accept=False)
    bad = root / "bad"
    count = 0
    for slot, changed in mutations(model, req, proof):
        bad.write_bytes(changed)
        triple = [model, req, proof]
        triple[slot] = bad
        run(binary, "verify-qwen4", *triple, accept=False)
        count += 1
    if count != 25:
        raise AssertionError("incomplete native rejection probes")
    stats["native"] = dict(probes=count, false_accepts=0)
    wrong = bytearray(req.read_bytes())
    wrong[-4] ^= 1
    bad.write_bytes(wrong)
    invalid = root / "invalid.bin"
    run(*prove[:-1], bad, invalid, accept=False)
    if invalid.exists():
        raise AssertionError("wrote a proof for an invalid winner")
    tensor = weights / "layers.1.mlp.experts.down_proj"
    raw = bytearray(tensor.read_bytes())
    raw[5] ^= 1
    tensor.write_bytes(raw)
    run(*prove, invalid, accept=False)
    if invalid.exists():
        raise AssertionError("wrote a proof for an invalid opening")
    return stats, wasm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, help="copy just the three public files to a new directory")
    args = parser.parse_args()
    binary = Path(os.environ["CARGO_TARGET_DIR"]) / "release/sglang_tpu_prove"
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        stats, result = exercise(binary, root)
        if args.packet is not None:
            args.packet.mkdir()
            for name in (MODEL, REQUEST, PROOF):
                (args.packet / name).write_bytes((root / "packet" / name).read_bytes())
        print(json.dumps(dict(**stats, wasm=json.loads(result))))
