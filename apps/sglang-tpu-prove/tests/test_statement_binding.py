"""An accepted proof is bound to the model's router weights, the prompt and the outputs.

    python -B tests/test_statement_binding.py PROVER_BINARY NEW_SCRATCH_DIR

Proves the same prompt under two weight files that differ only in the router
matrix of the MoE layer, checks with the JAX engine that the routing really
changed, and then offers every mismatched combination to the standalone
verifier: the other model's digest, a request with one output ID replaced and
a request with one prompt ID replaced. Only the two matching triples verify.
"""

import os
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sgl_jax_prove import IntEngine, Shape, decode_int4, encode_int4, load_weights  # noqa: E402

SPEC = "2,64,4,2,8,2,256"
PROMPT = [243, 230, 218, 205, 192, 180, 167, 155]
STEPS = 2


def run(*cmd):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=dict(os.environ, BENCH_LOCK_FD="0"))


def accepted(binary, model, request, proof):
    return run(binary, "verify", model, request, proof).returncode == 0


def main():
    binary, scratch = sys.argv[1:3]
    os.makedirs(scratch)
    shape = Shape.parse(SPEC)
    rng = np.random.default_rng(11)
    weights = rng.integers(-7, 8, shape.weight_count()).astype(np.int8)
    weights[rng.random(weights.size) < 0.1] = 0
    offset, router = 0, None
    for name, rows, width in shape.matrices():
        if name.endswith(".router"):
            router = slice(offset, offset + rows * width)
        offset += rows * width
    swapped = weights.copy()
    swapped[router] = -swapped[router]
    prompt = ",".join(map(str, PROMPT))
    proofs, routing = {}, {}
    for label, values in (("a", weights), ("b", swapped)):
        path = os.path.join(scratch, f"{label}.int4")
        with open(path, "wb") as f:
            f.write(encode_int4(values))
        assert np.array_equal(decode_int4(np.fromfile(path, np.uint8)), values)
        key, out = os.path.join(scratch, f"key_{label}"), os.path.join(scratch, f"out_{label}")
        assert run(binary, "setup", SPEC, path, key).returncode == 0
        proved = run(binary, "prove", key, prompt, STEPS, out)
        assert proved.returncode == 0, proved.stderr
        proofs[label] = (os.path.join(key, "model"), os.path.join(out, "request"), os.path.join(out, "proof.bin"))
        engine = IntEngine(shape, load_weights(path, shape, allow_trailing=False))
        result = engine.run(PROMPT, STEPS)
        want = list(struct.unpack(f"<{STEPS}I", open(proofs[label][1], "rb").read()[-4 * STEPS:]))
        assert result.tokens == want, f"JAX {result.tokens} and prover {want} disagree"
        routing[label] = np.sort(result.routing[0], axis=1)
    assert not np.array_equal(routing["a"], routing["b"]), "negating the router did not change the routing"

    for label in ("a", "b"):
        assert accepted(binary, *proofs[label]), f"honest proof {label} rejected"
    model_a, request_a, proof_a = proofs["a"]
    model_b, request_b, proof_b = proofs["b"]
    assert not accepted(binary, model_a, request_b, proof_b), "proof under swapped router accepted for model a"
    assert not accepted(binary, model_b, request_a, proof_a), "proof under model a accepted for swapped router"
    assert not accepted(binary, model_a, request_a, proof_b), "foreign proof accepted"
    raw = bytearray(open(request_a, "rb").read())
    for label, position in (("output", len(raw) - 4), ("prompt", 12)):
        forged = bytearray(raw)
        forged[position] ^= 1
        path = os.path.join(scratch, f"forged_{label}")
        with open(path, "wb") as f:
            f.write(forged)
        assert not accepted(binary, model_a, path, proof_a), f"request with a changed {label} ID accepted"
    changed = int((routing["a"] != routing["b"]).any(axis=1).sum())
    print(f"PASS statement binding: routing differs at {changed} of {len(routing['a'])} positions; "
          "2 honest triples accepted, 5 mismatched triples rejected")


if __name__ == "__main__":
    main()
