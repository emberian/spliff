#!/usr/bin/env python3
"""Check the JAX integer engine against its tables, itself and the Rust reference.

    python -B tests/test_int_engine.py RUST_BINARY SCRATCH_DIR

RUST_BINARY is a release build of `spark_prove_zkml` from the sibling
`sparkprove-zkml` application. SCRATCH_DIR receives one new subdirectory
holding the keys and proofs the binary writes, which is removed again when
every check passes. The exit status is non-zero on any mismatch.

1. The embedded tables equal `tables.rs` and an exact rational derivation.
2. Each integer operator equals a plain Python integer transcription.
3. The gated and the active-only MoE block agree in every int32 output.
4. Greedy token IDs equal the Rust binary's on the `small` shape (random
   keys and one supplied weight file), on one custom shape and on the
   `matched` shape.
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from sgl_jax_prove import int_model, int_moe, int_ops, tables  # noqa: E402

CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else '  ' + detail}", flush=True)
    return bool(ok)


def first_difference(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return f"shapes {a.shape} and {b.shape}"
    where = np.argwhere(a != b)
    if not len(where):
        return ""
    at = tuple(int(i) for i in where[0])
    return f"{len(where)} entries differ, first at {at}: {a[at]} and {b[at]}"


# Plain Python integer transcriptions of positive_cone.rs.


def rq_ref(x, shift):
    return max(-128, min(127, (x + (1 << (shift - 1))) >> shift))


def norm_ref(v):
    d = len(v)
    s = d + sum(x * x for x in v)
    a = math.isqrt((d << 20) // s)
    assert a * a * s <= d << 20 < (a + 1) * (a + 1) * s
    return a, [rq_ref(a * x, 6) for x in v]


def softmax_ref(scores):
    e = [tables.EXP_TABLE[s + 128] for s in scores]
    return [127 * x // sum(e) for x in e]


def top_ref(scores, k):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def check_tables(tables_rs):
    exp, silu = tables.derive_tables()
    check("tables: embedded exp equals the rational derivation", exp == tables.EXP_TABLE)
    check("tables: embedded silu equals the rational derivation", silu == tables.SILU_TABLE)
    if not tables_rs.is_file():
        check("tables: tables.rs is readable", False, "pass its location with --tables-rs")
        return
    rust_exp, rust_silu = tables.parse_rust_tables(tables_rs.read_text())
    check("tables: embedded exp equals tables.rs", rust_exp == tables.EXP_TABLE)
    check("tables: embedded silu equals tables.rs", rust_silu == tables.SILU_TABLE)


def check_ops(rng):
    codes = np.arange(-128, 128, dtype=np.int32)
    for name, table in (("silu", tables.SILU), ("exp", tables.EXP)):
        direct = np.asarray(int_ops.lut(jnp.asarray(codes), table))
        check(f"ops: {name} lookup reads the table", np.array_equal(direct, table))
        bilinear = np.asarray(int_ops.lut_bilinear(jnp.asarray(codes), table))
        check(f"ops: {name} one-hot lookup equals the direct lookup",
              np.array_equal(bilinear, direct), first_difference(bilinear, direct))

    # The rounding and saturation cases of the reference's own unit test.
    cases = [(-100000, -128), (-514, -128), (-6, -1), (-2, 0), (2, 1), (506, 127), (100000, 127)]
    got = np.asarray(int_ops.rq(jnp.asarray([x for x, _ in cases], dtype=jnp.int32), 2))
    check("ops: rq rounds halves up and saturates", got.tolist() == [y for _, y in cases])
    x = rng.integers(-(1 << 22), 1 << 22, size=4096)
    for shift in (4, 5, 6, 7, 8):
        got = np.asarray(int_ops.rq(jnp.asarray(x, dtype=jnp.int32), shift))
        want = [rq_ref(int(v), shift) for v in x]
        check(f"ops: rq by {shift} equals the integer reference",
              got.tolist() == want, first_difference(got, want))

    q = np.concatenate([np.arange(0, 5000), rng.integers(0, 1 << 22, size=4096), [(1 << 22) - 1]])
    got = np.asarray(int_ops.isqrt(jnp.asarray(q, dtype=jnp.int32)))
    check("ops: isqrt equals math.isqrt", got.tolist() == [math.isqrt(int(v)) for v in q])

    for d in (16, 512):
        rows = [np.zeros(d, dtype=np.int64)]
        rows += [rng.integers(-m, m + 1, size=d) for m in (1, 8, 40, 300, 1400)]
        block = np.stack(rows)
        scale = np.asarray(int_ops.rms_scale(jnp.asarray(block, dtype=jnp.int32)))
        got = np.asarray(int_ops.rms_norm(jnp.asarray(block, dtype=jnp.int32)))
        want = [norm_ref([int(v) for v in row]) for row in block]
        check(f"ops: RMSNorm scale at d={d} satisfies the bracket",
              scale.tolist() == [a for a, _ in want])
        check(f"ops: RMSNorm output at d={d} equals the integer reference",
              got.tolist() == [out for _, out in want])

    scores = rng.integers(-128, 128, size=(64, 37))
    scores[0], scores[1] = -128, 127
    live = np.ones(scores.shape, dtype=bool)
    got = np.asarray(int_ops.softmax(jnp.asarray(scores, dtype=jnp.int32), jnp.asarray(live)))
    want = [softmax_ref([int(v) for v in row]) for row in scores]
    check("ops: softmax equals floor(127 e / sum e)", got.tolist() == want)
    live[:, 20:] = False
    got = np.asarray(int_ops.softmax(jnp.asarray(scores, dtype=jnp.int32), jnp.asarray(live)))
    want = [softmax_ref([int(v) for v in row[:20]]) + [0] * 17 for row in scores]
    check("ops: softmax ignores positions that are not live", got.tolist() == want)

    tied = jnp.asarray([5, 5, 5, -20], dtype=jnp.int32)
    ids, bits = int_ops.top_k(tied, 2)
    check("ops: top-k breaks ties toward the lowest index", np.asarray(ids).tolist() == [0, 1])
    check("ops: top-k selection bits are one-hot per rank",
          np.asarray(bits).tolist() == [[1, 0, 0, 0], [0, 1, 0, 0]])
    check("ops: argmax breaks ties toward the lowest ID", int(int_ops.argmax(tied)) == 0)
    scores = rng.integers(-3, 4, size=(200, 8))
    for k in (1, 3, 8):
        ids, bits = int_ops.top_k(jnp.asarray(scores, dtype=jnp.int32), k)
        want = [top_ref([int(v) for v in row], k) for row in scores]
        check(f"ops: top-{k} of 8 equals the integer reference", np.asarray(ids).tolist() == want)
        check(f"ops: top-{k} of 8 never repeats an expert",
              np.asarray(bits).sum(axis=1).max() == 1 and np.asarray(bits).sum() == 200 * k)


def random_layer(rng, d, experts):
    def w(*shape):
        return jnp.asarray(rng.integers(-8, 8, size=shape), dtype=jnp.int8)

    return {
        "router": w(experts, d),
        "shared": (w(d, d), w(d, d), w(d, d)),
        "experts": (w(experts, d, d), w(experts, d, d), w(experts, d, d)),
    }


def check_moe_block(rng):
    for d, experts, k, tokens, shift in ((16, 4, 2, 7, 5), (64, 8, 3, 5, 5), (512, 4, 1, 9, 7)):
        layer = random_layer(rng, d, experts)
        hidden = jnp.asarray(rng.integers(-128, 128, size=(tokens, d)), dtype=jnp.int32)
        gated, gated_ids = int_moe.moe_block(hidden, layer, k, shift, int_moe.GATED)
        active, active_ids = int_moe.moe_block(hidden, layer, k, shift, int_moe.ACTIVE)
        label = f"moe: d={d} experts={experts} top-{k}"
        check(f"{label}: gated and active-only updates are equal",
              gated.dtype == jnp.int32 and np.array_equal(gated, active),
              first_difference(gated, active))
        check(f"{label}: both modes route the same experts", np.array_equal(gated_ids, active_ids))
        counts = int_moe.routing_counts(active_ids, experts)
        check(f"{label}: routed and skipped pairs add up",
              counts["routed"] == tokens * k and counts["skipped"] == tokens * (experts - k)
              and sum(counts["per_expert"]) == counts["routed"], str(counts))

    # Identical router rows tie every score, so each token must take experts 0 .. k-1.
    layer = random_layer(rng, 16, 4)
    layer["router"] = jnp.tile(layer["router"][:1], (4, 1))
    hidden = jnp.asarray(rng.integers(-128, 128, size=(6, 16)), dtype=jnp.int32)
    gated, ids = int_moe.moe_block(hidden, layer, 2, 5, int_moe.GATED)
    active, _ = int_moe.moe_block(hidden, layer, 2, 5, int_moe.ACTIVE)
    check("moe: tied router scores select the lowest experts",
          np.asarray(ids).tolist() == [[0, 1]] * 6)
    check("moe: gated and active-only agree under ties", np.array_equal(gated, active))


class Rust:
    """Runs the reference binary. A call whose process fails is repeated with
    a fresh output directory, because the prover's GPU dispatches can fail on
    a busy machine. A repeat never changes which IDs count as the reference:
    they are read from a run that completed."""

    def __init__(self, binary, run_dir, attempts):
        self.binary, self.run_dir, self.attempts = str(binary), run_dir, attempts
        self.count = self.repeats = 0

    def call(self, make_args):
        for attempt in range(1, self.attempts + 1):
            self.count += 1
            args, result = make_args(self.count)
            done = subprocess.run([self.binary, *map(str, args)], capture_output=True, text=True,
                                  timeout=1800)
            if not done.returncode:
                return done.stdout, result
            reason = " ".join((done.stderr.strip() or done.stdout.strip()).split())[:160]
            print(f"note Rust {args[0]} exited {done.returncode} on attempt {attempt}: {reason}",
                  flush=True)
            self.repeats += attempt < self.attempts
        raise RuntimeError(f"Rust {args[0]} failed {self.attempts} times")

    def setup(self, shape_name, weights="random"):
        def make_args(n):
            key = self.run_dir / f"key-{n}"
            return ("setup", shape_name, weights, key), key

        return self.call(make_args)[1]

    def prove(self, key, prompt, steps):
        def make_args(n):
            reply = self.run_dir / f"reply-{n}"
            return ("prove", key, ",".join(map(str, prompt)), steps, reply), reply

        out, _ = self.call(make_args)
        found = re.search(r"output=\[([0-9, ]*)\]", out)
        if found is None:
            raise RuntimeError(f"no output IDs in {out!r}")
        return [int(t) for t in found.group(1).split(",")]


def compare_with_rust(rust, key, label, cases, pad_prompt_to, max_len):
    """Decode every (prompt, steps) case in both modes and with the binary."""
    engines = {mode: int_model.IntEngine.from_key_dir(key, mode) for mode in int_moe.MODES}
    shape = engines[int_moe.ACTIVE].shape
    for prompt, steps in cases:
        want = rust.prove(key, prompt, steps)
        runs = {mode: engine.run(prompt, steps, pad_prompt_to, max_len)
                for mode, engine in engines.items()}
        gated, active = runs[int_moe.GATED], runs[int_moe.ACTIVE]
        name = f"{label}: prompt {len(prompt)}, {steps} steps"
        check(f"{name}: active-only tokens equal Rust {want}", active.tokens == want,
              f"got {active.tokens}")
        check(f"{name}: gated tokens equal Rust", gated.tokens == want, f"got {gated.tokens}")
        check(f"{name}: gated and active-only logits are equal",
              np.array_equal(gated.logits, active.logits),
              first_difference(gated.logits, active.logits))
        same_routes = len(gated.routing) == len(active.routing) and all(
            np.array_equal(a, b) for a, b in zip(gated.routing, active.routing))
        report = engines[int_moe.ACTIVE].routing_report(active)
        positions = len(prompt) + steps - 1
        moe_layers = sum(shape.is_moe(i) for i in range(shape.layers))
        check(f"{name}: routed {report['routed']}, skipped {report['skipped']} (token, expert) pairs",
              same_routes
              and report["routed"] == positions * moe_layers * shape.k
              and report["skipped"] == positions * moe_layers * (shape.experts - shape.k),
              str(report))
    return engines


def check_small(rust, rng):
    shape = int_model.SHAPES["small"]
    cases = [
        ([9, 0, 12], 3),
        ([2, 4], 2),
        ([31], 1),
        ([0], 16),
        (rng.integers(0, shape.vocab, size=40).tolist(), 5),
        (rng.integers(0, shape.vocab, size=113).tolist(), 16),
    ]
    engines = None
    for index in range(3):
        key = rust.setup("small")
        engines = compare_with_rust(rust, key, f"small, random key {index + 1}", cases, 128, 128)

    # The buckets above must not matter: decode again at the exact sizes.
    for prompt, steps in cases[:3] + cases[4:5]:
        padded = engines[int_moe.ACTIVE].run(prompt, steps, 128, 128)
        exact = engines[int_moe.ACTIVE].run(prompt, steps)
        check(f"small: prompt {len(prompt)}, {steps} steps decodes the same without padding",
              padded.tokens == exact.tokens and np.array_equal(padded.logits, exact.logits)
              and all(np.array_equal(a, b) for a, b in zip(padded.routing, exact.routing)))

    # A supplied weight file, uniform over all sixteen INT4 values.
    nibbles = rng.integers(-8, 8, size=shape.weight_count()).astype(np.int8)
    packed = int_model.encode_int4(nibbles)
    check("weights: INT4 encoding round-trips",
          np.array_equal(int_model.decode_int4(packed), nibbles)
          and len(packed) == shape.weight_bytes())
    weight_file = rust.run_dir / "supplied.int4"
    weight_file.write_bytes(packed)
    key = rust.setup("small", weight_file)
    check("weights: the key's private file starts with the supplied weights",
          (key / "private").read_bytes()[: len(packed)] == packed)
    compare_with_rust(rust, key, "small, supplied weights", cases, 128, 128)


def check_custom(rust, rng):
    # Dimensions neither fixture has: two KV groups under four heads at a
    # small width, eight experts and top-3.
    shape = int_model.Shape.parse("4,32,4,2,8,3,64")
    key = rust.setup(shape.spec())
    check(f"custom {shape.spec()}: the model file states the shape",
          int_model.Shape.from_model_file(key / "model") == shape)
    cases = [
        ([63, 0, 17], 4),
        (rng.integers(0, shape.vocab, size=50).tolist(), 9),
    ]
    compare_with_rust(rust, key, f"custom {shape.spec()}", cases, 64, 64)


def check_matched(rust, rng):
    shape = int_model.SHAPES["matched"]
    key = rust.setup("matched")
    check("matched: the model file states the matched shape",
          int_model.Shape.from_model_file(key / "model") == shape)
    cases = [
        (rng.integers(0, shape.vocab, size=61).tolist(), 4),
        (rng.integers(0, shape.vocab, size=8).tolist(), 2),
    ]
    compare_with_rust(rust, key, "matched, random key", cases, 61, 64)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("rust_binary", type=Path)
    parser.add_argument("scratch_dir", type=Path)
    parser.add_argument("--tables-rs", type=Path,
                        default=HERE.parents[2] / "sparkprove-zkml" / "src" / "tables.rs")
    parser.add_argument("--skip-matched", action="store_true")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--rust-attempts", type=int, default=8,
                        help="how often to start a Rust call whose process fails")
    args = parser.parse_args()
    if not args.rust_binary.is_file():
        parser.error(f"{args.rust_binary} is not a file")
    run_dir = args.scratch_dir / f"int-engine-{os.getpid()}-{time.time_ns()}"
    run_dir.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    print(f"jax {jax.__version__} on {jax.default_backend()}, x64 {jax.config.jax_enable_x64}")

    check_tables(args.tables_rs)
    check_ops(rng)
    check_moe_block(rng)
    rust = Rust(args.rust_binary.resolve(), run_dir, args.rust_attempts)
    check_small(rust, rng)
    check_custom(rust, rng)
    if not args.skip_matched:
        check_matched(rust, rng)

    failed = CHECKS.count(False)
    if failed:
        print(f"FAIL: {failed} of {len(CHECKS)} checks failed, outputs kept in {run_dir}")
        return 1
    shutil.rmtree(run_dir)
    print(f"PASS: {len(CHECKS)} checks, {rust.count} Rust calls of which {rust.repeats} were repeats")
    return 0


if __name__ == "__main__":
    sys.exit(main())
