"""Native integer inference of one benchmark case on the default JAX device.

    python -B bench/native_bench.py SHAPE WEIGHTS.int4 PROMPT_CSV STEPS OUT.json

Runs both MoE execution modes, checks that they agree, and writes the greedy
IDs, warm wall times and the routed/skipped (token, expert) pair counts.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import jax  # noqa: E402

from sgl_jax_prove import ACTIVE, GATED, IntEngine, Shape, load_weights  # noqa: E402


def main():
    spec, weights, prompt_csv, steps, out = sys.argv[1:6]
    shape = Shape.parse(spec)
    prompt = [int(t) for t in prompt_csv.split(",")]
    steps = int(steps)
    params = load_weights(weights, shape, allow_trailing=False)
    device = jax.devices()[0]
    result = {"device": str(device), "platform": device.platform, "jax": jax.__version__, "modes": {}}
    tokens = None
    for mode in (ACTIVE, GATED):
        engine = IntEngine(shape, params, mode)
        timing = engine.time_generate(prompt, steps, repeats=7)
        if tokens is None:
            tokens = timing["tokens"]
            result["routing"] = engine.routing_report(engine.run(prompt, steps))
        if timing["tokens"] != tokens:
            raise SystemExit(f"{mode} tokens {timing['tokens']} differ from {tokens}")
        result["modes"][mode] = {k: timing[k] for k in ("first_call_ms", "warm_ms", "median_ms")}
    result["tokens"] = tokens
    with open(out, "w") as f:
        json.dump(result, f, indent=1, default=int)
    print(json.dumps({"tokens": tokens, "median_ms": {m: v["median_ms"] for m, v in result["modes"].items()}}))


if __name__ == "__main__":
    main()
