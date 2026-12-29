"""Flatten `run_bench.py` results into one CSV row per (case, backend).

    python -B bench/summarize.py RESULTS.json [MORE.json ...] OUT.csv

Rates and ratios are derived here from the recorded times and counts.
"""

import csv
import json
import sys

COLUMNS = [
    "case", "backend", "layers", "hidden", "experts", "top_k", "vocab", "int4_weights",
    "prompt_len", "steps", "routed_pair_skip_pct", "routed_ring_skip_pct", "expert_group_skip_pct", "activation_ring_skip_pct",
    "commit_rings", "commit_rings_skipped", "offline_ms", "prove_ms", "host_native_ms",
    "jax_native_active_ms", "jax_native_gated_ms", "prove_over_jax_native", "prove_over_host_native",
    "proof_bytes", "cpu_verify_ms", "tamper_rejected", "tamper_trials",
    "commit_ms", "outer_ms", "gram_ms", "bin1_ms", "fold_ms", "round_ms", "jax_device",
]


def rows(entries):
    for entry in entries:
        native = entry.get("native") or {}
        routing = native.get("routing") or {}
        pairs = routing.get("routed", 0) + routing.get("skipped", 0)
        active = native.get("modes", {}).get("active", {}).get("median_ms")
        gated = native.get("modes", {}).get("gated", {}).get("median_ms")
        for backend, run in entry.get("runs", {}).items():
            kernels, skips, tamper = run["kernels"], run.get("skips", {}), run.get("tamper") or {}
            yield {
                "case": entry["case"],
                "backend": backend,
                "layers": run["layers"],
                "hidden": run["d"],
                "experts": run["experts"],
                "top_k": run["top_k"],
                "vocab": run["vocab"],
                "int4_weights": run["weights"],
                "prompt_len": run["prompt_len"],
                "steps": run["steps"],
                "routed_pair_skip_pct": round(100 * routing["skipped"] / pairs, 3) if pairs else "",
                "routed_ring_skip_pct": skips.get("routed_skip_pct", ""),
                "expert_group_skip_pct": skips.get("expert_skip_pct", ""),
                "activation_ring_skip_pct": skips.get("skip_pct", ""),
                "commit_rings": kernels["commit_rings"],
                "commit_rings_skipped": kernels["commit_rings_skipped"],
                "offline_ms": run["offline_ms"],
                "prove_ms": run["prove_ms"],
                "host_native_ms": run["host_native_ms"],
                "jax_native_active_ms": round(active, 4) if active else "",
                "jax_native_gated_ms": round(gated, 4) if gated else "",
                "prove_over_jax_native": round(run["prove_ms"] / active, 2) if active else "",
                "prove_over_host_native": round(run["prove_ms"] / run["host_native_ms"], 2),
                "proof_bytes": run.get("proof_bytes", ""),
                "cpu_verify_ms": run["cpu_verify_median_ms"],
                "tamper_rejected": tamper.get("rejected", ""),
                "tamper_trials": tamper.get("trials", ""),
                "commit_ms": kernels["commit"]["ms"],
                "outer_ms": kernels.get("outer", {}).get("ms", ""),
                "gram_ms": kernels["gram"]["ms"],
                "bin1_ms": kernels["bin1"]["ms"],
                "fold_ms": kernels["fold_bits"]["ms"],
                "round_ms": kernels["round"]["ms"],
                "jax_device": native.get("platform", ""),
            }


def main():
    *sources, out = sys.argv[1:]
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        for source in sources:
            data = json.load(open(source))
            # Either the driver's list or a record that wraps it under "cases".
            for row in rows(data["cases"] if isinstance(data, dict) else data):
                writer.writerow(row)


if __name__ == "__main__":
    main()
