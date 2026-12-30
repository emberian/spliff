"""Summarize independently checked recursive receipt fixtures."""
import csv
import json
from pathlib import Path
import sys


def report(root):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("profile", "recursive_verifier", "workload", "children", "rayon_threads",
                  "active_wires", "matrix_wires_in_total", "srel_bytes", "matrix_srel_in_total",
                  "prove_ms", "proof_bytes", "matrix_proof_in_total", "context_bytes",
                  "native_1core_ms", "wasm_1core_ms", "verify_trials", "native_rejected", "native_tested",
                  "wasm_rejected", "wasm_tested", "expanded_srel_bytes", "matrix_expanded_in_total",
                  "native_first_ms", "wasm_first_ms",
                  "reset_norm_sq", "reset_bound_sq", "reset_max_abs", "node"))
    shapes = {}
    for threads in (16, 48):
        for name, n in (("direct", 2), ("split", 2), ("prefix1", 1), ("prefix2", 2), ("prefix3", 3)):
            folder = root / f"out{threads}" / name

            def read(file):
                return json.loads((folder / (file + ".json")).read_text())

            r, native, wasm = map(read, ("record", "native", "wasm"))
            assert (r["name"], r["n"], r["threads"]) == (name, n, threads)
            assert native["rejected"] == 25
            wasm_flips = read("wasm-tamper")["rejected"]
            assert wasm_flips == 25
            assert min(native["first_ms"], wasm["first_ms"]) > 0
            assert min(native["ms"], wasm["ms"], r["prove_ms"]) > 0
            parts = 1 if name == "direct" else 2
            assert len(r["wires"]) == len(r["srel"]) == len(r["expanded"]) == len(r["proof"]) == parts
            assert min(r["wires"]) > 0
            for i in range(parts):
                assert r["srel"][i] == (folder / f"{i}.srel").stat().st_size
                assert r["proof"][i] == (folder / f"{i}.bin").stat().st_size
            shape = r["wires"], r["srel"], r["expanded"]
            assert shapes.setdefault(name, shape) == shape
            if name.startswith("prefix"):
                assert int(r["norm"]) <= int(r["bound"]) == 3264 * (129 << 21)**2
                assert r["max"] <= 129 << 21
                assert r["extra"] == 32*n + 64
            else:
                assert r["extra"] == (0 if parts == 1 else 32*n)

            def totals(field):
                return sum(r[field]), sum(r[field][1:])

            out.writerow((
                "CompactZk", "true", name, n, threads, *totals("wires"), *totals("srel"),
                f'{r["prove_ms"]:.3f}', *totals("proof"), r["extra"],
                f'{native["ms"]:.3f}', f'{wasm["ms"]:.3f}', 3, native["rejected"], 25,
                wasm_flips, 25, *totals("expanded"),
                f'{native["first_ms"]:.3f}', f'{wasm["first_ms"]:.3f}',
                r["norm"], r["bound"], r["max"], wasm["node"],
            ))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
