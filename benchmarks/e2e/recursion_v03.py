"""Summarize independently checked recursive receipt fixtures."""
import csv
import json
import re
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


def stages(root, profile):
    """Retain the two historical layouts and replace the current split counts."""
    with Path(__file__).with_name("recursion_v03_stages.csv").open() as f:
        history = [row for row in csv.reader(f) if row[0] != "v03"]
    fixture = json.loads((root / "out16/prefix1/record.json").read_text())
    summary = re.compile(r"total (\d+) wires, (\d+) ANDs, (\d+) links, (\d+) bytes \((\d+) framing\)")
    output = []
    lines = iter(profile.read_text().splitlines())
    for i, component in enumerate(("step", "matrix")):
        next(line for line in lines if line.startswith("stage,calls,lanes,"))
        rows = []
        for line in lines:
            totals = summary.fullmatch(line)
            if totals:
                break
            row = line.split(",")
            assert len(row) == 12
            assert int(row[3]) * int(row[4]) == int(row[5])
            output.append(["v03", component, len(rows), *row])
            rows.append(row)
        wires, products, links, size, framing = map(int, totals.groups())
        assert wires == fixture["wires"][i] == sum(int(r[5]) for r in rows)
        assert products == sum(int(r[6]) for r in rows)
        assert links == sum(int(r[7]) for r in rows)
        assert size == fixture["expanded"][i] == framing + sum(int(r[8]) for r in rows)
        output.append(["v03", component, "", "framing", *([""] * 7), framing, "", "", ""])
    csv.writer(sys.stdout, lineterminator="\n").writerows(history + output)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        stages(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        report(Path(sys.argv[1]))
