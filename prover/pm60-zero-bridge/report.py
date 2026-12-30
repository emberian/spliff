#!/usr/bin/env python3
"""Combine raw case CSVs or regenerate the Markdown table from a combined CSV."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

parser = argparse.ArgumentParser()
parser.add_argument("sources", nargs="+", type=Path)
parser.add_argument("-o", "--output", type=Path)
parser.add_argument("--wasm", type=Path)
parser.add_argument("--standalone", type=Path)
args = parser.parse_args()

def trial_id(row):
    return tuple(row[name] for name in ("device","circuit","instances","k","trial","bytes"))

standalone = {}
if args.standalone:
    with args.standalone.open() as f:
        standalone = {trial_id(row):row["standalone_ms"] for row in csv.DictReader(f)}

cases = {}
for path in args.sources:
    for file in sorted(path.glob("*.csv")) if path.is_dir() else [path]:
        with file.open() as fh:
            for row in csv.DictReader(fh):
                key = row["device"], row["circuit"], int(row["instances"]), int(row["k"])
                if args.standalone:
                    row["standalone_ms"] = standalone[trial_id(row)]
                cases.setdefault(key, []).append(row)
if not cases:
    raise ValueError("no complete cases")
for key, rows in cases.items():
    if sorted(int(r["trial"]) for r in rows) != list(range(1,8)):
        raise ValueError(f"expected seven independent trials for {key}")
    if not all(int(r["rejected"]) == 25 for r in rows):
        raise ValueError(f"incomplete mutation checks for {key}")
if args.output:
    with args.output.open("w") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(next(iter(cases.values()))[0]),lineterminator="\n")
        writer.writeheader()
        for key in sorted(cases):
            writer.writerows(cases[key])

wasm = {}
if args.wasm:
    for row in json.loads(args.wasm.read_text())["records"]:
        if len(row["wasm_ms"]) != 7 or row["rejected"] != 25:
            raise ValueError("incomplete Wasm trial")
        c,n,k = row["case"].split("-")
        key = ("rtx3080", c, int(n), int(k))
        if key not in cases:
            continue
        proof = next(r for r in cases[key] if int(r["trial"]) == row["trial"])
        if row["bytes"] != int(proof["bytes"]):
            raise ValueError("Wasm length mismatch")
        wasm.setdefault(row["case"], []).append(median(row["wasm_ms"]))

def span(v, digits):
    return f"{median(v):.{digits}f} [{min(v):.{digits}f}–{max(v):.{digits}f}]"

print("| Device | Cone | Batch | K | Prove s | Native ms | Peak MiB | Receipt B | Wasm ms |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
for (device, cone, n, k), rows in sorted(cases.items()):
    def metric(col):
        return [float(r[col]) for r in rows]
    values = wasm.get(f"{cone}-{n}-{k}") if device=="rtx3080" else None
    if values and len(values)!=7:
        raise ValueError("Wasm receipt count")
    w = span(values, 3) if values else "—"
    native = metric("standalone_ms" if "standalone_ms" in rows[0] else "verify_ms")
    print(f"| {device} | {cone} | {n} | {k} | {span([v/1000 for v in metric('prove_ms')],3)} "
          f"| {span(native,3)} | {max(metric('rss_kib'))/1024:.1f} "
          f"| {span(metric('bytes'),0)} | {w} |")
