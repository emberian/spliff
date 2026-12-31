"""Collect a completed release sweep. Input files are produced by release.py and paper/bench/run.py."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from release import CASES, HASHES

HERE = Path(__file__).resolve().parent
RX = "rx6750xt-i9-12900"
ZEN = "ryzen-ai9-zen5-890m-xdna2"
PROFILE_HOSTS = {
    "m2-max": ("m2.csv", "Apple M2 Max", "unavailable"),
    RX: ("i9.csv", "i9-12900", "2"),
    ZEN: ("zen.csv", "Ryzen AI 9", "2"),
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def profiles(base):
    long = []
    wide = []
    # The paper uses an independent set of receipts and timing runs.
    for host, (filename, model, mask) in PROFILE_HOSTS.items():
        data = read(base / filename)
        for r in data:
            affinity = r.pop("launch_affinity")
            if model not in r["cpu_model"] or affinity != mask:
                raise ValueError(f"{filename}: expected {model} with launch CPU list {mask}")
            wide.append(dict(platform=host, affinity=affinity, **r))
            for kind in ("native", "wasm"):
                wasm = kind == "wasm"
                long.append(
                    dict(
                        platform=host,
                        workload="spl",
                        profile=r["profile"],
                        tag=r["tag"],
                        rank=r["rank"],
                        secret_rings=r["secret_rings"],
                        rice=r["rice"],
                        format="SPLF60-v2",
                        runtime="wasm32+simd128" if wasm else "native",
                        tables=1,
                        columns=r["columns"],
                        proof_bytes=r["bytes"],
                        needs_replay="false",
                        threads=1,
                        affinity=affinity,
                        load1_start=r[kind + "_load1"],
                        warmups=20,
                        trials=r["trials"],
                        median_us=f"{float(r[kind + '_ms']) * 1000:.3f}",
                        p95_us=f"{float(r[kind + '_p95_ms']) * 1000:.3f}",
                        tamper_rejections=r["rejected" if wasm else "native_rejected"],
                        false_accepts=0,
                        changed_statement_rejected="true",
                        node=r["node"] if wasm else "",
                        wasm_bytes=r["module_bytes"] if wasm else "",
                        wasm_imports=r["imports"] if wasm else "",
                        proof_sha256=r["proof_sha256"],
                        wasm_sha256=r["wasm_sha256"] if wasm else "",
                    )
                )
    write(HERE / "verifier_profiles.csv", long)
    write(HERE / "verifier_profiles_v03.csv", wide)


def workloads(base):
    summary, raw, stages = [], [], []
    for name in CASES:
        folder = base / "out" / name
        trials, native, wasm = (
            json.loads((folder / (f + ".json")).read_text()) for f in ("trials", "native", "wasm")
        )
        warm = trials[1:]
        measured = sorted(warm, key=lambda r: r["prove_ms"])[1]
        assert measured["proof_bytes"] == native["bytes"]
        assert len(set(t["columns"] for t in trials)) == 1 and native["columns"] == measured["columns"]
        assert native["rejected"] == wasm["rejected"] == 25 and wasm["imports"] == 0
        assert min(wasm["times"] + native["times"]) > 0
        if name in HASHES:
            for s in map(json.loads, (folder / "stage.jsonl").read_text().splitlines()):
                if s["trial"] > 0:
                    stages.append(
                        dict(
                            platform=RX,
                            engine="vulkan",
                            threads=measured["threads"],
                            **s,
                            hashes_s=round(s["n"] * 1000 / s["stage1_ms"], 3),
                        )
                    )
        for r in warm:
            raw.append(
                dict(
                    workload=name,
                    trial=r["trial"],
                    load1=r["load1"],
                    busy_before_pct=r["busy_before_pct"],
                    stage1_ms=r["stage1_ms"],
                    prove_ms=round(r["prove_ms"], 6),
                    peak_rss_mib=r["peak_rss_mib"],
                    proof_bytes=r["proof_bytes"],
                    proof_sha256=r["proof_sha256"],
                    resident=r.get("resident", ""),
                )
            )
        r = measured
        n = r["n"]
        ms = r["prove_ms"]
        row = dict(
            platform=RX,
            workload=name,
            n=n,
            engine=r["engine"],
            threads=r["threads"],
            format="SPLF60-v2",
            profile=native["profile"],
            tag=native["tag"],
            rank=native["rank"],
            secret_rings=native["secret_rings"],
            privacy=r["privacy"],
            scope=r.get("scope", "standalone"),
            tables=len(native["rows"]),
            table_rows="+".join(map(str, native["rows"])),
            table_wires="+".join(map(str, native["wires"])),
            columns=native["columns"],
            needs_replay="false",
            fold_k=native["k"],
            resident=r.get("resident", ""),
            trials=3,
            median_trial=r["trial"],
            load1=r["load1"],
            stage1_ms=median(t["stage1_ms"] for t in warm) if r["stage1_ms"] else "",
            prove_ms=round(ms, 6),
            units_s=round(n * 1000 / ms, 3),
            hashes_s=round(n * 1000 / ms, 3) if name in HASHES else "",
            proof_bytes=native["bytes"],
            peak_rss_mib=r["peak_rss_mib"],
            expanded_srel_bytes=native["expanded"],
            verify_cpu=2,
            verify_trials=3,
            native_load1=round(native["load1"], 2),
            wasm_load1=round(wasm["load1"], 2),
            native_ms=round(native["ms"], 6),
            wasm_ms=round(wasm["ms"], 6),
            native_first_ms=round(native["first_ms"], 6),
            wasm_first_ms=round(wasm["first_ms"], 6),
            native_rejected=native["rejected"],
            wasm_rejected=wasm["rejected"],
            wasm_imports=wasm["imports"],
            wasm_bytes=wasm["module_bytes"],
            node=wasm["node"],
            proof_sha256=r["proof_sha256"],
        )
        summary.append(row)
    write(HERE / "workloads_e2e.csv", summary)
    write(HERE / "workloads_trials_v03.csv", raw)
    write(HERE / "stage1_v03.csv", stages)
    write(HERE / "co_spliff.csv", [r for r in summary if r["workload"].startswith("co_")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("--only", choices=("fleet", "profiles", "workloads"))
    args = p.parse_args()
    if not args.only or args.only == "profiles":
        profiles(args.base)
    if not args.only or args.only == "workloads":
        workloads(args.base)
    if not args.only or args.only == "fleet":
        write(
            HERE.parent / "composite/sha64k-v03.csv",
            read(args.base / "rx-fleet.csv") + read(args.base / "zen-fleet.csv"),
        )
