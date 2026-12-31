#!/usr/bin/env python3
"""Reduce fresh-process JSONL from hardware_v03.mjs. Never fill gaps by extrapolation."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

DEVICES = {"a100": "A100-SXM4-40GB", "rtx3080": "RTX-3080-10GB", "m2": "M2-Max"}
PQ = {
    "leanxmss-blake3": (1300, 1408),
    "leanxmss-sha256": (1300, 1408),
    "slh-dsa-64": (2, 16, 64),
    "ml-dsa-44": (64, 256),
}
RV = {
    "fibonacci": (65536, 1048576, 4194079, 13421000),
    "state_rollup": (15138816,),
    "sha256": (65536, 1048576),
    "chacha20": (65536,),
    "ipv4": (65536,),
    "mul_chain50": (65536, 1048576, 4194304),
    "ram_pointer_chase": (131072,),
}
HASH = {h: (65536,) for h in ("sha256", "blake3", "simon128", "keccak")}


def load(files):
    by_case = defaultdict(list)
    proofs, inputs = set(), {}
    for machine, paths in files.items():
        for path in paths:
            for line in path.read_text().splitlines():
                r = json.loads(line)
                h = r["suite"] == "hashes"
                assert r["backend"] in (("metal", "cpu") if machine == "m2" else ("cuda", "cpu"))
                assert r["selected"].startswith("spliff-" + r["backend"])
                assert r["cols"] == (5 if h else 3)
                assert r["resident"] in ("true", "false")
                assert r["prove_ms"] >= r["stage1_ms"] > 0 and r["rss"] > 0
                assert r["proof_bytes"] > 0 and r["proof_sha256"] not in proofs
                for key in ("proof_sha256", "vk", "statement"):
                    assert re.fullmatch("[0-9a-f]{64}", r[key])
                proofs.add(r["proof_sha256"])
                if r["sample"]:
                    assert r["verify_ms"] > 0 and r["rejected"] == 25
                    if r["suite"] == "pq":
                        assert r["wasm_ms"] > 0
                identity = (r["suite"], r["name"], r["units"])
                shape = (r["vk"], r["statement"], r["rows"], r["wires"], r["bits"])
                assert inputs.setdefault(identity, shape) == shape, identity
                by_case[machine, *identity].append(r)
    return by_case


def metadata(machine, r):
    return dict(hardware=DEVICES[machine], engine=r["backend"], threads=r["threads"],
                profile="ZeroAbortZk", columns=r["cols"], fold_k=r["k"], resident=r["resident"])


def proof(r):
    return dict(proof_bytes=r["proof_bytes"], proof_kib=f"{r['proof_bytes']/1024:.3f}",
                verify_1core_ms=r.get("verify_ms", ""), tamper_rejections=r.get("rejected", ""),
                load1=r["load"], vk_blake3=r["vk"], statement_blake3=r["statement"],
                proof_sha256=r["proof_sha256"])


def application(machine, r):
    n, ms = r["units"], r["prove_ms"]
    total = r["prepare_ms"] + ms
    info = dict(prepare_ms=r["prepare_ms"], prove_ms=ms,
                prepare_plus_prove_ms=f"{total:.3f}", peak_rss_gib=f"{r['rss']/2**30:.4f}")
    if r["suite"] == "pq":
        name = "slh-dsa-sha2-128s" if r["name"] == "slh-dsa-64" else r["name"]
        return dict(**metadata(machine, r), scheme=name, signatures=n, **info,
                    prove_s=f"{ms/1000:.6f}", sigs_per_s=f"{n*1000/ms:.5f}",
                    prepare_plus_prove_s=f"{total/1000:.6f}", e2e_sigs_per_s=f"{n*1000/total:.5f}",
                    verify_wasm_1core_ms=r["wasm_ms"], **proof(r))
    blocks = r["n"] if r["name"] == "state_rollup" else 0
    relation = "compiled" if blocks else "loop" if r["name"] == "fibonacci" else "trace"
    return dict(**metadata(machine, r), guest=r["name"], relation=relation, blocks=blocks,
                instructions=n, **info, prove_mhz=f"{n/(1000*ms):.6f}",
                e2e_mhz=f"{n/(1000*total):.6f}", rows=r["rows"], wires=r["wires"],
                bits_per_instruction=f"{r['bits']/n:.4f}", **proof(r))


def hash_row(machine, records):
    r = records[0]
    assert all(metadata(machine, s) == metadata(machine, r) for s in records)
    def mid(field):
        return median(s[field] for s in records)
    ms, stage = mid("prove_ms"), mid("stage1_ms")
    n = r["units"]
    base = dict(**metadata(machine, r), workload=r["name"], rows=n, prove_ms=ms,
                hashes_per_s=f"{1000*n/ms:.3f}", stage1_ms=stage,
                stage1_hashes_per_s=f"{1000*n/stage:.3f}", peak_rss_mib=f"{mid('rss')/2**20:.3f}")
    if len(records) == 1:
        return dict(**base, sample=r["sample"], **proof(r))
    return dict(**base, proof_bytes=mid("proof_bytes"), verify_1core_ms=mid("verify_ms"),
                tamper_rejections_per_receipt=min(s["rejected"] for s in records),
                samples=len(records), min_prove_ms=min(s["prove_ms"] for s in records),
                max_prove_ms=max(s["prove_ms"] for s in records))


def write(root, stem, rows):
    with (root / (stem + ".csv")).open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in DEVICES:
        p.add_argument("--" + name, type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    records = load({name: getattr(args, name) for name in DEVICES})
    outputs = defaultdict(list)
    for machine in DEVICES:
        for suite, cases, stem in [("pq", PQ, "pq_signatures_v03"),
                                   ("rv64im", RV, "rv64im_hardware_v03"),
                                   ("hashes", HASH, "hashes_a100_m2_v03")]:
            if machine == "rtx3080" and suite == "hashes":
                continue
            for name, sizes in cases.items():
                for n in sizes:
                    key = (machine, suite, name, n)
                    group = records.pop(key)
                    if suite == "hashes":
                        group.sort(key=lambda r: r["sample"])
                        assert [r["sample"] for r in group] == [0, 1, 2, 3], key
                        outputs[stem].append(hash_row(machine, group[1:]))
                        outputs[stem + "_samples"].extend(hash_row(machine, [r]) for r in group)
                    else:
                        modes = {(r["backend"], r["k"]) for r in group}
                        assert len(group) == len(modes), key
                        assert any(dev != "cpu" and (name != "state_rollup" or k == 1024)
                                   for dev, k in modes), key
                        group.sort(key=lambda r: (r["backend"] == "cpu", -r["k"]))
                        outputs[stem].extend(application(machine, r) for r in group)
    assert not records, list(records)
    args.out.mkdir(parents=True, exist_ok=True)
    for stem, rows in outputs.items():
        write(args.out, stem, rows)


if __name__ == "__main__":
    main()
