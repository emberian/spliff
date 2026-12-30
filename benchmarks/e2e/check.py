"""Audit paired samples and emit the direct-profile verifier ratchet input."""
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
ZEN = "ryzen-ai9-zen5-890m-xdna2"
RX = "rx6750xt-i9-12900"
RTX = "rtx3080"
MAC = "m2-max"
ENGINES = {
    RX: ("vulkan", "cpu+vulkan"),
    ZEN: ("cpu", "cpu+vulkan", "cpu+vulkan+xdna2"),
    RTX: ("cuda", "cpu+cuda"),
}
PROFILES = {
    ("and44", "CompactZk"),
    ("and44", "ZeroAbortZk"),
    ("and44", "StatisticalLhlZk72"),
    ("shielded", "CompactZk"),
    ("adder19", "ZeroAbortZk"),
}


def rows(name):
    with (ROOT / f"{name}.csv").open(newline="") as f:
        yield from csv.DictReader(f)


def check_profiles():
    seen = set()
    proofs = {}
    worst_us = {}
    for r in rows("verifier_profiles"):
        case = (r["workload"], r["profile"])
        k = (r["platform"], r["runtime"], case)
        assert k not in seen, k
        seen.add(k)
        multi = case[0] == "adder19"
        assert (r["tables"], r["columns"]) == (("19", "2") if multi else ("1", "1")), k
        assert r["threads"] == "1" and r["needs_replay"] == "false", k
        assert r["warmups"] == "20" and r["trials"] == "200", k
        assert r["tamper_rejections"] == "25" and r["false_accepts"] == "0", k
        assert r["changed_statement_rejected"] == "true", k
        proof = (r["proof_sha256"], int(r["proof_bytes"]))
        assert len(proof[0]) == 64 and proof[1] > 0 and proofs.setdefault(case, proof) == proof, k
        med = float(r["median_us"])
        assert 0 < med <= float(r["p95_us"]) < math.inf, k
        if r["runtime"] == "wasm32+simd128":
            assert r["wasm_imports"] == "0" and int(r["wasm_bytes"]) > 0, k
            if multi:
                continue
            metric = "wasm_simd128_single_table_max_ms"
        else:
            metric = "native_multi_table_max_ms" if multi else "native_single_table_max_ms"
        worst_us[metric] = max(med, worst_us.get(metric, 0))
    assert seen == {(p, rt, c) for p in (ZEN, RX, MAC)
                    for rt in ("native", "wasm32+simd128") for c in PROFILES}
    # Round the slowest per-case median up to the next whole microsecond.
    limits = {k: math.ceil(v) / 1000 for k, v in worst_us.items()}
    limits.update(
        clean=True,
        false_accepts=0,
        tamper_rejections=25,
        trials=200,
        wasm_imports=0,
    )
    return limits


CASES = {
    ("shielded", 1), ("delegation", 1), ("adder19", 40),
    ("fibonacci", 34), ("ml-dsa-44", 1), ("leanxmss-blake3", 1), ("slh-dsa-64", 1),
} | {(h, n) for h in ("sha256", "blake3") for n in (16384, 65536)} | {
    (g, n) for g in ("rv_sha256", "mul_chain50") for n in (1024, 7000, 65536)
}


def check_proof(r):
    assert r["needs_replay"] == "false" and int(r["proof_bytes"]) > 0, r
    assert 0 < float(r["total_prove_ms"]) < math.inf, r
    assert 0 < float(r["standalone_verify_us"]) < math.inf, r
    assert math.isclose(float(r["standalone_verify_us"]),
                        float(r["standalone_verify_ms"]) * 1000, abs_tol=0.001), r
    assert int(r["tables"]) == len(r["table_rows"].split("+")) == len(r["table_wires"].split("+"))
    if int(r["columns"]) in (3, 4):
        assert 0 < float(r["stage1_ms"]) <= float(r["total_prove_ms"]), r
    else:
        assert int(r["columns"]) in (1, 2) and not r["stage1_ms"], r
    if r["workload"] == "sha256":
        assert r["table_wires"] == "20562" and r["table_rows"] == r["n"], r


def check_provers():
    found = set()
    for r in rows("workloads_e2e"):
        check_proof(r)
        case = r["platform"], r["workload"], int(r["n"]), r["trace_k"] == "1024"
        assert case not in found and 0 < float(r["peak_rss_mib"]) < math.inf, r
        found.add(case)
    expected = {(p, name, n, False) for p in ENGINES for name, n in CASES}
    expected |= {(RTX, h, 1024 if h == "keccak" else 65536, True)
                 for h in ("sha256", "blake3", "simon128", "keccak")}
    assert found <= expected, found - expected
    pairs = {}
    for r in rows("all_silicon_coexecution"):
        check_proof(r)
        host, trial, engine = r["platform"], int(r["trial"]), r["engine"]
        assert (r["workload"], r["n"], r["columns"]) == ("sha256", "65536", "4")
        assert r["trace_fallback"] == "false" and r["trace_k"] == "128", r
        assert engine in ENGINES[host] and 1 <= trial <= 5, r
        panels = {d: int(r[d + "_panels"]) for d in ("cpu", "vulkan", "cuda", "xdna2")}
        assert all(n >= 0 and (not n or d in engine.split("+")) for d, n in panels.items()), r
        assert sum(panels.values()) == 171, r
        group = pairs.setdefault((host, trial), {})
        assert engine not in group, r
        group[engine] = int(r["order"])
    for (host, _), engines in pairs.items():
        assert set(engines) == set(ENGINES[host])
        assert sorted(engines.values()) == list(range(1, len(engines) + 1))
    for host in ENGINES:
        missing = sorted((w, n, k) for p, w, n, k in expected - found if p == host)
        count = sum(p == host for p, _ in pairs)
        print(f"{host}  {count}/5 complete rounds, {len(missing)} missing workloads", file=sys.stderr)
        for w, n, k in missing:
            print(" ", w, n, "trace K=1024" if k else "", file=sys.stderr)
    return found == expected and len(pairs) == 15


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the checks.")
    limits = check_profiles()
    if sys.argv[1:] == ["--complete"]:
        if not check_provers():
            raise SystemExit("Incomplete benchmark matrix")
    elif sys.argv[1:]:
        raise SystemExit("usage: check.py [--complete]")
    print(json.dumps(limits, sort_keys=True, indent=2))
