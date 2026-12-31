"""Check release samples, alternating pairs and the direct verifier latency ratchet."""

import json
import math
import sys
from statistics import median

from collect import HERE, RX, ZEN, read
from release import CASES, HASHES

PROFILES = {
    "CompactZk": (1, 22, 24, 24),
    "ZeroAbortZk": (2, 24, 26, 25),
    "StatisticalLhlZk": (3, 26, 78, 26),
    "StatisticalLhlZk72": (4, 26, 78, 26),
    "CoSpliffZk": (5, 26, 109, 30),
}
HOSTS = {"m2-max": "scheduler", RX: "cpu2", ZEN: "cpu2-4000MHz"}


def profile(r):
    tag, rank, rings, rice = PROFILES[r["profile"]]
    assert (int(r["tag"]), int(r["rank"]), int(r["secret_rings"])) == (tag, rank, rings), r
    if "rice" in r:
        assert tag <= 4 and int(r["rice"]) == rice, r


def digest(s):
    assert len(s) == 64 and int(s, 16) > 0


def check_profiles():
    wide = read(HERE / "verifier_profiles_v03.csv")
    paper = read(HERE.parents[1] / "paper/bench/verification.csv")
    assert [{k: r[k] for k in paper[0]} for r in wide if r["platform"] == "m2-max"] == paper
    data = {(r["platform"], r["profile"]): r for r in wide}
    assert len(wide) == len(data) == 12
    proofs = {}
    seen = set()
    worst = {}
    for r in read(HERE / "verifier_profiles.csv"):
        host, kind, name = r["platform"], r["runtime"], r["profile"]
        assert (host, kind, name) not in seen
        seen.add((host, kind, name))
        pair = data[host, name]
        profile(r)
        profile(pair)
        assert r["affinity"] == pair["affinity"] == HOSTS[host]
        assert r["workload"] == "spl" and r["format"] == "SPLF60-v2" and r["needs_replay"] == "false"
        assert r["tables"] == r["columns"] == pair["columns"] == r["threads"] == "1"
        assert r["warmups"] == "20" and r["trials"] == pair["trials"] == "200"
        assert r["tamper_rejections"] == pair["native_rejected"] == pair["rejected"] == "25"
        assert r["false_accepts"] == pair["imports"] == "0" and r["changed_statement_rejected"] == "true"
        assert r["proof_bytes"] == pair["bytes"] and 0 < int(pair["bytes"]) < 42000
        assert r["proof_sha256"] == pair["proof_sha256"] == proofs.setdefault(name, r["proof_sha256"])
        digest(pair["proof_sha256"])
        digest(pair["wasm_sha256"])
        assert pair["wasm_sha256"] == wide[0]["wasm_sha256"]
        prefix = "native" if kind == "native" else "wasm"
        if prefix == "wasm":
            assert r["wasm_imports"] == "0" and r["wasm_sha256"] == pair["wasm_sha256"]
            assert (
                r["wasm_bytes"] == pair["module_bytes"] == wide[0]["module_bytes"]
                and r["node"] == pair["node"]
            )
        assert float(r["load1_start"]) == float(pair[prefix + "_load1"]) >= 0
        ms = float(pair[prefix + "_ms"])
        p95 = float(pair[prefix + "_p95_ms"])
        assert 0 < ms <= p95 < math.inf
        assert math.isclose(ms * 1000, float(r["median_us"])) and math.isclose(p95 * 1000, float(r["p95_us"]))
        metric = "native_single_table_max_ms" if kind == "native" else "wasm_simd128_single_table_max_ms"
        worst[metric] = max(worst.get(metric, 0), math.ceil(float(r["median_us"])) / 1000)
    assert seen == {
        (h, k, p) for h in HOSTS for k in ("native", "wasm32+simd128") for p in list(PROFILES)[:4]
    }
    return dict(worst, clean=True, false_accepts=0, tamper_rejections=25, trials=200, wasm_imports=0)


def check_provers():
    summary = read(HERE / "workloads_e2e.csv")
    raw = read(HERE / "workloads_trials_v03.csv")
    stages = read(HERE / "stage1_v03.csv")
    assert {r["workload"] for r in summary} == set(CASES) and len(summary) == len(CASES)
    assert len(raw) == 3 * len(CASES) and len(stages) == 3 * len(HASHES)
    assert read(HERE / "co_spliff.csv") == [r for r in summary if r["workload"].startswith("co_")]
    for r in summary:
        name = r["workload"]
        n, engine = CASES[name]
        assert r["platform"] == RX and r["format"] == "SPLF60-v2" and r["needs_replay"] == "false"
        assert int(r["n"]) == (15138816 if name == "state_rollup" else n) and r["engine"] == engine
        profile(r)
        assert r["verify_cpu"] == "2" and r["threads"] == ("1" if name.startswith("co_") else "22")
        assert r["native_rejected"] == r["wasm_rejected"] == "25" and r["wasm_imports"] == "0"
        assert r["verify_trials"] == r["trials"] == "3"
        assert all(
            0 < float(r[k]) < math.inf
            for k in (
                "native_ms",
                "wasm_ms",
                "native_first_ms",
                "wasm_first_ms",
                "proof_bytes",
                "peak_rss_mib",
            )
        )
        rows = list(map(int, r["table_rows"].split("+")))
        assert len(rows) == len(r["table_wires"].split("+")) == int(r["tables"])
        cols = int(r["columns"])
        assert cols in (1, 3, 5)
        assert int(r["fold_k"]) == (
            1 if cols == 1 else min(1 << (max(rows) - 1).bit_length(), 128 if cols == 3 else 1024)
        )
        assert cols == (5 if name in HASHES else 1 if name in ("spl", "co_simon128") else 3), name
        trials = [t for t in raw if t["workload"] == name]
        assert [t["trial"] for t in trials] == ["1", "2", "3"]
        for t in trials:
            digest(t["proof_sha256"])
            assert 0 <= float(t["busy_before_pct"]) <= 10 and float(t["load1"]) >= 0
            assert 0 < float(t["prove_ms"]) < math.inf
            if cols == 1:
                assert not t["stage1_ms"] and not r["stage1_ms"]
            else:
                assert 0 < float(t["stage1_ms"]) < float(t["prove_ms"])
        selected = sorted(trials, key=lambda t: float(t["prove_ms"]))[1]
        assert r["median_trial"] == selected["trial"]
        assert all(
            selected[k] == r[k]
            for k in ("prove_ms", "proof_sha256", "proof_bytes", "peak_rss_mib", "load1", "resident")
        )
        if cols != 1:
            assert float(r["stage1_ms"]) == median(float(t["stage1_ms"]) for t in trials)
        assert math.isclose(float(r["units_s"]), 1000 * int(r["n"]) / float(r["prove_ms"]), abs_tol=0.001)
        if name in HASHES:
            ss = [t for t in stages if t["name"] == name]
            assert [t["trial"] for t in ss] == ["1", "2", "3"] and len({t["digest"] for t in ss}) == 1
            for t in ss:
                digest(t["digest"])
                assert t["n"] == r["n"] and t["wires"] == r["table_wires"] and t["engine"] == "vulkan"
                assert math.isclose(float(t["hashes_s"]), 65536000 / float(t["stage1_ms"]), abs_tol=0.001)
            assert r["hashes_s"] == r["units_s"]


def check_fleet():
    fleet = read(HERE.parent / "composite/sha64k-v03.csv")
    assert len(fleet) == 40 and len({r["digest"] for r in fleet}) == 1
    assert fleet[0]["digest"] == next(
        r["digest"] for r in read(HERE / "stage1_v03.csv") if r["name"] == "sha256"
    )
    for host, a, b in [
        (RX, "vulkan", "cpu+vulkan"),
        (ZEN, "cpu", "cpu+vulkan"),
        (ZEN, "cpu", "cpu+vulkan+xdna2"),
        (ZEN, "cpu+vulkan", "cpu+vulkan+xdna2"),
    ]:
        group = [r for r in fleet if (r["platform"], r["baseline"], r["candidate"]) == (host, a, b)]
        assert len(group) == 10
        for i, r in enumerate(group):
            assert r["format"] == "SPLF60-v2" and r["columns"] == "0" and r["profile"] == "ZeroAbortZk"
            assert r["threads"] == ("22" if host == RX else "24")
            assert r["rows"] == "65536" and r["wires"] == "20465" and r["panels"] == "171"
            trial = i // 2 + 1
            assert (int(r["trial"]), int(r["order"]), r["engine"]) == (
                trial,
                i % 2 + 1,
                (a, b)[(trial + i % 2) % 2],
            )
            assert 0 < float(r["stage1_ms"]) < float(r["total_ms"]) < math.inf
            assert 0 < int(r["proof_bytes"]) < 42000 and float(r["load1"]) >= 0
            panels = {d: int(r[d + "_panels"]) for d in ("cpu", "vulkan", "xdna2")}
            assert sum(panels.values()) == 171 and min(panels.values()) >= 0
            assert all(not n or d in r["engine"].split("+") for d, n in panels.items())


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--complete"]):
        raise SystemExit("usage: python3 check.py [--complete]")
    result = check_profiles()
    if sys.argv[1:]:
        check_provers()
        check_fleet()
    print(json.dumps(result, sort_keys=True, indent=2))
