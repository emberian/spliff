"""Turn one complete run of roofline.py and benchmark.py into the public CSV."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path

WORKLOADS = ("sha256", "blake3", "simon128", "keccak")
FIELDS = """
workload instances path k wires cone_rows pack panels trials cpu_parity
trace_ms b4_commit_ms gram_bin1_ms pass1_ms standalone_columns_ms tensor_bin1_ms
fold_z_ms total_tpu_stage1_ms instances_s int8_ops tops pct_measured_mxu pct_reference_mxu
measured_mxu_tops measured_hbm_gb_s bind_ms replay_wall_ms packed_mib pass1_mib
process_peak_mib proof_trials host_threads columns prove_ms proof_bytes verify_threads
verify_ms needs_replay device jax jaxlib libtpu relation_sha256 state_sha256
engine_sha256 rust_sha256
""".split()


def records(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.startswith("{")]


def b4_ops(rings, columns):
    # _ring_tiles has equal-length tiles, including the zero ring tail.
    tiles = (rings+111)//112
    padded = ((rings+tiles-1)//tiles)*tiles
    return 2*columns*padded*(256*2048 + 2*256*4*20)


def normalize(d, peak, bandwidth):
    x = dict(d)
    w, v, n = x["wires"], x["cone_rows"], x["instances"]
    if "k" in x:
        k, pack, p = x["k"], x["pack"], x["panels"]
        assert x["cpu_parity"] and p == (n+k*pack-1)//(k*pack)
        x["path"] = "replay"
        m = w*pack
        rings = (m+255)//256
        ops = b4_ops(rings, p*k) + 2*p*k*(k*v*pack + 256*m + m)
        # The folded column uses VPU butterflies and one byte-plane key dot.
        ops += 2*2*256*4*rings*20
        assert isclose(x["instances_s"], n*1000/x["total_tpu_stage1_ms"])
    else:
        assert x["needs_replay"] is False and x["verify_threads"] == 1
        assert x["columns"] in (3, 4, 5, 6)
        k = x["proof_k"]
        assert n % k == 0
        p = n//k
        x.update(k=k, path=x["scheme"], panels=p, pass1_mib=x["standalone_first_mib"],
                 fold_z_ms=x["standalone_z_ms"], packed_mib=n*w/8/2**20)
        tile = min(16384, max(64, 1 << (w-1).bit_length()))
        padded = (w+tile-1)//tile*tile
        # Archived v2 records always used 1024 rows.
        ops = 2*p*k*(k*v + x.get("tensor_rows", 1024)*padded + 18*w)
        if x["path"] == "b4":
            pack = min(p, 32)
            assert p % pack == 0
            x["pack"] = pack
            ops += b4_ops(pack*((w+255)//256), k*(p//pack))
        else:
            assert x["path"] == "pm60"
        x["total_tpu_stage1_ms"] = x["standalone_columns_ms"]+x["tensor_bin1_ms"]+x["fold_z_ms"]
        x["instances_s"] = n*1000/x["total_tpu_stage1_ms"]
    tops = ops/x["total_tpu_stage1_ms"]/1e9
    x.update(int8_ops=ops, tops=tops, pct_measured_mxu=100*tops/peak,
             pct_reference_mxu=100*tops/393.3, measured_mxu_tops=peak,
             measured_hbm_gb_s=bandwidth)
    return {k: round(x[k], 6) if isinstance(x[k], float) else x[k] for k in FIELDS if k in x}


def summarize(micro, measurements):
    meta, *cal = records(micro)
    peak = max(t["tops"] for t in cal if "tops" in t)
    bandwidth = max(t["gb_s"] for t in cal if "gb_s" in t)
    by_case = {}
    for x in records(measurements):
        assert all(x[k] == meta[k] for k in ("jax", "jaxlib", "libtpu", "device"))
        row = normalize(x, peak, bandwidth)
        key = (row["workload"], row["instances"], x.get("k"))
        if key in by_case:
            raise ValueError(f"duplicate result {key}")
        by_case[key] = row
    for field in ("engine_sha256", "trials"):
        assert len({x[field] for x in by_case.values()}) == 1
    rows = []
    for name in WORKLOADS:
        # A newly generated relation can be measured with a rebuilt library.
        # Keep both sizes, both panel widths and the receipt on the same ABI.
        workload = [v for (w, _, _), v in by_case.items() if w == name]
        for field in ("rust_sha256", "relation_sha256", "wires", "cone_rows"):
            assert len({v[field] for v in workload}) == 1
        for size in (16384, 65536):
            case = [by_case.pop((name, size, k)) for k in (256, 1024, None)]
            rows.extend(case)
    assert not by_case
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration")
    parser.add_argument("measurements")
    parser.add_argument("output")
    args = parser.parse_args()
    results = summarize(args.calibration, args.measurements)
    with open(args.output, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
