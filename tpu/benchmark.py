"""Run from a scratch directory with the matching Rust fixture and shared library."""
import argparse
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
from statistics import median
from time import perf_counter

import jax
import numpy as np
import mxu_srel_engine as mx


def timed(fn, *args):
    start = perf_counter()
    result = jax.block_until_ready(fn(*args))
    return result, 1000*(perf_counter()-start)


def component(fn, args, trials):
    run = fn.lower(*args).compile()
    jax.block_until_ready(run(*args))
    samples = []
    for _ in range(trials):
        value, elapsed = timed(run, *args)
        samples.append(elapsed)
        del value
    return median(samples)


def mib(n):
    return n / 2**20


def replay(e, stmt, host, x, rows, k, trials):
    print("Replay", rows, k, flush=True)
    first_times, second_times, bind_times, total_times = [], [], [], []
    for trial in range(trials+1):
        job = e._begin(stmt, rows)
        try:
            assert e.lib.capacity(job, k)
            pack, _, j, beta, key = jax.block_until_ready(e._plan(job, rows))
            first, second, render, images, project = e.replay(rows, pack, k)
            start = perf_counter()
            (packed, data, valid), t1 = timed(first, x, j, key)
            assert bool(valid)
            t = perf_counter()
            alpha = jax.device_put(mx._bind(e.lib, job, data, rows, pack, k)).block_until_ready()
            bind = 1000*(perf_counter()-t)
            state, t2 = timed(second, packed, alpha, beta, key)
            words = np.ascontiguousarray(state)
            wall = 1000*(perf_counter()-start)
            if not trial:
                assert e.lib.matches_cpu(job, words.ctypes.data, words.size, host.ctypes.data, host.size)
                ref = words.copy()
                stats = first.lower(x, j, key).compile().memory_analysis()
                work = stats.temp_size_in_bytes + stats.argument_size_in_bytes + stats.output_size_in_bytes
                print("Rust parity", rows, k, "pass1 MiB", mib(work), flush=True)
            else:
                np.testing.assert_array_equal(words, ref)
                first_times.append(t1)
                second_times.append(t2)
                bind_times.append(bind)
                total_times.append(wall)
            del packed, data, state, words
        finally:
            e.lib.free(job)
    trace = component(render, (x,), trials)
    packed = render(x).block_until_ready()
    b4 = component(images, (packed, key), trials)
    projection = component(project, (packed, j), trials)
    n = len(packed)
    stage_ms = median([a+b for a,b in zip(first_times, second_times)])
    return dict(k=k, pack=pack, panels=n, cpu_parity=True, trace_ms=trace,
                b4_commit_ms=b4, gram_bin1_ms=projection, fold_z_ms=median(second_times),
                pass1_ms=median(first_times), total_tpu_stage1_ms=stage_ms,
                instances_s=1000*rows/stage_ms,
                bind_ms=median(bind_times), replay_wall_ms=median(total_times),
                pass1_mib=mib(work), packed_mib=mib(packed.nbytes),
                state_sha256=hashlib.sha256(ref).hexdigest())


def standalone(e, stmt, x, rows, trials, proof_trials):
    print("Standalone", rows, flush=True)
    stages = {}
    def observe(name, fn, args):
        stages[name] = fn, args

    def prove(observe):
        job = e._begin(stmt, rows)
        try:
            return e._standalone(job, x, rows, observe)
        finally:
            e.lib.free(job)

    # The first proof compiles all callbacks and supplies real, transcript-derived
    # factors for independent device timings. The verifier receives only files.
    warm = prove(observe)
    assert e.verify(stmt, warm) and set(stages) == {"columns", "tensor", "z"}
    times = {key: component(fn, args, trials) for key, (fn, args) in stages.items()}
    fn, args = stages["columns"]
    stats = fn.lower(*args).compile().memory_analysis()
    columns_bytes = stats.temp_size_in_bytes + stats.argument_size_in_bytes + stats.output_size_in_bytes
    shared_k = len(stages["z"][1][1])
    tensor_rows = len(stages["tensor"][1][1][0])
    scheme = "b4" if stages["columns"][1][1] is not None else "pm60"
    stages.clear()
    samples = []
    for _ in range(proof_trials):
        start = perf_counter()
        wire = prove(None)
        ms = 1000*(perf_counter()-start)
        Path("proof.bin").write_bytes(wire)
        core = min(os.sched_getaffinity(0))
        result = subprocess.check_output(["taskset", "-c", str(core), "./tpu_fixture", "verify"],
                                         env=dict(os.environ, RAYON_NUM_THREADS="1"), text=True)
        verify, columns = result.split()
        samples.append((ms, float(verify), len(wire)))
        print("Verified", rows, samples[-1], flush=True)
    return dict(scheme=scheme, proof_k=shared_k, tensor_rows=tensor_rows, columns=int(columns),
                standalone_first_mib=mib(columns_bytes),
                standalone_columns_ms=times["columns"], tensor_bin1_ms=times["tensor"],
                standalone_z_ms=times["z"], prove_ms=median(s[0] for s in samples),
                verify_ms=median(s[1] for s in samples), proof_bytes=median(s[2] for s in samples),
                proof_trials=proof_trials, needs_replay=False, verify_threads=1)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=[
        f"{name}:{n}" for n in (16384, 65536)
        for name in ("sha256", "blake3", "simon128", "keccak")])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--proof-trials", type=int, default=1)
    parser.add_argument("--mode", choices=("all", "replay", "proof"), default="all")
    parser.add_argument("--output", default="results.jsonl")
    args = parser.parse_args()
    device, = jax.devices()
    assert device.platform == "tpu" and args.trials > 0 and args.proof_trials > 0
    os.environ["RAYON_NUM_THREADS"] = str(len(os.sched_getaffinity(0)))
    meta = dict(device=device.device_kind, jax=jax.__version__, jaxlib=version("jaxlib"),
                libtpu=version("libtpu"), host_threads=int(os.environ["RAYON_NUM_THREADS"]),
                engine_sha256=sha(mx.__file__), rust_sha256=sha("libspliff_ffi.so"))
    def record(**fields):
        event = json.dumps(dict(**meta, **fields,
                                process_peak_mib=mib(device.memory_stats()["peak_bytes_in_use"])))
        print(event, flush=True)
        with open(args.output, "a") as f:
            print(event, file=f)
    print(json.dumps(meta), flush=True)
    for case in args.cases:
        name, n = case.split(":")
        rows = int(n)
        subprocess.run(["./tpu_fixture", name, n], check=True,
                       env=dict(os.environ, SPLIFF_SREL_DIR=str(Path("srel").resolve())))
        srel = Path("relation.srel").read_bytes()
        if name != "keccak":
            assert srel == Path("srel", name+".srel").read_bytes()
        e = mx.Engine("libspliff_ffi.so", srel)
        stmt = Path("statement.bin").read_bytes()
        host = np.fromfile("planes.bin", "<u4").reshape(e.inputs, -1)
        x = jax.device_put(host).block_until_ready()
        common = dict(workload=name, instances=rows, wires=e.wires, cone_rows=e.nv,
                      relation_sha256=sha("relation.srel"), trials=args.trials)
        if args.mode != "proof":
            for k in (1024, 256):
                record(**common, **replay(e, stmt, host, x, rows, k, args.trials))
        if args.mode != "replay":
            record(**common, **standalone(e, stmt, x, rows, args.trials, args.proof_trials))
        del e, x, host, stmt, srel
        gc.collect()


if __name__ == "__main__":
    main()
