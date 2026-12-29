"""End-to-end measurement of proved integer MoE inference on one host.

    python -B bench/run_bench.py --bin BIN --work NEW_DIR --out RESULTS.json \
        --case NAME=SHAPE:PROMPT_LEN:STEPS [--case ...] [--backends host,service]

For every case and backend this proves a seeded synthetic model, verifies the
proof with a separate verifier process that receives only the model digest,
the request and the proof, runs the bit-tampering gauntlet on that verifier,
and times native inference of the same weights on the JAX device. The
`service` backend sends the bit and digit commitments, Gram, Bin1 and bit fold to
`sgl_jax_prove.kernel_service` on the JAX device, once with every result
compared against the host and once timed.

Only this script starts processes that use the accelerator, one at a time.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
REPO = APP.parents[1]
TAMPER = REPO / "scripts" / "test_proof_tampering.py"


def run(cmd, env=None, timeout=None, check=True):
    full = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    full.update(env or {})
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, env=full, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} exited {proc.returncode}\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")
    return proc


class KernelService:
    def __init__(self, work, args):
        self.socket = work / "kernels.sock"
        self.stats = work / "kernel_service.json"
        self.log = open(work / "kernel_service.log", "w")
        cmd = [sys.executable, "-B", "-m", "sgl_jax_prove.kernel_service", str(self.socket), "--stats", str(self.stats)]
        cmd += ["--commit-batch", str(args.commit_batch), "--gram-tile", str(args.gram_tile)]
        cmd += ["--bin1-tile", str(args.bin1_tile)]
        self.proc = subprocess.Popen(
            cmd, cwd=APP, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        )
        deadline = time.time() + 600
        while not self.socket.exists():
            if self.proc.poll() is not None or time.time() > deadline:
                raise RuntimeError("kernel service did not start; see kernel_service.log")
            time.sleep(0.2)

    def wait_for_stats(self, connections, timeout=120):
        """The service writes its statistics after each prover disconnects."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.stats.exists() and json.loads(self.stats.read_text())["connections"] >= connections:
                return
            time.sleep(0.2)
        raise RuntimeError("kernel service statistics were not written")

    def close(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=60)
        self.log.close()


def prove(args, shape, length, steps, dest, env):
    cmd = [args.bin, "bench", shape, args.seed, length, steps, dest]
    # The prover takes the checkout's benchmark lock for the whole run.
    full = {"SPLIFF_REPORT_SKIPS": "1"}
    full.update(env)
    began = time.perf_counter()
    proc = run(cmd, env=full, timeout=args.prove_timeout)
    record = None
    skips = {}
    for line in proc.stdout.splitlines():
        if line.startswith("{"):
            record = json.loads(line)
        else:
            for key, value in re.findall(r"(\w+)=([0-9.]+)", line):
                skips[key] = float(value) if "." in value else int(value)
    # Only publish a byte count once this specific file has passed
    # verification and the mutation suite.
    if record.pop("proof_bytes") != os.path.getsize(dest / "proof.bin"):
        raise RuntimeError("serialized proof size changed")
    record["skips"] = skips
    if "expert_groups" in skips:
        groups = skips["expert_groups"]
        zero = skips["expert_groups_skipped"]
        if groups * record["top_k"] != skips["routed_input_rings"]:
            raise RuntimeError("wrong number of routed rings")
        if not record["constant_time_zk"] and zero * record["experts"] < groups * (record["experts"] - record["top_k"]):
            raise RuntimeError("an inactive expert kept a ring live")
    record["process_wall_ms"] = (time.perf_counter() - began) * 1e3
    return record


def verify(args, directory, repeats=3):
    times = []
    for _ in range(repeats):
        proc = run([args.bin, "verify", directory / "model", directory / "request", directory / "proof.bin"])
        times.append(float(re.search(r"ACCEPT cpu_wall_ms=([0-9.]+)", proc.stdout).group(1)))
    return {"cpu_verify_ms": times, "cpu_verify_median_ms": statistics.median(times)}


def tamper(args, directory):
    cmd = [sys.executable, "-B", TAMPER, "--samples", args.tamper_samples, "--multi", args.tamper_multi]
    cmd += ["--tamper-public", "--timeout", "120", "--public", directory / "request", "--proof", directory / "proof.bin"]
    cmd += ["--", args.bin, "verify", directory / "model", "{public}", "{proof}"]
    proc = run(cmd, check=False, timeout=args.tamper_timeout)
    text = (proc.stdout + proc.stderr).strip()
    found = re.search(r"(\d+)/(\d+) bit/frame tampers REJECTED", text)
    if proc.returncode or not found or found.group(1) != found.group(2):
        raise RuntimeError(f"tamper checks failed: {text[-500:]}")
    return {
        "exit": proc.returncode,
        "rejected": int(found.group(1)) if found else None,
        "trials": int(found.group(2)) if found else None,
        "line": text.splitlines()[-1] if text else "",
    }


def certify(args, record, directory):
    proof = directory / "proof.bin"
    digest = hashlib.sha256(proof.read_bytes()).hexdigest()
    record.update(verify(args, directory))
    if not args.no_tamper and directory.name in args.tamper_backends.split(","):
        record["tamper"] = tamper(args, directory)
        if digest != hashlib.sha256(proof.read_bytes()).hexdigest():
            raise RuntimeError("proof changed while testing")
        record["proof_sha256"] = digest
        record["proof_bytes"] = os.path.getsize(proof)


def native(args, record, directory):
    out = directory / "native.json"
    prompt = ",".join(str(t) for t in record["prompt"])
    spec = ",".join(str(record[k]) for k in ("layers", "d", "heads", "groups", "experts", "top_k", "vocab"))
    run(
        [sys.executable, "-B", APP / "bench" / "native_bench.py", spec, directory / "weights.int4", prompt,
         record["steps"], out],
        timeout=args.native_timeout,
    )
    result = json.loads(out.read_text())
    if result["tokens"] != record["output"]:
        raise RuntimeError(f"JAX tokens {result['tokens']} differ from the prover's {record['output']}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--case", action="append", required=True, help="NAME=SHAPE:PROMPT_LEN:STEPS")
    ap.add_argument("--backends", default="host,service")
    ap.add_argument("--seed", default="42")
    ap.add_argument("--tamper-samples", default="256")
    ap.add_argument("--tamper-multi", default="64")
    ap.add_argument("--no-tamper", action="store_true")
    ap.add_argument("--tamper-backends", default="host,service", help="which proofs get the tampering gauntlet")
    ap.add_argument("--kernel-ops", default="commit,gram,bin1,outer,fold", help="kernels the service evaluates")
    ap.add_argument("--require-accelerator", action="store_true", help="fail on a CPU service or missing dispatch")
    ap.add_argument("--no-native", action="store_true")
    ap.add_argument("--commit-batch", type=int, default=2048)
    ap.add_argument("--gram-tile", type=int, default=1 << 15)
    ap.add_argument("--bin1-tile", type=int, default=1 << 12)
    ap.add_argument("--prove-timeout", type=float, default=3600)
    ap.add_argument("--tamper-timeout", type=float, default=7200)
    ap.add_argument("--native-timeout", type=float, default=1800)
    args = ap.parse_args()
    if args.require_accelerator and "service" not in args.backends.split(","):
        ap.error("--require-accelerator needs the service backend")
    args.work.mkdir(parents=True)
    backends = args.backends.split(",")
    results = []

    def flush():
        args.out.write_text(json.dumps(results, indent=1))

    for case in args.case:
        name, rest = case.split("=", 1)
        shape, length, steps = rest.split(":")
        entry = {"case": name, "shape": shape, "prompt_len": int(length), "steps": int(steps), "runs": {}}
        results.append(entry)
        base = args.work / name
        base.mkdir()
        try:
            if "host" in backends:
                record = prove(args, shape, length, steps, base / "host", {})
                certify(args, record, base / "host")
                entry["runs"]["host"] = record
                flush()
            if "service" in backends:
                service = KernelService(base, args)
                try:
                    env = {"SPLIFF_KERNEL_SERVICE": str(service.socket), "SPLIFF_KERNEL_OPS": args.kernel_ops}
                    checked = prove(args, shape, length, steps, base / "service_checked",
                                    dict(env, SPLIFF_KERNEL_CHECK="1"))
                    checked.update(verify(args, base / "service_checked", repeats=1))
                    entry["runs"]["service_checked"] = checked
                    flush()
                    record = prove(args, shape, length, steps, base / "service", env)
                    service.wait_for_stats(2)
                finally:
                    service.close()
                record["kernel_service"] = json.loads(service.stats.read_text())
                record["kernel_ops"] = args.kernel_ops
                if args.require_accelerator:
                    if record["kernel_service"]["info"]["platform"] not in ("gpu", "tpu"):
                        raise RuntimeError("accelerator required")
                    for run_record in (checked, record):
                        for op in args.kernel_ops.split(","):
                            k = run_record["kernels"]["fold_bits" if op == "fold" else op]
                            if not k["calls"] or k["calls"] != k["remote_calls"]:
                                raise RuntimeError(f"missing accelerator call for {op}")
                certify(args, record, base / "service")
                entry["runs"]["service"] = record
                flush()
            if not args.no_native:
                first = next(iter(entry["runs"].values()))
                entry["native"] = native(args, first, base / next(iter(entry["runs"])))
                flush()
        except Exception as exc:
            entry["error"] = str(exc)[-4000:]
            flush()
            print(f"{name}: FAILED {str(exc)[-600:]}", flush=True)
            continue
        summary = {k: (v["prove_ms"], v.get("proof_bytes"), v["cpu_verify_median_ms"]) for k, v in entry["runs"].items()}
        print(f"{name}: {summary}", flush=True)
    flush()
    if any("error" in entry for entry in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
