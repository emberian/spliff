"""Exercise the unmodified app benchmarks on original and re-emitted Wasm."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[2]
build = Path(sys.argv[1]).resolve()
build.mkdir(parents=True, exist_ok=True)
node = os.environ.get("NODE", "node")
compiler = os.environ.get("SINTERC", "sinterc")
release = Path("wasm32-unknown-unknown/release")


def benchmark(app, target, data, name):
    path = target / release / name
    print(path.name, path.stat().st_size, "bytes", hashlib.sha256(path.read_bytes()).hexdigest(),
          flush=True)
    env = dict(os.environ, CARGO_TARGET_DIR=str(target))
    if name.startswith("qwen4"):
        cmd = [node, "bench_qwen4_wasm.mjs", data]
        subprocess.run(cmd + ["--test"], cwd=app, env=env, check=True)
        subprocess.run(cmd, cwd=app, env=env, check=True)
        return
    # Spark exits 1 on a latency miss even when all correctness tests pass.
    # Only that specific result permits proceeding to the optimizer.
    result = subprocess.run([node, "bench_wasm.mjs", data, path], cwd=app, env=env,
                            capture_output=True, text=True)
    print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    complete = all(f"{case} verify_packet trials=" in result.stdout for case in ("61-4", "8-1"))
    if (result.returncode == 1 and complete and not result.stderr and
            result.stdout.count("ACCEPT, all mutations REJECT") == 2 and
            "target_lt_8_ms=false" in result.stdout):
        print("Spark passed correctness checks and missed its 8 ms target", flush=True)
        return
    result.check_returncode()


failures = 0
for folder, name, var in [
    ("sglang-tpu-prove", "qwen4_wasm_verify.wasm", "QWEN_DATA"),
    ("sparkprove-zkml", "spark_verifier.wasm", "SPARK_DATA"),
]:
    app = root / "apps" / folder
    target = app / "target"
    data = Path(os.environ.get(var, target / "validated")).resolve()
    benchmark(app, target, data, name)
    # A fresh path prevents an optimizer error from benchmarking stale output.
    out = Path(tempfile.mkdtemp(prefix="wasm-", dir=build))
    (out / release).mkdir(parents=True)
    result = subprocess.run([compiler, "optimize-wasm", target / release / name,
                             "-o", out / release / name])
    if result.returncode:
        print(name, "optimizer failed, no after measurements", flush=True)
        failures += 1
        continue
    benchmark(app, out, data, name)

sys.exit(int(failures != 0))
