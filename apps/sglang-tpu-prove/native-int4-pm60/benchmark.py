"""Lock the host for CPU measurements. Save all private data under a new directory."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

HERE = Path(__file__).resolve().parent


def measure(*args):
    return json.loads(subprocess.check_output(args, text=True))


def pipe_setup(binary, path, key, request):
    layout = subprocess.check_output([binary, "layout", "layer31"], text=True)
    with subprocess.Popen([binary, "setup", "layer31", "-", key],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        for line in layout.splitlines():
            size, name = line.split("\t")
            tensor = path / name
            if name.startswith("rows") and not tensor.exists():
                values = struct.unpack("<8sI48II16I", request.read_bytes())
                width = int(size) // 64
                with (path / name.replace("rows", "embed_tokens.weight")).open("rb") as src:
                    for token in values[2:50] + values[51:]:
                        src.seek(token * width)
                        row = src.read(width)
                        if len(row) != width:
                            raise ValueError("missing packet embedding row")
                        child.stdin.write(row)
                continue
            if tensor.stat().st_size != int(size):
                raise ValueError(f"wrong size of {name}")
            with tensor.open("rb") as src:
                shutil.copyfileobj(src, child.stdin, 1 << 20)
        child.stdin.close()
        output = child.stdout.read()
        if child.wait():
            raise RuntimeError("streaming setup failed")
    return json.loads(output)


def run(a):
    binary = a.bin / "q4-native"
    reader = a.bin / "q4-verify"
    os.environ["RAYON_NUM_THREADS"] = str(a.threads)
    out = a.destination
    out.mkdir(mode=0o700)
    scope = "full" if a.trace else "layer31"
    key = out / "key"
    trace = [a.trace] if a.trace else []
    pin = ["taskset", "-c", str(a.core)]
    report = dict(scope=scope, core=a.core, request_sha256=hashlib.sha256(
        a.request.read_bytes()).hexdigest(), modes={})
    if scope == "layer31":
        report["setup"] = pipe_setup(binary, a.weights, key, a.request)
    else:
        report["setup"] = measure(binary, "setup", scope, a.weights, key)
    for mode in ["public", "masked"]:
        samples = []
        for i in range(a.repeat):
            dest = out / f"{mode}-{i}"
            args = [mode, a.weights, key, a.request, dest, *trace]
            samples.append(measure(binary, "open", *args))
        subprocess.run([binary, "replay", *args], check=True, stdout=subprocess.DEVNULL)
        schedule = dest / "schedule" if mode == "public" else "-"
        public = [key / "model", a.request, schedule, dest / "receipt", str(a.trials)]
        native = measure(*pin, reader, *public)
        wasm = measure(*pin, "node", HERE / "verify.mjs", a.wasm, *public)
        assert native["rejected"] == wasm["rejected"] == 25
        assert native["receipt_bytes"] == wasm["receipt_bytes"] == samples[-1]["receipt_bytes"]
        report["modes"][mode] = dict(samples=samples, native=native, wasm=wasm,
                                      replay_passed=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("bin", "wasm"):
        parser.add_argument("--" + opt, required=True, type=Path)
    parser.add_argument("--trace", type=Path, help="Q4ROWS01 file for the full scope")
    parser.add_argument("--core", type=int, default=2)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("weights", type=Path)
    parser.add_argument("request", type=Path)
    parser.add_argument("destination", type=Path)
    opts = parser.parse_args()
    if min(opts.repeat, opts.trials, opts.threads) < 1:
        parser.error("positive sample, trial and thread counts required")
    os.umask(0o077)
    with open("/tmp/spliff-host-bench.lock", "ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = run(opts)
    print(json.dumps(result, indent=2))
