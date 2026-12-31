"""Print paired verifier measurements. Run from the repository root."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--privacy", choices=("structural", "constant-time"), default="structural")
parser.add_argument("--prepare", type=Path, help="build native driver and SIMD128 module in DIR")
parser.add_argument("--native-only", action="store_true", help="use the module from another host")
parser.add_argument("--run", type=Path, help="use a prepared DIR without compiling")
parser.add_argument("--reuse", action="store_true", help="read the four existing proofs from DIR")
args = parser.parse_args()
base = Path(__file__).resolve().parent
os.chdir(base.parents[1])
os.environ.pop("CARGO_ENCODED_RUSTFLAGS", None)
os.environ.update(RAYON_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def build(*args, **env):
    lines = subprocess.check_output(
        ["cargo", "build", "--locked", "--release", "--message-format=json-render-diagnostics", *args],
        env={**os.environ, **env},
        text=True,
    )
    return {
        m["target"]["name"]: m["filenames"][0]
        for m in map(json.loads, lines.splitlines())
        if m["reason"] == "compiler-artifact"
    }


def prepare(tmp):
    tmp.mkdir(parents=True, exist_ok=True)
    exe = tmp / "profiles"
    native = build("-p", "spliff-apps", "--example", "paper_profiles")
    shutil.copy2(native["paper_profiles"], exe)
    if not args.native_only:
        wasm = build(
            "-p",
            "spliff-verify",
            "--no-default-features",
            "--target",
            "wasm32-unknown-unknown",
            "--example",
            "wasm_verify",
            CARGO_PROFILE_RELEASE_LTO="fat",
            RUSTFLAGS="-C target-feature=+simd128 -C opt-level=3 -C lto=fat -C embed-bitcode=yes -C strip=symbols",
        )
        shutil.copyfile(wasm["wasm_verify"], tmp / "verify.wasm")


def launch_affinity():
    # Linux reports the calling thread's mask in compact CPU-list notation.
    # The child inherits this mask at exec, even when run.py did not set it.
    if sys.platform == "linux":
        for line in Path("/proc/thread-self/status").read_text().splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return line.split(":", 1)[1].strip()
        raise RuntimeError("missing CPU affinity in /proc/thread-self/status")
    return "unavailable"


def run(tmp):
    def load():
        subprocess.run(["uptime"], check=True, stdout=sys.stderr)
        return f"{os.getloadavg()[0]:.2f}"

    affinity = launch_affinity()
    native_load = load()
    native = subprocess.check_output(
        [tmp / "profiles", tmp, args.privacy, *(["reuse"] if args.reuse else [])], text=True
    )
    if launch_affinity() != affinity:
        raise RuntimeError("CPU affinity changed between driver launches")
    wasm_load = load()
    wasm_run = subprocess.check_output(["node", base / "profiles.mjs", tmp, tmp / "verify.wasm"], text=True)
    digest = lambda f: hashlib.sha256((tmp / f).read_bytes()).hexdigest()
    query = "JSON.stringify([process.version, require('node:os').cpus()[0].model])"
    node, cpu = json.loads(subprocess.check_output(["node", "-p", query]))
    if not cpu.strip():
        raise RuntimeError("missing CPU model")
    out = csv.writer(sys.stdout, lineterminator="\n")
    for left, right in zip(csv.reader(native.splitlines()), csv.reader(wasm_run.splitlines()), strict=True):
        if left[:2] != right[:2]:
            raise ValueError("different profiles or receipt lengths")
        extra = (
            ["native_load1", "wasm_load1", "node", "proof_sha256", "wasm_sha256"]
            if left[0] == "profile"
            else [native_load, wasm_load, node, digest(left[0] + ".bin"), digest("verify.wasm")]
        )
        host = ["cpu_model", "launch_affinity"] if left[0] == "profile" else [cpu.strip(), affinity]
        out.writerow(left + right[2:] + extra + host)


if args.prepare:
    prepare(args.prepare.resolve())
elif args.run:
    run(args.run.resolve())
else:
    with tempfile.TemporaryDirectory() as tmp:
        prepare(Path(tmp))
        run(Path(tmp))
