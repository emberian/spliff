"""Print paired verifier measurements. Run from the repository root."""

from pathlib import Path
import argparse
import csv
import json
import sys
import os
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--privacy", choices=("structural", "constant-time"), default="structural")
args = parser.parse_args()
base = Path(__file__).resolve().parent
os.chdir(base.parents[1])
os.environ.pop("CARGO_ENCODED_RUSTFLAGS", None)
os.environ.update(RAYON_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")


def build(*args, **env):
    lines = subprocess.check_output(
        ["cargo", "build", "--release", "--message-format=json-render-diagnostics", *args],
        env={**os.environ, **env},
        text=True,
    )
    return {
        m["target"]["name"]: m["filenames"][0]
        for m in map(json.loads, lines.splitlines())
        if m["reason"] == "compiler-artifact"
    }


libs = build("-p", "spliff-apps", "-p", "spliff-cpu", "--lib")
flags = []
for name in ("spliff_core", "spliff_prover", "spliff_cpu", "spliff_verify", "spliff_apps"):
    flags.extend(["--extern", name + "=" + libs[name]])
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
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "profiles"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-C",
            "panic=abort",
            "-C",
            "lto=thin",
            "-L",
            "dependency=" + str(Path(libs["spliff_core"]).parent),
            *flags,
            base / "profiles.rs",
            "-o",
            exe,
        ],
        check=True,
    )
    native = subprocess.check_output([exe, tmp, args.privacy], text=True)
    wasm_run = subprocess.check_output(["node", base / "profiles.mjs", tmp, wasm["wasm_verify"]], text=True)
    out = csv.writer(sys.stdout, lineterminator="\n")
    for left, right in zip(csv.reader(native.splitlines()), csv.reader(wasm_run.splitlines()), strict=True):
        if left[:2] != right[:2]:
            raise ValueError("different profiles or receipt lengths")
        out.writerow(left + right[2:])
