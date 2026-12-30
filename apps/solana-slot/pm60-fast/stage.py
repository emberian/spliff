"""Assemble an out-of-tree CUDA prover or standalone Rust/C++ verifier."""
from pathlib import Path
import shutil
import subprocess
import sys

here = Path(__file__).resolve().parent
app = here.parent
repo = app.parents[1]
core = repo / "prover/pm60-zero-bridge"
dst = Path(sys.argv[2]).resolve()
assert repo != dst and repo not in dst.parents
dst.mkdir(parents=True, exist_ok=True)


def copy(base, *names):
    for name in names:
        shutil.copyfile(base / name, dst / name)


def between(text, start, end):
    i = text.index(start)
    return text[i:text.index(end, i)]


copy(core, "field.h")
copy(here, "common.h", "rice.hpp")
for p in (repo / "third_party/blake3").iterdir():
    if p.suffix in (".c", ".h", ".S"):
        copy(p.parent, p.name)
copy(here, "statement.hpp")
if sys.argv[1] in ("cuda","linux"):
    copy(here, "build.cmd", "locked.ps1", "main.cpp", "response.hpp", "panels.cu", "logup.cuh")
    copy(here, "gaussian.hpp", "field.cuh")
    # Only the arithmetic and C++ utilities are shared. The transcript
    # domain matches the slot reader's key expansion.
    base = (core / "base.hpp").read_text()
    assert base.count("SPLIFF-PM60/v1/") == 1
    (dst / "base.hpp").write_text(base.replace("SPLIFF-PM60/v1/", "SPLIFF-PM60/f1/"))
    if sys.argv[1] == "cuda":
        # The vendored assembly uses the System V ABI on both hosts.
        impl = dst / "blake3_impl.h"
        text = impl.read_text()
        for fn in ("hash_many_avx2", "hash_many_sse41", "compress_xof_sse41", "compress_in_place_sse41"):
            signature = "void blake3_" + fn + "("
            assert text.count(signature) == 1
            text = text.replace(signature, "__attribute__((sysv_abi)) " + signature)
        impl.write_text(text)
    else:
        copy(here, "bench.py", "build_linux.sh", "run_linux.sh")
        copy(repo / "scripts", "locked.py")
    metal = (app / "kernels.metal").read_text()
    tables = between(metal, "constant uint sha_k", "inline uint rot_r")
    (dst / "constants.cuh").write_text(tables.replace("constant uint", "__device__ __constant__ W")
                                       .replace("constant uchar", "__device__ __constant__ Byte"))
    tiles = (repo / "prover/cuda-tensorcore/ampere/binary_tiles.cuh").read_text()
    assert tiles.count("row = blockIdx.x * 128") == 1
    (dst / "binary_tiles.cuh").write_text(tiles.replace("row = blockIdx.x * 128", "row = (blockIdx.x % 2) * 128"))
    with (dst / "cdt.inc").open("wb") as f:
        subprocess.run([sys.executable, here / "cdt.py"], stdout=f, check=True)
elif sys.argv[1] == "reader":
    copy(app, "epoch.rs", "epoch-1117.bin", "Cargo.lock")
    wire = (app / "wire.rs").read_text()
    # Keep the same slot leader, header and authenticated marker layout.
    wire = wire.split("#[repr(C)]")[0]
    wire = wire.replace(between(wire, "// Hard parser bound", "pub use crate::epoch"), "")
    wire = wire.replace(between(wire, "pub fn binding(", "// Borrow only"), "")
    (dst / "wire.rs").write_text("#![allow(dead_code)]\n" + wire)
    copy(here, "reader.cpp", "keygen.cpp", "test.cpp")
    copy(here, "Cargo.toml", "key.S", "verify.py")
    copy(repo / "scripts", "test_proof_tampering.py")
    build = (app / "build.rs").read_text().split("// Embed public CRS")[0]
    (dst / "build.rs").write_text(build + (here / "build_reader.rs").read_text())
    # Reuse the complete v10 ledger, BLS and bank checks. The raw marker
    # parser and the epoch-table generator are kept in only one place.
    verifier = (app / "verify.rs").read_text()
    reader = verifier.split('unsafe extern "C"')[0]
    reader += (here / "reader.rs").read_text()
    stack = between(verifier, "    let header = h;", "    check(wire::valid_size(")
    stack = stack.replace('wire::MAGIC, "expected SLDGR v10"', 'b"SLPM60A1", "expected SLPM60A1"')
    stack = stack.replace("let shreds =", "let _shreds =")
    stack = stack.replace(between(stack, "    // Separate", "    fn record"), "")
    assert "SLPM60A1" in stack
    (dst / "verify.rs").write_text(reader.replace("    // LEDGER", stack))
else:
    sys.exit("stage.py cuda|linux|reader DIRECTORY")
