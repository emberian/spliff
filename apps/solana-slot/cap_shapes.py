"""Round-trip two terminal layouts in isolation from the ledger protocol."""
from pathlib import Path
import os
import subprocess
import tempfile


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old}")
    return text.replace(old, new)


def main():
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    build = here / "build"
    b3 = root / "third_party/blake3"
    src = (build / "compact36.hpp").read_text()
    # For a single challenge the individual operator bound is already
    # the row bound. Leave the production sampler and profiles untouched.
    single = replace(src, "constexpr u64 row_op(int m) {",
                     "constexpr u64 row_op(int m) {\n    if (m == 1) return ColumnOp;")
    single = replace(single, "cols[] = {32, 12, 8, 6, 3}", "cols[] = {32, 12, 8, 6, 1}")
    single = replace(single, "planes[] = {3, 2, 2, 2, 0}", "planes[] = {3, 2, 2, 3, 0}")
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        files = ["blake3", "blake3_dispatch", "blake3_portable"]
        subprocess.run([os.getenv("CC", "cc"), "-O3", "-DBLAKE3_USE_NEON=0", "-c",
                        *(b3 / (f + ".c") for f in files)], cwd=tmp, check=True)
        for header in (src, single):
            Path(tmp, "compact36.hpp").write_text(header)
            subprocess.run([os.getenv("CXX", "c++"), "-O3", "-std=c++20", "-mcpu=native",
                            "-I.", "-I", root / "prover/libspliff/include",
                            here / "cap_shapes.cpp", *(f + ".o" for f in files),
                            "-o", "leaf_check"], cwd=tmp, check=True)
            subprocess.run(["./leaf_check"], cwd=tmp, check=True)


if __name__ == "__main__":
    main()
