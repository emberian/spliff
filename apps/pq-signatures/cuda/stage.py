"""Assemble the PQ application over the checkout's pinned Ampere protocol."""
import argparse
import importlib.util
import shutil
import subprocess
import tarfile
import tempfile
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
amp = root / "prover/cuda-tensorcore/ampere"
sys.dont_write_bytecode = True
sys.path.insert(0, str(amp))
spec = importlib.util.spec_from_file_location("amp_stage", amp / "stage.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
edit, section = base.replace, base.section


def router(out):
    # The frontend only needs the boolean primitives and signature constructors.
    ops = (here.parent / "opt_dag.hpp").read_text()
    ops = ops[ops.index("template <class Derived>"):ops.index("    template <class X>\n    array<X, 32> rotr32")]
    ops = section(ops, "    template <class X>\n    array<X, 3> skip7", "    template <class X> void assertEq", "")
    ops = edit(ops, "return disjOr(band(sel, t_val), band(neg(sel), f_val));",
               "X a = band(sel, t_val); return disjOr(a, band(neg(sel), f_val));")
    ops += """
    template<class S, class M> S sha256Compress(const S &s, const M &m, int n) {
        return self().macroSha256(s, m, n);
    }
    template<class S, class M, class W> S blake3Compress(const S &s, const M &m, const W &len,
                                                        const W &flags, int n) {
        return self().macroBlake3(s, m, len, flags, n);
    }
};
"""
    src = (here.parent / "pq_circuits.hpp").read_text()
    src = src[src.index("namespace pq_circuits {"):src.index("static inline CompiledDag buildSlh")]
    src = section(src, "static inline CompiledDag buildLean", "struct SlhCircuitLayout", "")
    # Separate incoming/outgoing blocks replace alternating Manchester ports.
    # No prover-selected link flags or private digit hints remain.
    for length, end in [("128", "    // 3. Remaining private witness inputs"),
                        ("LB", "    // 3. Remaining private witness inputs")]:
        src = section(src, "    // 2. Pinned front Manchester", end, f"""
    vector<X> link_in({length}), link_out({length});
    for (auto &x : link_in) x = ir.privBit();
    for (auto &x : link_out) x = ir.privBit();
""")
    src = section(src, "    B16 link_in;", "    array<W, 8> sha_iv_p", "")
    src = section(src, "    vector<X> link_in(LB);", "    B16 in_root;", "")
    src = section(src, "    array<array<X, 2>, 58> d_sel;", "    vector<B16> y_chains", "")
    src = section(src, "    for (int i = 0; i < 58; i++) {\n        ir.assertEq(d_sel", "    vector<vector<X>> terms;", """
    array<array<X, 2>, 58> d_sel;
    for (int i = 0; i < 58; ++i) d_sel[i] = {D[2*i], D[2*i+1]};
""")
    src = section(src, "    vector<array<X, 4>> wots_dsel(35);", "    vector<B16> wots_sig", "")
    src = section(src, "    for (int i = 0; i < 35; i++)\n        for (int b = 0; b < 4; b++)\n            ir.assertZero(",
                  "    array<array<X, 15>", "    const auto &wots_dsel = calc_digits;\n")
    src = section(src, "        X out_slot = ir.mux(col_is_odd, r_odd_raw[b]", "        ir.assertZero(ir.band(is_last_seg",
                  "        ir.bindLink(link_out[b], V[b]);\n")
    src = section(src, "        X out_slot = ir.mux(col_is_odd, r_odd_raw[i]", "    }\n    for (int b = 0; b < 128; b++)",
                  "        ir.bindLink(link_out[i], calc_link_out[i]);\n")
    native = (here.parent / "pq_crypto_native.hpp").read_text()
    code = "#pragma once\n#include <span>\nnamespace pq_native {\n"
    for start, stop in [("constexpr u32 SHA256_IV", "constexpr u32 SHA256_K"),
                        ("constexpr u32 BLAKE3_IV", "constexpr u8 BLAKE3_SCHED"),
                        ("constexpr int LX_T", "constexpr int LX_H"),
                        ("using Context =", "static inline void hmac_sha256_native")]:
        code += native[native.index(start):native.index(stop)]
    code += native[native.index("enum SlhAdrsType"):native.index("// FIPS 205 §11.2")]
    code += "\n".join(line for line in native.splitlines() if line.startswith("constexpr ") and "SLH_" in line)
    (out/"router.hpp").write_text(code + "\n}\n" + ops + src + "\n}\n")


def compression(out):
    # Use the same ordered adders in host adjoint and device trace. Expose
    # chaining value, whole block, length and flags as dynamic router ports.
    for name in ("circuit.hpp", "trace.inc"):
        path = out/name
        s = path.read_text()
        s = section(s, "    bool sim = kind == SIMON;", "    using W = array<X, 32>;", """
    constexpr bool oldSHA = false;
    using X = typename B::X;
""")
        s = section(s, "    W w[64];\n#ifdef ARITY", "    if (kind == BLAKE)", """
    W w[64];
    constexpr int inputBits = 832;
    for (int i = 0; i < 768; ++i)
        (i < 256 ? iv[i/32] : w[i/32-8])[i%32] = q.input(i, false);
""")
        s = edit(s, "s[8 + i][j] = q.bit((init[i] >> j) & 1);",
                 "s[8 + i][j] = i < 6 ? q.bit((init[i] >> j) & 1) : q.input(768 + (i-6)*32+j, false);")
        s = edit(s, "18944 - 768 + inputBits", "18176")
        s = edit(s, "(oldSHA ? 29696 : 27648) - 768 + inputBits", "26880")
        if name == "circuit.hpp":
            if '#include "workloads.hpp"' in s:
                s = edit(s, '#include "workloads.hpp"', '#include "shape.hpp"')
            else:
                s = section(s, 'struct Shape {', '// Two backends', '#include "shape.hpp"\n')
        path.write_text(s)


def control(out):
    # The control build commits to an invalid batch and must still reach
    # the end of the protocol. Its copies of two equations, which the
    # verifier tests again from the proof alone, are therefore left out.
    for name, line in [("gpu_cuda.hpp", '        require(t == expected, "aux check");'),
                       ("q36/cascade.hpp", '                    require(bankTarget == check, "mask bank split");')]:
        p = out/name
        p.write_text(edit(p.read_text(), line, f"#ifndef PQ_NEGATIVE_CONTROL\n{line}\n#endif"))


def stage(out):
    # Only the generic core is needed. Skip standalone hash fixture generation.
    with tempfile.TemporaryDirectory() as tmp:
        tree = "712942510185d28a7ab82c762392022d44cd6e79:prover/linux-avx512-vulkan-xdna2"
        archive = Path(tmp)/"source.tar"
        subprocess.run(["git", "-C", root, "archive", "-o", archive, tree,
                        "generate_cdt.py", "src"], check=True)
        with tarfile.open(archive) as files:
            files.extractall(tmp, filter="data")
        base.stage_sources(out, Path(tmp))
    base.accelerate_lifts(out)
    base.specialize(out)
    p = out/"cone.hpp"
    src = p.read_text().split('#include "lean_cone.hpp"')[0]
    p.write_text(src.replace("d.work.key ? d.work.key : ", ""))
    p = out/"q36/ring.hpp"
    p.write_text(p.read_text().replace("size_t off = digestWords;", "size_t off = 0;")
                 .replace("size_t off = 16;", "size_t off = 0;"))
    p = out/"parameters.cpp"
    src = p.read_text()
    src = src[:src.index("#endif", src.index("int main()"))+6] + "\n" + src[src.index("    for (int step = 0;"):]
    p.write_text(src[:src.index("    // Store the public transpose")] + "    CHECK(!fflush(stdout));\n}\n")
    for path in here.iterdir():
        if path.suffix in (".hpp", ".cpp", ".cuh", ".inc", ".sh", ".cmd", ".ps1") or path.name == "measure.py":
            shutil.copy(path, out)
    shutil.copy(here.parent / "pq_crypto_native.hpp", out)
    shutil.copy(here.parent / "flat-pm60/openssl.c", out)
    shutil.copy(root / "apps/rv64im-zkvm/cuda/with_lock.ps1", out)
    router(out)
    compression(out)
    import bridge
    bridge.adapt(out, edit, section)
    import device
    device.adapt(out, edit, section)
    control(out)
    shutil.copy(here / "dispatch.c", out)
    p = out/"common.hpp"
    p.write_text(edit(p.read_text(), "K==256 || K==1024", "K==512 || K==1024"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
