"""Stage the shared compact protocol and CUDA backend in an empty build tree.

The Linux implementation uses POSIX APIs and OpenSSL and embeds a Vulkan
driver in the executable. Keep the protocol sources single-sourced. Adapt
only the build copies, rejecting changed anchors instead of silently drifting.
"""
import argparse
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

here = Path(__file__).resolve().parent
prover = here.parents[1]
linux = prover / "linux-avx512-vulkan-xdna2"
blake = prover.parent / "third_party/blake3"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    return text.replace(old, new)


def section(text, start, stop, new):
    a = text.index(start)
    b = text.index(stop, a)
    return replace(text, text[a:b], new)


def stage(root):
    root.mkdir(exist_ok=False)
    (root / "build").mkdir()
    subprocess.run([sys.executable, "-B", linux / "generate_cdt.py", root / "build/cdt.bin"], check=True)
    for name in ("blake3.c", "blake3.h", "blake3_dispatch.c", "blake3_impl.h", "blake3_neon.c",
                 "blake3_portable.c", "blake3_avx2_x86-64_unix.S", "blake3_sse41_x86-64_unix.S"):
        shutil.copy(blake / name, root)
    shutil.copy(prover / "wire_domains.h", root)
    shutil.copy(linux / "compact.sha256", root)
    for f in here.iterdir():
        if f.suffix in (".c", ".cu", ".cuh", ".hpp", ".cpp", ".S", ".cmd", ".sh", ".ps1"):
            shutil.copy(f, root)
    src = linux / "src"
    for name in ("zen", "ntt", "passes", "field", "circuit", "cone", "round", "reduction",
                 "partial", "ring", "gaussian", "contract", "cascade", "adjoint", "bridge", "target"):
        shutil.copy(src / (name + ".hpp"), root)
    circuit = (src / "circuit.hpp").read_text()
    circuit = replace(circuit, "vector<u8> records;", "PublicRecords records;")
    circuit = replace(circuit, "return b ? ~0ull : 0;", "return b ? X(~0ull) : X(0);")
    (root / "circuit.hpp").write_text('#include "common.hpp"\n#include "verify_fast.hpp"\n' + circuit)
    # The public DAG and the projection are independent. The verifier
    # can evaluate the former during the parallel projection. The prover
    # still requires it before constructing the pair table.
    adj = (src / "adjoint.hpp").read_text()
    adj = replace(adj, "    par(ceildiv(dag.n, 2048), [&](int tile) {", """    auto init = [&](int tile) {""")
    adj = replace(adj, "    });\n    code += dag.n;", """    };
#if defined(_WIN32) && defined(__AVX2__)
    for (int j = 0; j < ceildiv(dag.n, 2048); ++j) init(j);
#else
    par(ceildiv(dag.n, 2048), init);
#endif
    code += dag.n;""")
    # Both Windows binaries link the same packed reverse program.
    adj = replace(adj, "#ifdef VERIFIER_ONLY", "#if defined(VERIFIER_ONLY) || defined(_WIN32)")
    adj = replace(adj, "namespace pcs {", """namespace pcs {
#if defined(_WIN32) && !defined(VERIFIER_ONLY)
extern "C" const u64 public_parameters[];
#endif""")
    (root / "adjoint.hpp").write_text(adj)
    bridge = (src / "bridge.hpp").read_text()
    bridge = replace(bridge, "        auto a = adjoint(dag, s, r, lo, factor, out);", """#if defined(_WIN32) && defined(__AVX2__) && defined(VERIFIER_ONLY)
        vector<F> a;
#else
        auto a = adjoint(dag, s, r, lo, factor, out);
#endif""")
    bridge = replace(bridge, " - io(a, out, lane) +", " +")
    bridge = replace(bridge, "        Carry carry = outer.fold", """        rhs = rhs - io(a, out, lane);
        Carry carry = outer.fold""")
    bridge = replace(bridge, '#include "adjoint.hpp"', '#include "adjoint.hpp"\n#include "project_at.hpp"')
    bridge = replace(bridge, "Eval pulled = projectAt(proj, wj, lin.point);", """#if defined(_WIN32) && defined(__AVX2__) && defined(VERIFIER_ONLY)
            Eval pulled = projectAVX(proj, wj, lin.point, [&] {
                a = adjoint(dag, s, r, lo, factor, out);
            });
#elif defined(__AVX2__)
            Eval pulled = projectAVX(proj, wj, lin.point);
#else
            Eval pulled = projectAt(proj, wj, lin.point);
#endif""")
    bridge = replace(bridge, "        vector<F> part(K);", """#if defined(__AVX2__)
        PublicLookup lookup(lut);
#endif
        vector<F> part(K);""")
    bridge = section(bridge, "                F x = a[1];", "                acc = acc + lane[l] * x;", """#if defined(__AVX2__)
                F x = a[1] + lookup.value(p);
#else
                F x = a[1];
                for (int j = 0; j < 32; ++j)
                    x = x + lut[j * 256 + p[j]];
#endif
""")
    (root / "bridge.hpp").write_text(bridge)
    contract = (src / "contract.hpp").read_text()
    contract = replace(contract, "struct Point {", '#include "short_dot.hpp"\nstruct Point {')
    contract = replace(contract, "        vector<F> wc;", "        RingDot imageDot(dual);\n        vector<F> wc;")
    contract = contract.replace("ShortDot::apply(dual, ", "imageDot(")
    contract = replace(contract, "        vector<array<F, 3>> pre(m);", """        RingDot dots[]{RingDot(cy[0].data()),RingDot(cy[1].data()),RingDot(cy[2].data())};
        vector<array<F, 3>> pre(m);""")
    contract = replace(contract, "ShortDot::apply(cy[i].data(), prev.c[j])", "dots[i](prev.c[j])")
    # The verifier splits D*planes weights at D-word boundaries.
    # For a fixed slice only the coefficients in the corresponding
    # floor-divided interval can be nonzero, even across a partial row.
    contract = replace(contract, """                for (int j = 0; j < D; j++) {
                    F t = low[l][j]""", """                for (int j = l * D / planes; j < ceildiv((l + 1) * D, planes); ++j) {
                    F t = low[l][j]""")
    contract = replace(contract, "        F dual[D] = {};", """        F dual[D] = {}, digitWeight[width];""")
    contract = replace(contract, """            for (int k = 0; k < D; k++) {
                auto v = z * w[j / D * D + (j + k) % D];""", """            digitWeight[j] = z;
        }
        par(D, [&](int k) {
            for (int j = 0; j < width; ++j) {
                auto v = digitWeight[j] * w[j / D * D + (j + k) % D];""")
    contract = replace(contract, "        }\n        RingDot imageDot", "        });\n        RingDot imageDot")
    contract = replace(contract, """        for (int i = 0; i < 3; i++)
            for (int k = 0; k < D; k++)
                for (int j = 0; j < D; ++j) {
                    auto v = low[i][j] * y[(k + j) % D];
                    cy[i][k] = k + j < D ? cy[i][k] + v : cy[i][k] - v;
                }""", """        par(3 * D, [&](int task) {
            int i = task / D, k = task % D;
            F sum{};
            for (int j = i * D / 3; j < ceildiv((i + 1) * D, 3); ++j) {
                auto v = low[i][j] * y[(k + j) % D];
                sum = k + j < D ? sum + v : sum - v;
            }
            cy[i][k] = sum;
        });""")
    contract = replace(contract, "scale * dot(low[i].data(), prev.coeff[j].data(), D);",
                       """scale * dot(low[i].data() + i * D / 3,
                                            prev.coeff[j].data() + i * D / 3,
                                            ceildiv((i + 1) * D, 3) - i * D / 3);""")
    (root / "contract.hpp").write_text(contract)
    passes = (src / "passes.hpp").read_text()
    passes = replace(passes, "    Shared<u32> raw{R * H / 16};", """#if defined(VERIFIER_ONLY) && defined(__AVX2__)
    Shared<u32> raw{0};
    Hash key{"spliff/private/bin1"};
    void expand(const Hash &seed) { key = seed; }
#else
    Shared<u32> raw{R * H / 16};""")
    passes = replace(passes, "seed.expand(raw.p, raw.size()); }", "seed.expand(raw.p, raw.size()); }\n#endif")
    (root / "passes.hpp").write_text(passes)
    constants = circuit[circuit.index("constexpr u32 RC"):circuit.index("static auto schedule")]
    program = circuit[circuit.index("template <class B> void circuit"):circuit.index("template <class U> static void traceWords")]
    program = replace(program, "void circuit", "__device__ void circuit")
    program = replace(program, "std::copy_n(t, 16, w);", "for(int k=0;k<16;k++) w[k]=t[k];")
    (root / "trace.inc").write_text(constants.replace("constexpr", "__constant__") + program.removesuffix("#ifdef ARITY\n"))
    common = (src / "common.hpp").read_text()
    for header in ("immintrin.h", "sched.h", "sys/file.h", "unistd.h", "openssl/rand.h", "openssl/sha.h"):
        common = replace(common, f"#include <{header}>\n", "")
    common = common.replace("../../../third_party/blake3/", "").replace("../../../prover/", "")
    common = section(common, "static void stamp()", "constexpr u32 P", "static void stamp() {}\n")
    common = replace(common, "CHECK(!posix_memalign((void **)&p, 64, size()))",
                     "{ p = (U *)alignedBuffer(size()); CHECK(p); }")
    common = replace(common, "if(owned)free(p)", "if(owned)releaseBuffer(p)")
    common = replace(common, "template <class F> void par", """#include "worker.hpp"
#if !defined(_WIN32) || !defined(VERIFIER_ONLY)
template <class F> void par""")
    common = replace(common, "static unsigned rev8", "#endif\nstatic unsigned rev8")
    (root / "common.hpp").write_text(
        '#include "portable.hpp"\n#ifdef __x86_64__\n#include <immintrin.h>\n#endif\n' + common)
    opening = replace((src / "opening.hpp").read_text(), "#include <openssl/bn.h>", "")
    opening = section(opening, "        using Big =", "        coins.next().get(&coin",
                      """        auto factors = (const u8 *)(cuts.data() + magnitudeCount);
        u128 threshold = acceptanceThreshold(x, factors), coin;
""")
    # Split each CDT draw across disjoint, byte-identical XOF ranges.
    opening = section(opening, "        h.get(u.data()", "            size_t bucket", """        vector<u8> sign(Responses);
        constexpr int chunk = 512;
        par((Responses + chunk - 1) / chunk, [&](int job) {
            int start = job * chunk, count = std::min(chunk, Responses - start);
            h.get(u.data() + start, count * 16, start * 16);
            h.get(sign.data() + start, count, u.size() * 16 + start);
            for (int i = start; i < start + count; i++) {
""")
    start = opening.index("            size_t bucket")
    stop = opening.index("        }\n    }\n};", start)
    body = opening[start:stop]
    opening = replace(opening, body + "        }", textwrap.indent(body, "    ") + "            }\n        });")
    (root / "opening.hpp").write_text(opening)
    params = replace((src / "parameters.cpp").read_text(), "int main() {", """int main() {
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif""")
    (root / "parameters.cpp").write_text(params)
    # Win64 calls the repository's System V AVX2 implementation via Clang's ABI adapter.
    impl = replace((root / "blake3_impl.h").read_text(), "void blake3_hash_many_avx2(",
                   "#ifdef _WIN32\n__attribute__((sysv_abi))\n#endif\nvoid blake3_hash_many_avx2(")
    for name in ("compress_xof", "compress_in_place", "hash_many"):
        symbol = f"void blake3_{name}_sse41("
        impl = replace(impl, symbol, "#ifdef _WIN32\n__attribute__((sysv_abi))\n#endif\n" + symbol)
    (root / "blake3_impl.h").write_text(impl)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
