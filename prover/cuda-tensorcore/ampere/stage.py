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
import tarfile
import tempfile
import compact36
import lean_cones
from pathlib import Path

here = Path(__file__).resolve().parent
prover = here.parents[1]
blake = prover.parent / "third_party/blake3"


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one occurrence of {old!r}")
    return text.replace(old, new)


def section(text, start, stop, new):
    a = text.index(start)
    b = text.index(stop, a)
    return replace(text, text[a:b], new)


def accelerate_lifts(root):
    # Only offload the two dense integer contractions. Leave the exact
    # division, signed digits, carry checks and verifier in the shared code.
    hdr = root / "q36/ring.hpp"
    hdr.write_text(replace(hdr.read_text(), "struct Device {", """struct Device {
    virtual vector<i64> qSum(int step, const vector<Ring> &c) = 0;
    virtual vector<i64> liftParts(const KeyMap &, const vector<i64> &) = 0;
    virtual vector<F> liftTranspose(const KeyMap &, const vector<F> &) = 0;"""))
    hdr = root / "q36/lift.hpp"
    s = replace(hdr.read_text(), "const vector<i64> &sum, Table &v)", "const vector<i64> &sum, Table &v, Device *gpu)")
    s = replace(s, "    par(cols / D, [&](int poly) {", """    auto parts = gpu ? gpu->liftParts(key,z) : vector<i64>{};
    par(cols / D, [&](int poly) {""")
    s = replace(s, "        for (int t = 0; t < key.n / D; ++t) {", """        if (gpu) {
            for (int h = 0; h < limbs; ++h) {
                auto src = parts.data() + h * 2 * cols + poly * D;
                std::copy_n(src,D,lo[h]);
                std::copy_n(src+cols,D,hi[h]);
            }
        } else for (int t = 0; t < key.n / D; ++t) {""")
    s = replace(s, "inline vector<F> transpose(", (here / "lift_transpose.inc").read_text() +
                "inline vector<F> transpose(")
    s = replace(s, "} // namespace pcs", "#endif\n} // namespace pcs")
    hdr.write_text(s)
    hdr = root / "q36/cascade.hpp"
    s = replace(hdr.read_text(), "            vector<i64> out(width);", """            if (engine.device)
                return engine.device->qSum(step, c);
            vector<i64> out(width);""")
    s = replace(s, "combinedImages(step, c), z);", "combinedImages(step, c), z, engine.device);")
    s = replace(s, "auto a = transpose(key, w);", "auto a = engine.device ? engine.device->liftTranspose(key,w) : transpose(key, w);")
    hdr.write_text(s)


def specialize(root):
    compact36.stage(root / "compact36.hpp")
    opening = root / "opening.hpp"
    s = replace(opening.read_text(), "spliff/private/b4-q36/v5", "spliff/private/b4-q36/r36-cap/v2")
    opening.write_text(s)
    hdr = root / "q36/ring.hpp"
    s = replace(hdr.read_text(), "struct Device {", """struct Device {
    virtual u64 prefix(int off, Table &v) = 0;""")
    hdr.write_text(s)
    hdr = root / "q36/cascade.hpp"
    s = replace(hdr.read_text(), "    Terminal term;", """    Terminal term;
    compact36::Opening cap;""")
    s = replace(s, '        Table vals;', """        if (t.prove) cap.coins.seed.put(coins->next().digest());
        Table vals;""")
    s = section(s, '        if (tape.prove) {\n            // The bank', '        return off;',
                textwrap.indent((here / "cap_bind.inc").read_text(), " " * 8))
    # The cap checks the full public final equation. Earlier layers
    # retain the factored Point verifier and the CUDA sumcheck.
    s = replace(s, '        if (!tape.prove)\n            return;\n        int planes',
                '        if (!tape.prove && step != last)\n            return;\n        int planes')
    s = replace(s, '        vector<F> tmp(engine.device ?', '        bool useGPU = engine.device && step != last;\n        vector<F> tmp(useGPU ?')
    s = replace(s, 'auto weights = engine.device ?', 'auto weights = useGPU ?')
    s = replace(s, '        if (engine.device) {\n            vector<int> counts;', '        if (useGPU) {\n            vector<int> counts;')
    call = '            equations(step, prev, step == 1 ? alpha : nullptr, blocks);'
    s = replace(s, call, textwrap.indent((here / "cap_finish.inc").read_text(), " " * 12) + call)
    hdr.write_text('#include "compact36.hpp"\n' + s)
    common = root / "common.hpp"
    common.write_text('#define CUDA_R36_CAP 1\n' + common.read_text())


def stage(root, shared):
    # v5 is a wire dependency, including the per-arity reverse programs
    # and known-answer vectors. Later Linux profiles change these APIs.
    with tempfile.TemporaryDirectory() as d:
        base = Path(d)
        tree = "712942510185d28a7ab82c762392022d44cd6e79:prover/linux-avx512-vulkan-xdna2"
        archive = base / "source.tar"
        subprocess.run(["git", "-C", prover.parent, "archive", "-o", archive, tree,
                        "generate_cdt.py", "q36.sha256", "src"], check=True)
        with tarfile.open(archive) as files:
            files.extractall(base, filter="data")
        stage_sources(root, base)
        lean_cones.emit(root)
        if shared:
            shutil.copy(base / "q36.sha256", root / "vectors.sha256")
    accelerate_lifts(root)
    if not shared:
        specialize(root)
        shutil.copy(here / "cap.sha256", root / "vectors.sha256")
        shutil.copy(here / "lean.sha256", root)


def stage_sources(root, linux):
    root.mkdir(exist_ok=False)
    (root / "build").mkdir()
    subprocess.run([sys.executable, "-B", linux / "generate_cdt.py", "--q36", root / "build/cdt.bin"], check=True)
    for name in ("blake3.c", "blake3.h", "blake3_dispatch.c", "blake3_impl.h", "blake3_neon.c",
                 "blake3_portable.c", "blake3_avx2_x86-64_unix.S", "blake3_sse41_x86-64_unix.S"):
        shutil.copy(blake / name, root)
    shutil.copy(prover / "wire_domains.h", root)

    for f in here.iterdir():
        if f.suffix in (".c", ".cu", ".cuh", ".hpp", ".cpp", ".S", ".cmd", ".sh", ".ps1"):
            shutil.copy(f, root)
    src = linux / "src"
    for name in ("zen", "ntt", "passes", "field", "circuit", "cone", "round", "reduction",
                 "partial", "ring", "gaussian", "contract", "cascade", "adjoint", "bridge", "target"):
        shutil.copy(src / (name + ".hpp"), root)
    shutil.copytree(src / "q36", root / "q36")
    cuda = prover.parent / "apps/rv64im-zkvm/cuda"
    for name in ("divide.hpp", "with_lock.ps1"):
        shutil.copy(cuda / name, root)
    circuit = (src / "circuit.hpp").read_text()
    circuit = section(circuit, "struct Shape {", "// Two backends", '#include "workloads.hpp"\n')
    circuit = replace(circuit, "return b ? ~0ull : 0;", "return b ? X(~0ull) : X(0);")
    (root / "circuit.hpp").write_text('#include "common.hpp"\n#include "verify_fast.hpp"\n' + circuit)
    cone = root / "cone.hpp"
    s = replace(cone.read_text(), "string name = d.sim", "string name = d.work.key ? d.work.key : d.sim")
    cone.write_text(s + '\n#include "lean_cone.hpp"\n')
    ring = root / "q36/ring.hpp"
    ring.write_text(replace(ring.read_text(), "size_t off = 16;", "size_t off = digestWords;"))
    adj = root / "adjoint.hpp"
    s = replace(adj.read_text(), "public_parameters + 16", "public_parameters + digestWords")
    s = replace(s, "scale <= -2 ?", "(scale == 2 || scale <= -2) ?")
    adj.write_text(s)
    # Keep the v5 verifier's reverse program and arithmetic. Use the
    # same worker team for projection and reverse traversal on Windows.
    bridge = (src / "bridge.hpp").read_text()
    bridge = replace(bridge, '#include "adjoint.hpp"', '#include "adjoint.hpp"\n#include "project_at.hpp"')
    bridge = replace(bridge, "            Eval pulled = projectAt(proj, wj, [&] { reverse(a); }, lin.point);",
                     """#if defined(__AVX2__)
            Eval pulled = projectAVX(proj, wj, lin.point, [&] { reverse(a); });
#else
            Eval pulled = projectAt(proj, wj, [&] { reverse(a); }, lin.point);
#endif""")
    bridge = replace(bridge, "        col.resize(cols);", """        // Batch the fixed V8 pins with independent port weights. Only
        // W and the affine constant change, so this commutes with reversal.
        for (int j = 0; j < s.fixedBits(); ++j) {
            F w = sm.field();
            int id = dag.wbase + s.fixedSlot(j);
            a[id] = a[id] + w;
            if (s.fixedValue(j))
                a[1] = a[1] - w;
        }
        col.resize(cols);""")
    bridge = replace(bridge, "        vector<F> part(K);", """#if defined(__AVX2__)
        PublicLookup lookup(lut);
#endif
        vector<F> part(K);""")
    bridge = section(bridge, "                F x = a[1];", "                acc = acc + lane[l] * x;", """#if defined(__AVX2__)
                F x = a[1] + lookup.value(p);
#else
                F x = a[1];
                for (int j = 0; j < s.recordBytes(); ++j)
                    x = x + lut[j * 256 + p[j]];
#endif
""")
    bridge = replace(bridge, "lut(32 * 256)", "lut(s.recordBytes() * 256)")
    bridge = replace(bridge, "byte < 32;", "byte < s.recordBytes();")
    bridge = replace(bridge, "s.sim || s.blake ?", "s.sim || s.blake || s.rv ?")
    bridge = replace(bridge, "(c * s.lanes + l) * 32;", "(c * s.lanes + l) * s.recordBytes();")
    (root / "bridge.hpp").write_text(bridge)
    constants = circuit[circuit.index("constexpr u32 RC"):circuit.index("static auto schedule")]
    program = circuit[circuit.index("template <class B> void circuit"):circuit.index("#ifndef ARITY\ntemplate <class B> void circuit(B &q, bool sim)")]
    program = replace(program, "void circuit", "__device__ void circuit")
    program = replace(program, "std::copy_n(t, 16, w);", "for(int k=0;k<16;k++) w[k]=t[k];")
    (root / "trace.inc").write_text(constants.replace("constexpr", "__constant__") + program)
    common = replace((src / "common.hpp").read_text(), "enum Kind {", "enum Kind : int {")
    for header in ("immintrin.h", "sched.h", "sys/file.h", "unistd.h", "openssl/rand.h", "openssl/sha.h"):
        common = replace(common, f"#include <{header}>\n", "")
    common = common.replace("../../../third_party/blake3/", "").replace("../../../prover/", "")
    common = '#define SPLIFF_Q36 1\n' + common
    common = section(common, "static void stamp()", "constexpr u32 P", "static void stamp() {}\n")
    common = replace(common, "CHECK(!posix_memalign((void **)&p, 64, size()))",
                     "{ p = (U *)alignedBuffer(size()); CHECK(p); }")
    common = replace(common, "if(owned)free(p)", "if(owned)releaseBuffer(p)")
    common = replace(common, "template <class F> void par", """#include "worker.hpp"
#if !defined(_WIN32) || !defined(VERIFIER_ONLY)
template <class F> void par""")
    common = replace(common, "static unsigned rev8", "#endif\nstatic unsigned rev8")
    (root / "common.hpp").write_text(
        '#include "portable.hpp"\n#ifdef __x86_64__\n#include <immintrin.h>\n#elif defined(__ARM_NEON)\n#include <arm_neon.h>\n#endif\n#ifdef _WIN32\n#include "divide.hpp"\n#endif\n' + common)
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
    params = replace(params, "vector<u32> program(4);", "vector<u32> program(workCount);")
    params = replace(params, "scale == 1 ||", "scale == 1 || scale == 2 ||")
    loop = "for (Kind k : {SHA16, SHA64, SIMON, BLAKE}) {"
    if params.count(loop) != 2 or params.count("circuit(d, k);") != 2:
        raise ValueError("parameter format changed")
    params = params.replace(loop, "for (int i = 0; i < workCount; ++i) {\n        Kind k = Kind(i);")
    params = params.replace("circuit(d, k);", "loadCircuit(d, k);")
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
    parser.add_argument("--shared-v5", action="store_true", help="reproduce the unmodified Linux v5 wire")
    args = parser.parse_args()
    stage(args.directory, args.shared_v5)
