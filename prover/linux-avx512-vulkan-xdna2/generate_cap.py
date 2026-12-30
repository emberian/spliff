"""Extract the shared Q36 arithmetic and opening for the Linux profile."""

import sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
here = here / "src/q36"
lib = root / "prover/libspliff/include/spliff"
cap = root / "apps/sparkprove-zkml/csrc/cap.cpp"


def part(s, first, last):
    i = s.index(first)
    return s[i : s.index(last, i)]


def change(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"expected a single {old!r}")
    return s.replace(old, new)


def stage(dst):
    common = (lib / "common.hpp").read_text()
    sampler = (lib / "zk_gaussian.hpp").read_text()
    src = cap.read_text()
    out = [
        """#pragma once
#include <mutex>
#include <span>
#include <map>
#include <cmath>
namespace compact36 {
using std::vector, std::array;
using ::Hash;
template<class Fn> void par_for(int n, Fn f) { ::par(n, f); }
inline double now_ms() { return ::ms(); }
constexpr u64 PRIME61 = (1ull << 61) - 1;
struct Fp3 { u64 a,b,c; };
struct RoundFp3 { Fp3 at0,at1,leading; };
"""
    ]
    out += [
        part(common, "constexpr u64 Q36 =", "// Bit-Exact Apple AMX"),
        part(
            sampler, "inline constexpr struct {", "inline array<u8, 32> os_urandom_32()"
        ),
        part(sampler, "struct CdtGaussianSampler {", "} // namespace spliff"),
    ]
    # The shared C++ rejection test has one fixed log M. Supply the
    # rational log M from the cap's public variance schedule instead.
    out[-1] = change(
        out[-1],
        "size_t n, u64 variance) {",
        "size_t n, u64 variance, u64 numM, u64 denM) {",
    )
    out[-1] = change(
        out[-1],
        "U256::unit192().add(U256::unit192().div_u64(288))",
        "div_shl192_u128(numM, denM)",
    )
    out += [
        part(src, "using K = K0_36;", "// One independent stream"),
        (here / "cap_key.inc").read_text(),
        part(src, "void randomize(", "// Only the deferred roots"),
        part(src, "struct Wire {", "#ifdef SPARK_PLANE_LIFT"),
        part(src, '    Hash tr{"sparkprove/r36/cascade/v4', "#endif"),
        part(src, "    double start = now_ms();", "#ifdef SPARK_PLANE_LIFT"),
        part(src, "// Cross-field equality.", "struct Bridge {"),
        (here / "prefix.inc").read_text(),
        part(
            src,
            "        witness.resize(rings * 64);",
            "    Form equations(Wire &t) const {",
        ),
        """    Form equations(Wire &t) const {
        Form f(rings);
        for (auto &p : prefixes)
            f.bind(t, p.id, p.start / 64, p.len / 64, p.root.data(), int(p.root.size()/64));
""",
        "        const int total_r = digits / 64 + Aux;\n",
        part(
            src,
            "        // Lift each independent scalar equation",
            "        const int workers = std::min(12, total_r)",
        ),
        (here / "cap_lift.inc").read_text(),
        part(src, "struct Layout {", "} // namespace\nextern"),
        (here / "compact_api.inc").read_text(),
    ]
    # Compute the same five dual tensors on both sides. The reader has
    # public weights only and consumes the masked lift from the wire.
    s = "".join(out) + "\n} // namespace compact36\n"
    s = change(
        s, "constexpr u64 P = (1ULL << 61) - 49663;", "constexpr u64 P = PRIME61;"
    )
    dot = part(s, "struct Dot {", "// Stream matrix rows directly")
    s = change(
        s,
        dot,
        "#if defined(__AVX512IFMA__) && (defined(VERIFIER_ONLY) || defined(CAP_TEST))\n"
        + (here / "cap_dot.inc").read_text()
        + "#else\n"
        + dot
        + "#endif\n",
    )
    s = change(s, "        array<Vec, Reps> dual;", "")
    s = change(s, "            dual[rep].resize(row.size());", "")
    s = change(
        s,
        "                auto a = weights[j][c];",
        """                if (!weights[j / 64])
                    continue;
                auto a = weights[j / 64][3 * (j % 64) + c];""",
    )
    # Support both the original square and the shared symmetric implementation.
    if "        Gram sq{};" in s:
        s = change(
            s,
            part(s, "        Gram sq{};", "        g = sq;") + "        g = sq;\n",
            (here / "cap_square.inc").read_text(),
        )
    s = change(
        s,
        part(s, "    bool get_golomb_rice(", "    bool at_exact_end()"),
        (here / "cap_rice.inc").read_text(),
    )
    if "BitWriter canonical;" in s:
        s = change(
            s,
            part(
                s,
                "            size_t pos = io.in.byte_pos;",
                "            auto c = commit(id, z.data(), 1, n, rank, false, false);",
            ),
            """            require(io.in.get_golomb_rice(z.data(), z.size()) && io.in.at_exact_end() && bounded(z));
""",
        )
    s = change(s, "sparkprove/r36/cascade/v4", "spliff/linux/q36/three-column/v1")
    s = s.replace("SPLIFF_CHECK(", "cap_check(")
    s = s.replace("sample_k0_36(", "cap_k0(").replace(
        "sample_challenge_c64(", "cap_challenge("
    )
    s = change(
        s,
        "namespace compact36 {",
        """namespace compact36 {
inline void cap_check(bool x) { if (!x) throw std::runtime_error("R36 invariant"); }""",
    )
    s = change(
        s,
        "std::sqrt(double(x))",
        "std::sqrt(double(u64(x)) + 0x1p64*double(u64(x>>64)))",
    )
    s = change(s, "double(hop->shift)", "double(u64(hop->shift))")
    s = change(
        s, "    bool prove, sparse;", "    int attempts = 0;\n    bool prove, sparse;"
    )
    s = change(
        s,
        "                invariant(tries < 65536);",
        "                invariant(tries < 65536);\n                ++io.attempts;",
    )
    s = change(s, "Wide = 7, WideDen = 2", "Wide = 12, WideDen = 1")
    s = change(s, "LeafRank = 27, LeafSecret = 24", "LeafRank = 20, LeafSecret = 16")
    pos = "void cascade(Wire &io, const Bridge &bridge) {"
    s = change(
        s,
        part(s, pos, "    std::unique_ptr<Hop> prev;"),
        (here / "cap_config.inc").read_text() + pos + "\n",
    )
    s = change(s, "step < 5; step++", "step < steps; step++")
    s = change(
        s,
        "static_assert(2000000LL * 42 * 63 + MaxAux * (63 + 65) + 63 < i64(Q36 / 2));",
        "",
    )
    s = change(
        s,
        "    std::fill(limits.end() - Pad, limits.end(), Digit2);",
        """    std::fill(limits.end() - Pad, limits.end(), Digit2);
    for (const auto &p : bridge.prefixes)
        std::fill_n(limits.begin() + p.start / 64, p.len / 64 - Blind, u64(64) * p.bound * p.bound);""",
    )
    s = change(
        s,
        "        const int total_r = digits / 64 + Aux;",
        '        t.profile("projection");\n        const int total_r = digits / 64 + Aux;',
    )
    s = change(
        s,
        "        hop->reduce(io, std::move(f));",
        '        io.profile("equations");\n        hop->reduce(io, std::move(f));',
    )
    s = s.replace("std::min(12, ", "std::min(omp_get_max_threads(), ")
    dst.write_text(s)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
