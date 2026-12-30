"""Build a portable specialization of the shared R36 opening.

Keep the ring arithmetic, carries, Libra, split folds and leaf verifier in
their original sources. Both CUDA applications use the same specialization
for p = 2^61-1 and variable-length, independently sealed prefixes.
"""
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
lib = root / "prover/libspliff/include/spliff"
cap = root / "apps/sparkprove-zkml/csrc/cap.cpp"


def part(s, first, last):
    i = s.index(first)
    return s[i:s.index(last, i)]


def change(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"expected a single {old!r}")
    return s.replace(old, new)


def stage(dst):
    common = (lib / "common.hpp").read_text()
    sampler = (lib / "zk_gaussian.hpp").read_text()
    src = cap.read_text()
    out = ['''#pragma once
#if defined(CUDA_PROVER)
#include <cuda.h>
#endif
#if defined(__AVX2__) && defined(CAP_EMBEDDED)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(CAP_EMBEDDED)
#include <arm_neon.h>
#endif
#include <mutex>
#include <span>
#include <map>
#include <cmath>
namespace compact36 {
using std::vector, std::array;
#ifdef RV_RUNS
using spliff::Hash;
using spliff::par_for;
#else
using ::Hash;
template<class Fn> void par_for(int n, Fn f) { ::par(n, f); }
#endif
inline double now_ms() { return ::ms(); }
constexpr u64 PRIME61 = (1ull << 61) - 1;
struct Fp3 { u64 a,b,c; };
struct RoundFp3 { Fp3 at0,at1,leading; };
''']
    out += [part(common, "constexpr u64 Q36 =", "// Bit-Exact Apple AMX"),
            part(sampler, "inline constexpr struct {", "inline array<u8, 32> os_urandom_32()"),
            part(sampler, "struct CdtGaussianSampler {", "} // namespace spliff")]
    # Index by the top twelve bits, then compare the full 128-bit
    # threshold. The range, rounding and XOF consumption stay unchanged.
    out[-1] = change(out[-1], '        i64 mag = 0;', """        static constexpr auto buckets = [] {
            array<u8,4096> offsets{};
            size_t m = 0;
            for (u128 k = 0; k < offsets.size(); k++) {
                while (m < std::size(CDT_CUTS) && CDT_CUTS[m].cut <= (k << 116)) ++m;
                offsets[size_t(k)] = u8(m);
            }
            return offsets;
        }();
        static_assert(std::size(CDT_CUTS) < 256);
        i64 mag = buckets[x >> 116];""")
    out += [part(src, "using K = K0_36;", "// One independent stream"),
            (here / "cap_key.inc").read_text(),
            (here / "cap_device.inc").read_text(),
            part(src, "void randomize(", "// Only the deferred roots"),
            (here / "cap_dot.inc").read_text(),
            part(src, "struct Wire {", "struct Bridge {"),
            (here / "cap_reader.inc").read_text(),
            (here / "prefix.inc").read_text(),
            part(src, "        witness.resize(rings * 64);", "    Form equations(Wire &t) const {"),
            '''    Form equations(Wire &t) const {
        Form f(rings);
#ifdef CAP_DEVICE
        if (t.prove && Device::active)
            Device::active->prefixes(f.q);
#endif
        for (auto &p : prefixes)
            f.bind(t, p.id, p.start / 64, p.len / 64, p.root.data(), int(p.root.size()/64));
''',
            part(src, "        const int total_r = digits / 64 + Aux;", "struct Layout {"),
            part(src, "struct Layout {", "} // namespace\nextern"), (here / "compact_api.inc").read_text()]
    # Compute the same five dual tensors on both sides. The reader has
    # public weights only and consumes the masked lift from the wire.
    s = ''.join(out) + '\n} // namespace compact36\n'
    # The two CUDA readers and the v2 vectors predate the change to the
    # shared application's column layout. Pin the complete wire schedule.
    s = change(s, 'constexpr int cols[] = {32, 12, 8, 6, 3}',
               'constexpr int cols[] = {32, 12, 6, 4, 3}')
    s = change(s, 'constexpr u64 P = (1ULL << 61) - 49663;', 'constexpr u64 P = PRIME61;')
    s = change(s, '        std::copy_n(x, digits, witness.begin());', '        const i64 *x = witness.data();')
    # Bind the wider response profile to the transcript. Use the native
    # Q192 rejection test from zk_gaussian.hpp with its fixed log M.
    s = change(s, 'sparkprove/r36/cascade/v4', 'spliff/r36/p61-prefix/v2')
    s = change(s, 'constexpr u64 Wide = 7, WideDen = 2;', 'constexpr u64 Wide = 12, WideDen = 1;')
    s = change(s, 'var, LogM, LogMDen))', 'var))')
    s = s.replace('SPLIFF_CHECK(', 'cap_check(')
    s = s.replace('sample_k0_36(', 'cap_k0(').replace('sample_challenge_c64(', 'cap_challenge(')
    s = change(s, 'namespace compact36 {', '''namespace compact36 {
inline void cap_check(bool x) { if (!x) throw std::runtime_error("R36 invariant"); }''')
    s = change(s, 'void cascade(Wire &io, const Bridge &bridge) {\n    constexpr int cols[]',
               'constexpr int cols[]')
    s = change(s, '    std::unique_ptr<Hop> prev;', 'void cascade(Wire &io, const Bridge &bridge) {\n    std::unique_ptr<Hop> prev;')
    # Avoid an unavailable Win64 compiler-rt conversion. root_up adjusts
    # the floating-point seed in both directions with integer arithmetic.
    s = change(s, 'std::sqrt(double(x))', 'std::sqrt(double(u64(x)) + 0x1p64*double(u64(x>>64)))')
    s = change(s, 'double(hop->shift)', 'double(u64(hop->shift))')
    s = change(s, '    const int workers = std::min(12, h),', """#ifdef CAP_DEVICE
    if (Device::active && cache_pages)
        return Device::active->commit(matrix,x,m,h,rank);
#endif
    const int workers = std::min(12, h),""")
    s = change(s, '\n    Digits z(n * 64);', """
#ifdef CAP_DEVICE
    if (Device::active)
        return Device::active->fold(w,n,a);
#endif
    Digits z(n * 64);""")
    s = change(s, '    bool prove, sparse;', '    int attempts = 0;\n    bool prove, sparse;')
    s = change(s, '                invariant(tries < 65536);', '                invariant(tries < 65536);\n                ++io.attempts;')
    s = change(s, '    const Key matrix(id, n);', """#ifdef CAP_DEVICE
    if (Device::active) return Device::active->project(id,n,alpha,dst);
#endif
    const Key matrix(id, n);
    require(rank <= 6);
    array<array<Multiplier,8>,6> twists;
    for (int k=0; k<rank; ++k)
        for (int s=0; s<8; ++s)
            twists[k][s].set(alpha[k][s]);""")
    s = change(s, '        Dot dot[8];', '        ReaderDot dot[8];')
    s = change(s, 'dot[s].add(alpha[k][s], raw + 8 * s);', 'dot[s].add(twists[k][s], raw + 8 * s);')
    s = change(s, '        Vec row(8 * total_r);', """        bool gpu = false;
#ifdef CAP_DEVICE
        gpu = Device::active && t.prove;
#endif
        t.profile("project");
        Vec row(gpu || !t.prove ? 0 : 8 * total_r);""")
    s = change(s, '        par_for(total_r,', '        if (t.prove && !gpu) par_for(total_r,')
    s = change(s, '        par_for(workers, [&](int tid) {\n            for (int r = tid * total_r',
               """        array<K,Reps> fullGPU{};
#ifdef CAP_DEVICE
        if (gpu) fullGPU=Device::active->lift(witness,total_r,betas,extras);
#endif
        if (!gpu && t.prove) par_for(workers, [&](int tid) {
            for (int r = tid * total_r""")
    s = change(s, '            K full{};', '            if (!t.prove) continue;\n            K full=fullGPU[rep];')
    s = change(s, '        par_for(int(row.size() / 8),', """#ifdef CAP_DEVICE
        if (gpu) Device::active->merge(f.q,mu,total_r);
#endif
        if (!t.prove) readerLift(f.q,total_r,prefixes,raw,betas,extras,mu);
        t.profile("lift");
        par_for(int(row.size() / 8),""")
    # The device packs directly from the unpadded rings. The CPU keeps
    # only the last 512 evaluations once the problem becomes small.
    s = change(s, '        Vec q, p, eval;\n        if (io.prove) {', """        Vec q, p, eval;
        bool packed = false;
#ifdef CAP_DEVICE
        if (io.prove && Device::active)
            packed = Device::active->prepare(w, f.q, width, height, h, n, m);
#endif
        if (packed) {
            p.resize(512);
            q.resize(512);
        } else if (io.prove) {""")
    s = change(s, '            p.resize(width);', '            if (!packed) {\n            p.resize(width);')
    s = change(s, '            if (leaf) {\n                masks.resize', '            }\n            if (leaf) {\n                masks.resize')
    s = change(s, '            K at{}, leading{}, third{};', """            K at{}, leading{}, third{};
#ifdef CAP_DEVICE
            bool gpuRound = packed && len >= 1024;
            if (gpuRound) Device::active->round(len,at,leading);
#endif""")
    s = change(s, '                int blocks = std::max(1, len / 4096);', """#ifdef CAP_DEVICE
                if (!gpuRound)
#endif
                {
                int blocks = std::max(1, len / 4096);""")
    s = change(s, '                    leading = leading + part[1];', '                    leading = leading + part[1];\n                }')
    s = change(s, '            // Power-of-two waves', """#ifdef CAP_DEVICE
            if (gpuRound) {
                Device::active->interpolate(len,p,q,x,i+1==rows);
                if (i+1==rows) eval.assign(p.begin(),p.begin()+m*8);
                continue;
            }
#endif
            // Power-of-two waves""")
    s = change(s, '        Form f = prev ?', '        io.profile("bind");\n        Form f = prev ?')
    s = change(s, '        hop->reduce(io,', '        io.profile("equations");\n        hop->reduce(io,')
    # Parallel integer subtotals, with the original exact quotient and
    # carry recurrence retained after summing the stripes.
    a = s.index("        for (int c = 0; c < 3; c++) {\n            i128 total")
    b = s.index("            // An inconsistent witness",a)
    s = s[:a] + """        constexpr int splits = 16;
        struct alignas(64) Part { i128 total{}; array<i64, Limbs> sums{}; };
        array<Part,3*splits> parts{};
#ifdef CAP_DEVICE
        if (Device::active) {
            auto sums = Device::active->totals(prefixes, raw, size, digits);
            for (int c = 0; c < 3; ++c) {
                parts[c].sums = sums[c];
                for (int i = Limbs; i-- > 0;)
                    parts[c].total = parts[c].total * 64 + sums[c][i];
            }
        } else
#endif
        par_for(3*splits, [&](int t) {
            auto &p = parts[t];
            int i = t / 3;
            for (int j = digits*i/splits; j < digits*(i+1)/splits; ++j) {
                u64 a = weights[j][t%3];
                p.total += i128(a)*x[j];
                for (int l=0; l<Limbs; ++l)
                    p.sums[l] += i64(limb(a,l))*x[j];
            }
        });
        for (int c = 0; c < 3; c++) {
            i128 total = -i128(target[c]);
            array<i64, Limbs> sums{};
            for (int j=0; j<splits; ++j) {
                total += parts[3*j+c].total;
                for (int l=0; l<Limbs; ++l) sums[l] += parts[3*j+c].sums[l];
            }
""" + s[b:]
    dst.write_text(s)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
