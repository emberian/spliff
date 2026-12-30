"""Select the shared stage-one definitions that do not require the Apple SDK."""
from pathlib import Path
import sys

lib = Path(__file__).resolve().parents[3] / "prover/libspliff/include/spliff"


def section(src, start, stop):
    begin = src.index(start)
    return src[begin:src.index(stop, begin)]


def stage(path):
    shared = (lib / "stage1.hpp").read_text()
    sampler = (lib / "zk_gaussian.hpp").read_text()
    common = (lib / "common.hpp").read_text()
    # Keep the exact CDT cuts, XOF sequence, NTT and key generation. Only
    # substitute the machine kernels. Fail the build if an anchor disappears.
    parts = ['''#pragma once
#include "common.hpp"
#include "wire_domains.h"
namespace spliff {
using namespace zkevm;
template<class Fn> void par_for(int n, Fn fn) { par(n, fn); }
''', section(common, "constexpr u32 P_B4", "inline double now_ms()"),
             section(sampler, "inline constexpr struct {", "inline array<u8, 32> os_urandom_32()"),
             section(sampler, "struct CdtGaussianSampler {", "// Canonical Little-Endian"),
             section(shared, "template <class U> struct SharedBuf", "    void release_host_freq()"),
             '''    void commit_blocks(SharedBuf<u32> &, int, SharedBuf<u32> &, bool, SharedBuf<u32> &) const;
''', section(shared, "    void add_mlwe_blinding(", "    // Commit one folded signed"),
             "};\n", section(shared, "struct SharedBlockBin1 {", "    // Bit-exact Apple AMX"),
             '''    void project_blocks(SharedBuf<u32> &, int, SharedBuf<i32> &, bool) const;
};
''', section(shared, "struct Int8Folder {", "#ifdef SPLIFF_ENABLE_METAL"),
             section(shared, "    void fold_cpu_lut_ref(", "    void fold_cpu_raw("),
             '''    void fold_bits(SharedBuf<u32> &w, SharedBuf<i32> &z, int rows, bool) const {
        fold_cpu_lut_ref(w.p, z.p, rows);
    }
};
} // namespace spliff
#if defined(PROVER) && defined(OSAKA_CUDA)
#include "cuda/host.hpp"
#elif defined(PROVER)
#include "x86.hpp"
#endif
''']
    src = "".join(parts).replace("__builtin_bitreverse8(", "reverseByte(")
    src = src.replace("struct NTT256 {", """inline u8 reverseByte(u8 x) {
    x = (x >> 4) | (x << 4);
    x = ((x & 0xcc) >> 2) | ((x & 0x33) << 2);
    return ((x & 0xaa) >> 1) | ((x & 0x55) << 1);
}
struct NTT256 {""")
    # A lower bound from the high 12 bits avoids a long linear scan.
    assert src.count("i64 mag = 0;") == 1
    src = src.replace("i64 mag = 0;", """static constexpr auto first = [] {
            array<u8, 4096> table{};
            size_t j = 0;
            for (size_t k = 0; k < table.size(); ++k) {
                while (j < std::size(CDT_CUTS) && CDT_CUTS[j].cut <= (u128(k) << 116)) ++j;
                table[k] = u8(j);
            }
            return table;
        }();
        static_assert(std::size(CDT_CUTS) < 256);
        i64 mag = first[x >> 116];""")
    path.write_text(src)


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
