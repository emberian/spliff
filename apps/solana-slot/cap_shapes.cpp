// Standalone size control for the two v10 prefix shapes. This source
// never participates in the ledger reader or either production writer.
#include <spliff/stage1.hpp>

using spliff::i8, spliff::u8, spliff::u16, spliff::u32, spliff::i32,
      spliff::i64, spliff::u64, spliff::u128, spliff::i128;
inline double ms() { return spliff::now_ms(); }
#define RV_RUNS
#include "compact36.hpp"

int main() {
    using namespace compact36;
    for (int columns : {10, 14}) {
        Opening writer, reader;
        Seed seed = spliff::os_urandom_32();
        writer.coins.seed.put(spliff::os_urandom_32());
        vector<Fp3> q;
        // Zero data satisfies the zero linear target. Keep the real
        // masks, blinding, rejection test, codec and reader equations.
        auto append = [&](int n, int planes) {
            array<u8, Opening::rootBytes> root{};
            vector<i32> x(n);
            int off = int(q.size());
            q.resize(off + n);
            for (int i = 0; i < n; ++i)
                q[off + i] = {u64(i + 1), u64(i + 1) * 17, u64(i + 1) * 77};
            writer.append(true, x.data(), n, off, planes, root.data());
            reader.append(false, static_cast<i32 *>(nullptr), n, off, planes, root.data());
        };
        for (int i = 0; i < 9; ++i)
            append(20 * 64 * 5, 2);
        append((columns * 20 + 2) * 64 * 5, 2);
        append(columns * 3 * 64 * 5, 2);
        append(32768 * 5, 1);

        auto &last = writer.list.back();
        int rings = (last.start + last.len) / 64 + Aux + Pad;
        require(rings == (columns == 10 ? 6964 : 7884));
        vector<u8> out;
        size_t pos = 0;
        writer.finish(true, seed, q, Fp3{}, out, pos);
        pos = 0;
        reader.finish(false, seed, q, Fp3{}, out, pos);
        require(pos == out.size());
        printf("hop0=%d leaf_columns=%d pre_leaf_digits=%d cap_bytes=%zu\n",
               rings, cols[4], planes[3], out.size());
    }
}
