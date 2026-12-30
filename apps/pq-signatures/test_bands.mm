#include "stream.hpp"

// Compare each output bit to its source independently of the transpose
// and the 11-lane gather. Guard words check both stride and tail stores.
template <int L> static void checkPacking() {
    constexpr int columns = 128 / L;
    bands::Slice rows[32];
    Hash h("spliff/pq/test-bands/v1");
    h.put(L);
    h.get(rows, sizeof(rows));
    for (int count : {1, columns - 1, columns}) {
        constexpr u32 guard = 0x5a69c3f0;
        vector<u32> tile(columns * bands::words + 1, guard);
        bands::pack32<L>(rows, tile.data() + 1, count);
        require(tile[0] == guard, "leading guard");
        for (int c = 0; c < columns; ++c) {
            auto out = tile.data() + 1 + c * bands::words;
            if (c < count)
                for (int bit = 0; bit < 32 * L; ++bit) {
                    int src = c * L + bit % L;
                    u32 expected = (rows[bit / L][src / 32] >> (src % 32)) & 1;
                    require(((out[bit / 32] >> (bit % 32)) & 1) == expected, "packed ring word");
                }
            for (int i = c < count ? L : 0; i < bands::words; ++i)
                require(out[i] == guard, "column guard");
        }
    }
}

int main() try {
    checkPacking<1>();
    checkPacking<2>();
    checkPacking<11>();
    HashTest test;
    test.init(true);
    // A consumer may ask for V first or revisit an earlier block.
    {
        bands::Reader trace(test.batch, test.dag);
        vector<u32> first(test.batch.cfg.K * bands::words), next(first.size());
        int last = test.batch.m / BLOCK_BITS - 1;
        trace(true, last, first);
        trace(false, 0, next);
        trace(true, last, next);
        trace.finish();
        require(first == next && trace.generations == 3, "nonsequential block read");
    }
    // The last live segment shares a register with inactive segments.
    test.batch.inst_pub_bits.back().back() ^= 1;
    bool rejected = false;
    try {
        bands::Reader invalid(test.batch, test.dag);
        invalid.finish();
    } catch (const std::runtime_error &e) {
        rejected = string(e.what()) == "unsatisfied signature constraints";
    }
    require(rejected, "invalid terminal digest");
    printf("PASS packed bands, replayed reads and invalid segment rejection\n");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
