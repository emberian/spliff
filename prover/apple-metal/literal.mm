// Additional kernel-only check at a height of 1,899,520 bits.
// The complete old SHA trace has four more rings per column.
#include "school.hpp"
int main() {
    @autoreleasepool {
        setbuf(stdout, nullptr);
        checkLock();
        metalInit();
        constexpr int actual = 1899520, padded = 29696 * 64;
        constexpr int rings = actual / 256;
        static_assert(actual % 256 == 0 && padded - actual == 1024);
        Statement s(false);
        s.generate(17);
        Key key(padded);
        Commit gpuJob(key);
        Shared<u32> w(padded * 8), v(padded * 8), c(K * 2048);
        vector<u32> packed(actual * 8), freq(8 * actual), ref(c.n);
        par(K, [&](int i) {
            Packed p{s.pub.data() + i * 1024, (u64 *)w.p + i * 29696, (u64 *)v.p + i * 29696, 1};
            circuit(p, false, true);
            u32 *src = w.p + i * (padded / 32);
            std::copy_n(src, actual / 32, packed.data() + i * (actual / 32));
            std::fill(src + actual / 32, src + padded / 32, 0);
        });
        for (int i = 0; i < 2; i++)
            std::copy_n(key.freq.data() + i * 4 * padded, 4 * actual, freq.data() + i * 4 * actual);
        auto rust = init_key(rings, freq.data());
        printf("height %d rings %d padded GPU stride %d\n", actual, rings, padded);
        for (int trial = 0; trial <= 5; trial++)
            for (int pos = 0; pos < 2; pos++) {
                bool cpu = (trial + pos) % 2 == 0;
                double start = ms();
                if (cpu)
                    rust_commit(rust, packed.data(), ref.data());
                else
                    gpuJob.run(w, c);
                double end = ms();
                if (!cpu)
                    CHECK(!memcmp(c.p, ref.data(), c.size()));
                printf("LITERAL,%d,%s,%.6f\n", trial, cpu ? "rust" : "compact8", end - start);
            }
        drop_key(rust);
        schoolbook(key, w.p, c.p);
        printf("PASS %zu residues against unpadded Rust and full schoolbook\n", c.n);
    }
}
