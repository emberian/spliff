// Exercise the 65,536-row carry on the real packed W stream.
// This diagnostic does not emit a proof or replace the verifier.
#include "stream.hpp"
#include <spliff/epoch_fold.hpp>

using Reset = spliff::CheckedEpochFold<512, 18, 16>;

int main(int argc, char **argv) try {
    SPLIFF_AUTORELEASEPOOL {
        require(argc == 2, "test_epochs PROFILE");
        bool metal = false;
#ifdef SPLIFF_ENABLE_METAL
        metal = !getenv("SPLIFF_CPU");
        if (metal) spliff::metal_ctx().init("../../prover/libspliff/kernels.metal");
#endif
        Fixture f(argv[1], false);
        auto &batch = f.batch;
        bands::Reader trace(batch, f.dag);
        vector<u32> block(batch.cfg.K * bands::words);
        Reset e(BLOCK_BITS, "spliff/pq/check-reset/v1", metal);
        std::fill_n(e.folder.alpha.p, e.folder.alpha.n, 127);
        require(!e.fits(), "positive carry overflow");
        std::fill_n(e.folder.alpha.p, e.folder.alpha.n, -127);
        require(!e.fits(), "negative carry overflow");
        double start = ms();
        int blocks = batch.m / BLOCK_BITS;
        for (int i = 0; i < blocks; ++i) {
            trace(false, i, block);
            e.append_columns(block);
        }
        trace.finish();
        if (e.used > e.carry) e.reset();
        constexpr int fresh = Reset::K - Reset::carry;
        require(trace.generations == 1 && e.number == (blocks * batch.cfg.K + fresh - 1) / fresh,
                "epoch count");
        auto digest = spliff::Hash("spliff/pq/check-terminal/v1");
        digest.bytes(e.packed.p, e.carry * e.words * sizeof(u32));
        printf("PASS arithmetic %s blocks=%d epochs=%d fresh=%d metal=%d ms=%.3f peak_MiB=%.3f carry=",
               argv[1], blocks, e.number, fresh, metal, ms() - start, peakRssGiB() * 1024);
        for (auto b : digest.digest()) printf("%02x", b);
        printf("\n");
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
