#include <spliff/stage1.hpp>
using namespace spliff;

static void check(int rank, int cols) {
    SharedBlockB4Key key(rank, true), column(rank, true, true);
    SharedBuf<u32> packed(cols * 2048, true), ref(cols * key.cw), result(ref.n, true);
    SharedBuf<u32> scratch(packed.n, true);
    Hash h("spliff/pq/metal/v1");
    h.get(packed.p, packed.byte_size());
    std::fill_n(packed.p, 2048, 0);
    std::fill_n(packed.p + 2048, 2048, ~0u);
    for (int c = 2; c < cols; ++c)
        std::fill_n(packed.p + c * 2048 + (c % 256) * 8, 8, 0);
    key.commit_blocks(packed, cols, ref, true, scratch);
    for (bool legacy : {true, false}) {
        std::fill_n(result.p, result.n, ~0u);
        vector<double> samples;
        for (int trial = 0; trial < 11; ++trial) @autoreleasepool {
            auto cb = (legacy ? key : column).commit_blocks_async(packed, cols, result, scratch);
            [cb waitUntilCompleted];
            SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
            if (!trial) SPLIFF_CHECK(std::equal(ref.p, ref.p + ref.n, result.p));
            samples.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000);
        }
        std::sort(samples.begin(), samples.end());
        printf("PASS B4 rank=%d K=%d legacy=%d gpu_ms=%.4f\n", rank, cols, legacy, samples[5]);
    }
    int t_count = cols == 64 ? 17 : cols == 256 ? 18 : 19;
    Int8Folder folder(cols, t_count, 65536);
    folder.sample(h);
    SampleFp3 random(h);
    vector<Fp3> a(t_count), d(t_count), ma(cols), md(cols);
    Fp3 gamma = random.field();
    for (int t = 0; t < t_count; ++t) {
        a[t] = random.field();
        d[t] = random.field();
        for (int i = 0; i < cols; ++i) {
            int alpha = folder.alpha[i * t_count + t];
            ma[i] = ma[i] + a[t].times(alpha);
            md[i] = md[i] + d[t].times(alpha);
        }
    }
    PackedLeaf leaf(ma, md, gamma);
    SharedBuf<PairFp3> rows(65536, true);
    leaf.contract(packed, rows);
    vector<i32> folded(65536 * t_count);
    folder.fold_cpu_raw(packed.p, folded.data(), 65536);
    for (int j = 0; j < 65536; ++j) {
        DotFp3 x, y;
        for (int t = 0; t < t_count; ++t) {
            x.add(a[t], folded[j * t_count + t]);
            y.add(d[t], folded[j * t_count + t]);
        }
        PairFp3 expected{x.sum(), y.sum() - gamma};
        SPLIFF_CHECK(rows[j] == expected);
    }
    printf("PASS packed leaf K=%d rows=65536\n", cols);
}
int main() {
    @autoreleasepool {
        metal_ctx().init("../../prover/libspliff/kernels.metal");
        check(7, 64);
        check(7, 256);
        check(8, 1024);
    }
}
