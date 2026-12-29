#pragma once
// CPU contraction of the packed column key. This is the same AES counter
// stream and rare-residue sampler as paired::Matrix::expand. Consume one
// page at a time to avoid allocating over 1 GiB on every verifier launch.
namespace slot {
using namespace paired;
inline void column_key(Point &p, Section z, const Matrix &a, span<const FR> y, int id) {
    Hash seed("spliff/paired/R64/crs/v2");
    seed.put(id);
    seed.put(a.h);
    seed.put(a.n);
    auto bytes = seed.digest();
    require(a.n == z.n / D && a.h == rankFirst && z.d == 1, "packed key dimensions");
    vector<FR> dual(a.h);
    for (int k = 0; k < a.h; k++)
        dual[k] = p.dual(y[k]);
    // The last page of a phase need not be full. Matrix::expand uses
    // global 32-ring counter groups, which may straddle a matrix row.
    int total = a.h * a.n;
    Weights partial(ceildiv(total, 1024));
    std::atomic<bool> failed = false;
    par_for(partial.size(), [&](int chunk) {
        CCCryptorRef aes = nullptr;
        if (CCCryptorCreate(kCCEncrypt, kCCAlgorithmAES, kCCOptionECBMode, bytes.data(), 32, nullptr,
                            &aes) != kCCSuccess) {
            failed = true;
            return;
        }
        alignas(64) u64 ctr[2048];
        alignas(64) Ring block[32];
        int start = chunk * 1024, end = std::min(total, start + 1024);
        F sum{};
        for (int first = start; first < end; first += 32) {
            int count = std::min(32, end - first);
            for (int i = 0; i < count * 32; i++) {
                ctr[2 * i] = u64(first) * 32 + i;
                ctr[2 * i + 1] = 0;
            }
            size_t written = 0;
            size_t bytes = count * sizeof(Ring);
            if (CCCryptorUpdate(aes, ctr, bytes, block, bytes, &written) != kCCSuccess ||
                written != bytes) {
                failed = true;
                break;
            }
            auto *d = reinterpret_cast<u64 *>(block);
            uint64x2_t peak{};
            for (int i = 0; i < count * D; i += 2) {
                auto v = vandq_u64(vld1q_u64(d + i), vdupq_n_u64(P));
                vst1q_u64(d + i, v);
                peak = vorrq_u64(peak, vceqq_u64(v, vdupq_n_u64(P)));
            }
            if (peak[0] | peak[1]) {
                auto retry = seed;
                retry.put(first);
                SampleFp3 coins(retry);
                for (int i = 0; i < count * D; i++)
                    if (d[i] == P)
                        d[i] = coins.limb();
            }
            for (int i = 0; i < count;) {
                int k = (first + i) / a.n;
                int stop = std::min(count, (k + 1) * a.n - first);
                for (; i < stop; ++i)
                    sum = sum + p.hi[z.off / D + first - k * a.n + i] * Point::dot(block[i], dual[k]);
            }
        }
        CCCryptorRelease(aes);
        partial[chunk] = sum;
    });
    require(!failed, "column key generation");
    for (F x : partial)
        p.value = p.value + x;
}
} // namespace slot
