#pragma once
// The shared adapter supplies the same public slot rows on both hosts.
// Cache their coefficient representation. Each product covers at most
// 32 rings. The full-precision Gaussian nonce uses the host fallback.
template<class T>
bool metal_commit(const Key &key, const T *x, int cols, int n, int rank, Image &out) {
    using spliff::SharedBuf;
    static_assert(32LL * 64 * 32768 * (Q36 / 2) < INT64_MAX);
    static thread_local std::map<array<int, 3>, SharedBuf<i64>> cache;
    for (int i = 0; i < n * cols * 64; ++i)
        if (x[i] < -32768 || x[i] > 32767)
            return false;
    auto &a = cache[{key.id, n, rank}];
    if (!a.n) {
        a.alloc(size_t(n) * rank * 64, true);
        par_for(n * rank, [&](int i) {
            u64 v[64];
            ring36().k0_slots_to_poly(key.cached_slots(i % n, i / n), v);
            for (int j = 0; j < 64; ++j)
                a[i * 64 + j] = i64(v[j]) - (v[j] > Q36 / 2 ? i64(Q36) : 0);
        });
    }
    int groups = ceildiv(n, 32);
    SharedBuf<spliff::i16> w(size_t(n) * cols * 64, true);
    SharedBuf<i64> parts(size_t(groups) * rank * cols * 64, true);
    std::copy_n(x, w.n, w.p);
    paired::run("slot_cap_product", ceildiv(cols * rank, 2), groups, {w.mtl, a.mtl, parts.mtl},
                {u32(n), u32(cols), u32(rank)});
    out.resize(cols * rank * 64);
    par_for(cols * rank, [&](int ck) {
        u64 poly[64];
        for (int i = 0; i < 64; ++i) {
            i128 total = 0;
            for (int g = 0; g < groups; ++g)
                total += parts[((g * cols * rank + ck) * 64) + i];
            poly[i] = q36_from_signed(total);
        }
        auto slots = ring36().poly_to_slots_k0(poly);
        std::memcpy(out.data() + ck * 64, slots.data(), sizeof(slots));
    });
    return true;
}

Digits metal_fold(const Digits &w, int n, const vector<array<i8, 64>> &c) {
    require(w.size() == c.size() * n * 64);
    spliff::SharedBuf<i64> src(w.size(), true), out(n * 64, true);
    spliff::SharedBuf<i8> challenge(c.size() * 64, true);
    std::copy(w.begin(), w.end(), src.p);
    std::memcpy(challenge.p, c.data(), challenge.n);
    paired::run("slot_cap_fold", ceildiv(n, 2), 1, {src.mtl, challenge.mtl, out.mtl},
                {u32(n), u32(c.size())});
    return {out.p, out.p + out.n};
}
