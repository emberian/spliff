// The reader already has the five masked lift values. Once the transcript
// has absorbed them, project and combine one ring at a time. This avoids
// allocating, clearing and re-reading five full dual tensors.
void readerLift(Vec &q, int rings, const auto &prefixes, const u64 *raw,
                const auto &betas, const auto &extras, const array<K, Reps> &mu) {
    static_assert(Checks == 33 && Reps == 5);
    // Each six-bit digit selects five multiples. Sum at most 33 products
    // below 2^42 per coordinate, then reduce just once.
    array<Multiplier,Reps> twists;
    for (int i = 0; i < Reps; ++i)
        twists[i].set(mu[i]);
    alignas(64) u64 table[Checks][64][Reps];
    for (int i = 0; i < Checks; ++i)
        for (int d = 0; d < 64; ++d)
            for (int rep = 0; rep < Reps; ++rep)
                table[i][d][rep] = d * betas[rep][i];
    // Expand one ring of the public equation on demand. Padding and
    // blind weights have zero scalar lift, but still carry the full
    // prefix projection that was added to q before this call.
    par_for(ceildiv(rings, 32), [&](int block) {
        size_t id = 0;
        for (int r = block * 32; r < std::min(rings, (block + 1) * 32); ++r) {
            while (id < prefixes.size() && 64 * r >= prefixes[id].start + prefixes[id].len)
                ++id;
            array<u64, 64> v[Reps];
            if (id == prefixes.size()) {
                int off = 64 * (r - (rings - Aux));
                for (int rep = 0; rep < Reps; ++rep)
                    std::copy_n(extras[rep].data() + off, 64, v[rep].data());
            } else {
                const auto &p = prefixes[id];
                int offset = 64 * r - p.start;
                if (offset >= p.len - 64 * Blind)
                    continue;
                const u64 *src = raw + 3 * p.offset;
                u64 weights[64][3], any = 0;
                constexpr u64 powers[] = {1, 85, 85 * 85};
                for (int j = 0; j < 64; ++j) {
                    int i = (offset + j) / p.planes;
                    u64 scale = powers[(offset + j) % p.planes];
                    for (int c = 0; c < 3; ++c) {
                        u128 t = u128(src[3 * i + c]) * scale;
                        u64 a = (u64(t) & P) + u64(t >> 61);
                        weights[j][c] = a >= P ? a - P : a;
                        any |= weights[j][c];
                    }
                }
                if (!any)
                    continue;
                for (int j = 0; j < 64; ++j) {
                    u64 acc[Reps]{};
                    for (int c = 0; c < 3; ++c) {
                        u64 a = weights[j][c];
                        for (int i = 0; i < Limbs; ++i, a >>= 6) {
                            auto p = table[c * Limbs + i][a & 63];
                            for (int rep = 0; rep < Reps; ++rep)
                                acc[rep] += p[rep];
                        }
                    }
                    for (int rep = 0; rep < Reps; ++rep)
                        v[rep][j] = q36_reduce(acc[rep]);
                }
            }
            ReaderDot sums[8];
            for (int rep = 0; rep < Reps; ++rep) {
                auto s = ring36().vec64_to_k0_dual(v[rep].data());
                for (int k = 0; k < 8; ++k)
                    sums[k].add(twists[rep], s[k].c.data());
            }
            for (int k = 0; k < 8; ++k)
                q[8 * r + k] = q[8 * r + k] + sums[k].value();
        }
    });
}
