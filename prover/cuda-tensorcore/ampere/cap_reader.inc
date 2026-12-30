#if defined(__AVX512IFMA__) && defined(CAP_EMBEDDED)
// Eight adjacent coefficients share every butterfly root. The input
// projections are below 33 * 63 * Q36, inside IFMA's 52-bit operand.
inline Slots readerDual(const u64 *v) {
    const auto &ring = ring36();
    auto mul = [](__m512i x, __m512i y) {
        return reduceSlots(_mm512_madd52lo_epu64(_mm512_setzero_si512(), x, y),
                           _mm512_madd52hi_epu64(_mm512_setzero_si512(), x, y));
    };
    __m512i g[8];
    for (int j = 0; j < 8; ++j)
        g[j] = _mm512_loadu_si512(v + 8 * j);
    // Defer reduction of the left branch. Each butterfly adds at
    // most Q36, and both operands of every product remain below 2^52.
    for (int d = 4; d; d /= 2)
        for (int b = 0; b < 8; b += 2 * d) {
            auto z = _mm512_set1_epi64(ring.w_pow[16 - d * Ring36::EXP[b]]);
            for (int i = b; i < b + d; ++i) {
                auto t = mul(g[i + d], z);
                g[i + d] = g[i] + _mm512_set1_epi64(Q36) - t;
                g[i] += t;
            }
        }
    Slots out;
    for (int s = 0; s < 8; ++s) {
        auto t = mul(g[s], _mm512_loadu_si512(ring.dual_scale[s]));
        // Odd residues are their own inverses modulo eight.
        auto p = _mm512_mullo_epi64(_mm512_set1_epi64(-Ring36::EXP[s]),
                                    _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7));
        _mm512_storeu_si512(out[s].c.data(), _mm512_permutexvar_epi64(p, t));
    }
    return out;
}
#else
inline Slots readerDual(const u64 *v) { return ring36().vec64_to_k0_dual(v); }
#endif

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
#if !defined(__AVX512IFMA__) || !defined(CAP_EMBEDDED)
    alignas(64) u64 table[Checks][64][Reps];
    for (int i = 0; i < Checks; ++i)
        for (int d = 0; d < 64; ++d)
            for (int rep = 0; rep < Reps; ++rep)
                table[i][d][rep] = d * betas[rep][i];
#endif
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
                u64 weights[3][64], any = 0;
                constexpr u64 powers[] = {1, 85, 85 * 85};
                for (int j = 0; j < 64; ++j) {
                    int i = (offset + j) / p.planes;
                    u64 scale = powers[(offset + j) % p.planes];
                    for (int c = 0; c < 3; ++c) {
                        u128 t = u128(src[3 * i + c]) * scale;
                        u64 a = (u64(t) & P) + u64(t >> 61);
                        weights[c][j] = a >= P ? a - P : a;
                        any |= weights[c][j];
                    }
                }
                if (!any)
                    continue;
#if defined(__AVX512IFMA__) && defined(CAP_EMBEDDED)
                for (int j = 0; j < 64; j += 8) {
                    __m512i acc[Reps]{};
                    for (int c = 0; c < 3; ++c) {
                        auto x = _mm512_loadu_si512(weights[c] + j);
                        for (int i = 0; i < Limbs; ++i) {
                            auto d = x & _mm512_set1_epi64(63);
                            for (int rep = 0; rep < Reps; ++rep) {
                                auto b = _mm512_set1_epi64(betas[rep][c * Limbs + i]);
                                acc[rep] = _mm512_madd52lo_epu64(acc[rep], d, b);
                            }
                            x = _mm512_srli_epi64(x, 6);
                        }
                    }
                    for (int rep = 0; rep < Reps; ++rep)
                        _mm512_storeu_si512(v[rep].data() + j, acc[rep]);
                }
#else
                for (int j = 0; j < 64; ++j) {
                    u64 acc[Reps]{};
                    for (int c = 0; c < 3; ++c) {
                        u64 a = weights[c][j];
                        for (int i = 0; i < Limbs; ++i, a >>= 6) {
                            auto p = table[c * Limbs + i][a & 63];
                            for (int rep = 0; rep < Reps; ++rep)
                                acc[rep] += p[rep];
                        }
                    }
                    for (int rep = 0; rep < Reps; ++rep)
                        v[rep][j] = q36_reduce(acc[rep]);
                }
#endif
            }
            ReaderDot sums[8];
            for (int rep = 0; rep < Reps; ++rep) {
                auto s = readerDual(v[rep].data());
                for (int k = 0; k < 8; ++k)
                    sums[k].add(twists[rep], s[k].c.data());
            }
            for (int k = 0; k < 8; ++k)
                q[8 * r + k] = q[8 * r + k] + sums[k].value();
        }
    });
}
