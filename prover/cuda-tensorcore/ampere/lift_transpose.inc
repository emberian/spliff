// Pack the three p61 coordinates in six signed 31-bit limbs. A dot
// has at most 3*4096 terms of magnitude < 2^43. Accumulate four or eight
// adjacent output coefficients without horizontal sums or wrap tests.
#if defined(__AVX2__) || defined(__ARM_NEON)
inline vector<F> transpose(const KeyMap &key, const vector<F> &w) {
    vector<array<i32, 6>> split(w.size());
    for (size_t j = 0; j < w.size(); ++j) {
        int i = 0;
        for (u64 x : {w[j].a, w[j].b, w[j].c}) {
            split[j][i++] = x & 0x7fffffff;
            split[j][i++] = x >> 31;
        }
    }
    vector<F> a(key.n);
    par(key.n / D, [&](int t) {
        auto src = &key.a[t * key.cols];
        alignas(64) i64 result[6][D]{};
        for (int off = 0; off < key.cols; off += D) {
            for (int l = 0; l < limbs; l++) {
                i32 ext[2 * D];
                for (int k = 0; k < D; k++) {
                    int b = limb(src[off + k], l);
                    ext[D - 1 - k] = b;
                    ext[2 * D - 1 - k] = -b;
                }
                auto p = split.data() + l * key.cols + off;
#ifdef __AVX512F__
                for (int k = 0; k < D; k += 8) {
                    __m512i sums[6]{};
                    for (int j = 0; j < D; ++j) {
                        auto v = _mm256_loadu_si256((const __m256i *)(ext + D - 1 - j + k));
                        auto x = _mm512_cvtepi32_epi64(v);
                        for (int i = 0; i < 6; ++i)
                            sums[i] += _mm512_mul_epi32(x, _mm512_set1_epi32(p[j][i]));
                    }
                    for (int i = 0; i < 6; ++i) {
                        auto dst = result[i] + k;
                        _mm512_store_si512(dst, _mm512_load_si512(dst) + sums[i]);
                    }
#elif defined(__AVX2__)
                for (int k = 0; k < D; k += 4) {
                    __m256i sums[6]{};
                    for (int j = 0; j < D; ++j) {
                        auto v = _mm_loadu_si128((const __m128i *)(ext + D - 1 - j + k));
                        auto x = _mm256_cvtepi32_epi64(v);
                        for (int i = 0; i < 6; ++i)
                            sums[i] += _mm256_mul_epi32(x, _mm256_set1_epi32(p[j][i]));
                    }
                    for (int i = 0; i < 6; ++i) {
                        auto dst = (__m256i *)(result[i] + k);
                        _mm256_store_si256(dst, _mm256_load_si256(dst) + sums[i]);
                    }
#else
                for (int k = 0; k < D; k += 4) {
                    int64x2_t lo[6]{}, hi[6]{};
                    for (int j = 0; j < D; ++j) {
                        auto v = vld1q_s32(ext + D - 1 - j + k);
                        for (int i = 0; i < 6; ++i) {
                            lo[i] = vmlal_n_s32(lo[i], vget_low_s32(v), p[j][i]);
                            hi[i] = vmlal_high_n_s32(hi[i], v, p[j][i]);
                        }
                    }
                    for (int i = 0; i < 6; ++i) {
                        auto dst = result[i] + k;
                        vst1q_s64(dst, vaddq_s64(vld1q_s64(dst), lo[i]));
                        vst1q_s64(dst + 2, vaddq_s64(vld1q_s64(dst + 2), hi[i]));
                    }
#endif
                }
            }
        }
        for (int k = 0; k < D; ++k) {
            auto join = [&](int i) {
                return fromSigned(result[i][k] + i128(result[i + 1][k]) * (1ll << 31));
            };
            a[t * D + k] = {join(0), join(2), join(4)};
        }
    });
    return a;
}
#else
