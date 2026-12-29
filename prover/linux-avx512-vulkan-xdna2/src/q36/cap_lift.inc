        // On read the masked lifts already appear in the transcript. Read
        // them once and combine the five duals while each ring is hot.
        array<K, Reps> mu;
        auto combine = [&] {
            for (auto &v : lift)
                t.field(v.c.data() + 1, 7);
            for (int rep = 0; rep < Reps; rep++) {
                mu[rep] = t.coin("combine lifts", rep);
                f.plane(digits / 64 + Aux, rep, mu[rep].scale(pad_weight[rep]));
                f.target = f.target + mu[rep] * lift[rep];
            }
        };
        if (!t.prove)
            combine();
#if defined(VERIFIER_ONLY) && defined(__AVX2__)
        // Pack the 33 multipliers for each scalar equation. A sum of
        // 33 products of a six-bit limb and a Q36 element fits in 48 bits.
        alignas(64) u64 coefficients[Checks][8]{};
        for (int i = 0; i < Checks; i++)
            for (int k = 0; k < Reps; k++)
                coefficients[i][k] = betas[k][i];
#endif
        const int workers = std::min(omp_get_max_threads(), total_r);
        vector<array<Dot, Reps>> sums(workers);
        auto accumulate = [&](int r, const array<Slots, Reps> &values) {
            for (int s = 0; s < 8; s++) {
                Dot dot;
                for (int rep = 0; rep < Reps; rep++)
                    dot.add(mu[rep], values[rep][s].c.data());
                f.q[8 * r + s] = f.q[8 * r + s] + dot.value();
            }
        };
        vector<array<Slots, Reps>> all(t.prove ? total_r : 0);
        par_for(workers, [&](int tid) {
            for (int r = tid * total_r / workers; r < (tid + 1) * total_r / workers; r++) {
                array<Slots, Reps> values;
                if (64 * r >= digits) {
                    for (int i = 0; i < Reps; i++)
                        values[i] = ring36().vec64_to_k0_dual(&extras[i][64 * r - digits]);
                } else {
                    if (!weights[r]) // Blind rings have zero lift weight.
                        continue;
                    u64 v[Reps][64];
                    for (int j = 0; j < 64; j++) {
                        u64 z[Reps]{};
#if defined(VERIFIER_ONLY) && defined(__AVX2__)
#if defined(__AVX512IFMA__)
                        __m512i sum{};
#else
                        __m256i low{}, high{};
#endif
                        for (int c = 0; c < 3; c++) {
                            auto a = weights[r][3 * j + c];
                            for (int i = 0; i < Limbs; i++, a >>= 6) {
                                auto p = coefficients[c * Limbs + i];
#if defined(__AVX512IFMA__)
                                auto limb = _mm512_set1_epi64(a & 63);
                                sum = _mm512_madd52lo_epu64(sum, limb, _mm512_load_si512(p));
#else
                                auto limb = _mm256_set1_epi64x(a & 63);
                                auto b = _mm256_load_si256((const __m256i *)p);
                                low = _mm256_add_epi64(low, _mm256_mul_epu32(limb, b));
                                high = _mm256_add_epi64(high, _mm256_mul_epu32(limb, _mm256_srli_epi64(b, 32)));
                                z[4] += (a & 63) * p[4];
#endif
                            }
                        }
#if defined(__AVX512IFMA__)
                        _mm512_mask_storeu_epi64(z, 31, sum);
#else
                        _mm256_storeu_si256((__m256i *)z, _mm256_add_epi64(low, _mm256_slli_epi64(high, 32)));
#endif
#else
                        for (int c = 0; c < 3; c++) {
                            auto a = weights[r][3 * j + c];
                            for (int i = 0; i < Limbs; i++, a >>= 6)
                                for (int k = 0; k < Reps; k++)
                                    z[k] += (a & 63) * betas[k][c * Limbs + i];
                        }
#endif
                        for (int k = 0; k < Reps; k++)
                            v[k][j] = q36_reduce(z[k]);
                    }
                    for (int k = 0; k < Reps; k++)
                        values[k] = ring36().vec64_to_k0_dual(v[k]);
                }
                if (t.prove) {
                    auto row = to_slots(&witness[64 * r]);
                    for (int i = 0; i < Reps; i++)
                        for (int s = 0; s < 8; s++)
                            sums[tid][i].add(values[i][s], row[s].c.data());
                    all[r] = values;
                } else
                    accumulate(r, values);
            }
        });
        if (t.prove) {
            for (int rep = 0; rep < Reps; rep++) {
                K full{};
                for (int tid = 0; tid < workers; tid++)
                    full = full + sums[tid][rep].value();
                u64 pad = pad_weight[rep];
                for (int i = 0; i < Planes; i++) {
                    full = full + to_slots(&witness[digits + (Aux + i) * 64])[rep].scale(pad);
                    pad = q36_mul(pad, Base);
                }
                for (int i = 1; i < 8; i++)
                    lift[rep].c[i] = full.c[i];
            }
            combine();
            par_for(total_r, [&](int r) { accumulate(r, all[r]); });
        }
        return f;
    }
};
