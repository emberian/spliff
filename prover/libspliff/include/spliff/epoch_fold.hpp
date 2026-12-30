#pragma once
#include "stage1.hpp"

namespace spliff {
// Transpose 32 32-bit words per NEON lane. Bit zero of each
// output wire is the first node in the group.
template <int D = 16> inline void transpose_bit_planes(uint32x4_t *x) {
    for (int i = 0; i < 32; i += 2 * D)
        for (int j = i; j < i + D; ++j) {
            auto &a = x[j], &b = x[j + D];
            auto swap = (vshrq_n_u32(a, D) ^ b) & vdupq_n_u32(~0u / ((1u << D) + 1));
            a ^= vshlq_n_u32(swap, D);
            b ^= swap;
        }
    if constexpr (D > 1)
        transpose_bit_planes<D / 2>(x);
}

// Arithmetic diagnostic only. No transcript, commitments or proof of
// circuit constraints. The carry lives in the first T*width bit planes.
template<int Arity, int Outputs, int Bits> struct CheckedEpochFold {
    static constexpr int K = Arity, T = Outputs, width = Bits;
    static constexpr int shift = 1 << (width - 1), carry = T * width;
    static_assert(K % 8 == 0 && T <= 20 && width > 1 && width <= 30 && carry < K);
    const int rows, words;
    const char *domain;
    const bool metal;
    Int8Folder folder;
    SharedBuf<u32> packed;
    SharedBuf<i32> folded;
    int used = carry, number = 0;

    CheckedEpochFold(int n, const char *tag, bool gpu = false)
        : rows(n), words(n / 32), domain(tag), metal(gpu), folder(K, T, n, gpu),
          packed(K * words, gpu), folded(T * rows, gpu) {
        SPLIFF_CHECK(n > 0 && n % (metal ? 256 : 32) == 0);
        std::fill_n(packed.p, carry * words, 0u);
        // A zero signed accumulator sets only the high plane of each column.
        for (int t = 0; t < T; ++t)
            std::fill_n(packed.p + ((t + 1) * width - 1) * words, words, ~u32{});
    }

    // A binary subset lies between the sum of negatives and the sum
    // of positives. Never truncate a draw or resample on overflow.
    bool fits() const {
        if constexpr (K * 127 < shift) return true;
        for (int t = 0; t < T; ++t) {
            int lo = 0, hi = 0;
            for (int c = 0; c < K; ++c) {
                int a = folder.alpha[c * T + t];
                lo += std::min(a, 0);
                hi += std::max(a, 0);
            }
            if (lo < -shift || hi >= shift) return false;
        }
        return true;
    }

    void append_columns(std::span<const u32> cols) {
        SPLIFF_CHECK(cols.size() % words == 0);
        while (!cols.empty()) {
            int count = std::min<size_t>(K - used, cols.size() / words);
            std::copy_n(cols.data(), count * words, packed.p + used * words);
            cols = cols.subspan(count * words);
            used += count;
            if (used == K) reset();
        }
    }

    void reset() {
        SPLIFF_CHECK(used > carry && used <= K);
        std::fill_n(packed.p + used * words, (K - used) * words, 0u);
        Hash h(domain);
        h.put(number);
        h.bytes(packed.p, packed.byte_size());
        folder.sample(h);
        SPLIFF_CHECK(fits());
        if (metal) {
#if defined(SPLIFF_ENABLE_METAL) && defined(__OBJC__)
            @autoreleasepool { folder.fold_bits(packed, folded, rows, false); }
#else
            SPLIFF_CHECK(false);
#endif
        } else {
            folder.fold_cpu_raw(packed.p, folded.p, rows);
        }

        // Check a different row of the product against an exact dot product.
        int sample = (number * 7919) % rows;
        for (int t = 0; t < T; ++t) {
            int sum = 0;
            for (int c = 0; c < used; ++c)
                if ((packed[c * words + sample / 32] >> (sample % 32)) & 1)
                    sum += folder.alpha[c * T + t];
            SPLIFF_CHECK(folded[sample * T + t] == sum);
        }

        // Transpose four coordinates at once. Store the carry planes,
        // then recompose from those stored words and check all rows.
        for (int t = 0; t < T; t += 4)
            for (int w = 0; w < words; ++w) {
                uint32x4_t tile[32]{};
                int live = std::min(4, T - t);
                for (int j = 0; j < 32; ++j)
                    for (int k = 0; k < live; ++k)
                        tile[j][k] = folded[(32 * w + j) * T + t + k] + shift;
                transpose_bit_planes(tile);
                for (int b = 0; b < width; ++b)
                    for (int k = 0; k < live; ++k)
                        packed[((t + k) * width + b) * words + w] = tile[b][k];
                std::fill_n(tile, 32, vdupq_n_u32(0));
                for (int b = 0; b < width; ++b)
                    for (int k = 0; k < live; ++k)
                        tile[b][k] = packed[((t + k) * width + b) * words + w];
                transpose_bit_planes(tile);
                for (int j = 0; j < 32; ++j)
                    for (int k = 0; k < live; ++k)
                        SPLIFF_CHECK(int(tile[j][k]) - shift == folded[(32 * w + j) * T + t + k]);
            }
        ++number;
        used = T * width;
    }
};
} // namespace spliff
