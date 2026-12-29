#pragma once
#include "delegation.hpp"

namespace delegation {
// Worker IDs are the ordered nonzero slots 1..n. Check every quorum at
// zero in both B4 primes against the very same images opened by SPLIFF.
inline bool honest(const Job &job) {
    auto [mode, sim, t, n] = job.profile;
    size_t words = job.words();
    if (job.extra.size() != n * words || job.pins.images.size() != words) return false;
    using Weights = array<u32, 5>;
    array<vector<Weights>, 2> quorums;
    for (int mask = 1; mask < 1 << n; ++mask) {
        if (std::popcount(unsigned(mask)) != t) continue;
        for (int pi = 0; pi < 2; ++pi) {
            u32 p = P_B4[pi];
            auto &weights = quorums[pi].emplace_back();
            for (int a = 0; a < n; ++a) if ((mask >> a) & 1) {
                u64 num = 1, den = 1;
                for (int b = 0; b < n; ++b) if (a != b && ((mask >> b) & 1)) {
                    num = num * (b + 1) % p;
                    den = den * (p + b - a) % p;
                }
                weights[a] = u32(num * mod_pow31(u32(den), p - 2, p) % p);
            }
        }
    }
    int half = job.cw() / 2;
    array<u8, 2 * K> valid{};
    par_for(2 * K, [&](int task) {
        int pi = task % 2;
        u32 p = P_B4[pi];
        size_t start = task * half;
        for (const auto &weights : quorums[pi])
            for (size_t i = start; i < start + half; ++i) {
                u64 sum = 0; // at most three products of 31-bit residues
                for (int a = 0; a < n; ++a) if (weights[a]) {
                    u32 c = job.extra[a * words + i];
                    if (c >= p) return;
                    sum += u64(c) * weights[a];
                }
                if (sum % p != job.pins.images[i]) return;
            }
        valid[task] = 1;
    });
    return std::all_of(valid.begin(), valid.end(), [](u8 x) { return x; });
}

#ifdef SPLIFF_ENABLE_METAL
// Private polynomial coefficients, independent across columns and primes.
// Seed mode expands a local XOF. Tape mode draws explicit random words.
struct Coefficients {
    Hash stream{"spliff/delegation/shamir/v1"};
    bool tape;
    u64 off = 0;
    array<u32, 1024> buf;
    size_t pos = buf.size();
    explicit Coefficients(bool tape) : tape(tape) {
        if (!tape) stream.put(os_urandom_32());
    }
    u32 draw(u32 p) {
        for (;;) {
            if (pos == buf.size()) {
                if (tape) arc4random_buf(buf.data(), sizeof(buf));
                else stream.get(buf.data(), sizeof(buf), off);
                off += sizeof(buf);
                pos = 0;
            }
            u32 v = buf[pos++] & 0x7fffffff;
            if (v < p) return v;
        }
    }
};

inline void share(Job &job, const SharedBlockB4Key &key,
                  std::span<const u32> bits, std::span<const i32> blind) {
    const auto &s = job.pub.shape;
    int t = job.profile.t, n = job.profile.n;
    int workers = std::min(2 * K, g_max_threads);
    par_for(workers, [&](int worker) {
        int rlen = key.blind_rings * 256;
        vector<i32> shares(n * s.H_blk);
        vector<i64> masks(n * rlen);
        vector<u32> image(key.cw);
        for (int task = worker; task < 2 * K; task += workers) {
            int col = task / 2, pi = task % 2;
            u32 p = P_B4[pi];
            int ab = col * s.B_blks;
            Coefficients rng(job.profile.mode == Tape);
            for (int j = 0; j < s.H_blk + rlen; ++j) {
                i64 secret = j < s.H_blk ? i64((bits[ab * (s.H_blk / 32) + j / 32] >> (j % 32)) & 1)
                                         : i64(blind[ab * rlen + j - s.H_blk]);
                u64 a = rng.draw(p), b = t == 3 ? rng.draw(p) : 0;
                for (int x = 1; x <= n; ++x) {
                    u32 y = u32((secret + p + x * (a + x * b)) % p);
                    if (j < s.H_blk) shares[(x - 1) * s.H_blk + j] = i32(y);
                    else masks[(x - 1) * rlen + j - s.H_blk] = y;
                }
            }
            for (int a = 0; a < n; ++a) {
                key.commit_signed_block_with_blind(&shares[a * s.H_blk], 1, &masks[a * rlen], image.data());
                int h = key.cw / 2;
                std::copy_n(image.data() + pi * h, h,
                            job.extra.data() + a * job.words() + col * key.cw + pi * h);
            }
        }
    });
    require(honest(job), "inconsistent worker images");
}
#endif
} // namespace delegation
