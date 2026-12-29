#pragma once
#include "../../prover/libspliff/include/spliff/stage1.hpp"
#include <CommonCrypto/CommonDigest.h>

// Shared between the two apps. The block order is column-major, then
// block, CRT modulus, module component and NTT frequency.
constexpr int Rank = 7, H = 65536, R = 256;
constexpr int Module = Rank * 256, CW = 2 * Module;
static_assert(P[0] == spliff::P_B4[0] && P[1] == spliff::P_B4[1]);

// Serialize named integers, never struct padding or pointers.
struct DagHash {
    vector<u32> words;
    void add(std::initializer_list<int> items) {
        for (int x : items)
            words.push_back(u32(x));
    }
    void list(const vector<int> &items) {
        words.push_back(items.size());
        words.insert(words.end(), items.begin(), items.end());
    }
    array<u8, 32> finish() const {
        array<u8, 32> out;
        CHECK(words.size() <= UINT32_MAX / sizeof(u32));
        CC_SHA256(words.data(), CC_LONG(words.size() * sizeof(u32)), out.data());
        return out;
    }
};

template <class U> static spliff::SharedBuf<U> view(Shared<U> &x) {
    spliff::SharedBuf<U> b;
    b.p = x.p;
    b.n = x.n;
    return b;
}
struct Key {
    spliff::SharedBlockB4Key a{Rank};
    int blocks;
    explicit Key(int m) : blocks(m / H) { CHECK(m > 0 && m % H == 0); }

#ifndef CHECK_ONLY
    void commit(Shared<u32> &w, Shared<u32> &c) const {
        int count = K * blocks;
        CHECK(c.n == size_t(count) * CW && w.n == size_t(count) * (H / 32));
        // Cap command duration for the large contract batches. Block
        // commitments have no column-dependent key or cross-block state.
        constexpr int limit = 32768;
        if (gpu && count > limit) {
            for (int begin = 0; begin < count; begin += limit) {
                @autoreleasepool {
                    int n = std::min(count - begin, limit);
                    Shared<u32> chunk(size_t(n) * (H / 32)), result(size_t(n) * CW);
                    memcpy(chunk.p, w.p + size_t(begin) * (H / 32), chunk.size());
                    commitBatch(chunk, result, n);
                    memcpy(c.p + size_t(begin) * CW, result.p, result.size());
                }
            }
        } else
            commitBatch(w, c, count);
    }
    void commitBatch(Shared<u32> &w, Shared<u32> &c, int count) const {
        Shared<u32> scratch(w.n);
        if (!gpu) {
            auto x = view(w), z = view(c), tmp = view(scratch);
            a.commit_blocks(x, count, z, true, tmp);
            return;
        }
        Shared<u32> compressed(a.compressed.n), lut(a.lut.n);
        Shared<spliff::Shoup31> tw(a.tw.n);
        memcpy(compressed.p, a.compressed.p, compressed.size());
        memcpy(lut.p, a.lut.p, lut.size());
        memcpy(tw.p, a.tw.p, tw.size());
        Batch b;
        array<u32, 4> cfg{256, u32(count), Rank, 0};
        b.run("swizzle_blk", 8, count / 8, 1, 256, {w, scratch}, cfg);
        b.run("compact8_blk", 32 * (count / 128), 2, 1, 128, {scratch, compressed, lut, tw, c}, cfg);
        b.wait();
    }
#endif

    // Evaluate A z + B r + e in the two NTT domains. Blinding and
    // data columns share the same integer lift across the CRT pair.
    template <class I, class Z = i16>
    void accumulate(u32 *dst, const Z *z, const I *noise, int stride = T, int rings = 256) const {
        for (int i = 0; i < 2; ++i) {
            u32 mod = P[i];
            u64 acc[Module]{};
            auto transform = [&](auto v, int stride, u32 *poly) {
                for (int j = 0; j < 256; ++j) {
                    int x = v[j * stride];
                    poly[j] = x < 0 ? mod + x : u32(x);
                }
                a.ntt[i].forward(poly);
            };
            auto mul = [&](auto data, int stride, const u32 *matrix, int rings) {
                for (int b = 0; b < rings; ++b) {
                    u32 poly[256];
                    transform(data + b * 256 * stride, stride, poly);
                    for (int j = 0; j < Module; ++j)
                        acc[j] += u64(matrix[b * Module + j]) * poly[j % 256];
                    if (b % 4 == 3)
                        for (auto &x : acc)
                            x %= mod;
                }
                for (int j = 0; j < Module; ++j)
                    acc[j] %= mod;
            };
            if (z)
                mul(z, stride, a.freq.data() + i * 256 * Module, rings);
            mul(noise, 1, a.blind_freq.data() + i * Rank * Module, Rank);
            for (int b = 0; b < Rank; ++b) {
                u32 e[256];
                transform(noise + Module + b * 256, 1, e);
                for (int j = 0; j < 256; ++j) {
                    auto &y = dst[i * Module + b * 256 + j];
                    y = (acc[b * 256 + j] + y + e[j]) % mod;
                }
            }
        }
    }
    bool check(const u32 *c, const i16 *z, const i32 *blind, const i8 *alpha) const {
        vector<u8> ok(blocks * T);
        par(blocks * T, [&](int task) {
            int b = task / T, t = task % T;
            u32 out[CW]{};
            auto r = blind + task * CW;
            for (int j = 0; j < CW; ++j)
                if (r[j] < -112 * 32512 || r[j] > 112 * 32512)
                    return;
            accumulate(out, z + b * H * T + t, r);
            i64 expected[CW]{};
            for (int k = 0; k < K; ++k) {
                auto src = c + (k * blocks + b) * CW;
                i64 x = alpha[k * T + t];
                for (int j = 0; j < CW; ++j)
                    expected[j] += x * src[j];
            }
            for (int j = 0; j < CW; ++j)
                if ((expected[j] - out[j]) % P[j / Module])
                    return;
            ok[task] = 1;
        });
        return std::find(ok.begin(), ok.end(), 0) == ok.end();
    }
};

struct Blind {
    vector<i8> noise;
    void add(const Key &key, u32 *c) {
        int count = K * key.blocks;
        noise.resize(size_t(count) * CW);
        array<u8, 32> seed;
        arc4random_buf(seed.data(), seed.size());
        par(count, [&](int block) {
            Hash h("apps/mlwe/sigma8/v1");
            h.put(seed);
            h.put(block);
            auto dst = noise.data() + block * CW;
            sample(h, dst);
            key.accumulate(c + block * CW, static_cast<const i16 *>(nullptr), dst);
        });
    }
    void fold(const Key &key, const i8 *alpha, i32 *out) const {
        par(key.blocks * T, [&](int task) {
            auto y = out + task * CW;
            std::fill_n(y, CW, 0);
            for (int k = 0; k < K; ++k) {
                auto src = noise.data() + (k * key.blocks + task / T) * CW;
                for (int j = 0; j < CW; ++j)
                    y[j] += int(src[j]) * alpha[k * T + task % T];
            }
        });
    }
    static void sample(const Hash &h, i8 *dst);
};
#include "cdt.hpp"

struct Projection {
    spliff::SharedBlockBin1 j;
    int blocks;
    explicit Projection(int m) : blocks(m / H) {}
    void expand(const Hash &h) {
        spliff::Hash seed(PC_WIRE_PREFIX "/apps/shared-bin1/v3");
        seed.put(h.digest());
        j.expand(seed);
    }
#ifndef CHECK_ONLY
    void project(Shared<u32> &w, Shared<i32> &y) const {
        int count = K * blocks;
        CHECK(y.n == size_t(count) * R);
        if (!gpu) {
            auto x = view(w);
            auto out = view(y);
            j.project_blocks(x, count, out, true);
            return;
        }
        Shared<u32> raw(j.raw.n);
        Shared<i32> bias(j.bias.n);
        memcpy(raw.p, j.raw.p, raw.size());
        memcpy(bias.p, j.bias.p, bias.size());
        Batch b;
        b.run("bin1_blk", R / 4, count / 4, 1, 128, {w, raw, bias, y}, {512, u32(count), 0, 0});
        b.wait();
    }
#endif
    bool check(const i32 *y, const i16 *z, const i8 *alpha) const {
        // Process four rows together. A checked coordinate in [-32512,32512]
        // has an exact signed-byte decomposition lo + 256 hi. A byte dot
        // with J is bounded by 128 H, so SDOT never overflows an i32 lane.
        vector<i8> signs(R * H);
        par(R, [&](int row) {
            auto x = j.raw.p + row * (H / 16), d = x + H / 32;
            for (int i = 0; i < H; ++i)
                signs[row * H + i] =
                    int((x[i / 32] >> (i % 32)) & 1) - int((d[i / 32] >> (i % 32)) & 1);
        });
        vector<u8> ok(blocks * T);
        par(blocks * T, [&](int task) {
            int b = task / T, t = task % T;
            vector<i8> lo(H), hi(H);
            for (int i = 0; i < H; ++i) {
                int v = z[(b * H + i) * T + t];
                lo[i] = i8(v);
                hi[i] = (v - int(lo[i])) / 256;
            }
            i64 rhs[R]{};
            for (int k = 0; k < K; ++k) {
                auto src = y + (k * blocks + b) * R;
                for (int row = 0; row < R; ++row)
                    rhs[row] += i64(src[row]) * alpha[k * T + t];
            }
            for (int row = 0; row < R; row += 4) {
                int32x4_t l[4]{}, h[4]{};
                for (int i = 0; i < H; i += 16) {
                    auto a = vld1q_s8(lo.data() + i);
                    auto b8 = vld1q_s8(hi.data() + i);
#pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        auto sign = vld1q_s8(signs.data() + (row + j) * H + i);
                        l[j] = vdotq_s32(l[j], sign, a);
                        h[j] = vdotq_s32(h[j], sign, b8);
                    }
                }
                for (int j = 0; j < 4; ++j)
                    if (i64(vaddvq_s32(l[j])) + 256ll * vaddvq_s32(h[j]) != rhs[row + j])
                        return;
            }
            ok[task] = 1;
        });
        return std::find(ok.begin(), ok.end(), 0) == ok.end();
    }
};
inline bool validBlocks(int m, int used, const u32 *c, const i32 *y, const i16 *z) {
    for (int block = 0; block < m / H * K; ++block) {
        i128 sq = 0;
        for (int j = 0; j < R; ++j) {
            i128 v = y[block * R + j];
            sq += v * v;
        }
        if (sq > i128(36) * 36 * H)
            return false;
        for (int j = 0; j < CW; ++j)
            if (c[block * CW + j] >= P[j / Module])
                return false;
    }
    i64 norm[T]{};
    for (int i = 0; i < m; ++i)
        for (int t = 0; t < T; ++t) {
            int x = z[i * T + t];
            if (std::abs(x) > 32512 || (i >= used && x))
                return false;
            norm[t] += i64(x) * x;
        }
    for (auto v : norm)
        if (v > i64(32512) * 32512 * used)
            return false;
    return true;
}
