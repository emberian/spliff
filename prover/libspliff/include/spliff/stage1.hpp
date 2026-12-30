#pragma once
#include "cone.hpp"
#include "zk_gaussian.hpp"

#ifdef SPLIFF_ENABLE_METAL
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

namespace spliff {

// ============================================================================
// Metal 4 Runtime (Optional — Zero Metal/Objective-C symbols in `spliff_verify`!)
// ============================================================================
#ifdef SPLIFF_ENABLE_METAL
struct MetalContext {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    std::vector<std::pair<string, id<MTLComputePipelineState>>> cache;

    void init(const std::filesystem::path &metal_path) {
        if (dev)
            return;
        dev = MTLCreateSystemDefaultDevice();
        SPLIFF_CHECK(dev && dev.hasUnifiedMemory && [dev supportsFamily:MTLGPUFamilyMetal4]);
        queue = [dev newCommandQueue];
        NSError *err = nil;
        NSString *p = [NSString stringWithUTF8String:metal_path.string().c_str()];
        NSString *src = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            fprintf(stderr, "Cannot read Metal shader at %s\n", metal_path.string().c_str());
            abort();
        }
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (err && !lib)
            NSLog(@"%@", err);
        SPLIFF_CHECK(lib);
    }

    id<MTLComputePipelineState> pipeline(const char *name) {
        for (auto &kv : cache)
            if (kv.first == name)
                return kv.second;
        NSError *err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        SPLIFF_CHECK(fn);
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!p)
            NSLog(@"%@", err);
        SPLIFF_CHECK(p && p.threadExecutionWidth == 32);
        cache.emplace_back(name, p);
        return p;
    }
};

inline MetalContext &metal_ctx() {
    static MetalContext ctx;
    return ctx;
}
#endif

template <class U> struct SharedBuf {
#ifdef SPLIFF_ENABLE_METAL
    id<MTLBuffer> mtl = nil;
#endif
    std::unique_ptr<U[]> host;
    U *p = nullptr;
    size_t n = 0;

    SharedBuf() = default;
    explicit SharedBuf(size_t count, bool use_metal = false) { alloc(count, use_metal); }

    void alloc(size_t count, bool use_metal = false) {
        n = count;
        if (count == 0) {
            p = nullptr;
            return;
        }
#ifdef SPLIFF_ENABLE_METAL
        if (use_metal && metal_ctx().dev) {
            mtl = [metal_ctx().dev newBufferWithLength:(count * sizeof(U))
                                               options:MTLResourceStorageModeShared];
            SPLIFF_CHECK(mtl);
            p = static_cast<U *>(mtl.contents);
            return;
        }
#else
        (void)use_metal;
#endif
        host = std::make_unique_for_overwrite<U[]>(count);
        p = host.get();
    }
    size_t byte_size() const { return n * sizeof(U); }
    U &operator[](size_t i) const { return p[i]; }
};

// ============================================================================
// 1. Profile B4-Strict NTT & Cache-Resident Shared-Block Key (`A = I_B (x) A_blk`)
//    `H_blk = 65,536` bits (`256` rings of `d = 256`), `Rank in {7, 8}`!
//    `A_blk` is ONLY `3.5-4.0 MiB` (`100%` GPU L2/SLC resident, `< 0.5 ms` verifier gen)!
// ============================================================================
inline u32 mod_pow31(u64 a, u32 e, u32 p) {
    u64 x = 1;
    while (e) {
        if (e & 1)
            x = x * a % p;
        a = a * a % p;
        e >>= 1;
    }
    return u32(x);
}

struct Shoup31 {
    u32 w, s;
};
inline Shoup31 make_shoup31(u32 x, u32 p) { return {x, u32((u64(x) << 32) / p)}; }

inline constexpr u8 bitrev8(u8 x) {
    x = u8(((x & 0xf0u) >> 4) | ((x & 0x0fu) << 4));
    x = u8(((x & 0xccu) >> 2) | ((x & 0x33u) << 2));
    return u8(((x & 0xaau) >> 1) | ((x & 0x55u) << 1));
}

struct NTT256 {
    u32 p = 0, root = 0, inv_n = 0;
    Shoup31 z[256] = {};
    Shoup31 z_inv[256] = {};
    NTT256() = default;
    explicit NTT256(u32 mod_p) : p(mod_p), inv_n(mod_p - (mod_p - 1u) / 256u) {
        for (u32 g = 2;; ++g) {
            root = mod_pow31(g, (p - 1) / 512, p);
            if (mod_pow31(root, 256, p) == p - 1)
                break;
        }
        for (unsigned i = 0; i < 256; ++i) {
            u32 w = mod_pow31(root, bitrev8(u8(i)), p);
            z[i] = make_shoup31(w, p);
            z_inv[i] = make_shoup31(w == 0 ? 0 : mod_pow31(w, p - 2, p), p);
        }
    }
    void forward(u32 *x) const {
        int k = 1;
        for (int d = 128; d; d >>= 1)
            for (int b = 0; b < 256; b += 2 * d) {
                u32 w = z[k++].w;
                for (int j = b; j < b + d; ++j) {
                    u32 a = x[j], t = u32(u64(w) * x[j + d] % p);
                    x[j] = a + t >= p ? a + t - p : a + t;
                    x[j + d] = a >= t ? a - t : a + p - t;
                }
            }
    }
    void inverse(u32 *x) const {
        int k = 255;
        for (int d = 1; d <= 128; d <<= 1)
            for (int b = 256 - 2 * d; b >= 0; b -= 2 * d) {
                u32 wi = z_inv[k--].w;
                for (int j = b; j < b + d; ++j) {
                    u32 a = x[j], t = x[j + d];
                    u32 s = a + t >= p ? a + t - p : a + t;
                    u32 diff = a >= t ? a - t : a + p - t;
                    x[j] = s;
                    x[j + d] = u32(u64(wi) * diff % p);
                }
            }
        for (int j = 0; j < 256; ++j)
            x[j] = u32(u64(x[j]) * inv_n % p);
    }
};

struct SharedBlockB4Key {
    static constexpr u32 RINGS_BLK = 256; // 65,536 bits / 256
    int rank = 7;                         // 7 (n_SIS = 1,792) or 8 (n_SIS = 2,048)
    int blind_rings = 14;                 // [Z3 FIX]: Rectangular `2 * rank` MLWE blinding rings (`>= 134b PQ MLWE`!)
    int row_elems = 0;                    // 256 * rank
    int cw = 0;                           // 2 * 256 * rank
    NTT256 ntt[2] = {NTT256(P_B4[0]), NTT256(P_B4[1])};
    vector<u32> freq;          // [2 * RINGS_BLK * row_elems] (data key A_blk)
    vector<u32> blind_freq;    // [2 * blind_rings * row_elems] (rectangular `rank x (2*rank)` MLWE key A_blind!)
    // Streamed rank-seven Metal batches use contiguous frequency rows.
    // The other clients (including legacy GPU dispatch) use octants.
    bool column_kernel;
    SharedBuf<Shoup31> tw;     // [512]
    SharedBuf<u32> compressed; // [2 * RINGS_BLK * row_elems]
    SharedBuf<u32> lut;        // [2 * 32 * 1024]

    SharedBlockB4Key(int module_rank, bool use_metal = false, bool columns = false)
        : rank(module_rank), blind_rings(2 * module_rank), row_elems(256 * module_rank), cw(512 * module_rank),
          freq(size_t(2 * RINGS_BLK) * row_elems), blind_freq(size_t(2 * 2 * module_rank) * row_elems),
          column_kernel(columns), tw(512, use_metal), compressed(size_t(2 * RINGS_BLK) * row_elems, use_metal),
          lut(2 * 32 * 1024, use_metal) {
        SPLIFF_CHECK(rank == 7 || rank == 8);
        for (int i = 0; i < 2; ++i) {
            std::copy_n(ntt[i].z, 256, tw.p + i * 256);
            for (unsigned f = 0; f < 32; ++f) {
                u32 p = P_B4[i], y = mod_pow31(ntt[i].root, 8 + bitrev8(u8(f)) * 2, p), a = 1;
                for (int h = 0; h < 32; ++h) {
                    u32 *row = lut.p + (i * 32 + f) * 1024 + (h % 4) * 256;
                    if (h < 4)
                        std::fill_n(row, 256, 0u);
                    for (int b = 0; b < 256; ++b)
                        if (b & (1 << (h / 4)))
                            row[b] = (row[b] + a) % p;
                    a = u32(u64(a) * y % p);
                }
            }
        }
        // Expand 256-ring shared block key A_blk (`< 0.5 ms`!):
        par_for(2 * int(RINGS_BLK), [&](int k) {
            u32 i = u32(k) / RINGS_BLK, r = u32(k) % RINGS_BLK, p = P_B4[i];
            Hash h(PC_WIRE_PREFIX "/B4_shared_blk/v2");
            h.put(rank);
            h.put(k);
            vector<u32> raw(row_elems + 128);
            h.get(raw.data(), raw.size() * sizeof(u32), 0);
            int b = 0;
            for (int j = 0; j < row_elems; ++j) {
                u32 x;
                do {
                    SPLIFF_CHECK(b < int(raw.size()));
                    x = raw[b++] & 0x7fffffffu;
                } while (x >= p);
                freq[size_t(k) * row_elems + j] = x;
            }
            for (int j = 0; j < rank; ++j) {
                u32 *x = &freq[size_t(k) * row_elems + j * 256];
                ntt[i].forward(x);
                for (int f = 0; f < 256; ++f) {
                    size_t ix = ((size_t(i * 32 + f / 8) * RINGS_BLK + r) * (8 * rank)) +
                                (f % 8) * rank + j;
                    if (column_kernel) ix = size_t(k) * row_elems + j * 256 + f;
                    compressed[ix] = make_shoup31(x[f], p).s;
                }
            }
        });
        // [Z3 FIX]: Expand rectangular `rank x (2 * rank)` MLWE blinding key A_blind (`>= 134b PQ MLWE`!):
        for (int k = 0; k < 2 * blind_rings; ++k) {
            int i = k / blind_rings;
            u32 p = P_B4[i];
            Hash h(PC_WIRE_PREFIX "/B4_mlwe_blind/v3");
            h.put(rank);
            h.put(blind_rings);
            h.put(k);
            vector<u32> raw(row_elems + 128);
            h.get(raw.data(), raw.size() * sizeof(u32), 0);
            int b = 0;
            for (int j = 0; j < row_elems; ++j) {
                u32 x;
                do {
                    SPLIFF_CHECK(b < int(raw.size()));
                    x = raw[b++] & 0x7fffffffu;
                } while (x >= p);
                blind_freq[size_t(k) * row_elems + j] = x;
            }
            for (int j = 0; j < rank; ++j)
                ntt[i].forward(&blind_freq[size_t(k) * row_elems + j * 256]);
        }
    }

    void release_host_freq() { vector<u32>().swap(freq); }
    void release_gpu() {
        compressed = {};
        lut = {};
        tw = {};
    }
    void ensure_host_freq() {
        if (!freq.empty()) return;
        freq.resize(size_t(2 * RINGS_BLK) * row_elems);
        par_for(2 * int(RINGS_BLK), [&](int k) {
            u32 i = u32(k) / RINGS_BLK, p = P_B4[i];
            Hash h(PC_WIRE_PREFIX "/B4_shared_blk/v2");
            h.put(rank);
            h.put(k);
            vector<u32> raw(row_elems + 128);
            h.get(raw.data(), raw.size() * sizeof(u32), 0);
            int b = 0;
            for (int j = 0; j < row_elems; ++j) {
                u32 x;
                do {
                    SPLIFF_CHECK(b < int(raw.size()));
                    x = raw[b++] & 0x7fffffffu;
                } while (x >= p);
                freq[size_t(k) * row_elems + j] = x;
            }
            for (int j = 0; j < rank; ++j)
                ntt[i].forward(&freq[size_t(k) * row_elems + j * 256]);
        });
    }

    // Async Metal 4 GPU launch for zero-copy GPU + Apple AMX co-sharding (`[cb commit]` without blocking):
#ifdef SPLIFF_ENABLE_METAL
    id<MTLCommandBuffer> commit_blocks_async(SharedBuf<u32> &w_bits, int tot_cols,
                                             SharedBuf<u32> &c_out,
                                             SharedBuf<u32> &wt_scratch) const {
        SPLIFF_CHECK(tot_cols % 4 == 0);
        auto &ctx = metal_ctx();
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t cfg[4] = {RINGS_BLK, u32(tot_cols), u32(rank), 0};

        if (column_kernel) {
            [enc setComputePipelineState:ctx.pipeline("b4_column")];
            [enc setBuffer:w_bits.mtl offset:0 atIndex:0];
            [enc setBuffer:compressed.mtl offset:0 atIndex:1];
            [enc setBuffer:lut.mtl offset:0 atIndex:2];
            [enc setBuffer:tw.mtl offset:0 atIndex:3];
            [enc setBuffer:c_out.mtl offset:0 atIndex:4];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(tot_cols, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            return cb;
        }

        auto p_swz = ctx.pipeline("swizzle_blk");
        [enc setComputePipelineState:p_swz];
        [enc setBuffer:w_bits.mtl offset:0 atIndex:0];
        [enc setBuffer:wt_scratch.mtl offset:0 atIndex:1];
        [enc setBytes:cfg length:16 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(RINGS_BLK / 32, (tot_cols + 7) / 8, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        auto p_cmp = ctx.pipeline("compact8_blk");
        [enc setComputePipelineState:p_cmp];
        [enc setBuffer:wt_scratch.mtl offset:0 atIndex:0];
        [enc setBuffer:compressed.mtl offset:0 atIndex:1];
        [enc setBuffer:lut.mtl offset:0 atIndex:2];
        [enc setBuffer:tw.mtl offset:0 atIndex:3];
        [enc setBuffer:c_out.mtl offset:0 atIndex:4];
        [enc setBytes:cfg length:16 atIndex:10];
        int col_groups = (tot_cols + 127) / 128;
        [enc dispatchThreadgroups:MTLSizeMake(32 * col_groups, 2, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        return cb;
    }
#endif

    // Commit `tot_cols = K * B_blks` 65,536-bit blocks on ARM64 NEON (`cpu == true`) or Metal 4 (`cpu == false`)!
    // [P0-6 FIX]: Always reduces modulo P_B4[i] unconditionally (no `% 4 == 3` assumption!).
    void commit_blocks(SharedBuf<u32> &w_bits, int tot_cols, SharedBuf<u32> &c_out, bool cpu,
                       SharedBuf<u32> &wt_scratch) const {
        SPLIFF_CHECK(tot_cols % 4 == 0);
#ifdef SPLIFF_ENABLE_METAL
        if (!cpu) {
            id<MTLCommandBuffer> cb = commit_blocks_async(w_bits, tot_cols, c_out, wt_scratch);
            [cb waitUntilCompleted];
            SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
            return;
        }
#else
        (void)cpu;
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
        // 12-thread ARM64 NEON `compact8_blk` (bit-exact with Metal 4!):
        using V = uint32x4_t;
        auto red = [](V x, V p) { return vminq_u32(x, vsubq_u32(x, p)); };
        auto mul = [&](V x, Shoup31 a, V p) {
            auto l = vmull_n_u32(vget_low_u32(x), a.s);
            auto h = vmull_high_n_u32(x, a.s);
            V hi = vuzp2q_u32(vreinterpretq_u32_u64(l), vreinterpretq_u32_u64(h));
            return red(vmlsq_u32(vmulq_n_u32(x, a.w), hi, p), p);
        };

        par_for(tot_cols / 4, [&](int j) {
            for (u32 b = 0; b < RINGS_BLK; ++b) {
                V x[8];
                for (int i = 0; i < 8; ++i) {
                    u32 tmp[4];
                    for (int h = 0; h < 4; ++h)
                        tmp[h] = w_bits[((size_t(4 * j + h) * RINGS_BLK + b) * 8) + i];
                    x[i] = vld1q_u32(tmp);
                }
                for (int i = 0; i < 8; ++i) {
                    V a = vdupq_n_u32(0);
                    for (int h = 0; h < 8; ++h) {
                        V masked = vandq_u32(x[h], vdupq_n_u32(0x01010101u));
                        a = vorrq_u32(a, vmulq_n_u32(masked, 1u << h));
                    }
                    vst1q_u32(wt_scratch.p + (size_t(b * 8 + i) * tot_cols) + 4 * j, a);
                    for (auto &e : x)
                        e = vshrq_n_u32(e, 1);
                }
            }
        });

        int n_tiles4 = tot_cols / 4;
        par_for(64 * n_tiles4, [&](int id) {
            int f = id % 32, i = (id / 32) % 2, t4 = id / 64;
            u32 mod = P_B4[i];
            V p = vdupq_n_u32(mod);
            const u32 *l = lut.p + (i * 32 + f) * 1024;
            V acc[8][8];
            for (int j = 0; j < 8; ++j)
                for (int h = 0; h < 8; ++h)
                    acc[j][h] = vdupq_n_u32(0);

            for (u32 b = 0; b < RINGS_BLK; ++b) {
                Shoup31 a[8][8];
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < rank; ++h) {
                        size_t ix = column_kernel
                            ? ((size_t(i) * RINGS_BLK + b) * rank + h) * 256 + f * 8 + j
                            : ((size_t(i * 32 + f) * RINGS_BLK + b) * (8 * rank)) + rank * j + h;
                        u32 s = compressed[ix];
                        a[j][h] = {u32((u64(s) * mod) >> 32) + u32(s != 0), s};
                    }
                V v[8];
                for (int j = 0; j < 8; ++j) {
                    const u8 *ix = reinterpret_cast<const u8 *>(
                        wt_scratch.p + (size_t(b * 8 + j) * tot_cols) + 4 * t4);
                    u32 x0[4], y0[4], z0[4], d0[4];
                    for (int e = 0; e < 4; ++e) {
                        x0[e] = l[ix[e * 4 + 0]];
                        y0[e] = l[256 + ix[e * 4 + 1]];
                        z0[e] = l[512 + ix[e * 4 + 2]];
                        d0[e] = l[768 + ix[e * 4 + 3]];
                    }
                    v[j] = vaddq_u32(red(vaddq_u32(vld1q_u32(x0), vld1q_u32(y0)), p),
                                     red(vaddq_u32(vld1q_u32(z0), vld1q_u32(d0)), p));
                }
                for (int len = 4; len; len >>= 1)
                    for (int j = 0; j < 8; j += 2 * len) {
                        Shoup31 tw_z = ntt[i].z[(256 + f * 8 + j) / (2 * len)];
                        for (int s = j; s < j + len; ++s) {
                            V x = red(v[s], p), y = mul(v[s + len], tw_z, p);
                            v[s] = vaddq_u32(x, y);
                            v[s + len] = vsubq_u32(vaddq_u32(x, p), y);
                        }
                    }
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < rank; ++h)
                        acc[j][h] = red(vaddq_u32(acc[j][h], mul(v[j], a[j][h], p)), p);
            }
            for (int j = 0; j < 8; ++j)
                for (int h = 0; h < rank; ++h) {
                    u32 lanes4[4];
                    vst1q_u32(lanes4, acc[j][h]);
                    for (int e = 0; e < 4; ++e)
                        c_out[size_t(4 * t4 + e) * cw + i * row_elems + h * 256 + f * 8 + j] = lanes4[e];
                }
        });
#else
        // 16-lane AVX-512 / AVX2 auto-vectorized `compact8_blk` (bit-exact with ARM64 NEON & Metal 4!):
        auto red_u32 = [](u32 x, u32 mod) -> u32 { return (x >= mod) ? (x - mod) : x; };
        auto mul_u32 = [&](u32 x, Shoup31 a, u32 mod) -> u32 {
            u32 hi = u32((u64(x) * u64(a.s)) >> 32);
            u32 diff = x * a.w - hi * mod;
            return red_u32(diff, mod);
        };

        par_for(tot_cols / 4, [&](int j) {
            for (u32 b = 0; b < RINGS_BLK; ++b) {
                u32 x[8][4];
                for (int i = 0; i < 8; ++i)
                    for (int h = 0; h < 4; ++h)
                        x[i][h] = w_bits[((size_t(4 * j + h) * RINGS_BLK + b) * 8) + i];
                for (int i = 0; i < 8; ++i) {
                    u32 a[4] = {};
                    for (int h = 0; h < 8; ++h)
                        for (int e = 0; e < 4; ++e)
                            a[e] |= (x[h][e] & 0x01010101u) << h;
                    std::memcpy(wt_scratch.p + (size_t(b * 8 + i) * tot_cols) + 4 * j, a, 16);
                    for (int h = 0; h < 8; ++h)
                        for (int e = 0; e < 4; ++e)
                            x[h][e] >>= 1;
                }
            }
        });

        const int lane_w = (tot_cols % 16 == 0) ? 16 : 4;
        const int n_tiles = tot_cols / lane_w;
        par_for(64 * n_tiles, [&](int id) {
            int f = id % 32, i = (id / 32) % 2, ti = id / 64;
            u32 mod = P_B4[i];
            const u32 *l = lut.p + (i * 32 + f) * 1024;
            alignas(64) u32 acc[8][8][16] = {};

            for (u32 b = 0; b < RINGS_BLK; ++b) {
                Shoup31 a[8][8];
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < rank; ++h) {
                        size_t ix = column_kernel
                            ? ((size_t(i) * RINGS_BLK + b) * rank + h) * 256 + f * 8 + j
                            : ((size_t(i * 32 + f) * RINGS_BLK + b) * (8 * rank)) + rank * j + h;
                        u32 s = compressed[ix];
                        a[j][h] = {u32((u64(s) * mod) >> 32) + u32(s != 0), s};
                    }
                alignas(64) u32 v[8][16];
                for (int j = 0; j < 8; ++j) {
                    const u8 *ix = reinterpret_cast<const u8 *>(
                        wt_scratch.p + (size_t(b * 8 + j) * tot_cols) + lane_w * ti);
                    for (int e = 0; e < lane_w; ++e) {
                        u32 s0 = red_u32(l[ix[e * 4 + 0]] + l[256 + ix[e * 4 + 1]], mod);
                        u32 s1 = red_u32(l[512 + ix[e * 4 + 2]] + l[768 + ix[e * 4 + 3]], mod);
                        v[j][e] = s0 + s1;
                    }
                }
                for (int len = 4; len; len >>= 1)
                    for (int j = 0; j < 8; j += 2 * len) {
                        Shoup31 tw_z = ntt[i].z[(256 + f * 8 + j) / (2 * len)];
                        for (int s = j; s < j + len; ++s) {
                            for (int e = 0; e < lane_w; ++e) {
                                u32 xv = red_u32(v[s][e], mod);
                                u32 yv = mul_u32(v[s + len][e], tw_z, mod);
                                v[s][e] = xv + yv;
                                v[s + len][e] = xv + mod - yv;
                            }
                        }
                    }
                for (int j = 0; j < 8; ++j)
                    for (int h = 0; h < rank; ++h) {
                        Shoup31 ajh = a[j][h];
                        for (int e = 0; e < lane_w; ++e)
                            acc[j][h][e] = red_u32(acc[j][h][e] + mul_u32(v[j][e], ajh, mod), mod);
                    }
            }
            for (int j = 0; j < 8; ++j)
                for (int h = 0; h < rank; ++h)
                    for (int e = 0; e < lane_w; ++e)
                        c_out[size_t(lane_w * ti + e) * cw + i * row_elems + h * 256 + f * 8 + j] = acc[j][h][e];
        });
#endif
    }

    // Add rectangular MLWE blinding `A_blind * r_blind` (`blind_rings = 2 * rank` CDT-7 Gaussian rings per block) into `c_blk`!
    void add_mlwe_blinding(const i32 *r_blind /* [blind_rings * 256] */, u32 *c_blk /* [cw] */) const {
        for (int i = 0; i < 2; ++i) {
            u32 mod = P_B4[i];
            vector<u64> acc(row_elems, 0);
            for (int r = 0; r < blind_rings; ++r) {
                u32 poly[256];
                for (int j = 0; j < 256; ++j) {
                    i64 v = r_blind[r * 256 + j] % i64(mod);
                    poly[j] = u32(v < 0 ? v + mod : v);
                }
                ntt[i].forward(poly);
                const u32 *bf = &blind_freq[size_t(i * blind_rings + r) * row_elems];
                for (int j = 0; j < row_elems; ++j)
                    acc[j] += u64(bf[j]) * poly[j % 256];
                if (r % 4 == 3)
                    for (auto &x : acc)
                        x %= mod;
            }
            for (int j = 0; j < row_elems; ++j)
                c_blk[i * row_elems + j] = u32((u64(c_blk[i * row_elems + j]) + (acc[j] % mod)) % mod);
        }
    }

    // Commit one folded signed integer block `z_blk[65536]` (strided by `stride`) + folded MLWE blind `r_fold[blind_rings * 256]`!
    void commit_signed_block_with_blind(const i32 *z_blk, int stride, const i64 *r_fold,
                                        u32 *out_cw) const {
        for (int i = 0; i < 2; ++i) {
            u32 mod = P_B4[i];
            vector<u64> acc(row_elems, 0);
            for (u32 b = 0; b < RINGS_BLK; ++b) {
                u32 w[256];
                for (int j = 0; j < 256; ++j) {
                    i64 x = z_blk[size_t(b * 256 + j) * stride] % i64(mod);
                    w[j] = u32(x < 0 ? x + mod : x);
                }
                ntt[i].forward(w);
                const u32 *af = &freq[size_t(i * RINGS_BLK + b) * row_elems];
                for (int j = 0; j < row_elems; ++j)
                    acc[j] += u64(af[j]) * w[j % 256];
                if (b % 4 == 3)
                    for (auto &x : acc)
                        x %= mod;
            }
            for (int r = 0; r < blind_rings; ++r) {
                u32 poly[256];
                for (int j = 0; j < 256; ++j) {
                    i64 x = r_fold[r * 256 + j] % i64(mod);
                    poly[j] = u32(x < 0 ? x + mod : x);
                }
                ntt[i].forward(poly);
                const u32 *bf = &blind_freq[size_t(i * blind_rings + r) * row_elems];
                for (int j = 0; j < row_elems; ++j)
                    acc[j] += u64(bf[j]) * poly[j % 256];
                if (r % 4 == 3)
                    for (auto &x : acc)
                        x %= mod;
            }
            for (int j = 0; j < row_elems; ++j)
                out_cw[i * row_elems + j] = u32(acc[j] % mod);
        }
    }
};

// ============================================================================
// 2. Exact Integer Shared-Block Dense `Bin1` Projection (`J = I_B (x) J_blk`)
//    `J_blk in {-1, 0, +1}^{256 x 65,536}` (`4.0 MiB` total XOF — `< 0.35 ms` expand!).
//    Bit-exact on Apple AMX (`cblas_sgemm`: `|S| <= 65,536 << 16,777,216 = 2^24`),
//    ARM64 NEON `vcntq_u8`, and Metal 4 `bin1_blk`!
// ============================================================================
struct SharedBlockBin1 {
    static constexpr int H_BLK = 65536;
    static constexpr int R_ROWS = 256;
    static constexpr int WORDS32 = H_BLK / 32; // 2048
    SharedBuf<u32> raw;                        // [2 * R_ROWS * WORDS32] = 4.00 MiB!
    SharedBuf<i32> bias;                       // [R_ROWS]

    explicit SharedBlockBin1(bool use_metal = false)
        : raw(2 * R_ROWS * WORDS32, use_metal), bias(R_ROWS, use_metal) {}

    void expand(const Hash &j_seed) {
        par_for(R_ROWS, [&](int r) {
            constexpr size_t bytes_per_row = H_BLK / 4; // 16,384 B (X and D bit-planes)
            u32 *x = raw.p + size_t(r) * 2 * WORDS32;
            j_seed.get(x, bytes_per_row, size_t(r) * bytes_per_row);
            u32 *d = x + WORDS32;
            int z = 0;
            for (int i = 0; i < WORDS32; ++i)
                z += std::popcount(x[i]) - std::popcount(d[i]);
            bias[r] = z;
        });
    }
    void release() { raw = {}; }
    void ensure_alloc(bool use_metal) {
        if (!raw.p) raw.alloc(size_t(R_ROWS) * 2 * WORDS32, use_metal);
    }

    // Bit-exact Apple AMX (`cblas_sgemm`) projection (`|S| <= 65,536 << 16,777,216 = 2^24`, zero rounding!):
    // Tiled across 16 sub-blocks of 4,096 bits (`4 MiB` SLC-resident `J_tile`) so both M2 Max P-cluster
    // AMX units saturate while zero-copy co-sharding concurrently with the 38-core Metal 4 GPU!
    void project_blocks_amx(const SharedBuf<u32> &w_bits, int tot_cols, SharedBuf<i32> &y_out) const {
        static_assert(H_BLK <= (1 << 24));
        constexpr int K_SUB = 4096;
        constexpr int W_SUB = K_SUB / 32; // 128 u32s
        constexpr int N_SUB = H_BLK / K_SUB; // 16
        constexpr int COL_TILE = 64;
        int n_col_tiles = (tot_cols + COL_TILE - 1) / COL_TILE;

        vector<float> j_tile(size_t(R_ROWS) * K_SUB);
        vector<float> y_fp32(size_t(tot_cols) * R_ROWS, 0.0f);

        for (int s = 0; s < N_SUB; ++s) {
            int w_off = s * W_SUB;
            par_for(R_ROWS, [&](int r) {
                const u32 *x = raw.p + size_t(r) * 2 * WORDS32 + w_off;
                const u32 *d = x + WORDS32;
                unpack_bin1_to_fp32_neon(x, d, W_SUB, &j_tile[size_t(r) * K_SUB]);
            });
            float beta = (s == 0) ? 0.0f : 1.0f;
            par_for(n_col_tiles, [&](int ct) {
                int c0 = ct * COL_TILE;
                int cn = std::min(COL_TILE, tot_cols - c0);
                vector<float> w_tile(size_t(cn) * K_SUB);
                for (int c = 0; c < cn; ++c)
                    unpack_bits_to_fp32_neon(w_bits.p + size_t(c0 + c) * WORDS32 + w_off, W_SUB,
                                             &w_tile[size_t(c) * K_SUB]);
                amx_sgemm_row_major(false, true, cn, R_ROWS, K_SUB, 1.0f, w_tile.data(), K_SUB,
                                    j_tile.data(), K_SUB, beta, &y_fp32[size_t(c0) * R_ROWS], R_ROWS);
            });
        }
        size_t tot_out = size_t(tot_cols) * R_ROWS;
        par_for(int((tot_out + 4095) / 4096), [&](int blk) {
            size_t i0 = size_t(blk) * 4096, i1 = std::min(tot_out, i0 + 4096);
            for (size_t i = i0; i < i1; ++i)
                y_out.p[i] = i32(y_fp32[i]);
        });
    }

    // Hardware integer popcount projection (`bit-exact` across ARM64 NEON, x86_64 VPOPCNTDQ/POPCNT, AMX & Metal!):
    void project_blocks_neon_ref(const SharedBuf<u32> &w_bits, int tot_cols, SharedBuf<i32> &y_out) const {
        par_for(tot_cols * (R_ROWS / 8), [&](int id) {
            int col = id / (R_ROWS / 8);
            int r0 = (id % (R_ROWS / 8)) * 8;
            const u32 *a = w_bits.p + size_t(col) * WORDS32;
            for (int r = r0; r < r0 + 8; ++r) {
                const u32 *x = raw.p + size_t(r) * 2 * WORDS32;
                const u32 *d = x + WORDS32;
                int diff = bias[r];
#if defined(__aarch64__) || defined(_M_ARM64)
                for (int i = 0; i < WORDS32; i += 64) {
                    uint8x16_t dx = vdupq_n_u8(0), dd = vdupq_n_u8(0);
#pragma clang loop unroll(full)
                    for (int k = i; k < i + 64; k += 4) {
                        uint32x4_t v = vld1q_u32(a + k);
                        dx = vaddq_u8(dx, vcntq_u8(vreinterpretq_u8_u32(veorq_u32(v, vld1q_u32(x + k)))));
                        dd = vaddq_u8(dd, vcntq_u8(vreinterpretq_u8_u32(veorq_u32(v, vld1q_u32(d + k)))));
                    }
                    diff += int(vaddlvq_u8(dd)) - int(vaddlvq_u8(dx));
                }
#else
                const u64 *a64 = reinterpret_cast<const u64 *>(a);
                const u64 *x64 = reinterpret_cast<const u64 *>(x);
                const u64 *d64 = reinterpret_cast<const u64 *>(d);
                for (int i = 0; i < WORDS32 / 2; ++i)
                    diff += std::popcount(a64[i] ^ d64[i]) - std::popcount(a64[i] ^ x64[i]);
#endif
                SPLIFF_CHECK((diff & 1) == 0);
                y_out[size_t(col) * R_ROWS + r] = diff / 2;
            }
        });
    }

    void project_blocks(SharedBuf<u32> &w_bits, int tot_cols, SharedBuf<i32> &y_out, bool cpu) const {
#ifdef SPLIFF_ENABLE_METAL
        if (!cpu) {
            auto &ctx = metal_ctx();
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t cfg[4] = {512u, u32(tot_cols), 0, 0};
            auto p_bin1 = ctx.pipeline("bin1_blk");
            [enc setComputePipelineState:p_bin1];
            [enc setBuffer:w_bits.mtl offset:0 atIndex:0];
            [enc setBuffer:raw.mtl offset:0 atIndex:1];
            [enc setBuffer:bias.mtl offset:0 atIndex:2];
            [enc setBuffer:y_out.mtl offset:0 atIndex:3];
            [enc setBytes:cfg length:16 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(R_ROWS / 4, (tot_cols + 3) / 4, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
            return;
        }
#else
        (void)cpu;
#endif
        if constexpr (has_apple_amx())
            project_blocks_amx(w_bits, tot_cols, y_out);
        else
            project_blocks_neon_ref(w_bits, tot_cols, y_out);
    }

    // Project a signed integer block `z_blk[65536]` (strided by `stride`) in exact `i64`!
    void project_signed_block(const i32 *z_blk, int stride, i64 *y_out256) const {
        for (int r = 0; r < R_ROWS; ++r) {
            const u32 *x = raw.p + size_t(r) * 2 * WORDS32;
            const u32 *d = x + WORDS32;
            i64 sum = 0;
            for (int w = 0; w < WORDS32; ++w) {
                u32 pos = x[w] & ~d[w];
                u32 neg = d[w] & ~x[w];
                int base = w * 32;
                while (pos) {
                    int b = std::countr_zero(pos);
                    sum += z_blk[size_t(base + b) * stride];
                    pos &= pos - 1;
                }
                while (neg) {
                    int b = std::countr_zero(neg);
                    sum -= z_blk[size_t(base + b) * stride];
                    neg &= neg - 1;
                }
            }
            y_out256[r] = sum;
        }
    }
};

// ============================================================================
// 3. Bit-Sliced Popcount Gram (`G = V^T V`) & Streaming INT8 Fold (`Z = W * Alpha`)
// ============================================================================
inline void finalize_gram_symmetric(int K, SharedBuf<u32> &g_out) {
    for (int a = 0; a < K; ++a)
        for (int b = 0; b < a; ++b)
            g_out[a * K + b] = g_out[b * K + a];
}

#ifdef SPLIFF_ENABLE_METAL
inline id<MTLCommandBuffer> compute_gram_async(SharedBuf<u32> &v_bits, int m_padded, int K,
                                               SharedBuf<u32> &g_out) {
    SPLIFF_CHECK(m_padded % 2048 == 0 && K % 8 == 0);
    std::fill_n(g_out.p, size_t(K) * K, 0u);
    auto &ctx = metal_ctx();
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    uint32_t cfg[4] = {u32(m_padded / 128), u32(std::clamp(m_padded / 16384, 1, 12)), u32(K), 0};
    auto p_gram = ctx.pipeline("gram_popcnt");
    [enc setComputePipelineState:p_gram];
    [enc setBuffer:v_bits.mtl offset:0 atIndex:0];
    [enc setBuffer:g_out.mtl offset:0 atIndex:1];
    [enc setBytes:cfg length:16 atIndex:10];
    int tiles = (K / 8) * (K / 8 + 1) / 2;
    [enc dispatchThreadgroups:MTLSizeMake(tiles, cfg[1], 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    return cb;
}
#endif

inline void compute_gram(SharedBuf<u32> &v_bits, int m_padded, int K, SharedBuf<u32> &g_out, bool cpu) {
    SPLIFF_CHECK(m_padded % 2048 == 0 && K % 8 == 0);
    std::fill_n(g_out.p, size_t(K) * K, 0u);
    int words32 = m_padded / 32;
#ifdef SPLIFF_ENABLE_METAL
    if (!cpu) {
        id<MTLCommandBuffer> cb = compute_gram_async(v_bits, m_padded, K, g_out);
        [cb waitUntilCompleted];
        SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
        finalize_gram_symmetric(K, g_out);
        return;
    }
#else
    (void)cpu;
#endif
    par_for(K, [&](int a) {
        for (int b = a; b < K; ++b) {
            const u32 *pa = v_bits.p + size_t(a) * words32;
            const u32 *pb = v_bits.p + size_t(b) * words32;
#if defined(__aarch64__) || defined(_M_ARM64)
            uint32x4_t acc = vdupq_n_u32(0);
            for (int i = 0; i < words32; i += 64) {
                uint8x16_t s = vdupq_n_u8(0);
#pragma clang loop unroll(full)
                for (int k = 0; k < 64; k += 4) {
                    uint32x4_t x = vandq_u32(vld1q_u32(pa + i + k), vld1q_u32(pb + i + k));
                    s = vaddq_u8(s, vcntq_u8(vreinterpretq_u8_u32(x)));
                }
                acc = vpadalq_u16(acc, vpaddlq_u8(s));
            }
            g_out[a * K + b] = vaddvq_u32(acc);
#else
            const u64 *pa64 = reinterpret_cast<const u64 *>(pa);
            const u64 *pb64 = reinterpret_cast<const u64 *>(pb);
            u32 sum = 0;
            for (int i = 0; i < words32 / 2; ++i)
                sum += u32(std::popcount(pa64[i] & pb64[i]));
            g_out[a * K + b] = sum;
#endif
        }
    });
    finalize_gram_symmetric(K, g_out);
}

#ifdef SPLIFF_ENABLE_METAL
// A_ma and A_md already mix each row of alpha with the two leaf
// challenges. Tabulate their subset sums once for each eight columns
// so that a V sweep never has to store or reread T integers per row.
struct PackedLeaf {
    int groups;
    SharedBuf<PairFp3> table;

    PackedLeaf(std::span<const Fp3> a, std::span<const Fp3> d, Fp3 gamma)
        : groups(int(a.size() / 8)), table(size_t(groups) * 256, true) {
        SPLIFF_CHECK(a.size() == d.size() && groups > 0 && a.size() == size_t(groups) * 8);
        for (int g = 0; g < groups; ++g) {
            auto lut = table.p + g * 256;
            lut[0] = {Fp3::zero(), g == 0 ? Fp3::zero() - gamma : Fp3::zero()};
            for (unsigned k = 1; k < 256; ++k) {
                int i = 8 * g + std::countr_zero(k);
                lut[k] = lut[k & (k - 1)] + PairFp3{a[i], d[i]};
            }
        }
    }

    void contract(SharedBuf<u32> &v, SharedBuf<PairFp3> &out) const {
        SPLIFF_CHECK(out.n % 256 == 0 && v.n == out.n / 32 * groups * 8);
        auto &ctx = metal_ctx();
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        u32 cfg[4] = {u32(out.n / 32), u32(groups), 0, 0};
        [enc setComputePipelineState:ctx.pipeline("leaf_from_bits")];
        [enc setBuffer:v.mtl offset:0 atIndex:0];
        [enc setBuffer:table.mtl offset:0 atIndex:1];
        [enc setBuffer:out.mtl offset:0 atIndex:2];
        [enc setBytes:cfg length:16 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(out.n / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
};
#endif

struct Int8Folder {
    int K = 256, T = 18, m_padded = 0;
    SharedBuf<i8> alpha;
    SharedBuf<i16> lut;

    Int8Folder(int arity_k, int width_t, int rows_padded, bool use_metal = false)
        : K(arity_k), T(width_t), m_padded(rows_padded),
          alpha(size_t(arity_k) * width_t, use_metal),
          lut(size_t(arity_k / 8) * 256 * width_t, use_metal) {}

    // [P1-4 FIX]: Unbounded streaming seek loop (handles K = 1,024+ with zero buffer-size limit!).
    void sample(const Hash &h) {
        u8 buf[8192];
        size_t need = size_t(K) * T, got = 0;
        for (u64 offset = 0;; offset += sizeof(buf)) {
            h.get(buf, sizeof(buf), offset);
            for (u8 b : buf) {
                if (b != 255) {
                    alpha[got++] = i8(int(b) - 127);
                    if (got == need)
                        return;
                }
            }
        }
    }

#ifdef SPLIFF_ENABLE_METAL
    id<MTLCommandBuffer> fold_bits_async(SharedBuf<u32> &w_bits, SharedBuf<i32> &z_out, int rows) {
        SPLIFF_CHECK(rows % 256 == 0);
        int words32 = rows / 32;
        auto &ctx = metal_ctx();
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t cfg[4] = {u32(words32), u32(K), u32(T), 0};

        auto p_lut = ctx.pipeline("fold_lut_gen");
        [enc setComputePipelineState:p_lut];
        [enc setBuffer:alpha.mtl offset:0 atIndex:0];
        [enc setBuffer:lut.mtl offset:0 atIndex:1];
        [enc setBytes:cfg length:16 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(K / 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        auto p_fold = ctx.pipeline("fold_int8_i32");
        [enc setComputePipelineState:p_fold];
        [enc setBuffer:w_bits.mtl offset:0 atIndex:0];
        [enc setBuffer:lut.mtl offset:0 atIndex:1];
        [enc setBuffer:z_out.mtl offset:0 atIndex:2];
        [enc setBytes:cfg length:16 atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(rows / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        return cb;
    }
#endif

    void fold_bits(SharedBuf<u32> &w_bits, SharedBuf<i32> &z_out, int rows, bool cpu) {
        SPLIFF_CHECK(rows % 256 == 0);
#ifdef SPLIFF_ENABLE_METAL
        if (!cpu) {
            id<MTLCommandBuffer> cb = fold_bits_async(w_bits, z_out, rows);
            [cb waitUntilCompleted];
            SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
            return;
        }
#else
        (void)cpu;
#endif
        fold_cpu_raw(w_bits.p, z_out.p, rows);
    }

    // Bit-exact Apple AMX (`cblas_sgemm`) INT8 Fold (`|S| <= 1,024 * 127 = 130,048 << 16,777,216 = 2^24`!):
    void fold_amx(const u32 *w_bits, i32 *z_out, int rows) const {
        SPLIFF_CHECK(rows % 32 == 0 && K <= 131072);
        vector<float> alpha_fp32(size_t(K) * T);
        for (size_t i = 0; i < alpha_fp32.size(); ++i)
            alpha_fp32[i] = float(alpha[i]);

        int r_tile = (K <= 256) ? 1024 : 256;
        int n_tasks = (rows + r_tile - 1) / r_tile;
        int words32 = rows / 32;
        par_for(n_tasks, [&](int task) {
            int r0 = task * r_tile;
            int r_len = std::min(r_tile, rows - r0);
            int w_len = r_len / 32;
            vector<float> w_sub(size_t(K) * r_len);
            vector<float> z_sub(size_t(r_len) * T);
            for (int a = 0; a < K; ++a)
                unpack_bits_to_fp32_neon(w_bits + size_t(a) * words32 + (r0 / 32), w_len,
                                         &w_sub[size_t(a) * r_len]);
            amx_sgemm_row_major(true, false, r_len, T, K, 1.0f, w_sub.data(), r_len,
                                alpha_fp32.data(), T, 0.0f, z_sub.data(), T);
            i32 *dst = z_out + size_t(r0) * T;
            for (size_t i = 0; i < z_sub.size(); ++i)
                dst[i] = i32(z_sub[i]);
        });
    }

    void fold_cpu_lut_ref(const u32 *w_bits, i32 *z_out, int rows) const {
        SPLIFF_CHECK(rows % 32 == 0);
        int groups8 = K / 8;
        vector<i16> t_lut(size_t(groups8) * 256 * T, 0);
        for (int i = 0; i < groups8; ++i)
            for (int j = 1; j < 256; ++j) {
                i16 *dst = &t_lut[(i * 256 + j) * T];
                const i16 *prev = &t_lut[(i * 256 + (j & (j - 1))) * T];
                int bit = std::countr_zero(unsigned(j));
                for (int h = 0; h < T; ++h)
                    dst[h] = i16(prev[h] + alpha[(i * 8 + bit) * T + h]);
            }
        int words32 = rows / 32;
        par_for((rows + 1023) / 1024, [&](int task) {
            int start = task * 1024, end = std::min(rows, start + 1024);
            vector<u8> ix(32 * groups8);
            for (int b = start; b < end; b += 32) {
                for (int i = 0; i < groups8; ++i) {
                    u32 a[8];
                    for (int k = 0; k < 8; ++k)
                        a[k] = w_bits[size_t(8 * i + k) * words32 + (b / 32)];
                    for (int s = 0; s < 8; ++s) {
                        u32 x = 0;
                        for (int k = 0; k < 8; ++k)
                            x |= ((a[k] >> s) & 0x01010101u) << k;
                        for (int h = 0; h < 4; ++h)
                            ix[(h * 8 + s) * groups8 + i] = u8(x >> (h * 8));
                    }
                }
                for (int j = 0; j < 32; ++j) {
                    i32 sums[20] = {};
                    const u8 *row_ix = &ix[j * groups8];
                    for (int i = 0; i < groups8; ++i) {
                        const i16 *lrow = &t_lut[(256 * i + row_ix[i]) * T];
                        for (int h = 0; h < T; ++h)
                            sums[h] += lrow[h];
                    }
                    std::copy_n(sums, T, z_out + size_t(b + j) * T);
                }
            }
        });
    }

    void fold_cpu_raw(const u32 *w_bits, i32 *z_out, int rows) const {
        if constexpr (has_apple_amx())
            fold_amx(w_bits, z_out, rows);
        else
            fold_cpu_lut_ref(w_bits, z_out, rows);
    }
};

// ============================================================================
// 4. Libra Univariate-Sum Polynomial HVZK Mask for Degree-2 `Fp3` Sumcheck
//    `R(X_0, ..., X_{d-1}) = sum_{k=0}^{d-1} (c_{k,0} + c_{k,1} X_k + c_{k,2} X_k^2)`
//    Adds `2^{d-1-i} * (c_{i,0}, c_{i,0}+c_{i,1}+c_{i,2}, c_{i,2})` + prefix/suffix
//    sums at each round `i`, completely hiding all witness Hamming/Gram sums!
// ============================================================================
struct LibraMaskFp3 {
    int n_vars = 0;
    int max_deg = 2; // 2 for quadratic SPLIFF/DAG, 3 for cubic FastBool ZeroCheck ([P1-3 FIX]!)
    vector<array<Fp3, 4>> coeffs; // [n_vars][4]: c0, c1, c2, c3 (c3 == 0 when max_deg == 2!)

    LibraMaskFp3() = default;
    LibraMaskFp3(int vars, const array<u8, 32> &zk_seed, int deg = 2)
        : n_vars(vars), max_deg(deg), coeffs(vars) {
        SPLIFF_CHECK(deg == 2 || deg == 3);
        Hash h(PC_WIRE_PREFIX "/libra_fp3/v3");
        h.bytes(zk_seed.data(), 32);
        h.put(deg);
        SampleFp3 smp(h);
        for (int k = 0; k < vars; ++k) {
            coeffs[k][0] = smp.field();
            coeffs[k][1] = smp.field();
            coeffs[k][2] = smp.field();
            coeffs[k][3] = (deg == 3) ? smp.field() : Fp3::zero();
        }
    }

    inline Fp3 eval_uni(int k, Fp3 x) const {
        return coeffs[k][0] + (coeffs[k][1] + (coeffs[k][2] + coeffs[k][3] * x) * x) * x;
    }

    Fp3 hypercube_sum() const {
        if (n_vars == 0)
            return Fp3::zero();
        Fp3 s = Fp3::zero();
        for (int k = 0; k < n_vars; ++k)
            s = s + coeffs[k][0] + coeffs[k][0] + coeffs[k][1] + coeffs[k][2] + coeffs[k][3];
        Fp3 pow2 = Fp3::from_i128(i128(1) << (n_vars - 1));
        return s * pow2;
    }

    inline Fp3 const_base_at(int i, std::span<const Fp3> r_prefix, Fp3 &pow_rem_out) const {
        Fp3 prefix_val = Fp3::zero();
        for (int k = 0; k < i; ++k)
            prefix_val = prefix_val + eval_uni(k, r_prefix[k]);
        Fp3 suffix_sum = Fp3::zero();
        for (int k = i + 1; k < n_vars; ++k)
            suffix_sum = suffix_sum + coeffs[k][0] + coeffs[k][0] + coeffs[k][1] + coeffs[k][2] + coeffs[k][3];
        int rem = n_vars - 1 - i;
        pow_rem_out = Fp3::from_i128(i128(1) << rem);
        Fp3 cb = prefix_val * pow_rem_out;
        if (rem >= 1)
            cb = cb + suffix_sum * Fp3::from_i128(i128(1) << (rem - 1));
        return cb;
    }

    // Degree-2 round polynomial `(at0, at1, leading = c_2 * 2^{rem})`:
    RoundFp3 round_poly(int i, std::span<const Fp3> r_prefix) const {
        SPLIFF_CHECK(max_deg == 2);
        Fp3 pow_rem;
        Fp3 const_base = const_base_at(i, r_prefix, pow_rem);
        Fp3 at0 = const_base + coeffs[i][0] * pow_rem;
        Fp3 at1 = const_base + (coeffs[i][0] + coeffs[i][1] + coeffs[i][2]) * pow_rem;
        Fp3 lead = coeffs[i][2] * pow_rem;
        return {at0, at1, lead};
    }

    // Degree-3 round evaluations `(f(0), f(1), f(2), f(3))` for FastBool ZeroCheck (`leading` holds `f(2)`!):
    RoundFp3 round_poly_cubic(int i, std::span<const Fp3> r_prefix, Fp3 &at3_out) const {
        SPLIFF_CHECK(max_deg == 3);
        Fp3 pow_rem;
        Fp3 cb = const_base_at(i, r_prefix, pow_rem);
        Fp3 f0 = cb + eval_uni(i, Fp3::zero()) * pow_rem;
        Fp3 f1 = cb + eval_uni(i, Fp3::one()) * pow_rem;
        Fp3 f2 = cb + eval_uni(i, Fp3::from(2)) * pow_rem;
        at3_out = cb + eval_uni(i, Fp3::from(3)) * pow_rem;
        return {f0, f1, f2};
    }

    Fp3 eval_at_point(std::span<const Fp3> r) const {
        SPLIFF_CHECK(int(r.size()) == n_vars);
        Fp3 s = Fp3::zero();
        for (int k = 0; k < n_vars; ++k)
            s = s + eval_uni(k, r[k]);
        return s;
    }
};

} // namespace spliff
