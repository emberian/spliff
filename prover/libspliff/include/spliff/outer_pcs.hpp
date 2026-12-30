#pragma once
#include "stage1.hpp"
#include <mutex>

namespace spliff {

// ============================================================================
// Succinct `< 100 KiB` Zero-Knowledge Outer PCS (`Q36 = 2^36 - 303`, `d = 64`,
// `K0_36 = F_{Q36^8}`, Balanced Base-85 `[-42, 42]`, Libra HVZK + Terminal
// 128-Bit CDT Discrete-Gaussian Rejection `sigma = 55,671.93`!)
//
// Reusable across BOTH:
//   - `ZK-SPLIFF` (capping `T = 18/19` folded accumulator columns `Z` + tucked
//     MLWE-blinded `u_1`, `u_2` tables, or external `18`-col VM/EVM accumulators!)
//   - `ZK-FastBool` (fair apples-to-apples comparison under the EXACT SAME
//     shared-block CRS, MLWE `u_1`, Libra HVZK sumcheck, and CDT Gaussian PCS!)
// ============================================================================

inline void decomp_base85(i64 val, int n_digits, i8 *out) {
    i64 x = val;
    for (int l = 0; l < n_digits; ++l) {
        i64 r = ((x % 85) + 85) % 85;
        if (r > 42)
            r -= 85;
        out[l] = i8(r);
        x = (x - r) / 85;
    }
    SPLIFF_CHECK(x == 0);
}

inline void decomp_u36_base85_6(u64 val, i8 *out6) {
    // Center mod Q36 into (-Q36/2, Q36/2] so 6 base-85 digits (85^6/2 = 1.88e11 > 3.43e10) fit with >5x margin!
    i64 centered = (val > (Q36 >> 1)) ? (i64(val) - i64(Q36)) : i64(val);
    decomp_base85(centered, 6, out6);
}

struct OuterStepSpec {
    int m_cols = 0;
    int r_col = 0;   // includes +1 LHL blinding ring!
    int kb = 0;      // MSIS column commitment rank over R_36 (BKZ >= 505, >= 134b PQ)
    int kb0 = 6;     // Flat root rank over R_36 (6 * 64 * 36b = 1,728 B, >160b PQ + LHL hiding)
    int dz = 2;      // Base-85 digits for folded response (3 if m_cols >= 12 else 2)
};

struct LibraMaskK0;
struct PlanarLibraBankLayout {
    static constexpr int MAX_S1_VARS = 32;
    static constexpr int MAX_K0_STEPS = 6;
    static constexpr int MAX_K0_VARS = 32;
    static constexpr int capacity(int step) { return step == 0 ? 32 : step == 5 ? 24 : 28; }
    static constexpr int R_S1_COEFFS = 9 * 5;
    static constexpr int R_S1_COEFFS_EXT = 12 * 5; // 60 rings (supports up to 32 vars * 4 Fp3 coeffs * 6 limbs)
    static constexpr int OFF_K0_COEFFS = R_S1_COEFFS_EXT; // 60
    static constexpr int R_K0_PER_STEP = 6 * 6;   // 36 rings per step
    static constexpr int R_K0_COEFFS = MAX_K0_STEPS * (R_K0_PER_STEP + 6); // 252 rings

    static constexpr int OFF_ULIB_BLIND = OFF_K0_COEFFS + R_K0_COEFFS; // 312
    static constexpr int R_ULIB_LHL = 20;         // [Z3 FIX]: 20 dense base-85 rings against rank-10 `u_libra` (`+10` rings MLWE headroom!)
    static constexpr int R_ULIB_OTP = 7 * 6;      // 42 OTP rings masking `leaf_s1_lifts`
    static constexpr int OFF_ULIB_OTP = OFF_ULIB_BLIND + R_ULIB_LHL; // 332
    static constexpr int R_ULIB_BLIND = R_ULIB_LHL + R_ULIB_OTP;     // 62
    static constexpr int U_LIBRA_RINGS = OFF_ULIB_BLIND + R_ULIB_BLIND; // Fixed-capacity custom layouts.
    // Exact radix-4 carry chains for the 3 `Libra_s1(r_s1)` `Fp3` equations (`3 * 5 = 15` rings):
    static constexpr int OFF_S1_QUO = U_LIBRA_RINGS; // 374
    static constexpr int R_S1_QUO = 3 * 5; // 15 rings!
    static constexpr int TOTAL_BANK_RINGS = U_LIBRA_RINGS + R_S1_QUO;  // 389 rings!

    // The constants above describe capacity for callers constructing custom
    // cascades. Factory-built cascades pack consecutive mask pairs across hops.
    int s1_rings = R_S1_COEFFS_EXT;
    array<int, MAX_K0_STEPS + 1> first_var{0, 32, 60, 88, 116, 144, 168};
    int blind_offset() const { return s1_rings + 6 * ((first_var.back() + 3) / 4); }
    int otp_offset() const { return blind_offset() + R_ULIB_LHL; }
    int committed() const { return otp_offset() + R_ULIB_OTP; }
    int total() const { return committed() + R_S1_QUO; }
    int mask_ring(int var) const { return s1_rings + 6 * (var / 4); }
    // Companion to pack_masks for fixed-capacity callers.
    static int group_start(int step, int group) {
        SPLIFF_CHECK(step >= 0 && step < MAX_K0_STEPS && group >= 0 && group < capacity(step) / 4);
        PlanarLibraBankLayout bank;
        return bank.mask_ring(bank.first_var[step] + 4 * group);
    }
    static int coeff_rings(int rounds, int degree) {
        return ((rounds * (degree + 1) * 6 + 63) / 64) * 5;
    }
    void pack(const vector<LibraMaskK0> &masks, vector<i8> &bank) const;
    static void pack_masks(const vector<LibraMaskK0> &masks, vector<i8> &bank) {
        PlanarLibraBankLayout{}.pack(masks, bank);
    }
};

struct OuterCascadeSpec {
    PlanarLibraBankLayout bank;
    int r0_rings = 0;
    vector<OuterStepSpec> steps;
    int m_leaf = 6;
    int r_leaf = 0;     // includes +24 MLWE blinding rings (>= 138.1b PQ MLWE!)
    int kb_leaf = 20;   // BKZ >= 517 (>= 137b PQ MSIS!)
    int cdt_level = 8;  // Exact integer CDT radix-3 level 8: variance = 3,099,363,904 (sigma = 55,671.93)
    u64 leaf_var = 0;
    i64 leaf_linf_bound = 0; // Enforced BOTH L2 AND L_inf on verifier ([P0] Apps Audit #2)!
    u128 leaf_l2_sq_bound = 0;

    OuterCascadeSpec() = default;
    explicit OuterCascadeSpec(size_t initial_digits, int arity_k) {
        r0_rings = int((initial_digits + 63) / 64);
        vector<int> ms = (arity_k <= 256) ? vector<int>{96, 20, 8, 5, 4, 4}
                                          : vector<int>{128, 24, 10, 6, 4, 4};
        int rc_cur = r0_rings;
        for (size_t idx = 0; idx < ms.size(); ++idx) {
            int m_s = ms[idx];
            int r_col = (rc_cur + m_s - 1) / m_s + 1; // +1 LHL statistical blinding ring!
            int dz = (m_s >= 12) ? 3 : 2;
            int kb = (idx == 0) ? 22 : (idx == 1 ? 20 : (idx == 2 ? 19 : 18));
            steps.push_back({m_s, r_col, kb, 6, dz});
            // Next hop holds: folded z (r_col * 64 * dz) + T_s (m_s * kb * 64 * 6) + Z_eval_s (m_s * 64 * 6)
            // + Libra mask for this hop's K0 sumcheck (26 * 3 * 8 * 6 = 3,744 digits = 59 rings)!
            size_t next_dig = size_t(r_col) * 64 * dz + size_t(m_s) * (kb + 1) * 64 * 6 + 3744;
            rc_cur = int((next_dig + 63) / 64);
        }
        m_leaf = 6;
        r_leaf = (rc_cur + m_leaf - 1) / m_leaf + 24; // +24 MLWE base-85 blinding rings (>145b PQ MLWE!)
        kb_leaf = 20;
        cdt_level = 8;
        leaf_var = CdtGaussianSampler::variance_for_level(cdt_level); // 3,099,363,904
        // sigma = sqrt(3,099,363,904) = 55,671.93 -> 9.5*sigma L_inf bound = 528,884 (< Q36/2 by 65,000x!),
        // 1.15 * sigma * sqrt(N_leaf) L2 bound -> squared = (4 * leaf_var * N_leaf) / 3!
        leaf_linf_bound = 528884;
        size_t n_leaf_scalars = size_t(r_leaf) * 64;
        leaf_l2_sq_bound = (u128(leaf_var) * u128(n_leaf_scalars) * 135ULL) / 100ULL;
    }
};

// ============================================================================
// Hardware AES-CTR Streamed R_36 Matrix Key (`A_s in R_36^{kb x r_col}`)
// ============================================================================
struct StreamMatrix36 {
    static constexpr int SHARED_BLK_RINGS = 2048;
    array<u8, 32> seed;
    AesCtr128 aes;

    static array<u8, 32> derive_seed(const char *domain, int step_id) {
        Hash h(domain);
        h.put(step_id);
        return h.digest();
    }

    StreamMatrix36() : seed{}, aes(seed) {}
    StreamMatrix36(const char *domain, int step_id)
        : seed(derive_seed(domain, step_id)), aes(seed) {}

    // The counter is global within the key. Block commitments restart the
    // index explicitly by using a separate column for each block.
    inline void expand_poly(int row, int r, u64 *out64) const {
        u64 dom = (u64(row) << 32) | 0x5233364dULL;
        int filled = 0;
        for (u64 ctr = u64(r) * 64ULL; filled < 64; ctr += 4) {
            uint8x16_t b0, b1, b2, b3;
            aes.blocks4(ctr, dom, b0, b1, b2, b3);
            u64 w[8];
            vst1q_u64(w + 0, vreinterpretq_u64_u8(b0));
            vst1q_u64(w + 2, vreinterpretq_u64_u8(b1));
            vst1q_u64(w + 4, vreinterpretq_u64_u8(b2));
            vst1q_u64(w + 6, vreinterpretq_u64_u8(b3));
            for (int k = 0; k < 8 && filled < 64; ++k) {
                u64 v = w[k] & ((1ULL << 36) - 1ULL);
                if (v < Q36)
                    out64[filled++] = v;
            }
        }
    }

    // A key owns only public data. Materialize pages on demand so streamed
    // proofs never need a full r_col by kb matrix. Copies share the cache.
    static constexpr int PAGE = 256;
    using Slots = array<K0_36, 8>;
    struct Page {
        int rows, kb;
        vector<Slots> slots;
        SharedBuf<float> limbs;
        std::once_flag packed;

        Page(int rows, int kb) : rows(rows), kb(kb), slots(size_t(rows) * kb) {}
    };
    struct Cache {
        std::mutex lock;
        vector<std::shared_ptr<Page>> pages;
        SharedBuf<i8> gpu_w;
        SharedBuf<i64> gpu_parts;
    };
    std::shared_ptr<Cache> cache = std::make_shared<Cache>();
    bool use_metal = false;
    mutable int max_retained_polys = 16384;

    // Shared pages are immutable after construction. A consumer already
    // holding a page keeps it alive until its CPU or Metal work is done.
    void release_pages() const {
        std::lock_guard guard(cache->lock);
        cache->pages.clear();
        cache->gpu_w = {};
        cache->gpu_parts = {};
    }

    std::shared_ptr<Page> page(int first, int rows, int kb, bool need_slots = true) const {
        SPLIFF_CHECK(first >= 0 && first % PAGE == 0 && rows > 0 && rows <= PAGE);
        // Keep at most one block's worth of pages and cap the number of
        // cached polynomials for high-rank keys.
        int index = first / PAGE;
        bool retain = first < SHARED_BLK_RINGS && size_t(first + rows) * kb <= size_t(max_retained_polys);
        std::unique_lock guard(cache->lock);
        if (retain) {
            if (int(cache->pages.size()) <= index)
                cache->pages.resize(index + 1);
            auto &p = cache->pages[index];
            if (p && p->rows >= rows && p->kb == kb && (!need_slots || !p->slots.empty()))
                return p;
        } else {
            guard.unlock();
        }
        auto p = std::make_shared<Page>(rows, kb);
        par_for(rows, [&](int r) {
            for (int k = 0; k < kb; ++k) {
                u64 raw[64];
                expand_poly(k, first + r, raw);
                auto &sl = p->slots[r * kb + k];
                for (int s = 0; s < 8; ++s)
                    std::copy_n(raw + s * 8, 8, sl[s].c.data());
            }
        });
        if (retain)
            cache->pages[index] = p;
        return p;
    }

    // Eight consecutive Toeplitz rows suffice. Multiplication by X^(-8h)
    // of the input yields the next eight outputs, including the wrap sign.
    // Layout [r][k][limb][d % 8][j] is shared by Accelerate and Metal.
    void prepare_limbs(Page &p) const {
        std::call_once(p.packed, [&] {
            p.limbs.alloc(p.slots.size() * 3 * 8 * 64, use_metal);
            par_for(int(p.slots.size()), [&](int rk) {
                u64 a[64];
                ring36().k0_slots_to_poly(p.slots[rk], a);
                for (int l = 0; l < 3; ++l) {
                    float shift[128];
                    for (int j = 0; j < 64; ++j) {
                        float v = float((a[63 - j] >> (12 * l)) & 4095);
                        shift[j] = v;
                        shift[64 + j] = -v;
                    }
                    for (int d = 0; d < 8; ++d)
                        std::copy_n(shift + 63 - d, 64, &p.limbs[((rk * 3 + l) * 8 + d) * 64]);
                }
            });
        });
    }

    // Fast low-RAM (`<= 1 MiB` tile, `0 B` per-thread `parts`) `K0Dot` unreduced `u128` slot contraction!
    template <class Load>
    void add_scalar_page(int first, int n, int m_cols, int kb, Load load, vector<u64> &t_out) const {
        auto p = page(first, n, kb);
        constexpr int COL_TILE = 32;
        vector<Slots> sl_tile(size_t(n) * std::min(m_cols, COL_TILE));
        vector<u8> nz_tile(size_t(n) * std::min(m_cols, COL_TILE));

        for (int c0 = 0; c0 < m_cols; c0 += COL_TILE) {
            int cn = std::min(COL_TILE, m_cols - c0);
            par_for(n * cn, [&](int idx) {
                int r = idx / cn, lc = idx % cn;
                u64 poly[64]{};
                if (!load(c0 + lc, r, poly)) {
                    nz_tile[idx] = 0;
                    return;
                }
                nz_tile[idx] = 1;
                sl_tile[idx] = ring36().poly_to_slots_k0(poly);
            });

            par_for(cn * kb, [&](int ck) {
                int lc = ck / kb, k = ck % kb;
                array<K0Dot, 8> dots{};
                for (int r = 0; r < n; ++r) {
                    int idx = r * cn + lc;
                    if (!nz_tile[idx]) continue;
                    const auto &a = p->slots[r * kb + k];
                    const auto &b = sl_tile[idx];
                    for (int s = 0; s < 8; ++s)
                        dots[s].add(a[s], b[s]);
                }
                size_t out_base = size_t((c0 + lc) * kb + k) * 64;
                for (int s = 0; s < 8; ++s) {
                    K0_36 sv = dots[s].sum();
                    for (int d = 0; d < 8; ++d)
                        t_out[out_base + s * 8 + d] = q36_add(t_out[out_base + s * 8 + d], sv.c[d]);
                }
            });
        }
    }

    // Retain the old boolean parameter for callers. Both modes use the
    // absolute key index, including for partial or offset columns.
    template <class T_in>
    void commit_cols_scalar_ref(const T_in &w, size_t w_len, int m_cols, int r_col, int kb,
                                vector<u64> &t_out, size_t w_offset = 0, bool = false) const {
        t_out.assign(size_t(m_cols) * kb * 64, 0);
        for (int first = 0; first < r_col; first += PAGE) {
            add_scalar_page(first, std::min(PAGE, r_col - first), m_cols, kb, [&](int col, int r, u64 *a) {
                size_t base = (size_t(col) * r_col + first + r) * 64;
                if (base >= w_len) return false;
                for (size_t j = 0; j < std::min<size_t>(64, w_len - base); ++j)
                    a[j] = q36_from_signed(i64(w[w_offset + base + j]));
                return true;
            }, t_out);
        }
    }

    // Existing ring-major i32 entry point. Every row is independent.
    void commit_folded(const vector<i32> &w, int cols, int rows, int kb, vector<u64> &out) const {
        SPLIFF_CHECK(w.size() == size_t(rows) * cols * 64);
        out.assign(size_t(cols) * kb * 64, 0);
        for (int first = 0; first < rows; first += PAGE) {
            add_scalar_page(first, std::min(PAGE, rows - first), cols, kb, [&](int col, int r, u64 *a) {
                const i32 *src = &w[(size_t(first + r) * cols + col) * 64];
                for (int j = 0; j < 64; ++j) a[j] = q36_from_signed(src[j]);
                return true;
            }, out);
        }
    }

    // Each SGEMM result contains exactly one ring. Even the sum of
    // absolute products is at most 64 * 4095 * 42 < 2^24. Accumulate
    // across rings in signed integers (PAGE * 64 * 42 * 2^36 < 2^56).
    static_assert(64 * 4095 * 42 < (1 << 24));
    static void commit_amx(const Page &p, const i8 *w, int n, int cols, vector<i64> &sum) {
        int nt = std::min(g_max_threads, n);
        vector<vector<i64>> parts(nt, vector<i64>(sum.size()));
        par_for(nt, [&](int tid) {
            int width = cols * 8;
            vector<float> b(size_t(width) * 64), c(size_t(width) * p.kb * 24);
            for (int r = n * tid / nt; r < n * (tid + 1) / nt; ++r) {
                for (int col = 0; col < cols; ++col) {
                    const i8 *src = w + (size_t(r) * cols + col) * 64;
                    float shifted[128];
                    for (int j = 0; j < 64; ++j) {
                        shifted[j] = float(src[j]);
                        shifted[64 + j] = -shifted[j];
                    }
                    for (int h = 0; h < 8; ++h)
                        std::copy_n(shifted + 8 * h, 64, &b[(col * 8 + h) * 64]);
                }
                amx_sgemm_row_major(false, true, p.kb * 24, width, 64, 1.0f,
                                    &p.limbs[size_t(r) * p.kb * 24 * 64], 64,
                                    b.data(), 64, 0.0f, c.data(), width);
                for (int k = 0; k < p.kb; ++k)
                    for (int d = 0; d < 8; ++d) {
                        const float *v = &c[(k * 24 + d) * width];
                        i64 *dst = &parts[tid][(k * 8 + d) * width];
                        for (int i = 0; i < width; ++i)
                            dst[i] += i64(v[i]) + 4096 * i64(v[i + width * 8]) +
                                      16777216 * i64(v[i + width * 16]);
                    }
            }
        });
        for (auto &part : parts)
            for (size_t i = 0; i < sum.size(); ++i)
                sum[i] += part[i];
    }

    template <class RingFn>
    void commit_rings(RingFn &&ring, int m_cols, int r_col, int kb, vector<u64> &t_out) const {
        size_t size = size_t(m_cols) * kb * 64;
        t_out.assign(size, 0);
        vector<u64> poly(size);
        bool gpu = false;
#ifdef SPLIFF_ENABLE_METAL
        gpu = use_metal && metal_ctx().dev && m_cols >= 4 && r_col >= 128;
#endif
        size_t need_w = size_t(r_col) * m_cols * 64;
        SharedBuf<i8> cpu_w(gpu ? 0 : size_t(std::min(PAGE, r_col)) * m_cols * 64, false);
        if (gpu && cache->gpu_w.n < need_w)
            cache->gpu_w.alloc(need_w, true);
#ifdef SPLIFF_ENABLE_METAL
        if (gpu) {
            auto &w_all = cache->gpu_w;
            std::atomic<bool> wide{false};
            par_for(r_col, [&](int r) {
                bool outside = false;
                for (int col = 0; col < m_cols; ++col) {
                    i8 *dst = &w_all[(size_t(r) * m_cols + col) * 64];
                    if constexpr (std::is_invocable_v<RingFn, int, int, i8 *>)
                        ring(col, r, dst);
                    else
                        std::copy_n(ring(col, r), 64, dst);
                    for (int j = 0; j < 64; ++j)
                        outside |= dst[j] < -42 || dst[j] > 42;
                }
                if (outside) wide.store(true, std::memory_order_relaxed);
            });
            if (!wide.load(std::memory_order_relaxed)) {
                int n_pages = (r_col + PAGE - 1) / PAGE;
                vector<std::shared_ptr<Page>> pgs(n_pages);
                constexpr int segment = 32;
                int tot_groups = 0;
                bool all_mtl = true;
                for (int pi = 0; pi < n_pages; ++pi) {
                    int first = pi * PAGE, n = std::min(PAGE, r_col - first);
                    pgs[pi] = page(first, n, kb, true);
                    prepare_limbs(*pgs[pi]);
                    if (!pgs[pi]->limbs.mtl) all_mtl = false;
                    tot_groups += (n + segment - 1) / segment;
                }
                if (all_mtl) {
                    size_t need_parts = size * size_t(tot_groups);
                    if (cache->gpu_parts.n < need_parts)
                        cache->gpu_parts.alloc(need_parts, true);
                    auto &parts = cache->gpu_parts;
                    @autoreleasepool {
                        auto &ctx = metal_ctx();
                        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:ctx.pipeline("commit_r36")];
                        int g_off = 0;
                        for (int pi = 0; pi < n_pages; ++pi) {
                            int first = pi * PAGE, n = std::min(PAGE, r_col - first);
                            int groups = (n + segment - 1) / segment;
                            u32 cfg[4] = {u32(n), u32(m_cols), u32(kb), segment};
                            [enc setBuffer:w_all.mtl offset:(size_t(first) * m_cols * 64) atIndex:0];
                            [enc setBuffer:pgs[pi]->limbs.mtl offset:0 atIndex:1];
                            [enc setBuffer:parts.mtl offset:(size_t(g_off) * size * sizeof(i64)) atIndex:2];
                            [enc setBytes:cfg length:sizeof(cfg) atIndex:10];
                            [enc dispatchThreadgroups:MTLSizeMake(m_cols, kb, groups)
                                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                            g_off += groups;
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                    }
                    par_for(m_cols * kb, [&](int ck) {
                        int col = ck / kb, k = ck % kb;
                        u64 p64[64];
                        for (int d = 0; d < 64; ++d) {
                            size_t idx_in_g = ((size_t(k) * 8 + d % 8) * m_cols + col) * 8 + d / 8;
                            i64 v = 0;
                            for (int g = 0; g < tot_groups; ++g)
                                v += parts[size_t(g) * size + idx_in_g];
                            p64[d] = q36_from_signed(v);
                        }
                        auto sl = ring36().poly_to_slots_k0(p64);
                        for (int j = 0; j < 64; ++j)
                            t_out[size_t(ck) * 64 + j] = sl[j / 8].c[j % 8];
                    });
                    return;
                }
            }
        }
#endif
        SharedBuf<i8> &w = cpu_w;
        vector<i64> sum(size);
        for (int first = 0; first < r_col; first += PAGE) {
            int n = std::min(PAGE, r_col - first);
            std::atomic<bool> wide{false};
            par_for(n, [&](int r) {
                for (int col = 0; col < m_cols; ++col) {
                    i8 *dst = &w[(size_t(r) * m_cols + col) * 64];
                    if constexpr (std::is_invocable_v<RingFn, int, int, i8 *>)
                        ring(col, first + r, dst);
                    else
                        std::copy_n(ring(col, first + r), 64, dst);
                    bool outside = false;
                    for (int j = 0; j < 64; ++j)
                        outside |= dst[j] < -42 || dst[j] > 42;
                    if (outside) wide.store(true, std::memory_order_relaxed);
                }
            });
            if (wide || !has_apple_amx()) {
                add_scalar_page(first, n, m_cols, kb, [&](int col, int r, u64 *a) {
                    const i8 *src = &w[(size_t(r) * m_cols + col) * 64];
                    for (int j = 0; j < 64; ++j) a[j] = q36_from_signed(src[j]);
                    return true;
                }, t_out);
                continue;
            }
            auto p = page(first, n, kb, true);
            prepare_limbs(*p);
            std::fill(sum.begin(), sum.end(), 0);
#ifdef SPLIFF_ENABLE_METAL
            if (gpu && p->limbs.mtl) {
                auto &ctx = metal_ctx();
                constexpr int segment = 32;
                int groups = (n + segment - 1) / segment;
                size_t need_parts = sum.size() * groups;
                if (cache->gpu_parts.n < need_parts)
                    cache->gpu_parts.alloc(need_parts, true);
                auto &parts = cache->gpu_parts;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    u32 cfg[4] = {u32(n), u32(m_cols), u32(p->kb), segment};
                    [enc setComputePipelineState:ctx.pipeline("commit_r36")];
                    [enc setBuffer:w.mtl offset:0 atIndex:0];
                    [enc setBuffer:p->limbs.mtl offset:0 atIndex:1];
                    [enc setBuffer:parts.mtl offset:0 atIndex:2];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(m_cols, p->kb, groups)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                }
                par_for(m_cols * kb, [&](int ck) {
                    int col = ck / kb, k = ck % kb;
                    for (int d = 0; d < 64; ++d) {
                        size_t idx_in_g = ((size_t(k) * 8 + d % 8) * m_cols + col) * 8 + d / 8;
                        i64 v = 0;
                        for (int g = 0; g < groups; ++g)
                            v += parts[size_t(g) * sum.size() + idx_in_g];
                        auto &x = poly[ck * 64 + d];
                        x = q36_add(x, q36_from_signed(v));
                    }
                });
                continue;
            }
#endif
            commit_amx(*p, w.p, n, m_cols, sum);
            par_for(m_cols * kb, [&](int ck) {
                int col = ck / kb, k = ck % kb;
                for (int d = 0; d < 64; ++d) {
                    i64 v = sum[((k * 8 + d % 8) * m_cols + col) * 8 + d / 8];
                    auto &x = poly[ck * 64 + d];
                    x = q36_add(x, q36_from_signed(v));
                }
            });
        }
        par_for(m_cols * kb, [&](int ck) {
            auto sl = ring36().poly_to_slots_k0(&poly[size_t(ck) * 64]);
            for (int j = 0; j < 64; ++j) {
                auto &dst = t_out[ck * 64 + j];
                dst = q36_add(dst, sl[j / 8].c[j % 8]);
            }
        });
    }

    template <class T_in>
    void commit_cols_fast_slots(const T_in &w, size_t w_len, int m_cols, int r_col, int kb,
                                vector<u64> &t_out, size_t w_offset = 0) const {
        if constexpr (std::is_same_v<std::decay_t<decltype(w[0])>, i8>) {
            if (m_cols >= 4) {
                commit_rings([&](int col, int r, i8 *dst) {
                    size_t base = (size_t(col) * r_col + r) * 64;
                    size_t count = base < w_len ? std::min<size_t>(64, w_len - base) : 0;
                    for (size_t j = 0; j < count; ++j) dst[j] = w[w_offset + base + j];
                    std::fill(dst + count, dst + 64, i8(0));
                }, m_cols, r_col, kb, t_out);
                return;
            }
        }
        commit_cols_scalar_ref(w, w_len, m_cols, r_col, kb, t_out, w_offset);
    }

    vector<array<K0_36, 8>> slot_functional_base(int r_col, int kb, const vector<array<K0_36, 8>> &alpha_ks,
                                                 K0_36 col_weight = K0_36::one()) const {
        vector<Slots> base_q(r_col);
        for (int first = 0; first < r_col; first += PAGE) {
            int n = std::min(PAGE, r_col - first);
            auto p = page(first, n, kb);
            par_for(n, [&](int r) {
                auto &sum = base_q[first + r];
                for (int k = 0; k < kb; ++k)
                    for (int s = 0; s < 8; ++s)
                        sum[s] = sum[s] + alpha_ks[k][s] * p->slots[r * kb + k][s];
                if (col_weight != K0_36::one())
                    for (auto &v : sum) v = col_weight * v;
            });
        }
        return base_q;
    }
    void build_slot_functional(int r_col, int kb, const vector<array<K0_36, 8>> &alpha_ks,
                               auto &&q_slots_out /* [r_col * 8] */, K0_36 col_weight = K0_36::one()) const {
        if (r_col * kb < 8192) {
            u64 raw64[64];
            for (int r = 0; r < r_col; ++r) {
                array<u128, 8> lo[8] = {};
                array<u128, 7> hi[8] = {};
                for (int k = 0; k < kb; ++k) {
                    expand_poly(k, r, raw64);
                    for (int s = 0; s < 8; ++s) {
                        const u64 *wc = alpha_ks[k][s].c.data();
                        const u64 *ac = raw64 + s * 8;
                        for (int i = 0; i < 8; ++i) {
                            u128 wi = wc[i];
                            for (int j = 0; j < 8 - i; ++j) lo[s][i + j] += wi * ac[j];
                            for (int j = 8 - i; j < 8; ++j) hi[s][i + j - 8] += wi * ac[j];
                        }
                    }
                }
                for (int s = 0; s < 8; ++s) {
                    K0_36 v;
                    for (int d = 0; d < 7; ++d)
                        v.c[d] = q36_reduce(lo[s][d] + u128(OMEGA36) * q36_reduce(hi[s][d]));
                    v.c[7] = q36_reduce(lo[s][7]);
                    if (col_weight != K0_36::one()) v = col_weight * v;
                    q_slots_out[size_t(r) * 8 + s] = q_slots_out[size_t(r) * 8 + s] + v;
                }
            }
            return;
        }
        auto base_q = slot_functional_base(r_col, kb, alpha_ks, col_weight);
        par_for(r_col, [&](int r) {
            const auto &bq = base_q[r];
            for (int s = 0; s < 8; ++s)
                q_slots_out[size_t(r) * 8 + s] = q_slots_out[size_t(r) * 8 + s] + bq[s];
        });
    }

    // Direct zero-allocation slot commitment for pre-transformed `[r_col][8]` `K0_36` slots (e.g. verifier terminal leaf).
    void commit_precomputed_slots_serial(const vector<array<K0_36, 8>> &w_slots, int r_col, int kb,
                                         vector<u64> &t_out) const {
        t_out.assign(size_t(kb) * 64, 0ULL);
        vector<array<array<u128, 8>, 8>> lo(kb);
        vector<array<array<u128, 7>, 8>> hi(kb);
        for (int k = 0; k < kb; ++k) {
            for (auto &a : lo[k]) a.fill(0);
            for (auto &a : hi[k]) a.fill(0);
        }
        u64 raw64[64];
        for (int r = 0; r < r_col; ++r) {
            for (int k = 0; k < kb; ++k) {
                expand_poly(k, r, raw64);
                for (int s = 0; s < 8; ++s) {
                    const u64 *wc = w_slots[r][s].c.data();
                    const u64 *ac = raw64 + s * 8;
                    for (int i = 0; i < 8; ++i) {
                        u128 wi = wc[i];
                        for (int j = 0; j < 8 - i; ++j) lo[k][s][i + j] += wi * ac[j];
                        for (int j = 8 - i; j < 8; ++j) hi[k][s][i + j - 8] += wi * ac[j];
                    }
                }
            }
        }
        for (int k = 0; k < kb; ++k)
            for (int s = 0; s < 8; ++s) {
                u64 *dst = &t_out[(k * 8 + s) * 8];
                for (int d = 0; d < 7; ++d)
                    dst[d] = q36_reduce(lo[k][s][d] + u128(OMEGA36) * q36_reduce(hi[k][s][d]));
                dst[7] = q36_reduce(lo[k][s][7]);
            }
    }

    // Contract the same absolute ring indices used in the commitment.
    K0_36 contract_verifier_fast_slots(int r_col, int kb, const K0_36 *eq_r, const K0_36 *eq_slot8,
                                       const vector<array<K0_36, 8>> &alpha_ks) const {
        vector<array<K0_36, 8>> w_ks(kb);
        for (int k = 0; k < kb; ++k)
            for (int s = 0; s < 8; ++s)
                w_ks[k][s] = alpha_ks[k][s] * eq_slot8[s];

        int nt = (size_t(r_col) * kb >= 2048) ? std::min(12, g_max_threads) : 1;
        vector<K0_36> parts(nt, K0_36::zero());
        int chunk = (r_col + nt - 1) / nt;

        par_for(nt, [&](int tid) {
            int r0 = tid * chunk, r1 = std::min(r_col, r0 + chunk);
            K0_36 acc = K0_36::zero();
            u64 raw64[64];
            for (int r = r0; r < r1; ++r) {
                u128 lo[8] = {}, hi[7] = {};
                for (int k = 0; k < kb; ++k) {
                    expand_poly(k, r, raw64);
                    for (int s = 0; s < 8; ++s) {
                        const u64 *wc = w_ks[k][s].c.data();
                        const u64 *ac = raw64 + s * 8;
                        for (int i = 0; i < 8; ++i) {
                            u128 wi = wc[i];
                            for (int j = 0; j < 8 - i; ++j)
                                lo[i + j] += wi * ac[j];
                            for (int j = 8 - i; j < 8; ++j)
                                hi[i + j - 8] += wi * ac[j];
                        }
                    }
                }
                K0_36 r_sum;
                for (int d = 0; d < 7; ++d) {
                    u64 hr = q36_reduce(hi[d]);
                    r_sum.c[d] = q36_reduce(lo[d] + u128(OMEGA36) * u128(hr));
                }
                r_sum.c[7] = q36_reduce(lo[7]);
                acc = acc + eq_r[r] * r_sum;
            }
            parts[tid] = acc;
        });

        K0_36 tot = K0_36::zero();
        for (const auto &p : parts)
            tot = tot + p;
        return tot;
    }
};

// ============================================================================
// Libra Univariate-Sum HVZK Mask for `K0_36` Outer Sumchecks
// ============================================================================
struct LibraMaskK0 {
    int n_vars = 0;
    vector<array<K0_36, 3>> coeffs; // [n_vars][3]: zero-sum 2*c0 + c1 + c2 == 0!

    LibraMaskK0() = default;
    LibraMaskK0(int vars, const array<u8, 32> &seed, int step_id) : n_vars(vars), coeffs(vars) {
        Hash h(PC_WIRE_PREFIX "/libra_k0/v2");
        h.bytes(seed.data(), 32);
        h.put(step_id);
        const u64 neg_inv2 = Q36 - ((Q36 + 1ULL) >> 1); // -1/2 mod Q36
        for (int k = 0; k < vars; ++k) {
            coeffs[k][1] = sample_k0_36(h, "c1", u64(k));
            coeffs[k][2] = sample_k0_36(h, "c2", u64(k));
            coeffs[k][0] = (coeffs[k][1] + coeffs[k][2]).scale(neg_inv2);
        }
    }

    K0_36 hypercube_sum() const { return K0_36::zero(); }

    RoundK0_36 round_poly(int i, std::span<const K0_36> r_prefix) const {
        K0_36 prefix_val = K0_36::zero();
        for (int k = 0; k < i; ++k) {
            const K0_36 &rk = r_prefix[k];
            prefix_val = prefix_val + coeffs[k][0] + (coeffs[k][1] + coeffs[k][2] * rk) * rk;
        }
        K0_36 suffix_sum = K0_36::zero();
        for (int k = i + 1; k < n_vars; ++k)
            suffix_sum = suffix_sum + coeffs[k][0] + coeffs[k][0] + coeffs[k][1] + coeffs[k][2];

        int rem = n_vars - 1 - i;
        u64 pow_rem = q36_reduce(u128(1) << rem);
        K0_36 base = prefix_val.scale(pow_rem);
        if (rem >= 1)
            base = base + suffix_sum.scale(q36_reduce(u128(1) << (rem - 1)));
        return {
            base + coeffs[i][0].scale(pow_rem),
            base + (coeffs[i][0] + coeffs[i][1] + coeffs[i][2]).scale(pow_rem),
            coeffs[i][2].scale(pow_rem),
        };
    }

    K0_36 eval_at_point(std::span<const K0_36> r) const {
        SPLIFF_CHECK(int(r.size()) == n_vars);
        K0_36 s = K0_36::zero();
        for (int k = 0; k < n_vars; ++k) {
            const K0_36 &rk = r[k];
            s = s + coeffs[k][0] + (coeffs[k][1] + coeffs[k][2] * rk) * rk;
        }
        return s;
    }
};

// ============================================================================
// Succinct Proof Wire Format (`< 95 KiB` on disk, ZK + Non-Malleable!)
// ============================================================================
constexpr u32 SPLIFF_WIRE_MAGIC = 0x464c5053u; // "SPLF"
constexpr u8 SPLIFF_WIRE_VERSION = 4;

struct OuterHopWire {
    vector<u64> u_pre;           // [6 * 64] = 1,728 B: commits `T_s` BEFORE step sumcheck ([P0-1 FIX]!)
    vector<u64> u_post;          // [6 * 64] = 1,728 B: commits `Z_ev_s` AFTER step sumcheck & BEFORE `c_s`!
    vector<RoundK0_36> rounds;   // [n_vars]: elided at1 -> 72 B/round!
};

struct SuccinctProofWire {
    u32 magic = SPLIFF_WIRE_MAGIC;
    u8 version = SPLIFF_WIRE_VERSION;
    u8 arm_mode = 0; // 0 = ZK-SPLIFF, 1 = ZK-FastBool, 2 = Heterogeneous DAG, 3 = Streamed Block-Fold
    u16 arity_k = 256;
    u32 total_instances = 16384;
    array<u8, 32> cone_sha256 = {}; // Pinned `.cone` file digest (or DAG vk_root)!

    // 1. Pre-J, Libra-Bank, Post-J (`u_2`), & Post-Stage-1 (`u_3`) Outer Roots ([P0-2 FIX]!):
    array<u64, 6 * 64> u1_pre_j = {};    // Commits Stage-1 block commitments C + mask_P + mask_Q BEFORE J!
    array<u64, 10 * 64> u_libra = {};    // Commits ALL Libra polynomial coeffs (Stage 1 + Hops 0..5) BEFORE J!
    array<u64, 6 * 64> u2_post_j = {};   // Commits Stage-1 (Y, G/V_col) AFTER J and BEFORE Alpha!
    array<u64, 6 * 64> u3_post_s1 = {};  // Commits (Z, R_fold, D_Z_v8, p61_carries) BEFORE `v4_rlc`!

    // 2. Stage-1 Combined V6+V7 (or FastBool ZeroCheck) Libra-Masked `Fp3` Sumcheck:
    Fp3 stage1_masked_claim = {};
    vector<RoundFp3> stage1_rounds;      // Elided `at1 = claim - at0`!
    vector<Fp3> stage1_cubic_at3;        // [n_s1_rounds] ONLY when arm_mode == 1 (degree-3 ZeroCheck f(3)!)
    PairFp3 stage1_end = {};
    // Stage-2 (`arm_mode == 3`) V8 + ColumnBus Multilinear Reduction to `r = (r_in, r_blk)`:
    Fp3 stage2_masked_claim = {};
    vector<RoundFp3> stage2_rounds;
    Fp3 stage2_end = {};
    array<u64, 35> hop0_lifts = {};
    array<u64, 35> leaf_s1_lifts = {};

    // 3. 6-Hop Uniform `R_36` (`K0_36`) Base-85 Split-Fold Cascade:
    vector<OuterHopWire> hops;

    // 4. Compact 2-Column Schnorr / FIPS-204 Terminal Leaf (`m_leaf = 2`! Implicit `t_y` & `U[i][y]` via 32B `leaf_chal_seed`!):
    vector<u64> leaf_t;                  // [m_leaf * kb_leaf * 64] = 2 * 12 * 64 u36s = 6,912 B (`t_y` ELIDED!)
    vector<u64> leaf_z_eval;             // [(m_leaf * m_leaf - 1) * 64] = 3 * 64 u36s = 864 B (`U[1][1]` & `U[:,y]` ELIDED!)
    array<u8, 32> leaf_chal_seed = {};   // 32 B: `H(tr || t_y || U[:, y])` Schnorr / FIPS-204 implicit mask binding!
    vector<i64> z_terminal;              // [r_leaf * 64] Golomb-Rice coded!

    vector<u8> serialize() const {
        BitWriter bw;
        bw.put_pod(magic);
        bw.put_byte(version);
        bw.put_byte(arm_mode);
        bw.put_pod(arity_k);
        bw.put_pod(total_instances);
        bw.put_bytes(cone_sha256.data(), 32);

        bw.put_u36_vec(u1_pre_j.data(), u1_pre_j.size());
        bw.put_u36_vec(u_libra.data(), u_libra.size());
        bw.put_u36_vec(u2_post_j.data(), u2_post_j.size());
        bw.put_u36_vec(u3_post_s1.data(), u3_post_s1.size());

        bw.put_fp3_tight(stage1_masked_claim);
        SPLIFF_CHECK(stage1_rounds.size() <= 40);
        bw.put_byte(u8(stage1_rounds.size()));
        for (const auto &rnd : stage1_rounds)
            bw.put_round_fp3_elided(rnd);
        if (arm_mode == 1) {
            SPLIFF_CHECK(stage1_cubic_at3.size() == stage1_rounds.size());
            for (const auto &a3 : stage1_cubic_at3)
                bw.put_fp3_tight(a3);
        }
        bw.put_fp3_tight(stage1_end.x);
        bw.put_fp3_tight(stage1_end.y);
        if (arm_mode == 3) {
            bw.put_fp3_tight(stage2_masked_claim);
            SPLIFF_CHECK(stage2_rounds.size() <= 40);
            bw.put_byte(u8(stage2_rounds.size()));
            for (const auto &rnd : stage2_rounds)
                bw.put_round_fp3_elided(rnd);
            bw.put_fp3_tight(stage2_end);
        }
        bw.put_u36_vec(hop0_lifts.data(), hop0_lifts.size());

        bw.put_byte(u8(hops.size()));
        for (const auto &hp : hops) {
            SPLIFF_CHECK(hp.u_pre.size() == 6 * 64 && hp.u_post.size() == 6 * 64);
            bw.put_u36_vec(hp.u_pre.data(), hp.u_pre.size());
            bw.put_u36_vec(hp.u_post.data(), hp.u_post.size());
            bw.put_byte(u8(hp.rounds.size()));
            for (const auto &rnd : hp.rounds)
                bw.put_round_k0_elided(rnd);
        }

        bw.put_u36_vec(leaf_s1_lifts.data(), leaf_s1_lifts.size());
        bw.put_u36_vec(leaf_t.data(), leaf_t.size());
        bw.put_u36_vec(leaf_z_eval.data(), leaf_z_eval.size());
        bw.put_bytes(leaf_chal_seed.data(), 32);
        bw.put_golomb_rice(z_terminal.data(), z_terminal.size());
        return bw.buf;
    }

    bool deserialize(std::span<const u8> raw, const OuterCascadeSpec &spec, int expected_s1_rounds,
                     int expected_s2_rounds = 0) {
        BitReader br(raw.data(), raw.size());
        if (!br.get_pod(magic) || magic != SPLIFF_WIRE_MAGIC)
            return false;
        if (!br.get_byte(version) || version != SPLIFF_WIRE_VERSION)
            return false;
        if (!br.get_byte(arm_mode) || arm_mode > 3)
            return false;
        if (!br.get_pod(arity_k) || !br.get_pod(total_instances))
            return false;
        if (!br.get_bytes(cone_sha256.data(), 32))
            return false;

        if (!br.get_u36_vec(u1_pre_j.data(), u1_pre_j.size()))
            return false;
        if (!br.get_u36_vec(u_libra.data(), u_libra.size()))
            return false;
        if (!br.get_u36_vec(u2_post_j.data(), u2_post_j.size()))
            return false;
        if (!br.get_u36_vec(u3_post_s1.data(), u3_post_s1.size()))
            return false;

        if (!br.get_fp3_tight(stage1_masked_claim))
            return false;
        u8 ns1 = 0;
        if (!br.get_byte(ns1) || int(ns1) != expected_s1_rounds)
            return false;
        stage1_rounds.resize(ns1);
        for (int i = 0; i < int(ns1); ++i)
            if (!br.get_round_fp3_elided(stage1_rounds[i]))
                return false;
        stage1_cubic_at3.clear();
        if (arm_mode == 1) {
            stage1_cubic_at3.resize(ns1);
            for (int i = 0; i < int(ns1); ++i)
                if (!br.get_fp3_tight(stage1_cubic_at3[i]))
                    return false;
        }
        if (!br.get_fp3_tight(stage1_end.x) || !br.get_fp3_tight(stage1_end.y))
            return false;
        stage2_rounds.clear();
        if (arm_mode == 3) {
            if (!br.get_fp3_tight(stage2_masked_claim))
                return false;
            u8 ns2 = 0;
            if (!br.get_byte(ns2) || int(ns2) != expected_s2_rounds)
                return false;
            stage2_rounds.resize(ns2);
            for (int i = 0; i < int(ns2); ++i)
                if (!br.get_round_fp3_elided(stage2_rounds[i]))
                    return false;
            if (!br.get_fp3_tight(stage2_end))
                return false;
        } else if (expected_s2_rounds != 0) {
            return false;
        }
        if (!br.get_u36_vec(hop0_lifts.data(), hop0_lifts.size()))
            return false;

        u8 nhops = 0;
        if (!br.get_byte(nhops) || size_t(nhops) != spec.steps.size())
            return false;
        hops.resize(nhops);
        for (size_t i = 0; i < nhops; ++i) {
            auto &hp = hops[i];
            hp.u_pre.resize(6 * 64);
            hp.u_post.resize(6 * 64);
            if (!br.get_u36_vec(hp.u_pre.data(), hp.u_pre.size()))
                return false;
            if (!br.get_u36_vec(hp.u_post.data(), hp.u_post.size()))
                return false;
            u8 nr = 0;
            int exp_nr = 3 + int(std::bit_width(unsigned(std::max(1, spec.steps[i].r_col - 1)))) +
                         int(std::bit_width(unsigned(std::max(1, spec.steps[i].m_cols - 1))));
            if (!br.get_byte(nr) || int(nr) != exp_nr)
                return false;
            hp.rounds.resize(nr);
            for (int j = 0; j < int(nr); ++j)
                if (!br.get_round_k0_elided(hp.rounds[j]))
                    return false;
        }

        if (!br.get_u36_vec(leaf_s1_lifts.data(), leaf_s1_lifts.size()))
            return false;

        leaf_t.resize(size_t(spec.m_leaf) * spec.kb_leaf * 64);
        leaf_z_eval.resize(size_t(spec.m_leaf * spec.m_leaf * 8 - 1) * 8);
        if (!br.get_u36_vec(leaf_t.data(), leaf_t.size()))
            return false;
        if (!br.get_u36_vec(leaf_z_eval.data(), leaf_z_eval.size()))
            return false;
        if (!br.get_bytes(leaf_chal_seed.data(), 32))
            return false;

        z_terminal.resize(size_t(spec.r_leaf) * 64);
        if (!br.get_golomb_rice(z_terminal.data(), z_terminal.size()))
            return false;

        return br.at_exact_end();
    }
};

} // namespace spliff
