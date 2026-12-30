#pragma once
#include "block_pins.hpp"
#include "streamed_relation.hpp"
#include <mutex>
#include <optional>
#include <unordered_map>

namespace spliff {

// ============================================================================
// Streamed `I_B (x) A_blk` Shared-Key Block-Fold Prover & Sub-10ms Verifier
// (`arm_mode == 3`, `B_blks -> 1` Terminal `65,536`-Row Block)
// ============================================================================

struct BlockFoldPublicKeys {
    StreamMatrix36 c_col{PC_WIRE_PREFIX "/bf_c_col/v1", 401};
    StreamMatrix36 c_mid{PC_WIRE_PREFIX "/bf_c_mid/v1", 402};
    StreamMatrix36 c_top{PC_WIRE_PREFIX "/bf_c_top/v1", 403};
    StreamMatrix36 y_mid{PC_WIRE_PREFIX "/bf_y_mid/v1", 404};
    StreamMatrix36 y_top{PC_WIRE_PREFIX "/bf_y_top/v1", 405};

    explicit BlockFoldPublicKeys(bool metal = false, int max_polys = 36864) {
        c_col.use_metal = c_mid.use_metal = c_top.use_metal = metal;
        y_mid.use_metal = y_top.use_metal = metal;
        c_col.max_retained_polys = c_mid.max_retained_polys = c_top.max_retained_polys = max_polys;
        y_mid.max_retained_polys = y_top.max_retained_polys = max_polys;
    }
    void release_pages() const {
        c_col.release_pages();
        c_mid.release_pages();
        c_top.release_pages();
        y_mid.release_pages();
        y_top.release_pages();
    }
};

// Stride-4 polynomial ring index (`Y = X^4` inside `Z[X]/(X^256 + 1)`):
// Ring `g` (`b4_r = g >> 2`, `v = g & 3`), coefficient `u in 0..63`.
inline constexpr int bf_stride4_idx(int g, int u) {
    return ((g >> 2) << 8) | (u << 2) | (g & 3);
}

// Lossless 14-bit signed accumulator (`7` bytes per `4` values in `[-8191, +8191]`,
// `-8192` sentinel -> sharded `i32` overflow table). Every 64-element ring occupies
// an exact 112-byte boundary so parallel ring accumulation is data-race-free.
class CompactInt14Acc {
    static constexpr int SENTINEL = -8192;
    static constexpr int SHARDS = 16;
    vector<u8> packed;
    array<std::unordered_map<u32, i32>, SHARDS> over;
    mutable array<std::mutex, SHARDS> mtx;

    static void unpack4(const u8 *src, i32 *out4) {
        u64 w = 0;
        std::memcpy(&w, src, 7);
        for (int i = 0; i < 4; ++i) {
            int raw = int((w >> (14 * i)) & 0x3fffULL);
            out4[i] = (raw >= 8192) ? (raw - 16384) : raw;
        }
    }
    static void pack4(const i32 *in4, u8 *dst) {
        u64 w = 0;
        for (int i = 0; i < 4; ++i)
            w |= u64(u32(in4[i]) & 0x3fffU) << (14 * i);
        std::memcpy(dst, &w, 7);
    }

  public:
    CompactInt14Acc() = default;
    explicit CompactInt14Acc(size_t n_rings) : packed(n_rings * 112, 0) {}
    void init(size_t n_rings) {
        packed.assign(n_rings * 112, 0);
        for (auto &m : over) m.clear();
    }
    void release() {
        vector<u8>().swap(packed);
        for (auto &m : over) m.clear();
    }
    void add_ring64(size_t ring_idx, const i64 *delta64) {
        u8 *base = packed.data() + ring_idx * 112;
        int sh = int(ring_idx & (SHARDS - 1));
        u32 idx0 = u32(ring_idx * 64);
        for (int g = 0; g < 16; ++g) {
            i32 cur[4];
            unpack4(base + g * 7, cur);
            for (int k = 0; k < 4; ++k) {
                i64 d = delta64[g * 4 + k];
                i64 prev = cur[k];
                if (prev == SENTINEL) {
                    std::lock_guard<std::mutex> lk(mtx[sh]);
                    prev = over[sh][idx0 + g * 4 + k];
                }
                i64 nxt = prev + d;
                if (nxt >= -8191 && nxt <= 8191) {
                    if (cur[k] == SENTINEL) {
                        std::lock_guard<std::mutex> lk(mtx[sh]);
                        over[sh].erase(idx0 + g * 4 + k);
                    }
                    cur[k] = i32(nxt);
                } else {
                    SPLIFF_CHECK(nxt >= INT32_MIN && nxt <= INT32_MAX);
                    {
                        std::lock_guard<std::mutex> lk(mtx[sh]);
                        over[sh][idx0 + g * 4 + k] = i32(nxt);
                    }
                    cur[k] = SENTINEL;
                }
            }
            pack4(cur, base + g * 7);
        }
    }
    void read_ring64(size_t ring_idx, i64 *out64) const {
        const u8 *base = packed.data() + ring_idx * 112;
        int sh = int(ring_idx & (SHARDS - 1));
        u32 idx0 = u32(ring_idx * 64);
        for (int g = 0; g < 16; ++g) {
            i32 cur[4];
            unpack4(base + g * 7, cur);
            for (int k = 0; k < 4; ++k) {
                if (cur[k] != SENTINEL) {
                    out64[g * 4 + k] = cur[k];
                } else {
                    std::lock_guard<std::mutex> lk(mtx[sh]);
                    auto it = over[sh].find(idx0 + g * 4 + k);
                    SPLIFF_CHECK(it != over[sh].end());
                    out64[g * 4 + k] = it->second;
                }
            }
        }
    }
};

// Compact ring-planar digit container for `BlockFoldMeta`. Decodes the three
// large folded sections (`M*_1`, `D^(Z)*_C`, `Z*`) on-the-fly per 64-byte ring.
class BlockFoldDigits {
    const StreamedRelation::BlockFoldMeta &m;
    vector<i8> pre_sec4;
    vector<i8> post_sec4;

    static constexpr i64 BIAS4 = (85LL * 85 * 85 * 85 - 1) / 2;           // 26,100,312
    static constexpr i64 BIAS6 = (85LL * 85 * 85 * 85 * 85 * 85 - 1) / 2; // 188,574,757,812
    static constexpr u64 DIV85[6] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL};

    static void extract_plane4(const i64 *vals64, int plane, i8 *out64) {
        u64 div = DIV85[plane];
        for (int j = 0; j < 64; ++j) {
            i64 v = vals64[j] + BIAS4;
            SPLIFF_CHECK(v >= 0 && v <= 2 * BIAS4);
            out64[j] = i8(int((u64(v) / div) % 85ULL) - 42);
        }
    }

  public:
    CompactInt14Acc m1_star;
    vector<i64> dc_fold; // [T * rc_col * 64] exact 6-plane integer accumulator
    vector<i32> z_star;  // [T * 1024 * 64] in stride-4 ring order `[t][g][u]`

    explicit BlockFoldDigits(const StreamedRelation::BlockFoldMeta &meta)
        : m(meta), pre_sec4(size_t(meta.h0.r_dc_start) * 64, 0) {}

    void alloc_post_and_z() {
        if (z_star.empty())
            z_star.assign(size_t(m.T) * 1024 * 64, 0);
        if (post_sec4.empty()) {
            size_t post_rings = size_t(m.h0.total_rings - m.h0.r_dc_start - m.r_m1_star - m.r_dc_fold - m.r_z_star);
            post_sec4.assign(post_rings * 64, 0);
        }
    }

    void alloc_fold_accumulators() {
        alloc_post_and_z();
        m1_star.init(size_t(m.K) * m.M1_RINGS_COL);
        dc_fold.assign(size_t(m.T) * m.rc_col * 64, 0LL);
    }

    void release() {
        vector<i8>().swap(pre_sec4);
        vector<i8>().swap(post_sec4);
        m1_star.release();
        vector<i64>().swap(dc_fold);
        vector<i32>().swap(z_star);
    }

    size_t post_offset(int r) const {
        SPLIFF_CHECK(r >= m.h0.r_dc_start);
        SPLIFF_CHECK(!(r >= m.off_m1_star && r < m.off_m1_star + m.r_m1_star));
        SPLIFF_CHECK(!(r >= m.off_dc_fold && r < m.off_dc_fold + m.r_dc_fold));
        SPLIFF_CHECK(!(r >= m.off_z_star && r < m.off_z_star + m.r_z_star));
        int adj = r - m.h0.r_dc_start;
        if (r >= m.off_m1_star + m.r_m1_star) adj -= m.r_m1_star;
        if (r >= m.off_dc_fold + m.r_dc_fold) adj -= m.r_dc_fold;
        if (r >= m.off_z_star + m.r_z_star) adj -= m.r_z_star;
        return size_t(adj) * 64;
    }

    i8 &operator[](size_t pos) {
        int r = int(pos / 64);
        if (r < m.h0.r_dc_start) return pre_sec4[pos];
        return post_sec4[post_offset(r) + (pos % 64)];
    }
    const i8 &operator[](size_t pos) const {
        int r = int(pos / 64);
        if (r < m.h0.r_dc_start) return pre_sec4[pos];
        return post_sec4[post_offset(r) + (pos % 64)];
    }

    const i8 *ring(size_t r_sz, i8 *scratch) const {
        int r = int(r_sz);
        if (r < m.h0.r_dc_start)
            return &pre_sec4[r_sz * 64];
        if (r >= m.off_m1_star && r < m.off_m1_star + m.r_m1_star) {
            int rel = r - m.off_m1_star;
            i64 vals[64];
            m1_star.read_ring64(size_t(rel / 4), vals);
            extract_plane4(vals, rel % 4, scratch);
            return scratch;
        }
        if (r >= m.off_dc_fold && r < m.off_dc_fold + m.r_dc_fold) {
            int rel = r - m.off_dc_fold;
            size_t base = size_t(rel / 6) * 64;
            u64 div = DIV85[rel % 6];
            for (int j = 0; j < 64; ++j) {
                i64 v = dc_fold[base + j] + BIAS6;
                SPLIFF_CHECK(v >= 0 && v <= 2 * BIAS6);
                scratch[j] = i8(int((u64(v) / div) % 85ULL) - 42);
            }
            return scratch;
        }
        if (r >= m.off_z_star && r < m.off_z_star + m.r_z_star) {
            int rel = r - m.off_z_star;
            size_t base = size_t(rel / 6) * 64;
            u64 div = DIV85[rel % 6];
            for (int j = 0; j < 64; ++j) {
                i64 v = i64(z_star[base + j]) + BIAS6;
                SPLIFF_CHECK(v >= 0 && v <= 2 * BIAS6);
                scratch[j] = i8(int((u64(v) / div) % 85ULL) - 42);
            }
            return scratch;
        }
        return &post_sec4[post_offset(r)];
    }
};

// Deterministic `Fp3` weights for `ColumnBus` in `arm_mode == 3`:
inline vector<Fp3> bf_bus_weights_fp3(const Hash &j_seed, size_t width) {
    Hash h(PC_WIRE_PREFIX "/bf_column_bus_fp3/v1");
    h.put(j_seed.digest());
    SampleFp3 smp(h);
    vector<Fp3> out(width);
    for (size_t i = 0; i < width; ++i)
        out[i] = smp.field();
    return out;
}

inline vector<Fp3> bf_bus_pin_values_fp3(const ColumnBus &bus, std::span<const Fp3> coeff) {
    vector<Fp3> pins(bus.values.size(), Fp3::zero());
    for (size_t b = 0; b < bus.values.size(); ++b)
        for (size_t i = 0; i < bus.values[b].size(); ++i)
            if (bus.values[b][i])
                pins[b] = pins[b] + coeff[i];
    return pins;
}

// Stage-2 disjoint ZK mask coefficients at `r_s2 = (r_0 .. r_{n_base-1}, r_top2)`:
inline void compute_stage2_mask_coeffs(std::span<const Fp3> r_s2, Fp3 &r_top2_out,
                                       Fp3 &coeff_mp2_out, Fp3 &coeff_mq2_out) {
    int n_tot = int(r_s2.size());
    SPLIFF_CHECK(n_tot >= 3);
    int n_base = n_tot - 1;
    r_top2_out = r_s2[n_base];
    Fp3 tail_zero = Fp3::one();
    for (int i = 2; i < n_base; ++i)
        tail_zero = tail_zero * (Fp3::one() - r_s2[i]);
    Fp3 om0 = Fp3::one() - r_s2[0], om1 = Fp3::one() - r_s2[1];
    coeff_mp2_out = r_top2_out * om0 * om1 * tail_zero;
    coeff_mq2_out = r_top2_out * (r_s2[0] - r_s2[1]) * tail_zero;
}

// Sample `(V5)` challenges (`v5_t`, `v5_r`) after `stage2_end` and `rho_lib2`:
struct BlockFoldV5Challenges {
    array<vector<u64>, 5> v5_t;        // [5][T]
    array<array<u64, 256>, 5> v5_r;    // [5][256]

    static BlockFoldV5Challenges sample(Hash &tr, int T) {
        tr.put(u32(0x42465635u)); // "BFV5"
        Hash h(PC_WIRE_PREFIX "/bf_v5_chal/v1");
        h.put(tr.digest());
        h.put(T);
        u64 buf[256];
        int pos = 256;
        u64 seek = 0;
        auto next_q36 = [&]() -> u64 {
            for (;;) {
                if (pos == 256) {
                    h.get(buf, sizeof(buf), seek);
                    pos = 0;
                    seek += sizeof(buf);
                }
                u64 v = buf[pos++] & ((1ULL << 36) - 1ULL);
                if (v < Q36) return v;
            }
        };
        BlockFoldV5Challenges ch;
        for (int rep = 0; rep < 5; ++rep) {
            ch.v5_t[rep].resize(T);
            for (int t = 0; t < T; ++t) ch.v5_t[rep][t] = next_q36();
            for (int r = 0; r < 256; ++r) ch.v5_r[rep][r] = next_q36();
        }
        return ch;
    }
};

// Homogeneous `K0_36` slot-bridge challenges derived deterministically from `sb_chal`
// (strictly after `hops[0].u_pre` binds all of `BlockFoldDigits`!).
struct BlockFoldExtraSlotChallenges {
    vector<array<K0_36, 8>> alpha_c_col; // [21][8]
    vector<K0_36> gt;                    // [T]
    vector<array<K0_36, 8>> alpha_c_mid; // [16][8]
    vector<K0_36> gm;                    // [n_m1_ch]
    vector<array<K0_36, 8>> alpha_c_top; // [16][8]
    vector<array<K0_36, 8>> alpha_y_mid; // [16][8]
    vector<K0_36> gym;                   // [n_y_ch]
    vector<array<K0_36, 8>> alpha_y_top; // [16][8]
    vector<array<K0_36, 8>> alpha_ev8;   // [30][8]
    array<array<K0_36, 8>, 5> alpha_v5_z;
    array<array<K0_36, 8>, 5> alpha_v5_y;

    BlockFoldExtraSlotChallenges(const ScalarBridgeChallenges &sc,
                                 const StreamedRelation::BlockFoldMeta &m) {
        Hash h(PC_WIRE_PREFIX "/bf_extra_slots/v2");
        h.put(sc.g_node_w);
        u64 ctr = 0;
        auto draw_mat = [&](int rows) {
            vector<array<K0_36, 8>> out(rows);
            for (int k = 0; k < rows; ++k)
                for (int s = 0; s < 8; ++s)
                    out[k][s] = sample_k0_36(h, "es_m", ctr++);
            return out;
        };
        auto draw_pows = [&](int len) {
            K0_36 g = sample_k0_36(h, "es_g", ctr++);
            vector<K0_36> p(std::max(1, len), K0_36::one());
            for (int i = 1; i < len; ++i) p[i] = p[i - 1] * g;
            return p;
        };
        alpha_c_col = draw_mat(m.KB_COL);
        gt = draw_pows(m.T);
        alpha_c_mid = draw_mat(m.KB_BLK);
        gm = draw_pows(m.n_m1_ch);
        alpha_c_top = draw_mat(m.KB_BLK);
        alpha_y_mid = draw_mat(m.KB_BLK);
        gym = draw_pows(m.n_y_ch);
        if (m.n_y_ch > 1)
            alpha_y_top = draw_mat(m.KB_BLK);
        alpha_ev8 = draw_mat(30);
        for (int rep = 0; rep < 5; ++rep)
            for (int s = 0; s < 8; ++s) {
                alpha_v5_z[rep][s] = sample_k0_36(h, "es_v5z", ctr++);
                alpha_v5_y[rep][s] = sample_k0_36(h, "es_v5y", ctr++);
            }
    }
};

// Precompute `(V5)` slot-domain adjoint polynomials `hat_J[5][1024][8]` and `hat_V[5][4][8]`:
struct BlockFoldV5SlotAdjoints {
    array<vector<array<K0_36, 8>>, 5> hat_J; // [5][1024][8]
    array<array<array<K0_36, 8>, 4>, 5> hat_V;

    BlockFoldV5SlotAdjoints(const SharedBlockBin1 &bin1_key, const BlockFoldV5Challenges &v5c) {
        const auto &ring = ring36();
        array<vector<u64>, 5> j_adj;
        for (auto &v : j_adj) v.resize(65536);
        constexpr int tile = 256;
        par_for(65536 / tile, [&](int group) {
            i64 acc[tile][5]{};
            for (int r = 0; r < 256; ++r) {
                const u32 *x = bin1_key.raw.p + size_t(r) * 4096 + group * (tile / 32);
                const u32 *d = x + 2048;
                i64 w[5];
                for (int rep = 0; rep < 5; ++rep) w[rep] = i64(v5c.v5_r[rep][r]);
                for (int j = 0; j < tile / 32; ++j) {
                    for (u32 mask = x[j] & ~d[j]; mask; mask &= mask - 1) {
                        auto &row = acc[j * 32 + std::countr_zero(mask)];
                        for (int rep = 0; rep < 5; ++rep) row[rep] += w[rep];
                    }
                    for (u32 mask = d[j] & ~x[j]; mask; mask &= mask - 1) {
                        auto &row = acc[j * 32 + std::countr_zero(mask)];
                        for (int rep = 0; rep < 5; ++rep) row[rep] -= w[rep];
                    }
                }
            }
            for (int j = 0; j < tile; ++j)
                for (int rep = 0; rep < 5; ++rep)
                    j_adj[rep][group * tile + j] = q36_from_signed(acc[j][rep]);
        });

        for (int rep = 0; rep < 5; ++rep)
            hat_J[rep].resize(1024);
        par_for(16, [&](int tid) {
            for (int g = tid * 64; g < (tid + 1) * 64; ++g)
                for (int rep = 0; rep < 5; ++rep) {
                    u64 chk[64];
                    chk[0] = j_adj[rep][bf_stride4_idx(g, 0)];
                    for (int u = 1; u < 64; ++u) {
                        u64 val = j_adj[rep][bf_stride4_idx(g, 64 - u)];
                        chk[u] = (val == 0) ? 0ULL : (Q36 - val);
                    }
                    hat_J[rep][g] = ring.poly_to_slots_k0(chk);
                }
        });
        for (int rep = 0; rep < 5; ++rep) {
            for (int rg = 0; rg < 4; ++rg) {
                u64 chk[64];
                chk[0] = v5c.v5_r[rep][rg * 64 + 0];
                for (int u = 1; u < 64; ++u) {
                    u64 val = v5c.v5_r[rep][rg * 64 + (64 - u)];
                    chk[u] = (val == 0) ? 0ULL : (Q36 - val);
                }
                hat_V[rep][rg] = ring.poly_to_slots_k0(chk);
            }
        }
    }
};

// Compute `\gamma_c[u] = sum_{k=0}^{63-u} c[k] * theta^{u+k} - sum_{k=64-u}^{63} c[k] * theta^{u+k-64}` in `Fp3`:
inline void bf_eval_negacyclic_weights_fp3(const Fp3 *c64, Fp3 theta, array<Fp3, 64> &out_w) {
    array<Fp3, 64> tp;
    tp[0] = Fp3::one();
    for (int i = 1; i < 64; ++i) tp[i] = tp[i - 1] * theta;
    for (int u = 0; u < 64; ++u) {
        Fp3 acc = Fp3::zero();
        for (int k = 0; k < 64 - u; ++k)
            acc = acc + c64[k] * tp[u + k];
        for (int k = 64 - u; k < 64; ++k)
            acc = acc - c64[k] * tp[u + k - 64];
        out_w[u] = acc;
    }
}

inline void bf_eval_negacyclic_weights_i8_fp3(const array<i8, 64> &c64, const array<Fp3, 64> &tp,
                                              array<Fp3, 64> &out_w) {
    for (int u = 0; u < 64; ++u) {
        DotFp3 acc;
        for (int k = 0; k < 64 - u; ++k)
            if (c64[k] != 0) acc.add(tp[u + k], c64[k]);
        for (int k = 64 - u; k < 64; ++k)
            if (c64[k] != 0) acc.add(tp[u + k - 64], -int(c64[k]));
        out_w[u] = acc.sum();
    }
}

// ============================================================================
// Prover & Verifier Shared Hop-0 Bridge (`Scalar` + `ExtraSlot` Functionals)
// ============================================================================
struct BlockFoldHop0Bridge {
    static constexpr int N_V4_EQS = V4FullRlcChallenges::N_EQS; // 16
    static constexpr u64 P85_11[11] = {
        1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL,
        377149515625ULL % Q36, 32057708828125ULL % Q36,
        (u128(32057708828125ULL) * 85ULL) % Q36,
        (u128(32057708828125ULL) * 7225ULL) % Q36,
        (u128(32057708828125ULL) * 614125ULL) % Q36,
    };
    static constexpr u128 P85_U128[15] = {
        1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL, 4437053125ULL,
        377149515625ULL, 32057708828125ULL,
        u128(32057708828125ULL) * 85ULL,
        u128(32057708828125ULL) * 7225ULL,
        u128(32057708828125ULL) * 614125ULL,
        u128(32057708828125ULL) * 52200625ULL,
        u128(32057708828125ULL) * 4437053125ULL,
        u128(32057708828125ULL) * 377149515625ULL,
        u128(32057708828125ULL) * 32057708828125ULL,
    };

    const WorkloadShape &sh;
    const StreamedRelation &rel;
    const StreamedRelation::BlockFoldMeta &m;
    const BlockFoldPublicKeys &bf_pk;
    const Int8Folder &folder;
    const V4FullRlcChallenges &v4_rlc;
    const FullCodewordV4Adjoints &v4_adj;
    const BlockFoldV5Challenges &v5_chal;
    const BlockFoldV5SlotAdjoints &v5_adj;
    const vector<array<i8, 64>> &c_blk;
    const vector<array<K0_36, 8>> &c_blk_slots;
    const ScalarBridgeChallenges &sc;

    // Pre-`c_b` & Post-`c_b` `Fp3` equation parameters:
    vector<Fp3> A_ma, A_md, A_mg;
    vector<Fp3> bus_port_a;              // [num_ports * K]: net link weight on `P_{p, a}`
    vector<Fp3> bus_fold_pa;             // [num_ports * K]: `\gamma_bus[p] * sum_t m_v8[t] \alpha_{a, t}`
    Fp3 bus_pin_rhs;
    Fp3 rho_x, rho_y, c_mp1, c_mq1, c_mp2, c_mq2, scale_s2;
    Fp3 s1_claim, s2_claim, s2_end, rhs_x, rhs_y;
    vector<Fp3> eq_blk;                  // [B]
    vector<Fp3> m_star;                  // [T]
    array<Fp3, 2> theta_v8;
    array<vector<Fp3>, 2> phi_v8;        // [2][1024 * 64] (`eq_g[g] * psi_q[u]`)
    array<array<Fp3, 64>, 2> tp_v8;      // [2][64] (`theta_v8[q]^u`)

    // `Q36` LUTs & powers:
    array<array<Radix4ByteLut, 5>, N_V4_EQS> v4_luts;
    array<array<Radix4ByteLut, 5>, 18> p61_luts;
    array<array<array<u64, 60>, 5>, N_V4_EQS> v4_lw;
    array<array<array<u64, 60>, 5>, 18> p61_lw;
    u64 p61_rhs18[18] = {};
    array<BlockPowers36, 5> pw_dc, pw_dz4, pw_dr4, pw_dv8, pw_v5_eq;
    array<vector<u64>, 5> A_star, Phi_star, B_star; // [5][1024*64], [5][1024*64], [5][8*Rank*64]
    array<vector<u64>, 5> C_star_w;                 // [5][2 * 4 * Rank * 64]
    array<u64, 5> rhs = {};

    // Slot functionals (allocated ONLY on Prover when `init_prover_slots()` is called):
    std::optional<BlockFoldExtraSlotChallenges> es_chal;
    vector<array<K0_36, 8>> f_c_col, f_c_mid, f_c_top, f_y_mid, f_y_top;
    vector<K0_36> w_a_col;               // [K]: `sum_t gt[t] * alpha_{a, t}`
    array<vector<u64>, 5> v5_a;          // [5][K]: `sum_t v5_t[rep][t] * alpha_{a, t} mod Q36`

    BlockFoldHop0Bridge(
        const WorkloadShape &shape, const StreamedRelation &relation,
        const StreamedRelation::BlockFoldMeta &meta, const BlockFoldPublicKeys &bpk,
        const Int8Folder &fold, const V4FullRlcChallenges &rlc, const FullCodewordV4Adjoints &adj_v4,
        const BlockFoldV5Challenges &v5c, const BlockFoldV5SlotAdjoints &v5a,
        const vector<array<i8, 64>> &cb, const vector<array<K0_36, 8>> &cb_slots,
        std::span<const Fp3> mix_a, std::span<const Fp3> mix_d, Fp3 gamma_v6,
        const vector<Fp3> &bus_link_w, const vector<Fp3> &bus_pins,
        const vector<Fp3> &gamma_bus,
        Fp3 rx_mix, Fp3 ry_mix, Fp3 mp1, Fp3 mq1, Fp3 mp2, Fp3 mq2, Fp3 r_top2,
        Fp3 s1_cl, Fp3 s2_cl, Fp3 s2_ed, Fp3 s1_rhs_x, Fp3 s1_rhs_y,
        std::span<const Fp3> r_in, std::span<const Fp3> r_blk,
        const vector<Fp3> &m_st, array<Fp3, 2> th_v8,
        const ScalarBridgeChallenges &chal)
        : sh(shape), rel(relation), m(meta), bf_pk(bpk), folder(fold),
          v4_rlc(rlc), v4_adj(adj_v4), v5_chal(v5c), v5_adj(v5a),
          c_blk(cb), c_blk_slots(cb_slots), sc(chal),
          rho_x(rx_mix), rho_y(ry_mix), c_mp1(mp1), c_mq1(mq1), c_mp2(mp2), c_mq2(mq2),
          scale_s2(Fp3::one() - r_top2), s1_claim(s1_cl), s2_claim(s2_cl), s2_end(s2_ed),
          rhs_x(s1_rhs_x), rhs_y(s1_rhs_y), m_star(m_st), theta_v8(th_v8) {

        const int K = m.K, T = m.T, B = m.B, Rank = m.Rank;
        A_ma.assign(K, Fp3::zero());
        A_md.assign(K, Fp3::zero());
        A_mg.assign(K, Fp3::zero());
        for (int a = 0; a < K; ++a)
            for (int t = 0; t < T; ++t) {
                Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
                A_ma[a] = A_ma[a] + fal * mix_a[t];
                A_md[a] = A_md[a] + fal * mix_d[t];
                A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
            }

        bus_port_a.assign(size_t(m.num_ports) * K, Fp3::zero());
        bus_fold_pa.assign(size_t(m.num_ports) * K, Fp3::zero());
        bus_pin_rhs = Fp3::zero();
        for (size_t li = 0; li < rel.bus.links.size(); ++li) {
            auto [p, a, q, b] = rel.bus.links[li];
            Fp3 w = bus_link_w[li];
            bus_port_a[p * K + a] = bus_port_a[p * K + a] + w;
            if (q >= 0)
                bus_port_a[q * K + b] = bus_port_a[q * K + b] - w;
            else
                bus_pin_rhs = bus_pin_rhs + w * bus_pins[b];
        }
        vector<Fp3> m_v8_loc(T);
        for (int t = 0; t < T; ++t) m_v8_loc[t] = rho_x * mix_a[t] + rho_y * mix_d[t];
        for (int p = 0; p < m.num_ports; ++p)
            for (int a = 0; a < K; ++a) {
                DotFp3 sum_t;
                for (int t = 0; t < T; ++t)
                    sum_t.add(m_v8_loc[t], folder.alpha[a * T + t]);
                bus_fold_pa[p * K + a] = gamma_bus[p] * sum_t.sum();
            }

        eq_blk = r_blk.empty() ? vector<Fp3>{Fp3::one()} : build_eq_fp3(r_blk);
        eq_blk.resize(B, Fp3::zero());

        auto eq_v = build_eq_fp3(r_in.subspan(0, 2));
        auto eq_u = build_eq_fp3(r_in.subspan(2, 6));
        auto eq_b4 = build_eq_fp3(r_in.subspan(8, 8));
        vector<Fp3> eq_g(1024);
        for (int g = 0; g < 1024; ++g) eq_g[g] = eq_b4[g >> 2] * eq_v[g & 3];
        array<Fp3, 64> chk_u;
        chk_u[0] = eq_u[0];
        for (int u = 1; u < 64; ++u) chk_u[u] = Fp3::zero() - eq_u[64 - u];

        for (int q = 0; q < 2; ++q) {
            array<Fp3, 64> psi_q;
            bf_eval_negacyclic_weights_fp3(chk_u.data(), theta_v8[q], psi_q);
            phi_v8[q].resize(1024 * 64);
            for (int g = 0; g < 1024; ++g)
                for (int u = 0; u < 64; ++u)
                    phi_v8[q][g * 64 + u] = eq_g[g] * psi_q[u];

            tp_v8[q][0] = Fp3::one();
            for (int i = 1; i < 64; ++i) tp_v8[q][i] = tp_v8[q][i - 1] * theta_v8[q];
        }

        Hash h_p61_ext(PC_WIRE_PREFIX "/bf_p61_ext_lw/v1");
        h_p61_ext.put(sc.g_node_w);
        for (int eq = 0; eq < N_V4_EQS; ++eq)
            for (int rep = 0; rep < 5; ++rep)
                v4_lw[eq][rep] = sc.v4_limb_w[rep][eq];
        for (int eq = 0; eq < 18; ++eq)
            for (int rep = 0; rep < 5; ++rep) {
                if (eq < 16) {
                    p61_lw[eq][rep] = sc.p61_limb_w[rep][eq];
                } else {
                    for (int b = 0; b < 60; ++b)
                        p61_lw[eq][rep][b] = sample_k0_36(h_p61_ext, "lw", u64(((eq - 16) * 5 + rep) * 60 + b)).c[0];
                }
            }
        par_for(N_V4_EQS + 18, [&](int idx) {
            if (idx < N_V4_EQS) {
                for (int rep = 0; rep < 5; ++rep) v4_luts[idx][rep].init(v4_lw[idx][rep]);
            } else {
                int eq = idx - N_V4_EQS;
                for (int rep = 0; rep < 5; ++rep) p61_luts[eq][rep].init(p61_lw[eq][rep]);
            }
        });

        Fp3 s2_cl_rhs = s2_claim - (rho_x * rhs_x + rho_y * rhs_y);
        p61_rhs18[0] = s1_claim.a;     p61_rhs18[1] = s1_claim.b;     p61_rhs18[2] = s1_claim.c;
        p61_rhs18[3] = bus_pin_rhs.a;  p61_rhs18[4] = bus_pin_rhs.b;  p61_rhs18[5] = bus_pin_rhs.c;
        p61_rhs18[6] = s2_cl_rhs.a;    p61_rhs18[7] = s2_cl_rhs.b;    p61_rhs18[8] = s2_cl_rhs.c;
        p61_rhs18[9] = s2_end.a;       p61_rhs18[10] = s2_end.b;      p61_rhs18[11] = s2_end.c;
        for (int eq = 12; eq < 18; ++eq) p61_rhs18[eq] = 0ULL;

        for (int eq = 0; eq < 12; ++eq)
            emit_radix4_carry_ring_weights(m.off_p61_pre + eq * 5, PRIME61, p61_rhs18[eq],
                                           p61_lw[eq], P85_11, rhs, [](int, int, int, u64) {});
        for (int eq = 12; eq < 18; ++eq)
            emit_radix4_carry_ring_weights_wide(m.off_p61_post + (eq - 12) * 5, PRIME61, 0ULL,
                                                p61_lw[eq], P85_11, rhs, [](int, int, int, u64) {});

        for (int rep = 0; rep < 5; ++rep) {
            fill_pow_table_q36(sc.g_dc[rep], N_V4_EQS * T * 30, pw_dc[rep]);
            fill_pow_table_q36(sc.g_dz4[rep], N_V4_EQS * T * 24, pw_dz4[rep]);
            fill_pow_table_q36(sc.g_dr4[rep], N_V4_EQS * T * 28, pw_dr4[rep]);
            fill_pow_table_q36(sc.g_dv8[rep], 6 * T * 42, pw_dv8[rep]);
            fill_pow_table_q36(q36_add(2ULL, sc.g_node_w[rep][0] % (Q36 - 3ULL)), B * 5, pw_v5_eq[rep]);

            v5_a[rep].assign(K, 0ULL);
            for (int a = 0; a < K; ++a) {
                u128 s = 0;
                for (int t = 0; t < T; ++t)
                    s += u128(v5_chal.v5_t[rep][t]) * q36_from_signed(folder.alpha[a * T + t]);
                v5_a[rep][a] = q36_reduce(s);
            }
            A_star[rep].assign(1024 * 64, 0ULL);
            Phi_star[rep].assign(1024 * 64, 0ULL);
            B_star[rep].assign(size_t(8 * Rank) * 64, 0ULL);
            C_star_w[rep].assign(size_t(8 * Rank) * 64, 0ULL);
        }

        u64 gz_eq[5][N_V4_EQS], gr_eq[5][N_V4_EQS], gc_eq[5][N_V4_EQS];
        u64 factors_v8[6][7][5]{};
        for (int rep = 0; rep < 5; ++rep) {
            u64 gz_step = pw_dz4[rep][T * 24], gr_step = pw_dr4[rep][T * 28], gc_step = pw_dc[rep][T * 30];
            gz_eq[rep][0] = gr_eq[rep][0] = gc_eq[rep][0] = 1ULL;
            for (int e = 1; e < N_V4_EQS; ++e) {
                gz_eq[rep][e] = q36_mul(gz_eq[rep][e - 1], gz_step);
                gr_eq[rep][e] = q36_mul(gr_eq[rep][e - 1], gr_step);
                gc_eq[rep][e] = q36_mul(gc_eq[rep][e - 1], gc_step);
            }
            for (int qc = 0; qc < 6; ++qc)
                for (int m9 = 0; m9 < 7; ++m9)
                    factors_v8[qc][m9][rep] = pw_dv8[rep][qc * T * 42 + m9];
        }

        par_for(16, [&](int tid) {
            for (int g = tid * 64; g < (tid + 1) * 64; ++g)
                for (int u = 0; u < 64; ++u) {
                    int idx = bf_stride4_idx(g, u);
                    Fp3 p0 = phi_v8[0][g * 64 + u], p1 = phi_v8[1][g * 64 + u];
                    u64 coords[6] = {p0.a, p0.b, p0.c, p1.a, p1.b, p1.c};
                    u64 ws[5]{};
                    for (int qc = 0; qc < 6; ++qc) {
                        u64 v = coords[qc];
                        for (int m9 = 0; m9 < 7 && v != 0; ++m9, v >>= 9)
                            for (int rep = 0; rep < 5; ++rep)
                                ws[rep] += factors_v8[qc][m9][rep] * (v & 511ULL);
                    }
                    for (int rep = 0; rep < 5; ++rep) {
                        Phi_star[rep][g * 64 + u] = q36_reduce(ws[rep]);
                        u64 gz = sc.g_dz4[rep], gz2 = q36_mul(gz, gz), gz3 = q36_mul(gz2, gz);
                        u128 sum = 0;
                        for (int eq = 0; eq < N_V4_EQS; ++eq) {
                            u32 v = v4_adj.a_adj[eq][idx];
                            u64 am = q36_reduce(u128(v & 511u) + u128((v >> 9) & 511u) * gz +
                                                u128((v >> 18) & 511u) * gz2 + u128(v >> 27) * gz3);
                            sum += u128(gz_eq[rep][eq]) * am;
                        }
                        A_star[rep][g * 64 + u] = q36_reduce(sum);
                    }
                }
        });

        for (int rep = 0; rep < 5; ++rep) {
            u64 gr = sc.g_dr4[rep], gr2 = q36_mul(gr, gr), gr3 = q36_mul(gr2, gr);
            for (int rg = 0; rg < 8 * Rank; ++rg)
                for (int u = 0; u < 64; ++u) {
                    int idx = bf_stride4_idx(rg, u);
                    u128 sum = 0;
                    for (int eq = 0; eq < N_V4_EQS; ++eq) {
                        u32 v = v4_adj.b_adj[eq][idx];
                        u64 bm = q36_reduce(u128(v & 511u) + u128((v >> 9) & 511u) * gr +
                                            u128((v >> 18) & 511u) * gr2 + u128(v >> 27) * gr3);
                        sum += u128(gr_eq[rep][eq]) * bm;
                    }
                    B_star[rep][rg * 64 + u] = q36_reduce(sum);
                }

            for (int pi = 0; pi < 2; ++pi)
                for (int cg_loc = 0; cg_loc < 4 * Rank; ++cg_loc)
                    for (int u = 0; u < 64; ++u) {
                        int idx = bf_stride4_idx(cg_loc, u);
                        u128 sum = 0;
                        for (int em = 0; em < N_V4_EQS / 2; ++em) {
                            int eq = 2 * em + pi;
                            sum += u128(gc_eq[rep][eq]) * q36_from_signed(v4_rlc.cw_w[eq][idx]);
                        }
                        C_star_w[rep][(pi * 4 * Rank + cg_loc) * 64 + u] = q36_reduce(sum);
                    }
        }
    }

    void init_prover_slots() {
        if (es_chal) return;
        es_chal.emplace(sc, m);
        f_c_col = bf_pk.c_col.slot_functional_base(m.rc_col, m.KB_COL, es_chal->alpha_c_col);
        f_c_mid = bf_pk.c_mid.slot_functional_base(std::min(m.PERIOD, m.K * m.M1_RINGS_COL), m.KB_BLK,
                                                   es_chal->alpha_c_mid);
        f_c_top = bf_pk.c_top.slot_functional_base(m.n_m1_ch * m.DIG_RINGS, m.KB_BLK, es_chal->alpha_c_top);
        f_y_mid = bf_pk.y_mid.slot_functional_base(std::min(m.PERIOD, m.K * 12), m.KB_BLK, es_chal->alpha_y_mid);
        if (m.n_y_ch > 1)
            f_y_top = bf_pk.y_top.slot_functional_base(m.n_y_ch * m.DIG_RINGS, m.KB_BLK, es_chal->alpha_y_top);
        w_a_col.assign(m.K, K0_36::zero());
        for (int a = 0; a < m.K; ++a)
            for (int t = 0; t < m.T; ++t)
                w_a_col[a] = w_a_col[a] + es_chal->gt[t].scale_signed(folder.alpha[a * m.T + t]);
    }

    // Populate scalar `F_{Q36}` weights on `[out.lo, out.hi)`:
    void fill_scalar(ProverHop0BridgeBuf &out) const {
        const int K = m.K, T = m.T, B = m.B, Rank = m.Rank;
        const int lo = out.lo, hi = out.hi;
        auto add_s = [&](int rep, int ring_idx, int elem, u64 wt) { out.add_single(rep, ring_idx, elem, wt); };
        auto add_p = [&](int rep, int base_ring, int elem, int n_planes, u64 wt) {
            out.add_planar(rep, base_ring, elem, n_planes, wt, P85_11);
        };
        auto meets = [&](int first, int count) { return first < hi && first + count > lo; };
        auto span = [&](int start, i64 n, int planes) {
            i64 groups = (n + 63) / 64;
            i64 g0 = std::clamp<i64>((i64(lo) - start) / planes, 0, groups);
            i64 g1 = std::clamp<i64>((i64(hi) - start + planes - 1) / planes, 0, groups);
            return std::pair<i64, i64>{g0 * 64, std::min(n, g1 * 64)};
        };
        for (int rep = 0; rep < 5; ++rep)
            out.rhs[rep] = q36_add(out.rhs[rep], rhs[rep]);

        auto emit_fp3_6limbs_lut = [&](int base_ring0, int flat_off, Fp3 coeff, int eq_idx0) {
            if (coeff == Fp3::zero()) return;
            Fp3 two31_f = Fp3::from(1LL << 31);
            Fp3 c_hi = coeff * two31_f;
            Fp3 b_lo[3] = {coeff, {fp61_reduce(u128(5) * coeff.c), coeff.a, coeff.b},
                           {fp61_reduce(u128(5) * coeff.b), fp61_reduce(u128(5) * coeff.c), coeff.a}};
            Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                           {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};
            for (int coord = 0; coord < 3; ++coord) {
                int f0 = flat_off + 2 * coord + 0, f1 = flat_off + 2 * coord + 1;
                u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                int r0 = base_ring0 + (f0 / 64) * 5, e0 = f0 % 64;
                int r1 = base_ring0 + (f1 / 64) * 5, e1 = f1 % 64;
                if (!meets(r0, 5) && !meets(r1, 5)) continue;
                for (int l = 0; l < 5; ++l)
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 w0 = q36_reduce(u128(p61_luts[eq_idx0 + 0][rep].eval12(u128(blo3[0]) * P85_U128[l])) +
                                            u128(p61_luts[eq_idx0 + 1][rep].eval12(u128(blo3[1]) * P85_U128[l])) +
                                            u128(p61_luts[eq_idx0 + 2][rep].eval12(u128(blo3[2]) * P85_U128[l])));
                        u64 w1 = q36_reduce(u128(p61_luts[eq_idx0 + 0][rep].eval12(u128(bhi3[0]) * P85_U128[l])) +
                                            u128(p61_luts[eq_idx0 + 1][rep].eval12(u128(bhi3[1]) * P85_U128[l])) +
                                            u128(p61_luts[eq_idx0 + 2][rep].eval12(u128(bhi3[2]) * P85_U128[l])));
                        add_s(rep, r0 + l, e0, w0);
                        add_s(rep, r1 + l, e1, w1);
                    }
            }
        };

        // 1. Carry-ring self-weights:
        array<u64, 5> dummy_rhs = {};
        for (int eq = 0; eq < 12; ++eq)
            if (meets(m.off_p61_pre + eq * 5, 5))
                emit_radix4_carry_ring_weights(m.off_p61_pre + eq * 5, PRIME61, p61_rhs18[eq],
                                               p61_lw[eq], P85_11, dummy_rhs, add_s);
        for (int eq = 12; eq < 18; ++eq)
            if (meets(m.off_p61_post + (eq - 12) * 5, 5))
                emit_radix4_carry_ring_weights_wide(m.off_p61_post + (eq - 12) * 5, PRIME61, 0ULL,
                                                    p61_lw[eq], P85_11, dummy_rhs, add_s);
        for (int eq = 0; eq < N_V4_EQS; ++eq)
            if (meets(m.off_v4_carries + eq * 5, 5))
                emit_radix4_carry_ring_weights_wide(m.off_v4_carries + eq * 5, P_B4[eq & 1], 0ULL,
                                                    v4_lw[eq], P85_11, dummy_rhs, add_s);

        // 2. `u1_masks` ties (`off_u1_masks`, 5 rings):
        if (meets(m.off_u1_masks, 5)) {
            emit_fp3_6limbs_lut(m.off_u1_masks, 0,  Fp3::one(), 0);                      // libra_s1_sum -> eq 0..2
            emit_fp3_6limbs_lut(m.off_u1_masks, 6,  Fp3::zero() - rho_x * c_mp1, 6);     // -rho_x*c_mp1*mask_P1 -> eq 6..8
            emit_fp3_6limbs_lut(m.off_u1_masks, 12, Fp3::zero() - rho_y * c_mq1, 6);     // -rho_y*c_mq1*mask_Q1 -> eq 6..8
            emit_fp3_6limbs_lut(m.off_u1_masks, 18, Fp3::one(), 6);                      // libra_s2_sum -> eq 6..8
            emit_fp3_6limbs_lut(m.off_u1_masks, 24, Fp3::one(), 6);                      // mask_P2 -> eq 6..8
            emit_fp3_6limbs_lut(m.off_u1_masks, 24, c_mp2, 9);                           // c_mp2*mask_P2 -> eq 9..11
            emit_fp3_6limbs_lut(m.off_u1_masks, 30, c_mq2, 9);                           // c_mq2*mask_Q2 -> eq 9..11
        }

        // 3. Upper-triangle Gram `G[a <= b]` + `ColumnBus` `P_{p, a}` (`off_u2_g`):
        if (meets(m.off_u2_g, m.r_u2_g)) {
            auto [i0, i1] = span(m.off_u2_g, m.n_g_tri, 5);
            // Map flat upper-triangle index `idx` to `(a, b)` with `0 <= a <= b < K`:
            int a_cur = 0, row_start = 0;
            for (i64 idx = i0; idx < i1; ++idx) {
                while (row_start + (K - a_cur) <= idx) {
                    row_start += (K - a_cur);
                    ++a_cur;
                }
                int b_cur = a_cur + int(idx - row_start);
                Fp3 wg = (a_cur == b_cur) ? (A_ma[a_cur] * A_md[a_cur] + A_mg[a_cur])
                                          : (A_ma[a_cur] * A_md[b_cur] + A_ma[b_cur] * A_md[a_cur]);
                u64 g3[3] = {wg.a, wg.b, wg.c};
                int r0 = m.off_u2_g + int(idx / 64) * 5, elem = int(idx % 64);
                for (int l = 0; l < 5; ++l)
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 wt = q36_reduce(u128(p61_luts[0][rep].eval12(u128(g3[0]) * P85_U128[l])) +
                                            u128(p61_luts[1][rep].eval12(u128(g3[1]) * P85_U128[l])) +
                                            u128(p61_luts[2][rep].eval12(u128(g3[2]) * P85_U128[l])));
                        add_s(rep, r0 + l, elem, wt);
                    }
            }
            for (int pa = 0; pa < m.num_ports * K; ++pa) {
                int flat0 = m.n_g_tri + pa * 6;
                emit_fp3_6limbs_lut(m.off_u2_g, flat0, bus_port_a[pa], 3);
                emit_fp3_6limbs_lut(m.off_u2_g, flat0, bus_fold_pa[pa], 6);
            }
        }

        // 4. `E^{(V8)}_b(Y)` (`off_ev8`, `B * 30` rings: `u == 0` ties to `stage2_end` in eqs `9..11`)
        //    and folded `E^*_{V8}(Y)` (`off_ev8_star`, `120` rings: `u = 0..63` ties to eqs `12..17`):
        if (meets(m.off_ev8, m.r_ev8)) {
            Fp3 two31_f = Fp3::from(1LL << 31);
            int b0 = std::clamp((lo - m.off_ev8) / 30, 0, B);
            int b1 = std::clamp((hi - m.off_ev8 + 29) / 30, 0, B);
            for (int b = b0; b < b1; ++b) {
                int br0 = m.off_ev8 + b * 30;
                Fp3 c_end = scale_s2 * eq_blk[b];
                if (c_end != Fp3::zero()) {
                    Fp3 c_hi = c_end * two31_f;
                    Fp3 b_lo[3] = {c_end, {fp61_reduce(u128(5) * c_end.c), c_end.a, c_end.b},
                                   {fp61_reduce(u128(5) * c_end.b), fp61_reduce(u128(5) * c_end.c), c_end.a}};
                    Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                                   {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};
                    for (int coord = 0; coord < 3; ++coord) {
                        int rl0 = br0 + (2 * coord + 0) * 5;
                        int rh0 = br0 + (2 * coord + 1) * 5;
                        u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                        u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                        for (int l = 0; l < 5; ++l)
                            for (int rep = 0; rep < 5; ++rep) {
                                add_s(rep, rl0 + l, 0, q36_reduce(
                                    u128(p61_luts[9][rep].eval12(u128(blo3[0]) * P85_U128[l])) +
                                    u128(p61_luts[10][rep].eval12(u128(blo3[1]) * P85_U128[l])) +
                                    u128(p61_luts[11][rep].eval12(u128(blo3[2]) * P85_U128[l]))));
                                add_s(rep, rh0 + l, 0, q36_reduce(
                                    u128(p61_luts[9][rep].eval12(u128(bhi3[0]) * P85_U128[l])) +
                                    u128(p61_luts[10][rep].eval12(u128(bhi3[1]) * P85_U128[l])) +
                                    u128(p61_luts[11][rep].eval12(u128(bhi3[2]) * P85_U128[l]))));
                            }
                    }
                }
            }
        }
        if (meets(m.off_ev8_star, m.r_ev8_star)) {
            Fp3 two31_f = Fp3::from(1LL << 31);
            for (int q = 0; q < 2; ++q) {
                int eq0 = 12 + q * 3;
                for (int u = 0; u < 64; ++u) {
                    Fp3 neg_t = Fp3::zero() - tp_v8[q][u];
                    if (neg_t == Fp3::zero()) continue;
                    Fp3 c_hi = neg_t * two31_f;
                    Fp3 b_lo[3] = {neg_t, {fp61_reduce(u128(5) * neg_t.c), neg_t.a, neg_t.b},
                                   {fp61_reduce(u128(5) * neg_t.b), fp61_reduce(u128(5) * neg_t.c), neg_t.a}};
                    Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                                   {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};
                    for (int coord = 0; coord < 3; ++coord) {
                        u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                        u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                        for (int l = 0; l < 5; ++l)
                            for (int pb = 0; pb < 4; ++pb) {
                                int rl = m.off_ev8_star + ((2 * coord + 0) * 5 + l) * 4 + pb;
                                int rh = m.off_ev8_star + ((2 * coord + 1) * 5 + l) * 4 + pb;
                                u128 p85 = P85_U128[l + pb];
                                for (int rep = 0; rep < 5; ++rep) {
                                    add_s(rep, rl, u, q36_reduce(
                                        u128(p61_luts[eq0 + 0][rep].eval12(u128(blo3[0]) * p85)) +
                                        u128(p61_luts[eq0 + 1][rep].eval12(u128(blo3[1]) * p85)) +
                                        u128(p61_luts[eq0 + 2][rep].eval12(u128(blo3[2]) * p85))));
                                    add_s(rep, rh, u, q36_reduce(
                                        u128(p61_luts[eq0 + 0][rep].eval12(u128(bhi3[0]) * p85)) +
                                        u128(p61_luts[eq0 + 1][rep].eval12(u128(bhi3[1]) * p85)) +
                                        u128(p61_luts[eq0 + 2][rep].eval12(u128(bhi3[2]) * p85))));
                                }
                            }
                    }
                }
            }
        }

        // 5. `(V5)` constant-term equality `E^{(V5)}_{b, rep}[0] - F^{(Y)}_{b, rep}[0] == 0` (`off_ev5`):
        if (meets(m.off_ev5, m.r_ev5)) {
            int b0 = std::clamp((lo - m.off_ev5) / 60, 0, B);
            int b1 = std::clamp((hi - m.off_ev5 + 59) / 60, 0, B);
            for (int b = b0; b < b1; ++b)
                for (int r_v5 = 0; r_v5 < 5; ++r_v5)
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 w = pw_v5_eq[rep][b * 5 + r_v5];
                        add_p(rep, m.off_ev5 + (b * 10 + r_v5) * 6, 0, 6, w);
                        add_p(rep, m.off_ev5 + (b * 10 + 5 + r_v5) * 6, 0, 6, w == 0 ? 0ULL : (Q36 - w));
                    }
        }

        // 6. Single-block `(V4)` radix-4 ties + direct exact-over-Z dot-product ties:
        {
            auto [i0, i1] = span(m.off_dz4_one, i64(N_V4_EQS) * T * 24, 5);
            for (i64 idx = i0; idx < i1; ++idx) {
                int eq = int(idx / (T * 24)), t = int(idx % (T * 24)) / 24, lm = int(idx % 24);
                i128 coeff = i128(v4_rlc.bt_w[eq][t]) * i128(P85_U128[lm / 4]) * (i128(1) << (9 * (lm % 4)));
                emit_signed_5planes_radix4(m.off_dz4_one, int(idx), coeff, v4_luts[eq], add_s);
            }
        }
        {
            auto [i0, i1] = span(m.off_dr4_one, i64(N_V4_EQS) * T * 28, 5);
            for (i64 idx = i0; idx < i1; ++idx) {
                int eq = int(idx / (T * 28)), t = int(idx % (T * 28)) / 28, lm = int(idx % 28);
                i128 coeff = i128(v4_rlc.bt_w[eq][t]) * i128(P85_U128[lm / 4]) * (i128(1) << (9 * (lm % 4)));
                emit_signed_5planes_radix4(m.off_dr4_one, int(idx), coeff, v4_luts[eq], add_s);
            }
        }
        {
            auto [i0, i1] = span(m.off_dc_one, i64(N_V4_EQS) * T * 30, 5);
            for (i64 idx = i0; idx < i1; ++idx) {
                int eq = int(idx / (T * 30)), t = int(idx % (T * 30)) / 30, lp = int(idx % 30);
                int lc = lp / 6, p = lp % 6;
                i128 coeff = -i128(v4_rlc.bt_w[eq][t]) * i128(P85_U128[lc + p]);
                emit_signed_5planes_radix4(m.off_dc_one, int(idx), coeff, v4_luts[eq], add_s);
            }
        }
        {
            auto [i0, i1] = span(m.off_dz_v8_one, i64(6) * T * 42, 5);
            for (i64 idx = i0; idx < i1; ++idx) {
                int qc = int(idx / (T * 42)), rem = int(idx % (T * 42));
                int t = rem / 42, lm = rem % 42;
                int q = qc / 3, coord = qc % 3, lz = lm / 7, m9 = lm % 7;
                u64 basis3[3]{};
                basis3[coord] = fp61_reduce(P85_U128[lz] << (9 * m9));
                Fp3 term = m_star[t] * Fp3{basis3[0], basis3[1], basis3[2]};
                u64 t3[3] = {term.a, term.b, term.c};
                int r0 = m.off_dz_v8_one + int(idx / 64) * 5, elem = int(idx % 64);
                int eq0 = 12 + q * 3;
                for (int pl = 0; pl < 5; ++pl)
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 wt = q36_reduce(u128(p61_luts[eq0 + 0][rep].eval12(u128(t3[0]) * P85_U128[pl])) +
                                            u128(p61_luts[eq0 + 1][rep].eval12(u128(t3[1]) * P85_U128[pl])) +
                                            u128(p61_luts[eq0 + 2][rep].eval12(u128(t3[2]) * P85_U128[pl])));
                        add_s(rep, r0 + pl, elem, wt);
                    }
            }
        }

        auto powers = [&](int start, i64 n, const array<BlockPowers36, 5> &pw) {
            auto [i0, i1] = span(start, n, 5);
            for (i64 idx = i0; idx < i1; ++idx)
                for (int rep = 0; rep < 5; ++rep)
                    add_p(rep, start + int(idx / 64) * 5, int(idx % 64), 5, Q36 - pw[rep][idx]);
        };
        powers(m.off_dc_one, i64(N_V4_EQS) * T * 30, pw_dc);
        powers(m.off_dz4_one, i64(N_V4_EQS) * T * 24, pw_dz4);
        powers(m.off_dr4_one, i64(N_V4_EQS) * T * 28, pw_dr4);
        powers(m.off_dz_v8_one, i64(6) * T * 42, pw_dv8);

        // `D_C_one` weight on `off_dc_fold` (`[t < T][cg < 8*Rank][lc < 5][p < 6]`):
        if (meets(m.off_dc_fold, m.r_dc_fold)) {
            int f0 = std::max(0, lo - m.off_dc_fold);
            int f1 = std::min(m.r_dc_fold, hi - m.off_dc_fold);
            for (int f = f0; f < f1; ++f) {
                int p = f % 6, q2 = f / 6;
                int rc = q2 % m.rc_col, t = q2 / m.rc_col;
                int cg = rc / 5, lc = rc % 5;
                int lp = lc * 6 + p;
                for (int rep = 0; rep < 5; ++rep) {
                    u64 g_tl = pw_dc[rep][t * 30 + lp];
                    const u64 *cw64 = &C_star_w[rep][cg * 64];
                    u64 *dst = out.at(rep, m.off_dc_fold + f);
                    for (int u = 0; u < 64; ++u)
                        dst[u] = q36_reduce(u128(dst[u]) + u128(g_tl) * cw64[u]);
                }
            }
        }

        // `D_Z_v4_one` + `D_Z_v8_one` weight on `off_z_star` (`[t < T][g < 1024][lz < 6]`):
        if (meets(m.off_z_star, m.r_z_star)) {
            int f0 = std::max(0, lo - m.off_z_star);
            int f1 = std::min(m.r_z_star, hi - m.off_z_star);
            for (int f = f0; f < f1; ++f) {
                int lz = f % 6, q1 = f / 6;
                int g = q1 % 1024, t = q1 / 1024;
                for (int rep = 0; rep < 5; ++rep) {
                    u64 wz4 = pw_dz4[rep][t * 24 + lz * 4];
                    u64 wv8 = pw_dv8[rep][t * 42 + lz * 7];
                    const u64 *as = &A_star[rep][g * 64];
                    const u64 *ps = &Phi_star[rep][g * 64];
                    u64 *dst = out.at(rep, m.off_z_star + f);
                    for (int u = 0; u < 64; ++u)
                        dst[u] = q36_reduce(u128(dst[u]) + u128(wz4) * as[u] + u128(wv8) * ps[u]);
                }
            }
        }

        // `D_R_v4_one` weight on `off_r_star` (`[t < T][rg < 8*Rank][lr < 7]`):
        if (meets(m.off_r_star, m.r_r_star)) {
            int f0 = std::max(0, lo - m.off_r_star);
            int f1 = std::min(m.r_r_star, hi - m.off_r_star);
            for (int f = f0; f < f1; ++f) {
                int lr = f % 7, q1 = f / 7;
                int rg = q1 % (8 * Rank), t = q1 / (8 * Rank);
                for (int rep = 0; rep < 5; ++rep) {
                    u64 wr4 = pw_dr4[rep][t * 28 + lr * 4];
                    const u64 *bs = &B_star[rep][rg * 64];
                    u64 *dst = out.at(rep, m.off_r_star + f);
                    for (int u = 0; u < 64; ++u)
                        dst[u] = q36_reduce(u128(dst[u]) + u128(wr4) * bs[u]);
                }
            }
        }
    }

    // Add homogeneous `K0_36` slot equations (`Eq S1 .. S7`) on `[lo, hi)` for Prover:
    void fill_extra_slots(int lo, int hi, K0_36 *q_range) const {
        SPLIFF_CHECK(es_chal.has_value());
        const auto &es = *es_chal;
        for (int fr = lo; fr < hi; ++fr) {
            K0_36 *qr = q_range + size_t(fr - lo) * 8;
            if (fr >= m.off_u1_digests && fr < m.off_u1_digests + m.B * m.DIG_RINGS) {
                int rel = fr - m.off_u1_digests;
                int lu = rel % 6, q1 = rel / 6;
                int k = q1 % m.KB_BLK, b = q1 / m.KB_BLK;
                for (int s = 0; s < 8; ++s)
                    qr[s] = qr[s] - (c_blk_slots[b][s] * es.alpha_c_top[k][s]).scale(P85_11[lu]);
            } else if (fr >= m.off_u2_digests && fr < m.off_u2_digests + m.B * m.DIG_RINGS) {
                int rel = fr - m.off_u2_digests;
                int lu = rel % 6, q1 = rel / 6;
                int k = q1 % m.KB_BLK, b = q1 / m.KB_BLK;
                const auto &ay = (m.n_y_ch > 1) ? es.alpha_y_top : es.alpha_y_mid;
                for (int s = 0; s < 8; ++s)
                    qr[s] = qr[s] - (c_blk_slots[b][s] * ay[k][s]).scale(P85_11[lu]);
            } else if (fr >= m.off_ev8 && fr < m.off_ev8 + m.r_ev8) {
                int rel = fr - m.off_ev8;
                int idx30 = rel % 30, b = rel / 30;
                for (int s = 0; s < 8; ++s)
                    qr[s] = qr[s] - c_blk_slots[b][s] * es.alpha_ev8[idx30][s];
            } else if (fr >= m.off_ev8_star && fr < m.off_ev8_star + m.r_ev8_star) {
                int rel = fr - m.off_ev8_star;
                int pb = rel % 4, idx30 = rel / 4;
                for (int s = 0; s < 8; ++s)
                    qr[s] = qr[s] + es.alpha_ev8[idx30][s].scale(P85_11[pb]);
            } else if (fr >= m.off_ev5 && fr < m.off_ev5 + m.r_ev5) {
                int rel = fr - m.off_ev5;
                int le = rel % 6, q1 = rel / 6;
                int idx10 = q1 % 10, b = q1 / 10;
                int rep = idx10 % 5;
                const auto &av5 = (idx10 < 5) ? es.alpha_v5_z[rep] : es.alpha_v5_y[rep];
                for (int s = 0; s < 8; ++s)
                    qr[s] = qr[s] - (av5[s] * c_blk_slots[b][s]).scale(P85_11[le]);
            } else if (fr >= m.off_m1_star && fr < m.off_m1_star + m.r_m1_star) {
                int rel = fr - m.off_m1_star;
                int pb = rel % 4, idx_m1 = rel / 4;
                int ch = idx_m1 / m.PERIOD, r_in_ch = idx_m1 % m.PERIOD;
                int lm = idx_m1 % 6, q1 = idx_m1 / 6;
                int k = q1 % m.KB_COL, a = q1 / m.KB_COL;
                for (int s = 0; s < 8; ++s) {
                    K0_36 w1 = (es.gm[ch] * f_c_mid[r_in_ch][s]).scale(P85_11[pb]);
                    K0_36 w2 = (w_a_col[a] * es.alpha_c_col[k][s]).scale(P85_11[lm + pb]);
                    qr[s] = qr[s] + w1 - w2;
                }
            } else if (fr >= m.off_m1_mid_star && fr < m.off_m1_mid_star + m.r_m1_mid_star) {
                int rel = fr - m.off_m1_mid_star;
                int pb = rel % 4, r_top = rel / 4;
                int l_mid = r_top % 6, q1 = r_top / 6;
                int k = q1 % m.KB_BLK, ch = q1 / m.KB_BLK;
                for (int s = 0; s < 8; ++s) {
                    K0_36 w_top = f_c_top[r_top][s].scale(P85_11[pb]);
                    K0_36 w_sub = (es.gm[ch] * es.alpha_c_mid[k][s]).scale(P85_11[l_mid + pb]);
                    qr[s] = qr[s] + w_top - w_sub;
                }
            } else if (fr >= m.off_dc_fold && fr < m.off_dc_fold + m.r_dc_fold) {
                int rel = fr - m.off_dc_fold;
                int p = rel % 6, q2 = rel / 6;
                int rc = q2 % m.rc_col, t = q2 / m.rc_col;
                for (int s = 0; s < 8; ++s)
                    qr[s] = qr[s] + (es.gt[t] * f_c_col[rc][s]).scale(P85_11[p]);
            } else if (fr >= m.off_y_star && fr < m.off_y_star + m.r_y_star) {
                int rel = fr - m.off_y_star;
                int pb = rel % 4, idx_y = rel / 4;
                int ch = idx_y / m.PERIOD, r_in_ch = idx_y % m.PERIOD;
                int ly = idx_y % 3, q1 = idx_y / 3;
                int rg = q1 % 4, a = q1 / 4;
                for (int s = 0; s < 8; ++s) {
                    K0_36 w_ym = ((m.n_y_ch > 1 ? es.gym[ch] : K0_36::one()) * f_y_mid[r_in_ch][s]).scale(P85_11[pb]);
                    K0Dot v5d;
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 sc_y = q36_mul(v5_a[rep][a], P85_11[ly + pb]);
                        v5d.add(es.alpha_v5_y[rep][s], v5_adj.hat_V[rep][rg][s].scale(sc_y));
                    }
                    qr[s] = qr[s] + w_ym + v5d.sum();
                }
            } else if (m.n_y_ch > 1 && fr >= m.off_y_mid_star && fr < m.off_y_mid_star + m.r_y_mid_star) {
                int rel = fr - m.off_y_mid_star;
                int pb = rel % 4, r_top = rel / 4;
                int l_mid = r_top % 6, q1 = r_top / 6;
                int k = q1 % m.KB_BLK, ch = q1 / m.KB_BLK;
                for (int s = 0; s < 8; ++s)
                    qr[s] = qr[s] + f_y_top[r_top][s].scale(P85_11[pb]) -
                            (es.gym[ch] * es.alpha_y_mid[k][s]).scale(P85_11[l_mid + pb]);
            } else if (fr >= m.off_z_star && fr < m.off_z_star + m.r_z_star) {
                int rel = fr - m.off_z_star;
                int lz = rel % 6, q1 = rel / 6;
                int g = q1 % 1024, t = q1 / 1024;
                for (int s = 0; s < 8; ++s) {
                    K0Dot v5d;
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 sc_z = q36_mul(v5_chal.v5_t[rep][t], P85_11[lz]);
                        v5d.add(es.alpha_v5_z[rep][s], v5_adj.hat_J[rep][g][s].scale(sc_z));
                    }
                    qr[s] = qr[s] + v5d.sum();
                }
            }
        }
    }

    // Zero-allocation rank-1 `eq_c[col] * eq_r[r_in]` evaluator (`0 B` verifier `rwt` table!):
    struct VerifierRingEval {
        int data = 1;
        const vector<K0_36> &eq_c;
        const vector<K0_36> &eq_r;

        inline K0_36 operator[](int f) const {
            return eq_c[f / data] * eq_r[f % data];
        }
        inline K0_36 planes(int base_ring, int n_planes) const {
            int c0 = base_ring / data, r0 = base_ring % data;
            if (r0 + n_planes <= data) {
                u128 acc[8] = {};
                for (int l = 0; l < n_planes; ++l) {
                    u64 p85 = P85_11[l];
                    const u64 *rc = eq_r[r0 + l].c.data();
                    for (int d = 0; d < 8; ++d) acc[d] += u128(rc[d]) * p85;
                }
                K0_36 r;
                for (int d = 0; d < 8; ++d) r.c[d] = q36_reduce(acc[d]);
                return eq_c[c0] * r;
            }
            u128 acc[8] = {};
            for (int l = 0; l < n_planes; ++l) {
                u64 p85 = P85_11[l];
                K0_36 rw = (*this)[base_ring + l];
                for (int d = 0; d < 8; ++d) acc[d] += u128(rw.c[d]) * p85;
            }
            K0_36 r;
            for (int d = 0; d < 8; ++d) r.c[d] = q36_reduce(acc[d]);
            return r;
        }
        inline K0_36 planes_m1_24(int base_ring) const {
            int c0 = base_ring / data, r0 = base_ring % data;
            if (r0 + 24 <= data) {
                u128 s24[8] = {};
                for (int lm = 0; lm < 6; ++lm)
                    for (int pb = 0; pb < 4; ++pb) {
                        u64 p85 = P85_11[lm + pb];
                        const u64 *rc = eq_r[r0 + lm * 4 + pb].c.data();
                        for (int d = 0; d < 8; ++d) s24[d] += u128(rc[d]) * p85;
                    }
                K0_36 ks;
                for (int d = 0; d < 8; ++d) ks.c[d] = q36_reduce(s24[d]);
                return eq_c[c0] * ks;
            }
            u128 s24[8] = {};
            for (int lm = 0; lm < 6; ++lm)
                for (int pb = 0; pb < 4; ++pb) {
                    u64 p85 = P85_11[lm + pb];
                    K0_36 rw = (*this)[base_ring + lm * 4 + pb];
                    for (int d = 0; d < 8; ++d) s24[d] += u128(rw.c[d]) * p85;
                }
            K0_36 ks;
            for (int d = 0; d < 8; ++d) ks.c[d] = q36_reduce(s24[d]);
            return ks;
        }
    };

    // Fast Sub-10ms Verifier Contraction of Scalar Bridge at `r_0` using zero-alloc `VerifierRingEval`!
    K0_36 contract_verifier_scalar(const VerifierRingEval &rwt,
                                   const array<array<K0_36, 64>, 5> &eq_c64) const {
        const int K = m.K, T = m.T, B = m.B, Rank = m.Rank;
        auto rg_eval = [&](int base_ring, int n_planes) -> K0_36 {
            return rwt.planes(base_ring, n_planes);
        };

        K0_36 total = K0_36::zero();
        auto add_s_ver = [&](int rep, int ring_idx, int elem, u64 wt) {
            if (wt == 0) return;
            total = total + rwt[ring_idx] * eq_c64[rep][elem].scale(wt);
        };

        array<u64, 5> dummy_rhs = {};
        for (int eq = 0; eq < 12; ++eq)
            emit_radix4_carry_ring_weights(m.off_p61_pre + eq * 5, PRIME61, p61_rhs18[eq],
                                           p61_lw[eq], P85_11, dummy_rhs, add_s_ver);
        for (int eq = 12; eq < 18; ++eq)
            emit_radix4_carry_ring_weights_wide(m.off_p61_post + (eq - 12) * 5, PRIME61, 0ULL,
                                                p61_lw[eq], P85_11, dummy_rhs, add_s_ver);
        for (int eq = 0; eq < N_V4_EQS; ++eq)
            emit_radix4_carry_ring_weights_wide(m.off_v4_carries + eq * 5, P_B4[eq & 1], 0ULL,
                                                v4_lw[eq], P85_11, dummy_rhs, add_s_ver);

        auto ver_fp3_6 = [&](int base_ring0, int flat_off, Fp3 coeff, int eq_idx0) -> K0_36 {
            if (coeff == Fp3::zero()) return K0_36::zero();
            Fp3 two31_f = Fp3::from(1LL << 31);
            Fp3 c_hi = coeff * two31_f;
            Fp3 b_lo[3] = {coeff, {fp61_reduce(u128(5) * coeff.c), coeff.a, coeff.b},
                           {fp61_reduce(u128(5) * coeff.b), fp61_reduce(u128(5) * coeff.c), coeff.a}};
            Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                           {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};
            K0_36 acc = K0_36::zero();
            for (int coord = 0; coord < 3; ++coord) {
                int f0 = flat_off + 2 * coord + 0, f1 = flat_off + 2 * coord + 1;
                u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                int r0 = base_ring0 + (f0 / 64) * 5, e0 = f0 % 64;
                int r1 = base_ring0 + (f1 / 64) * 5, e1 = f1 % 64;
                for (int l = 0; l < 5; ++l) {
                    const K0_36 rw0 = rwt[r0 + l], rw1 = rwt[r1 + l];
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 w0 = q36_reduce(u128(p61_luts[eq_idx0 + 0][rep].eval12(u128(blo3[0]) * P85_U128[l])) +
                                            u128(p61_luts[eq_idx0 + 1][rep].eval12(u128(blo3[1]) * P85_U128[l])) +
                                            u128(p61_luts[eq_idx0 + 2][rep].eval12(u128(blo3[2]) * P85_U128[l])));
                        u64 w1 = q36_reduce(u128(p61_luts[eq_idx0 + 0][rep].eval12(u128(bhi3[0]) * P85_U128[l])) +
                                            u128(p61_luts[eq_idx0 + 1][rep].eval12(u128(bhi3[1]) * P85_U128[l])) +
                                            u128(p61_luts[eq_idx0 + 2][rep].eval12(u128(bhi3[2]) * P85_U128[l])));
                        acc = acc + rw0 * eq_c64[rep][e0].scale(w0) + rw1 * eq_c64[rep][e1].scale(w1);
                    }
                }
            }
            return acc;
        };
        total = total + ver_fp3_6(m.off_u1_masks, 0,  Fp3::one(), 0)
                      + ver_fp3_6(m.off_u1_masks, 6,  Fp3::zero() - rho_x * c_mp1, 6)
                      + ver_fp3_6(m.off_u1_masks, 12, Fp3::zero() - rho_y * c_mq1, 6)
                      + ver_fp3_6(m.off_u1_masks, 18, Fp3::one(), 6)
                      + ver_fp3_6(m.off_u1_masks, 24, Fp3::one(), 6)
                      + ver_fp3_6(m.off_u1_masks, 24, c_mp2, 9)
                      + ver_fp3_6(m.off_u1_masks, 30, c_mq2, 9);

        // Parallelized Upper-triangle Gram `G[a <= b]` + `ColumnBus` (`off_u2_g`):
        {
            int n_tri_grps = (m.n_g_tri + 63) / 64;
            vector<K0_36> tri_parts(n_tri_grps, K0_36::zero());
            par_for(n_tri_grps, [&](int gb) {
                int i0 = gb * 64, i1 = std::min(m.n_g_tri, i0 + 64);
                u128 acc_l[5][8] = {};
                int a_cur = 0, row_start = 0;
                for (int idx = i0; idx < i1; ++idx) {
                    while (row_start + (K - a_cur) <= idx) {
                        row_start += (K - a_cur);
                        ++a_cur;
                    }
                    int b_cur = a_cur + (idx - row_start);
                    Fp3 wg = (a_cur == b_cur) ? (A_ma[a_cur] * A_md[a_cur] + A_mg[a_cur])
                                              : (A_ma[a_cur] * A_md[b_cur] + A_ma[b_cur] * A_md[a_cur]);
                    u64 g3[3] = {wg.a, wg.b, wg.c};
                    int e = idx & 63;
                    for (int l = 0; l < 5; ++l)
                        for (int rep = 0; rep < 5; ++rep) {
                            u64 wt = q36_reduce(u128(p61_luts[0][rep].eval12(u128(g3[0]) * P85_U128[l])) +
                                                u128(p61_luts[1][rep].eval12(u128(g3[1]) * P85_U128[l])) +
                                                u128(p61_luts[2][rep].eval12(u128(g3[2]) * P85_U128[l])));
                            const u64 *ec = eq_c64[rep][e].c.data();
                            for (int d = 0; d < 8; ++d) acc_l[l][d] += u128(ec[d]) * wt;
                        }
                }
                K0_36 loc = K0_36::zero();
                for (int l = 0; l < 5; ++l) {
                    K0_36 in_l;
                    for (int d = 0; d < 8; ++d) in_l.c[d] = q36_reduce(acc_l[l][d]);
                    loc = loc + rwt[m.off_u2_g + gb * 5 + l] * in_l;
                }
                tri_parts[gb] = loc;
            });
            for (const auto &p : tri_parts) total = total + p;

            int n_pa = m.num_ports * K;
            if (n_pa > 0) {
                vector<K0_36> pa_parts(n_pa);
                par_for(n_pa, [&](int pa) {
                    int flat0 = m.n_g_tri + pa * 6;
                    pa_parts[pa] = ver_fp3_6(m.off_u2_g, flat0, bus_port_a[pa], 3) +
                                   ver_fp3_6(m.off_u2_g, flat0, bus_fold_pa[pa], 6);
                });
                for (const auto &p : pa_parts) total = total + p;
            }
        }

        // `E^{(V8)}_b[0]` (`off_ev8`, `u == 0` ONLY!) + `E^*_{V8}(Y)` (`off_ev8_star`, `120` rings):
        {
            Fp3 two31_f = Fp3::from(1LL << 31);
            vector<K0_36> ev8_parts(B, K0_36::zero());
            par_for(B, [&](int b) {
                Fp3 cf = scale_s2 * eq_blk[b];
                if (cf == Fp3::zero()) return;
                int br0 = m.off_ev8 + b * 30;
                Fp3 c_hi = cf * two31_f;
                Fp3 b_lo[3] = {cf, {fp61_reduce(u128(5) * cf.c), cf.a, cf.b},
                               {fp61_reduce(u128(5) * cf.b), fp61_reduce(u128(5) * cf.c), cf.a}};
                Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                               {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};
                K0_36 loc = K0_36::zero();
                for (int coord = 0; coord < 3; ++coord) {
                    u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                    u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                    for (int l = 0; l < 5; ++l) {
                        u128 acc_l[8] = {}, acc_h[8] = {};
                        for (int rep = 0; rep < 5; ++rep) {
                            u64 wl = q36_reduce(
                                u128(p61_luts[9][rep].eval12(u128(blo3[0]) * P85_U128[l])) +
                                u128(p61_luts[10][rep].eval12(u128(blo3[1]) * P85_U128[l])) +
                                u128(p61_luts[11][rep].eval12(u128(blo3[2]) * P85_U128[l])));
                            u64 wh = q36_reduce(
                                u128(p61_luts[9][rep].eval12(u128(bhi3[0]) * P85_U128[l])) +
                                u128(p61_luts[10][rep].eval12(u128(bhi3[1]) * P85_U128[l])) +
                                u128(p61_luts[11][rep].eval12(u128(bhi3[2]) * P85_U128[l])));
                            const u64 *ec = eq_c64[rep][0].c.data();
                            for (int d = 0; d < 8; ++d) {
                                acc_l[d] += u128(ec[d]) * wl;
                                acc_h[d] += u128(ec[d]) * wh;
                            }
                        }
                        K0_36 kl, kh;
                        for (int d = 0; d < 8; ++d) {
                            kl.c[d] = q36_reduce(acc_l[d]);
                            kh.c[d] = q36_reduce(acc_h[d]);
                        }
                        loc = loc + rwt[br0 + (2 * coord + 0) * 5 + l] * kl +
                              rwt[br0 + (2 * coord + 1) * 5 + l] * kh;
                    }
                }
                ev8_parts[b] = loc;
            });
            for (const auto &p : ev8_parts) total = total + p;

            u128 acc_star[120][8] = {};
            for (int q = 0; q < 2; ++q) {
                int eq0 = 12 + q * 3;
                for (int u = 0; u < 64; ++u) {
                    Fp3 neg_t = Fp3::zero() - tp_v8[q][u];
                    if (neg_t == Fp3::zero()) continue;
                    Fp3 c_hi = neg_t * two31_f;
                    Fp3 b_lo[3] = {neg_t, {fp61_reduce(u128(5) * neg_t.c), neg_t.a, neg_t.b},
                                   {fp61_reduce(u128(5) * neg_t.b), fp61_reduce(u128(5) * neg_t.c), neg_t.a}};
                    Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                                   {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};
                    for (int coord = 0; coord < 3; ++coord) {
                        u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                        u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                        for (int l = 0; l < 5; ++l)
                            for (int pb = 0; pb < 4; ++pb) {
                                int il = ((2 * coord + 0) * 5 + l) * 4 + pb;
                                int ih = ((2 * coord + 1) * 5 + l) * 4 + pb;
                                u128 p85 = P85_U128[l + pb];
                                for (int rep = 0; rep < 5; ++rep) {
                                    u64 wl = q36_reduce(
                                        u128(p61_luts[eq0 + 0][rep].eval12(u128(blo3[0]) * p85)) +
                                        u128(p61_luts[eq0 + 1][rep].eval12(u128(blo3[1]) * p85)) +
                                        u128(p61_luts[eq0 + 2][rep].eval12(u128(blo3[2]) * p85)));
                                    u64 wh = q36_reduce(
                                        u128(p61_luts[eq0 + 0][rep].eval12(u128(bhi3[0]) * p85)) +
                                        u128(p61_luts[eq0 + 1][rep].eval12(u128(bhi3[1]) * p85)) +
                                        u128(p61_luts[eq0 + 2][rep].eval12(u128(bhi3[2]) * p85)));
                                    const u64 *ec = eq_c64[rep][u].c.data();
                                    for (int d = 0; d < 8; ++d) {
                                        acc_star[il][d] += u128(ec[d]) * wl;
                                        acc_star[ih][d] += u128(ec[d]) * wh;
                                    }
                                }
                            }
                    }
                }
            }
            for (int i = 0; i < 120; ++i) {
                K0_36 ki;
                for (int d = 0; d < 8; ++d) ki.c[d] = q36_reduce(acc_star[i][d]);
                total = total + rwt[m.off_ev8_star + i] * ki;
            }
        }

        // `(V5)` constant-term equality `E^{(V5)}_{b, rep}[0] - F^{(Y)}_{b, rep}[0] == 0`:
        for (int b = 0; b < B; ++b)
            for (int r_v5 = 0; r_v5 < 5; ++r_v5) {
                K0_36 diff = rg_eval(m.off_ev5 + (b * 10 + r_v5) * 6, 6) -
                             rg_eval(m.off_ev5 + (b * 10 + 5 + r_v5) * 6, 6);
                for (int rep = 0; rep < 5; ++rep)
                    total = total + diff * eq_c64[rep][0].scale(pw_v5_eq[rep][b * 5 + r_v5]);
            }

        // Single-block `(V4)` + `(V8)` radix-4 ties (`B_term = 1` -> tiny!):
        auto ver_v4_tie = [&](int base_r, int n_ints, auto &&fn) {
            int n_grps = (n_ints + 63) / 64;
            for (int gb = 0; gb < n_grps; ++gb) {
                u128 acc_l[5][8] = {};
                int e_end = std::min(64, n_ints - gb * 64);
                for (int e = 0; e < e_end; ++e) {
                    auto [eq, sc_val] = fn(gb * 64 + e);
                    if (sc_val == 0) continue;
                    bool neg = (sc_val < 0);
                    u128 c_abs = neg ? u128(-sc_val) : u128(sc_val);
                    for (int l = 0; l < 5; ++l) {
                        u128 cp = c_abs * P85_U128[l];
                        for (int rep = 0; rep < 5; ++rep) {
                            u64 w = v4_luts[eq][rep].eval12(cp);
                            if (neg && w != 0) w = Q36 - w;
                            const u64 *ec = eq_c64[rep][e].c.data();
                            for (int d = 0; d < 8; ++d) acc_l[l][d] += u128(ec[d]) * w;
                        }
                    }
                }
                for (int l = 0; l < 5; ++l) {
                    K0_36 in_l;
                    for (int d = 0; d < 8; ++d) in_l.c[d] = q36_reduce(acc_l[l][d]);
                    total = total + rwt[base_r + gb * 5 + l] * in_l;
                }
            }
        };
        ver_v4_tie(m.off_dz4_one, N_V4_EQS * T * 24, [&](int idx) -> std::pair<int, i128> {
            int eq = idx / (T * 24), t = (idx % (T * 24)) / 24, lm = idx % 24;
            return {eq, i128(v4_rlc.bt_w[eq][t]) * i128(P85_U128[lm / 4]) * (i128(1) << (9 * (lm % 4)))};
        });
        ver_v4_tie(m.off_dr4_one, N_V4_EQS * T * 28, [&](int idx) -> std::pair<int, i128> {
            int eq = idx / (T * 28), t = (idx % (T * 28)) / 28, lm = idx % 28;
            return {eq, i128(v4_rlc.bt_w[eq][t]) * i128(P85_U128[lm / 4]) * (i128(1) << (9 * (lm % 4)))};
        });
        ver_v4_tie(m.off_dc_one, N_V4_EQS * T * 30, [&](int idx) -> std::pair<int, i128> {
            int eq = idx / (T * 30), t = (idx % (T * 30)) / 30, lp = idx % 30;
            int lc = lp / 6, p = lp % 6;
            return {eq, -i128(v4_rlc.bt_w[eq][t]) * i128(P85_U128[lc + p])};
        });
        {
            int n_ints = 6 * T * 42, n_grps = (n_ints + 63) / 64;
            for (int gb = 0; gb < n_grps; ++gb) {
                u128 acc_l[5][8] = {};
                int e_end = std::min(64, n_ints - gb * 64);
                for (int e = 0; e < e_end; ++e) {
                    int idx = gb * 64 + e;
                    int qc = idx / (T * 42), rem = idx % (T * 42);
                    int t = rem / 42, lm = rem % 42;
                    int q = qc / 3, coord = qc % 3, lz = lm / 7, m9 = lm % 7;
                    u64 basis3[3]{};
                    basis3[coord] = fp61_reduce(P85_U128[lz] << (9 * m9));
                    Fp3 term = m_star[t] * Fp3{basis3[0], basis3[1], basis3[2]};
                    u64 t3[3] = {term.a, term.b, term.c};
                    int eq0 = 12 + q * 3;
                    for (int pl = 0; pl < 5; ++pl)
                        for (int rep = 0; rep < 5; ++rep) {
                            u64 wt = q36_reduce(u128(p61_luts[eq0 + 0][rep].eval12(u128(t3[0]) * P85_U128[pl])) +
                                                u128(p61_luts[eq0 + 1][rep].eval12(u128(t3[1]) * P85_U128[pl])) +
                                                u128(p61_luts[eq0 + 2][rep].eval12(u128(t3[2]) * P85_U128[pl])));
                            const u64 *ec = eq_c64[rep][e].c.data();
                            for (int d = 0; d < 8; ++d) acc_l[pl][d] += u128(ec[d]) * wt;
                        }
                }
                for (int pl = 0; pl < 5; ++pl) {
                    K0_36 in_l;
                    for (int d = 0; d < 8; ++d) in_l.c[d] = q36_reduce(acc_l[pl][d]);
                    total = total + rwt[m.off_dz_v8_one + gb * 5 + pl] * in_l;
                }
            }
        }

        auto sub_d = [&](int r_start, int n_ints, const auto &pw) {
            int n_grps = (n_ints + 63) / 64;
            for (int gb = 0; gb < n_grps; ++gb) {
                K0_36 rg5 = rg_eval(r_start + gb * 5, 5);
                u128 acc8[8] = {};
                int e_end = std::min(64, n_ints - gb * 64);
                for (int e = 0; e < e_end; ++e) {
                    int idx = gb * 64 + e;
                    for (int rep = 0; rep < 5; ++rep) {
                        u64 nw = Q36 - pw[rep][idx];
                        const u64 *ec = eq_c64[rep][e].c.data();
                        for (int d = 0; d < 8; ++d) acc8[d] += u128(ec[d]) * nw;
                    }
                }
                K0_36 in_k;
                for (int d = 0; d < 8; ++d) in_k.c[d] = q36_reduce(acc8[d]);
                total = total + rg5 * in_k;
            }
        };
        sub_d(m.off_dc_one, N_V4_EQS * T * 30, pw_dc);
        sub_d(m.off_dz4_one, N_V4_EQS * T * 24, pw_dz4);
        sub_d(m.off_dr4_one, N_V4_EQS * T * 28, pw_dr4);
        sub_d(m.off_dz_v8_one, 6 * T * 42, pw_dv8);

        // Contract `D_C_one` on `off_dc_fold` using `rwt` (`280` `K0_36` muls total -> `< 0.15 ms`!):
        for (int rep = 0; rep < 5; ++rep)
            for (int cg = 0; cg < 8 * Rank; ++cg) {
                u128 w_sum[8] = {};
                for (int t = 0; t < T; ++t) {
                    int base_f = m.off_dc_fold + (t * m.rc_col + cg * 5) * 6;
                    int c0 = base_f / rwt.data, r0 = base_f % rwt.data;
                    if (r0 + 30 <= rwt.data) {
                        u128 sub[8] = {};
                        for (int lp = 0; lp < 30; ++lp) {
                            u64 sc_lp = pw_dc[rep][t * 30 + lp];
                            const u64 *rc = rwt.eq_r[r0 + lp].c.data();
                            for (int d = 0; d < 8; ++d) sub[d] += u128(rc[d]) * sc_lp;
                        }
                        K0_36 sr;
                        for (int d = 0; d < 8; ++d) sr.c[d] = q36_reduce(sub[d]);
                        K0_36 prod = rwt.eq_c[c0] * sr;
                        for (int d = 0; d < 8; ++d) w_sum[d] += prod.c[d];
                    } else {
                        for (int lp = 0; lp < 30; ++lp) {
                            u64 sc_lp = pw_dc[rep][t * 30 + lp];
                            K0_36 rw = rwt[base_f + lp];
                            for (int d = 0; d < 8; ++d) w_sum[d] += u128(rw.c[d]) * sc_lp;
                        }
                    }
                }
                K0_36 cg_w, k_cw;
                u128 acc8[8] = {};
                const u64 *cw64 = &C_star_w[rep][cg * 64];
                for (int u = 0; u < 64; ++u)
                    for (int d = 0; d < 8; ++d)
                        acc8[d] += u128(eq_c64[rep][u].c[d]) * cw64[u];
                for (int d = 0; d < 8; ++d) {
                    cg_w.c[d] = q36_reduce(w_sum[d]);
                    k_cw.c[d] = q36_reduce(acc8[d]);
                }
                total = total + cg_w * k_cw;
            }

        // Contract `D_Z_v4_one` + `D_Z_v8_one` on `off_z_star` in parallel across 16 shards (`< 0.25 ms`!):
        {
            array<K0_36, 16> z_parts{};
            par_for(16, [&](int sh_i) {
                K0_36 loc = K0_36::zero();
                for (int g = sh_i * 64; g < (sh_i + 1) * 64; ++g)
                    for (int rep = 0; rep < 5; ++rep) {
                        u128 wa_s[8] = {}, wp_s[8] = {};
                        for (int t = 0; t < T; ++t) {
                            int base_f = m.off_z_star + (t * 1024 + g) * 6;
                            int c0 = base_f / rwt.data, r0 = base_f % rwt.data;
                            if (r0 + 6 <= rwt.data) {
                                u128 sa[8] = {}, sp[8] = {};
                                for (int lz = 0; lz < 6; ++lz) {
                                    u64 wz = pw_dz4[rep][t * 24 + lz * 4];
                                    u64 wv = pw_dv8[rep][t * 42 + lz * 7];
                                    const u64 *rc = rwt.eq_r[r0 + lz].c.data();
                                    for (int d = 0; d < 8; ++d) {
                                        sa[d] += u128(rc[d]) * wz;
                                        sp[d] += u128(rc[d]) * wv;
                                    }
                                }
                                K0_36 ka_r, kp_r;
                                for (int d = 0; d < 8; ++d) {
                                    ka_r.c[d] = q36_reduce(sa[d]);
                                    kp_r.c[d] = q36_reduce(sp[d]);
                                }
                                K0_36 pa = rwt.eq_c[c0] * ka_r, pp = rwt.eq_c[c0] * kp_r;
                                for (int d = 0; d < 8; ++d) {
                                    wa_s[d] += pa.c[d];
                                    wp_s[d] += pp.c[d];
                                }
                            } else {
                                for (int lz = 0; lz < 6; ++lz) {
                                    u64 wz = pw_dz4[rep][t * 24 + lz * 4];
                                    u64 wv = pw_dv8[rep][t * 42 + lz * 7];
                                    K0_36 rw = rwt[base_f + lz];
                                    for (int d = 0; d < 8; ++d) {
                                        wa_s[d] += u128(rw.c[d]) * wz;
                                        wp_s[d] += u128(rw.c[d]) * wv;
                                    }
                                }
                            }
                        }
                        u128 acc_a[8] = {}, acc_p[8] = {};
                        const u64 *as = &A_star[rep][g * 64];
                        const u64 *ps = &Phi_star[rep][g * 64];
                        for (int u = 0; u < 64; ++u)
                            for (int d = 0; d < 8; ++d) {
                                acc_a[d] += u128(eq_c64[rep][u].c[d]) * as[u];
                                acc_p[d] += u128(eq_c64[rep][u].c[d]) * ps[u];
                            }
                        K0_36 rwa, rwp, ka, kp;
                        for (int d = 0; d < 8; ++d) {
                            rwa.c[d] = q36_reduce(wa_s[d]);
                            rwp.c[d] = q36_reduce(wp_s[d]);
                            ka.c[d] = q36_reduce(acc_a[d]);
                            kp.c[d] = q36_reduce(acc_p[d]);
                        }
                        loc = loc + rwa * ka + rwp * kp;
                    }
                z_parts[sh_i] = loc;
            });
            for (const auto &p : z_parts) total = total + p;
        }

        // Contract `D_R_v4_one` on `off_r_star` using `rwt` (`280` `K0_36` muls -> `< 0.10 ms`!):
        for (int rep = 0; rep < 5; ++rep)
            for (int rg = 0; rg < 8 * Rank; ++rg) {
                u128 wr_s[8] = {};
                for (int t = 0; t < T; ++t) {
                    int base_f = m.off_r_star + (t * 8 * Rank + rg) * 7;
                    for (int lr = 0; lr < 7; ++lr) {
                        u64 wr = pw_dr4[rep][t * 28 + lr * 4];
                        K0_36 rw = rwt[base_f + lr];
                        for (int d = 0; d < 8; ++d) wr_s[d] += u128(rw.c[d]) * wr;
                    }
                }
                u128 acc8[8] = {};
                const u64 *bs = &B_star[rep][rg * 64];
                for (int u = 0; u < 64; ++u)
                    for (int d = 0; d < 8; ++d)
                        acc8[d] += u128(eq_c64[rep][u].c[d]) * bs[u];
                K0_36 rw, kb;
                for (int d = 0; d < 8; ++d) {
                    rw.c[d] = q36_reduce(wr_s[d]);
                    kb.c[d] = q36_reduce(acc8[d]);
                }
                total = total + rw * kb;
            }
        return total;
    }

    // Fast Sub-10ms Verifier Contraction of Extra Slot Equations (`Eq S1 .. S8`) using zero-alloc `VerifierRingEval`!
    K0_36 contract_verifier_extra_slots(const VerifierRingEval &rwt, const vector<K0_36> &eq_slot) const {
        BlockFoldExtraSlotChallenges es(sc, m);
        auto rg_eval = [&](int base_ring, int n_planes) -> K0_36 {
            return rwt.planes(base_ring, n_planes);
        };

        K0_36 total = K0_36::zero();

        // Eq S1 (`A_c_col`):
        {
            vector<K0_36> eq_rc(m.rc_col, K0_36::zero());
            par_for(m.rc_col, [&](int rc) {
                K0_36 acc = K0_36::zero();
                for (int t = 0; t < m.T; ++t)
                    acc = acc + es.gt[t] * rg_eval(m.off_dc_fold + (t * m.rc_col + rc) * 6, 6);
                eq_rc[rc] = acc;
            });
            total = total + bf_pk.c_col.contract_verifier_fast_slots(m.rc_col, m.KB_COL, eq_rc.data(),
                                                                     eq_slot.data(), es.alpha_c_col);

            array<K0_36, StreamedRelation::BlockFoldMeta::KB_COL> s_acol;
            for (int k = 0; k < m.KB_COL; ++k) {
                K0_36 ss = K0_36::zero();
                for (int s = 0; s < 8; ++s) ss = ss + eq_slot[s] * es.alpha_c_col[k][s];
                s_acol[k] = ss;
            }
            vector<K0_36> a_parts(m.K);
            par_for(m.K, [&](int a) {
                K0_36 wa = K0_36::zero();
                for (int t = 0; t < m.T; ++t)
                    wa = wa + es.gt[t].scale_signed(folder.alpha[a * m.T + t]);
                K0_36 k_acc = K0_36::zero();
                for (int k = 0; k < m.KB_COL; ++k) {
                    int base_f = m.off_m1_star + (a * m.KB_COL + k) * 24;
                    k_acc = k_acc + s_acol[k] * rwt.planes_m1_24(base_f);
                }
                a_parts[a] = wa * k_acc;
            });
            for (const auto &p : a_parts) total = total - p;
        }

        // Eq S2 (`A_c_mid`) & Eq S3 (`A_c_top`):
        {
            int m1_tot = m.K * m.M1_RINGS_COL;
            int blk_len = std::min(m.PERIOD, m1_tot);
            vector<K0_36> eq_cmid(blk_len, K0_36::zero());
            par_for(blk_len, [&](int r_in_ch) {
                K0_36 acc = K0_36::zero();
                for (int ch = 0; ch * m.PERIOD + r_in_ch < m1_tot; ++ch) {
                    int idx = ch * m.PERIOD + r_in_ch;
                    acc = acc + es.gm[ch] * rg_eval(m.off_m1_star + idx * 4, 4);
                }
                eq_cmid[r_in_ch] = acc;
            });
            total = total + bf_pk.c_mid.contract_verifier_fast_slots(blk_len, m.KB_BLK, eq_cmid.data(),
                                                                     eq_slot.data(), es.alpha_c_mid);

            array<K0_36, StreamedRelation::BlockFoldMeta::KB_BLK> s_amid;
            for (int k = 0; k < m.KB_BLK; ++k) {
                K0_36 ss = K0_36::zero();
                for (int s = 0; s < 8; ++s) ss = ss + eq_slot[s] * es.alpha_c_mid[k][s];
                s_amid[k] = ss;
            }
            int top_len = m.n_m1_ch * m.DIG_RINGS;
            vector<K0_36> eq_ctop(top_len, K0_36::zero());
            for (int r_top = 0; r_top < top_len; ++r_top) {
                K0_36 r4 = rg_eval(m.off_m1_mid_star + r_top * 4, 4);
                eq_ctop[r_top] = r4;
                int l_mid = r_top % 6, q1 = r_top / 6;
                int k = q1 % m.KB_BLK, ch = q1 / m.KB_BLK;
                total = total - (es.gm[ch] * s_amid[k] * r4).scale(P85_11[l_mid]);
            }
            total = total + bf_pk.c_top.contract_verifier_fast_slots(top_len, m.KB_BLK, eq_ctop.data(),
                                                                     eq_slot.data(), es.alpha_c_top);

            array<array<K0_36, 8>, StreamedRelation::BlockFoldMeta::KB_BLK> ect;
            for (int k = 0; k < m.KB_BLK; ++k)
                for (int s = 0; s < 8; ++s)
                    ect[k][s] = eq_slot[s] * es.alpha_c_top[k][s];
            vector<K0_36> u1_parts(m.B);
            par_for(m.B, [&](int b) {
                K0_36 loc = K0_36::zero();
                for (int k = 0; k < m.KB_BLK; ++k) {
                    K0_36 ss = K0_36::zero();
                    for (int s = 0; s < 8; ++s) ss = ss + c_blk_slots[b][s] * ect[k][s];
                    loc = loc + rg_eval(m.off_u1_digests + (b * m.KB_BLK + k) * 6, 6) * ss;
                }
                u1_parts[b] = loc;
            });
            for (const auto &p : u1_parts) total = total - p;
        }

        // Eq S4 (`A_y_mid`) & Eq S5 (`A_y_top`) + Eq S7 (`(V5)` on `Y*` vs `F^(Y)_b`):
        {
            int y_tot = m.K * 12;
            int y_blk_len = std::min(m.PERIOD, y_tot);
            vector<K0_36> eq_ymid(y_blk_len, K0_36::zero());
            array<array<K0_36, 4>, 5> s_v5y;
            for (int rep = 0; rep < 5; ++rep)
                for (int rg = 0; rg < 4; ++rg) {
                    K0_36 ss = K0_36::zero();
                    for (int s = 0; s < 8; ++s)
                        ss = ss + eq_slot[s] * es.alpha_v5_y[rep][s] * v5_adj.hat_V[rep][rg][s];
                    s_v5y[rep][rg] = ss;
                }
            for (int idx_y = 0; idx_y < y_tot; ++idx_y) {
                K0_36 r4 = rg_eval(m.off_y_star + idx_y * 4, 4);
                K0_36 ch_w = (m.n_y_ch > 1) ? es.gym[idx_y / m.PERIOD] : K0_36::one();
                eq_ymid[idx_y % m.PERIOD] = eq_ymid[idx_y % m.PERIOD] + ch_w * r4;
                int ly = idx_y % 3, q1 = idx_y / 3;
                int rg = q1 % 4, a = q1 / 4;
                for (int rep = 0; rep < 5; ++rep)
                    total = total + r4 * s_v5y[rep][rg].scale(q36_mul(v5_a[rep][a], P85_11[ly]));
            }
            total = total + bf_pk.y_mid.contract_verifier_fast_slots(y_blk_len, m.KB_BLK, eq_ymid.data(),
                                                                     eq_slot.data(), es.alpha_y_mid);

            if (m.n_y_ch > 1) {
                array<K0_36, StreamedRelation::BlockFoldMeta::KB_BLK> s_aym;
                for (int k = 0; k < m.KB_BLK; ++k) {
                    K0_36 ss = K0_36::zero();
                    for (int s = 0; s < 8; ++s) ss = ss + eq_slot[s] * es.alpha_y_mid[k][s];
                    s_aym[k] = ss;
                }
                int ytop_len = m.n_y_ch * m.DIG_RINGS;
                vector<K0_36> eq_ytop(ytop_len, K0_36::zero());
                for (int r_top = 0; r_top < ytop_len; ++r_top) {
                    K0_36 r4 = rg_eval(m.off_y_mid_star + r_top * 4, 4);
                    eq_ytop[r_top] = r4;
                    int l_mid = r_top % 6, q1 = r_top / 6;
                    int k = q1 % m.KB_BLK, ch = q1 / m.KB_BLK;
                    total = total - (es.gym[ch] * s_aym[k] * r4).scale(P85_11[l_mid]);
                }
                total = total + bf_pk.y_top.contract_verifier_fast_slots(ytop_len, m.KB_BLK, eq_ytop.data(),
                                                                         eq_slot.data(), es.alpha_y_top);
            }
            const auto &ay_u2 = (m.n_y_ch > 1) ? es.alpha_y_top : es.alpha_y_mid;
            array<array<K0_36, 8>, StreamedRelation::BlockFoldMeta::KB_BLK> eyt;
            for (int k = 0; k < m.KB_BLK; ++k)
                for (int s = 0; s < 8; ++s)
                    eyt[k][s] = eq_slot[s] * ay_u2[k][s];
            vector<K0_36> u2_parts(m.B);
            par_for(m.B, [&](int b) {
                K0_36 loc = K0_36::zero();
                for (int k = 0; k < m.KB_BLK; ++k) {
                    K0_36 ss = K0_36::zero();
                    for (int s = 0; s < 8; ++s) ss = ss + c_blk_slots[b][s] * eyt[k][s];
                    loc = loc + rg_eval(m.off_u2_digests + (b * m.KB_BLK + k) * 6, 6) * ss;
                }
                u2_parts[b] = loc;
            });
            for (const auto &p : u2_parts) total = total - p;
        }

        // Eq S6 (`(V5)` on `Z*` vs `E^{(V5)}_b`), Eq S7 (`F^{(Y)}_b`), & Eq S8 (`E^*_{V8}` vs `E^{(V8)}_b`):
        {
            array<K0_36, 16> z5_parts{};
            par_for(16, [&](int sh_i) {
                K0_36 loc = K0_36::zero();
                for (int g = sh_i * 64; g < (sh_i + 1) * 64; ++g)
                    for (int rep = 0; rep < 5; ++rep) {
                        u128 rg_s[8] = {};
                        for (int t = 0; t < m.T; ++t) {
                            u64 vt = v5_chal.v5_t[rep][t];
                            K0_36 r6 = rwt.planes(m.off_z_star + (t * 1024 + g) * 6, 6);
                            for (int d = 0; d < 8; ++d) rg_s[d] += u128(r6.c[d]) * vt;
                        }
                        K0_36 rg6, ss = K0_36::zero();
                        for (int d = 0; d < 8; ++d) rg6.c[d] = q36_reduce(rg_s[d]);
                        for (int s = 0; s < 8; ++s)
                            ss = ss + eq_slot[s] * es.alpha_v5_z[rep][s] * v5_adj.hat_J[rep][g][s];
                        loc = loc + rg6 * ss;
                    }
                z5_parts[sh_i] = loc;
            });
            for (const auto &p : z5_parts) total = total + p;

            array<array<K0_36, 8>, 5> ev5z, ev5y;
            array<array<K0_36, 8>, 30> eev8;
            for (int rep = 0; rep < 5; ++rep)
                for (int s = 0; s < 8; ++s) {
                    ev5z[rep][s] = eq_slot[s] * es.alpha_v5_z[rep][s];
                    ev5y[rep][s] = eq_slot[s] * es.alpha_v5_y[rep][s];
                }
            for (int i = 0; i < 30; ++i)
                for (int s = 0; s < 8; ++s)
                    eev8[i][s] = eq_slot[s] * es.alpha_ev8[i][s];

            vector<K0_36> b_parts(m.B);
            par_for(m.B, [&](int b) {
                K0_36 loc = K0_36::zero();
                for (int rep = 0; rep < 5; ++rep) {
                    K0_36 sz = K0_36::zero(), sy = K0_36::zero();
                    for (int s = 0; s < 8; ++s) {
                        sz = sz + c_blk_slots[b][s] * ev5z[rep][s];
                        sy = sy + c_blk_slots[b][s] * ev5y[rep][s];
                    }
                    loc = loc + rg_eval(m.off_ev5 + (b * 10 + rep) * 6, 6) * sz +
                          rg_eval(m.off_ev5 + (b * 10 + 5 + rep) * 6, 6) * sy;
                }
                for (int idx30 = 0; idx30 < 30; ++idx30) {
                    K0_36 s8 = K0_36::zero();
                    for (int s = 0; s < 8; ++s) s8 = s8 + c_blk_slots[b][s] * eev8[idx30][s];
                    loc = loc + rwt[m.off_ev8 + b * 30 + idx30] * s8;
                }
                b_parts[b] = loc;
            });
            for (const auto &p : b_parts) total = total - p;

            for (int idx30 = 0; idx30 < 30; ++idx30) {
                K0_36 r4 = rg_eval(m.off_ev8_star + idx30 * 4, 4);
                K0_36 ss = K0_36::zero();
                for (int s = 0; s < 8; ++s) ss = ss + eev8[idx30][s];
                total = total + r4 * ss;
            }
        }

        return total;
    }
};

// ============================================================================
// Prover Entry Point: `prove_streamed_block_fold_zk` (`arm_mode == 3`)
// ============================================================================
template <class ProverWs>
inline SuccinctProofWire prove_streamed_block_fold_zk(
    ProverWs &ws, const PublicStatement &stmt, const ReadTraceBlock &read,
    const array<u8, 32> &zk_seed, StageTimings *timings_out) {

    const StreamedRelation &rel = *ws.relation;
    const auto &cone = ws.cone;
    const auto &sh = ws.shape;
    const bool cpu = !ws.use_metal;
    const int K = sh.K, T = sh.T, B = sh.B_blks, Rank = sh.Rank, cw = 512 * Rank;
    const int blind_rings = ws.b4_key.blind_rings;
    const auto m = rel.block_fold_meta();
    const auto &spec = ws.spec_spliff;
    const auto &pk = ws.pk_spliff;
    BlockFoldPublicKeys bf_pk(ws.use_metal, (!ws.use_metal || K == 1024) ? 5760 : 36864);
    ws.b4_key.release_host_freq();
    ws.bin1_key.ensure_alloc(ws.use_metal);

    StageTimings tm{};
    double t_all = now_ms(), t0 = t_all;
    auto lap = [&](double &acc) {
        double now = now_ms();
        acc += now - t0;
        t0 = now;
    };

    SuccinctProofWire proof;
    proof.arm_mode = 3;
    proof.arity_k = u16(K);
    proof.total_instances = u32(sh.total_instances);
    proof.cone_sha256 = cone.cone_sha256;

    // 1. Pre-sample combined Stage-1 + Stage-2 Libra HVZK bank & endpoint masks:
    LibraMaskFp3 libra_s12(m.n_s1_rounds + m.n_s2_rounds, zk_seed, 2);
    auto s1_hypercube = [&]() {
        Fp3 s = Fp3::zero();
        for (int k = 0; k < m.n_s1_rounds; ++k) {
            Fp3 term = libra_s12.coeffs[k][0] + libra_s12.coeffs[k][0] + libra_s12.coeffs[k][1] + libra_s12.coeffs[k][2];
            s = s + term.times(1LL << 0); // scaled by 2^{n_s1_rounds - 1}:
        }
        // Exact sub-hypercube sum of first `m.n_s1_rounds` variables:
        u64 scale1 = fp61_reduce(u128(1) << (m.n_s1_rounds - 1));
        Fp3 tot = Fp3::zero();
        for (int k = 0; k < m.n_s1_rounds; ++k) {
            Fp3 tk = libra_s12.coeffs[k][0] + libra_s12.coeffs[k][0] + libra_s12.coeffs[k][1] + libra_s12.coeffs[k][2];
            tot = tot + Fp3{fp61_reduce(u128(tk.a) * scale1), fp61_reduce(u128(tk.b) * scale1), fp61_reduce(u128(tk.c) * scale1)};
        }
        return tot;
    };
    auto s2_hypercube = [&]() {
        u64 scale2 = fp61_reduce(u128(1) << (m.n_s2_rounds - 1));
        Fp3 tot = Fp3::zero();
        for (int k = 0; k < m.n_s2_rounds; ++k) {
            const auto &cf = libra_s12.coeffs[m.n_s1_rounds + k];
            Fp3 tk = cf[0] + cf[0] + cf[1] + cf[2];
            tot = tot + Fp3{fp61_reduce(u128(tk.a) * scale2), fp61_reduce(u128(tk.b) * scale2), fp61_reduce(u128(tk.c) * scale2)};
        }
        return tot;
    };
    auto sub_round_poly = [&](int offset, int n_vars, int i, std::span<const Fp3> r_pref) -> RoundFp3 {
        Fp3 prefix_val = Fp3::zero();
        for (int k = 0; k < i; ++k) {
            Fp3 rk = r_pref[k];
            const auto &cf = libra_s12.coeffs[offset + k];
            prefix_val = prefix_val + cf[0] + (cf[1] + cf[2] * rk) * rk;
        }
        Fp3 suffix_sum = Fp3::zero();
        for (int k = i + 1; k < n_vars; ++k) {
            const auto &cf = libra_s12.coeffs[offset + k];
            suffix_sum = suffix_sum + cf[0] + cf[0] + cf[1] + cf[2];
        }
        int rem = n_vars - 1 - i;
        u64 p_rem = fp61_reduce(u128(1) << rem);
        auto sc_fp3 = [](Fp3 f, u64 s) -> Fp3 {
            return {fp61_reduce(u128(f.a) * s), fp61_reduce(u128(f.b) * s), fp61_reduce(u128(f.c) * s)};
        };
        Fp3 base = sc_fp3(prefix_val, p_rem);
        if (rem >= 1)
            base = base + sc_fp3(suffix_sum, fp61_reduce(u128(1) << (rem - 1)));
        const auto &cfi = libra_s12.coeffs[offset + i];
        return {
            base + sc_fp3(cfi[0], p_rem),
            base + sc_fp3(cfi[0] + cfi[1] + cfi[2], p_rem),
            sc_fp3(cfi[2], p_rem),
        };
    };
    auto sub_eval = [&](int offset, int n_vars, std::span<const Fp3> r_pt) -> Fp3 {
        Fp3 s = Fp3::zero();
        for (int k = 0; k < n_vars; ++k) {
            Fp3 rk = r_pt[k];
            const auto &cf = libra_s12.coeffs[offset + k];
            s = s + cf[0] + (cf[1] + cf[2] * rk) * rk;
        }
        return s;
    };

    vector<LibraMaskK0> libras_k0(spec.steps.size());
    for (size_t st = 0; st < spec.steps.size(); ++st) {
        const auto &sp = spec.steps[st];
        int nv = 3 + int(std::bit_width(unsigned(std::max(1, sp.r_col - 1)))) +
                 int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
        libras_k0[st] = LibraMaskK0(nv, zk_seed, int(100 + st));
    }
    auto ulibra_planar = commit_libra_bank(spec.bank, pk, libra_s12, libras_k0, zk_seed, proof.u_libra);

    Fp3 mask_P1, mask_Q1, mask_P2, mask_Q2;
    {
        Hash hmp(PC_WIRE_PREFIX "/bf_term_masks/v1");
        hmp.bytes(zk_seed.data(), 32);
        SampleFp3 smp(hmp);
        mask_P1 = smp.field();
        mask_Q1 = smp.field();
        mask_P2 = smp.field();
        mask_Q2 = smp.field();
    }
    Fp3 lib_s1_sum = s1_hypercube(), lib_s2_sum = s2_hypercube();
    BlockFoldDigits w0(m);
    {
        i64 u1_masks_64[64] = {};
        split_fp3_6limbs(lib_s1_sum, &u1_masks_64[0]);
        split_fp3_6limbs(mask_P1, &u1_masks_64[6]);
        split_fp3_6limbs(mask_Q1, &u1_masks_64[12]);
        split_fp3_6limbs(lib_s2_sum, &u1_masks_64[18]);
        split_fp3_6limbs(mask_P2, &u1_masks_64[24]);
        split_fp3_6limbs(mask_Q2, &u1_masks_64[30]);
        pack_ring_planar_i64(u1_masks_64, 5, &w0[size_t(m.off_u1_masks) * 64]);
    }

    // Blinding coins for block 0 (`CDT-7` MLWE blinding `r_{0, 0..K-1}`):
    auto sample_r0_coins = [&](vector<i32> &r0_out) {
        r0_out.resize(size_t(K) * blind_rings * 256);
        Hash hm(PC_WIRE_PREFIX "/bf_b0_mlwe_seed/v1");
        hm.bytes(zk_seed.data(), 32);
        streamed_b4_coins(hm.digest(), r0_out);
    };

    // Helper: convert `c_blocks[col_cnt * cw]` in-place from NTT-256 frequency domain to coefficient domain!
    auto b4_intt_cols = [&](u32 *c_ptr, int col_cnt) {
        par_for(col_cnt, [&](int c) {
            u32 *col_cw = c_ptr + size_t(c) * cw;
            for (int pi = 0; pi < 2; ++pi)
                for (int h = 0; h < Rank; ++h)
                    ws.b4_key.ntt[pi].inverse(col_cw + (pi * Rank + h) * 256);
        });
    };

    // Helper: unpack one column `a`'s `C_poly[cw]` into `[rc_col][64]` stride-4 base-85 digits!
    auto unpack_c_col_base85 = [&](const u32 *col_cw, i8 *dst_rc_64) {
        for (int cg = 0; cg < cw / 64; ++cg) {
            int poly_idx = cg >> 2, v = cg & 3;
            const u32 *poly = col_cw + poly_idx * 256;
            i64 vals[64];
            for (int u = 0; u < 64; ++u) vals[u] = i64(poly[u * 4 + v]);
            pack_ring_planar_i64(vals, 5, dst_rc_64 + size_t(cg * 5) * 64);
        }
    };

    // 2. PASS 1 (Fused `W + V` Sweep): Commit `C_b -> M_{1,b} -> U_{1,b}` (`u1_pre_j`) AND accumulate `Gram` (`G = V^T V`)!
    vector<u64> g_tri(m.n_g_tri, 0ULL);
    {
        const int col_tile = (K == 1024) ? 128 : K;
        constexpr int TOP_BATCH = 16;
        const size_t top_col_bytes = size_t(m.n_m1_ch) * m.DIG_RINGS * 64;
        SharedBuf<u32> w_bits(size_t(K) * 2048, ws.use_metal);
        SharedBuf<u32> c_tile(size_t(col_tile) * cw, ws.use_metal);
        SharedBuf<u32> wt_scratch(ws.b4_key.column_kernel ? 0 : size_t(2048) * col_tile, ws.use_metal);
        SharedBuf<u32> gram_blk(size_t(K) * K, ws.use_metal);
        vector<i8> m1_blk(size_t(K) * m.M1_RINGS_COL * 64);
        vector<i8> top_batch_buf(size_t( std::min(B, TOP_BATCH) ) * top_col_bytes);

        vector<i32> r0_mlwe;
        sample_r0_coins(r0_mlwe);

        auto flush_c_top_batch = [&](int b0_batch, int cnt) {
            if (cnt <= 0) return;
            vector<u64> top_slots;
            bf_pk.c_top.commit_cols_fast_slots(top_batch_buf, size_t(cnt) * top_col_bytes, cnt,
                                               m.n_m1_ch * m.DIG_RINGS, m.KB_BLK, top_slots);
            par_for(cnt * m.KB_BLK, [&](int bk) {
                int b_idx = b0_batch + bk / m.KB_BLK, k = bk % m.KB_BLK;
                pack_ring_planar_u36_slots(&top_slots[size_t(bk) * 64],
                                           &w0[size_t(m.off_u1_digests + (b_idx * m.KB_BLK + k) * 6) * 64]);
            });
        };

        for (int b = 0; b < B; ++b) {
            read(false, b, {w_bits.p, w_bits.n});
            for (int a0 = 0; a0 < K; a0 += col_tile) {
                SharedBuf<u32> w_slice;
#ifdef SPLIFF_ENABLE_METAL
                if (!cpu && col_tile == K) {
                    ws.b4_key.commit_blocks(w_bits, col_tile, c_tile, false, wt_scratch);
                } else
#endif
                if (!cpu) {
                    SharedBuf<u32> w_sub(size_t(col_tile) * 2048, true);
                    std::copy_n(w_bits.p + size_t(a0) * 2048, w_sub.n, w_sub.p);
                    ws.b4_key.commit_blocks(w_sub, col_tile, c_tile, false, wt_scratch);
                } else {
                    w_slice.p = w_bits.p + size_t(a0) * 2048;
                    w_slice.n = size_t(col_tile) * 2048;
                    ws.b4_key.commit_blocks(w_slice, col_tile, c_tile, true, wt_scratch);
                }
                if (b == 0) {
                    par_for(col_tile, [&](int loc) {
                        ws.b4_key.add_mlwe_blinding(&r0_mlwe[size_t(a0 + loc) * blind_rings * 256],
                                                    &c_tile[size_t(loc) * cw]);
                    });
                }
                b4_intt_cols(c_tile.p, col_tile);

                vector<i8> dc_tile(size_t(col_tile) * m.rc_col * 64);
                par_for(col_tile, [&](int loc) {
                    unpack_c_col_base85(&c_tile[size_t(loc) * cw], &dc_tile[size_t(loc) * m.rc_col * 64]);
                });
                vector<u64> m1_slots;
                bf_pk.c_col.commit_cols_fast_slots(dc_tile, dc_tile.size(), col_tile, m.rc_col, m.KB_COL, m1_slots);
                par_for(col_tile * m.KB_COL, [&](int ak) {
                    int a = a0 + ak / m.KB_COL, k = ak % m.KB_COL;
                    pack_ring_planar_u36_slots(&m1_slots[size_t(ak) * 64],
                                               &m1_blk[size_t((a * m.KB_COL + k) * 6) * 64]);
                });
            }
            if (b == 0) vector<i32>().swap(r0_mlwe);

            int m1_rings_tot = K * m.M1_RINGS_COL;
            vector<u64> mid_slots;
            bf_pk.c_mid.commit_rings([&](int ch, int r, i8 *dst) {
                int idx = ch * m.PERIOD + r;
                if (idx < m1_rings_tot)
                    std::copy_n(&m1_blk[size_t(idx) * 64], 64, dst);
                else
                    std::fill_n(dst, 64, i8(0));
            }, m.n_m1_ch, std::min(m.PERIOD, m1_rings_tot), m.KB_BLK, mid_slots);
            int slot_in_batch = b % TOP_BATCH;
            i8 *mid_dst = &top_batch_buf[size_t(slot_in_batch) * top_col_bytes];
            par_for(m.n_m1_ch * m.KB_BLK, [&](int ck) {
                pack_ring_planar_u36_slots(&mid_slots[size_t(ck) * 64], mid_dst + size_t(ck * 6) * 64);
            });
            if (slot_in_batch + 1 == TOP_BATCH || b + 1 == B) {
                if (K == 1024) bf_pk.c_mid.release_pages();
                flush_c_top_batch(b - slot_in_batch, slot_in_batch + 1);
                if (K == 1024) bf_pk.c_top.release_pages();
            }

            // Duplex `V_b` read immediately after `W_b` -> Metal `gram_popcnt`!
            read(true, b, {w_bits.p, w_bits.n});
            compute_gram(w_bits, sh.H_blk, K, gram_blk, cpu);
            int idx = 0;
            for (int a = 0; a < K; ++a)
                for (int c = a; c < K; ++c, ++idx)
                    g_tri[idx] += gram_blk[a * K + c];
        }
        bf_pk.release_pages();
    }
    commit_two_tier_planar(pk.root_u1_blk, pk.root_u1, 0, m.h0.r_u1_raw, m.h0.n_u1_blks,
                           m.h0.r_u1_mid, m.h0.r_u1_top_tot, PC_WIRE_PREFIX "/u1_lhl/v3",
                           zk_seed, w0, proof.u1_pre_j);
    pk.root_u1_blk.release_pages();
    pk.root_u1.release_pages();
    lap(tm.commit_ms);

    // 3. PASS 2 (`W` Sweep): Absorb `(u1_pre_j, u_libra)`, expand `J_blk`, compute `Y_b -> U_{2,b}` & `ColumnBus` `P_{p, a}` -> `u2_post_j`!
    TranscriptV2 tr;
    Hash j_seed = tr.bind_u1(cone, stmt, 3, proof.u1_pre_j, proof.u_libra);
    ws.bin1_key.expand(j_seed);
    auto bus_w = bf_bus_weights_fp3(j_seed, rel.bus.width());
    auto bus_pins = bf_bus_pin_values_fp3(rel.bus, bus_w);
    vector<Fp3> bus_P(size_t(m.num_ports) * K, Fp3::zero());
    {
        constexpr int Y_BATCH = 16;
        const int y_rings = K * 12;
        SharedBuf<u32> w_bits(size_t(K) * 2048, ws.use_metal);
        SharedBuf<i32> y_blk(size_t(K) * 256, ws.use_metal);
        vector<i8> y_batch_buf(m.n_y_ch == 1
                                   ? size_t(std::min(B, Y_BATCH)) * y_rings * 64
                                   : size_t(std::min(B, Y_BATCH)) * m.n_y_ch * m.DIG_RINGS * 64);
        vector<i8> y_digits(m.n_y_ch == 1 ? 0 : size_t(y_rings) * 64);

        for (int b = 0; b < B; ++b) {
            read(false, b, {w_bits.p, w_bits.n});
            ws.bin1_key.project_blocks(w_bits, K, y_blk, cpu);
            int slot_in_batch = b % Y_BATCH;
            i8 *yd_dst = (m.n_y_ch == 1)
                             ? &y_batch_buf[size_t(slot_in_batch) * y_rings * 64]
                             : y_digits.data();
            par_for(K, [&](int a) {
                for (int rg = 0; rg < 4; ++rg) {
                    i64 vals[64];
                    std::copy_n(y_blk.p + size_t(a) * 256 + rg * 64, 64, vals);
                    pack_ring_planar_i64(vals, 3, yd_dst + size_t(a * 12 + rg * 3) * 64);
                }
            });
            if (m.n_y_ch == 1) {
                if (slot_in_batch + 1 == Y_BATCH || b + 1 == B) {
                    int cnt = slot_in_batch + 1, b0_b = b - slot_in_batch;
                    vector<u64> ym_slots;
                    bf_pk.y_mid.commit_cols_fast_slots(y_batch_buf, size_t(cnt) * y_rings * 64,
                                                       cnt, y_rings, m.KB_BLK, ym_slots);
                    for (int bk = 0; bk < cnt * m.KB_BLK; ++bk)
                        pack_ring_planar_u36_slots(
                            &ym_slots[size_t(bk) * 64],
                            &w0[size_t(m.off_u2_digests + ((b0_b + bk / m.KB_BLK) * m.KB_BLK + (bk % m.KB_BLK)) * 6) * 64]);
                }
            } else {
                vector<u64> ym_slots;
                bf_pk.y_mid.commit_rings([&](int ch, int r, i8 *dst) {
                    int idx = ch * m.PERIOD + r;
                    if (idx < y_rings) std::copy_n(&y_digits[size_t(idx) * 64], 64, dst);
                    else std::fill_n(dst, 64, i8(0));
                }, m.n_y_ch, std::min(m.PERIOD, y_rings), m.KB_BLK, ym_slots);
                i8 *ym_dst = &y_batch_buf[size_t(slot_in_batch) * m.n_y_ch * m.DIG_RINGS * 64];
                for (int ck = 0; ck < m.n_y_ch * m.KB_BLK; ++ck)
                    pack_ring_planar_u36_slots(&ym_slots[size_t(ck) * 64], ym_dst + size_t(ck * 6) * 64);
                if (slot_in_batch + 1 == Y_BATCH || b + 1 == B) {
                    int cnt = slot_in_batch + 1, b0_b = b - slot_in_batch;
                    vector<u64> yt_slots;
                    bf_pk.y_top.commit_cols_fast_slots(y_batch_buf, size_t(cnt) * m.n_y_ch * m.DIG_RINGS * 64,
                                                       cnt, m.n_y_ch * m.DIG_RINGS, m.KB_BLK, yt_slots);
                    for (int bk = 0; bk < cnt * m.KB_BLK; ++bk)
                        pack_ring_planar_u36_slots(
                            &yt_slots[size_t(bk) * 64],
                            &w0[size_t(m.off_u2_digests + ((b0_b + bk / m.KB_BLK) * m.KB_BLK + (bk % m.KB_BLK)) * 6) * 64]);
                }
            }

            // `ColumnBus` `Fp3` projection on block `b`:
            for (int p = 0; p < m.num_ports; ++p) {
                vector<size_t> sel;
                for (size_t i = 0; i < rel.bus.rows[p].size(); ++i)
                    if (rel.bus.rows[p][i] / 65536 == b) sel.push_back(i);
                if (sel.empty()) continue;
                par_for(K, [&](int a) {
                    Fp3 acc = Fp3::zero();
                    const u32 *wa = w_bits.p + size_t(a) * 2048;
                    for (size_t i : sel) {
                        int r = rel.bus.rows[p][i] % 65536;
                        if ((wa[r >> 5] >> (r & 31)) & 1u)
                            acc = acc + bus_w[i];
                    }
                    bus_P[p * K + a] = bus_P[p * K + a] + acc;
                });
            }
        }
        bf_pk.release_pages();
    }
    for (auto [p, a, q, b] : rel.bus.links) {
        Fp3 rhs_p = (q < 0) ? bus_pins.at(b) : bus_P.at(q * K + b);
        if (!(bus_P.at(p * K + a) == rhs_p))
            throw std::runtime_error("inconsistent trace link");
    }
    {
        vector<i64> g_flat(size_t(m.r_u2_g / 5) * 64, 0LL);
        for (int i = 0; i < m.n_g_tri; ++i) g_flat[i] = i64(g_tri[i]);
        for (int pa = 0; pa < m.num_ports * K; ++pa)
            split_fp3_6limbs(bus_P[pa], &g_flat[m.n_g_tri + pa * 6]);
        for (int gb = 0; gb < m.r_u2_g / 5; ++gb)
            pack_ring_planar_i64(&g_flat[gb * 64], 5, &w0[size_t(m.off_u2_g + gb * 5) * 64]);
    }
    commit_u2_planar(m.h0, pk, zk_seed, w0, proof.u2_post_j);
    pk.root_u2_blk.release_pages();
    pk.root_u2.release_pages();
    lap(tm.proj_ms);

    // 4. Sample `Alpha` & Stage-1 mixers, then run PASS 3 (`V` Stage-1 Leaf Sumcheck -> `r_s1`, `stage1_end`):
    Int8Folder folder(K, T, sh.m_padded, ws.use_metal);
    tr.bind_u2_and_sample_alpha(proof.u2_post_j, folder);
    if (!rel.fits_field(folder))
        throw std::runtime_error("prime61_wrap_guard");
    vector<Fp3> mix_a, mix_d, gamma_out(sh.outputs), gamma_tie(sh.pub_ties);
    Fp3 gamma_v6 = Fp3::zero();
    tr.sample_stage1_mixers(T, mix_a, mix_d, gamma_v6, gamma_out, gamma_tie);

    vector<Fp3> A_ma(K, Fp3::zero()), A_md(K, Fp3::zero()), A_mg(K, Fp3::zero());
    for (int a = 0; a < K; ++a)
        for (int t = 0; t < T; ++t) {
            Fp3 fal = Fp3::from(folder.alpha[a * T + t]);
            A_ma[a] = A_ma[a] + fal * mix_a[t];
            A_md[a] = A_md[a] + fal * mix_d[t];
            A_mg[a] = A_mg[a] - fal * (mix_a[t] * gamma_v6);
        }
    Fp3 raw_s1_claim = Fp3::zero();
    {
        int idx = 0;
        for (int a = 0; a < K; ++a)
            for (int b = a; b < K; ++b, ++idx) {
                Fp3 wg = (a == b) ? (A_ma[a] * A_md[a] + A_mg[a])
                                  : (A_ma[a] * A_md[b] + A_ma[b] * A_md[a]);
                raw_s1_claim = raw_s1_claim + wg * Fp3::from(i64(g_tri[idx]));
            }
    }
    proof.stage1_masked_claim = raw_s1_claim + lib_s1_sum;
    tr.h.put(proof.stage1_masked_claim);

    vector<Fp3> r_s1(m.n_s1_rounds);
    Fp3 running_s1 = proof.stage1_masked_claim;
    {
        PairFp3 zk_pair = {Fp3::zero(), Fp3::zero()};
        proof.stage1_rounds.resize(m.n_s1_rounds);
        auto send_s1_round = [&](int rnd, RoundFp3 data_poly) {
            if (rnd == 0) {
                data_poly.leading = data_poly.leading + (Fp3::zero() - mask_P1) * mask_Q1;
            } else {
                Fp3 zp = zk_pair.prod();
                data_poly.at0 = data_poly.at0 + zp;
                data_poly.leading = data_poly.leading + zp;
            }
            RoundFp3 msg = sub_round_poly(0, m.n_s1_rounds, rnd, std::span<const Fp3>(r_s1.data(), rnd));
            msg.at0 = msg.at0 + data_poly.at0;
            msg.at1 = msg.at1 + data_poly.at1;
            msg.leading = msg.leading + data_poly.leading;
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s1);
            proof.stage1_rounds[rnd] = msg;
            tr.h.put(rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval(ri);
            if (rnd == 0) zk_pair = {(Fp3::one() - ri) * mask_P1, ri * mask_Q1};
            else zk_pair = zk_pair * (Fp3::one() - ri);
            return ri;
        };

        const int pitch = int(std::bit_ceil(unsigned(sh.lanes)));
        // Choose `k_sw1 in {0, 6, 7, 8}` so `sh.bits - k_sw1 <= 18` (`<= 12.0 MiB` table in Sweep 2!):
        const int k_sw1 = (sh.bits <= 18) ? 0 : std::clamp(sh.bits - 18, 6, 8);
        const int k_grp = 1 << k_sw1;
        SharedBuf<u32> v_bits(size_t(K) * 2048, ws.use_metal);
        SharedBuf<PairFp3> rows(sh.H_blk, ws.use_metal);
        SharedBuf<i32> vf_cpu(cpu ? size_t(sh.H_blk) * T : 0, false);
#ifdef SPLIFF_ENABLE_METAL
        std::optional<PackedLeaf> packed_leaf;
        if (!cpu) packed_leaf.emplace(A_ma, A_md, gamma_v6);
#endif
        auto eval_v_block = [&](int b, int &live_out) {
            read(true, b, {v_bits.p, v_bits.n});
            live_out = std::max(0, std::min(sh.H_blk, sh.m - b * sh.H_blk));
#ifdef SPLIFF_ENABLE_METAL
            if (packed_leaf) {
                @autoreleasepool { packed_leaf->contract(v_bits, rows); }
                return;
            }
#endif
            folder.fold_bits(v_bits, vf_cpu, sh.H_blk, true);
            par_for((live_out + 4095) / 4096, [&](int blk) {
                for (int j = blk * 4096; j < std::min(live_out, (blk + 1) * 4096); ++j) {
                    const i32 *vf = &vf_cpu[size_t(j) * T];
                    DotFp3 da, dd;
                    for (int t = 0; t < T; ++t) {
                        da.add(mix_a[t], vf[t]);
                        dd.add(mix_d[t], vf[t]);
                    }
                    rows[j] = {da.sum(), dd.sum() - gamma_v6};
                }
            });
        };

        const int nt = std::max(1, std::min(12, g_max_threads));
        if (k_sw1 > 0) {
            int gates_per_grp = std::max(1, k_grp / pitch);
            size_t per = size_t(gates_per_grp) * sh.lanes;
            vector<Fp3> mat(size_t(k_grp) * k_grp, Fp3::zero());
#ifdef SPLIFF_ENABLE_METAL
            SharedBuf<Fp3> d_mat(!cpu ? size_t(k_grp) * k_grp : 0, true);
            SharedBuf<PairFp3> d_held(!cpu && sh.lanes != pitch ? sh.H_blk + per : 0, true);
            if (d_mat.n) std::fill_n(d_mat.p, d_mat.n, Fp3::zero());
#endif
            vector<PairFp3> held;
            for (int b = 0; b < B; ++b) {
                int live = 0;
                eval_v_block(b, live);
#ifdef SPLIFF_ENABLE_METAL
                if (d_mat.n && sh.lanes == pitch) {
                    if (live > 0) @autoreleasepool {
                        auto &ctx = metal_ctx();
                        u32 cfg[4] = {u32(live), u32(k_grp), u32(pitch), u32(sh.lanes)};
                        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:ctx.pipeline("leaf_gram_tile")];
                        [enc setBuffer:rows.mtl offset:0 atIndex:0];
                        [enc setBuffer:d_mat.mtl offset:0 atIndex:1];
                        [enc setBytes:cfg length:16 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(k_grp, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(k_grp, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                    }
                    continue;
                }
#endif
                held.insert(held.end(), rows.p, rows.p + live);
                if (b + 1 == B)
                    held.resize(((held.size() + per - 1) / per) * per);
                size_t chunks = held.size() / per;
                if (chunks) {
#ifdef SPLIFF_ENABLE_METAL
                    if (d_mat.n) {
                        size_t n_live = chunks * per;
                        std::copy_n(held.data(), n_live, d_held.p);
                        @autoreleasepool {
                            auto &ctx = metal_ctx();
                            u32 cfg[4] = {u32(n_live), u32(k_grp), u32(pitch), u32(sh.lanes)};
                            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:ctx.pipeline("leaf_gram_tile")];
                            [enc setBuffer:d_held.mtl offset:0 atIndex:0];
                            [enc setBuffer:d_mat.mtl offset:0 atIndex:1];
                            [enc setBytes:cfg length:16 atIndex:10];
                            [enc dispatchThreadgroups:MTLSizeMake(k_grp, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(k_grp, 1, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                        }
                        held.erase(held.begin(), held.begin() + n_live);
                        continue;
                    }
#endif
                    vector<vector<Fp3>> parts(nt, vector<Fp3>(mat.size(), Fp3::zero()));
                    par_for(nt, [&](int tid) {
                        auto &loc = parts[tid];
                        for (size_t c = chunks * tid / nt; c < chunks * (tid + 1) / nt; ++c) {
                            const PairFp3 *ch_p = held.data() + c * per;
                            int n_sub = gates_per_grp * pitch / k_grp;
                            for (int s = 0; s < n_sub; ++s) {
                                for (int i = 0; i < k_grp; ++i) {
                                    int ai = s * k_grp + i;
                                    PairFp3 pi = (ai % pitch < sh.lanes) ? ch_p[(ai / pitch) * sh.lanes + (ai % pitch)] : PairFp3{};
                                    if (pi.x == Fp3::zero()) continue;
                                    for (int j = 0; j < k_grp; ++j) {
                                        int aj = s * k_grp + j;
                                        PairFp3 pj = (aj % pitch < sh.lanes) ? ch_p[(aj / pitch) * sh.lanes + (aj % pitch)] : PairFp3{};
                                        loc[i * k_grp + j] = loc[i * k_grp + j] + pi.x * pj.y;
                                    }
                                }
                            }
                        }
                    });
                    for (const auto &loc : parts)
                        for (size_t idx = 0; idx < mat.size(); ++idx)
                            mat[idx] = mat[idx] + loc[idx];
                    held.erase(held.begin(), held.begin() + chunks * per);
                }
            }
#ifdef SPLIFF_ENABLE_METAL
            if (d_mat.n) std::copy_n(d_mat.p, mat.size(), mat.data());
#endif
            for (int width = k_grp, rnd = 0; width > 1; width >>= 1, ++rnd) {
                RoundFp3 data{};
                for (int j = 0; j < width; j += 2) {
                    data.at0 = data.at0 + mat[j * width + j];
                    data.at1 = data.at1 + mat[(j + 1) * width + (j + 1)];
                    data.leading = data.leading + mat[(j + 1) * width + (j + 1)] - mat[(j + 1) * width + j] -
                                   mat[j * width + (j + 1)] + mat[j * width + j];
                }
                Fp3 ri = send_s1_round(rnd, data), ni = Fp3::one() - ri;
                Fp3 w00 = ni * ni, w01 = ni * ri, w11 = ri * ri;
                int hw = width >> 1;
                vector<Fp3> nxt(size_t(hw) * hw);
                for (int i = 0; i < hw; ++i)
                    for (int j = 0; j < hw; ++j)
                        nxt[i * hw + j] = w00 * mat[(2 * i) * width + (2 * j)] +
                                          w01 * (mat[(2 * i) * width + (2 * j + 1)] + mat[(2 * i + 1) * width + (2 * j)]) +
                                          w11 * mat[(2 * i + 1) * width + (2 * j + 1)];
                mat.swap(nxt);
            }
        }

        // Sweep 2 (or sole sweep when `sh.bits <= 18`): build `table[2^{sh.bits - k_sw1}]` (`<= 12 MiB`) and fold in-place!
        size_t cells = size_t(1) << (sh.bits - k_sw1);
        vector<PairFp3> table(cells, PairFp3{Fp3::zero(), Fp3::zero()});
        {
            auto eq_sw = build_eq_fp3(std::span<const Fp3>(r_s1.data(), k_sw1));
            int gates_per_grp = std::max(1, k_grp / pitch);
            size_t per = size_t(gates_per_grp) * sh.lanes, first_gate = 0;
            vector<PairFp3> held;
            for (int b = 0; b < B; ++b) {
                int live = 0;
                eval_v_block(b, live);
                held.insert(held.end(), rows.p, rows.p + live);
                if (b + 1 == B)
                    held.resize(((held.size() + per - 1) / per) * per);
                size_t chunks = held.size() / per;
                if (chunks) {
                    int groups = gates_per_grp * pitch / k_grp;
                    par_for(nt, [&](int tid) {
                        for (size_t c = chunks * tid / nt; c < chunks * (tid + 1) / nt; ++c) {
                            const PairFp3 *ch_p = held.data() + c * per;
                            size_t cell0 = (first_gate + c * gates_per_grp) * pitch / k_grp;
                            for (int g = 0; g < groups; ++g) {
                                PairFp3 v{};
                                for (int u = 0; u < k_grp; ++u) {
                                    int at = g * k_grp + u;
                                    if (at % pitch < sh.lanes)
                                        v = v + ch_p[(at / pitch) * sh.lanes + (at % pitch)] * eq_sw[u];
                                }
                                table[cell0 + g] = v;
                            }
                        }
                    });
                    first_gate += chunks * gates_per_grp;
                    held.erase(held.begin(), held.begin() + chunks * per);
                }
            }
        }
        v_bits = {};
        rows = {};
        vf_cpu = {};

        for (int rnd = k_sw1; rnd < sh.bits; ++rnd) {
            size_t half = cells >> 1;
            vector<RoundFp3> parts(nt);
            par_for(nt, [&](int tid) {
                RoundFp3 loc{};
                for (size_t j = half * tid / nt; j < half * (tid + 1) / nt; ++j) {
                    PairFp3 x = table[2 * j], y = table[2 * j + 1];
                    loc.at0 = loc.at0 + x.prod();
                    loc.at1 = loc.at1 + y.prod();
                    loc.leading = loc.leading + (y - x).prod();
                }
                parts[tid] = loc;
            });
            RoundFp3 data{};
            for (const auto &loc : parts) {
                data.at0 = data.at0 + loc.at0;
                data.at1 = data.at1 + loc.at1;
                data.leading = data.leading + loc.leading;
            }
            Fp3 ri = send_s1_round(rnd, data);
            size_t pref = std::min(half, size_t(1024));
            for (size_t j = 0; j < pref; ++j)
                table[j] = table[2 * j] + (table[2 * j + 1] - table[2 * j]) * ri;
            for (size_t lo = pref; lo < half; lo *= 2)
                par_for(nt, [&](int tid) {
                    for (size_t j = lo + lo * tid / nt; j < lo + lo * (tid + 1) / nt; ++j)
                        table[j] = table[2 * j] + (table[2 * j + 1] - table[2 * j]) * ri;
                });
            cells = half;
        }
        {
            int rnd = sh.bits;
            PairFp3 x = table[0], y = zk_pair;
            RoundFp3 msg = sub_round_poly(0, m.n_s1_rounds, rnd, std::span<const Fp3>(r_s1.data(), rnd));
            msg.at0 = msg.at0 + x.prod();
            msg.at1 = msg.at1 + y.prod();
            msg.leading = msg.leading + (y - x).prod();
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s1);
            proof.stage1_rounds[rnd] = msg;
            tr.h.put(rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s1[rnd] = ri;
            running_s1 = msg.eval(ri);
            proof.stage1_end = x + (y - x) * ri;
        }
    }
    Fp3 exp_lib1 = running_s1 - proof.stage1_end.prod();
    SPLIFF_CHECK(sub_eval(0, m.n_s1_rounds, r_s1) == exp_lib1);
    tr.h.put(proof.stage1_end);
    lap(tm.sumcheck_ms);

    // 5. Build Low-RAM Streamed Adjoint & Run Stage-2 (`V8` + `ColumnBus`) Multilinear Sumcheck -> `(r_in, r_blk)`!
    auto adj_ev = rel.make_adjoint_eval(std::span<const Fp3>(r_s1.data(), sh.bits), folder, mix_a, mix_d, tr.h);
    Fp3 r_top1, c_mp1, c_mq1;
    compute_disjoint_mask_coeffs(r_s1, r_top1, c_mp1, c_mq1);
    Fp3 scale_data1 = Fp3::one() - r_top1;
    Fp3 rhs_x = proof.stage1_end.x - scale_data1 * adj_ev.pub_terms.x;
    Fp3 rhs_y = proof.stage1_end.y - scale_data1 * (adj_ev.pub_terms.y - gamma_v6 * adj_ev.active_gate_sum);
    lap(tm.tie_ms);

    // Sample Stage-2 mixers strictly after `stage1_end` (unified `m_v8` right factor!):
    tr.h.put(u32(0x42465332u)); // "BFS2"
    SampleFp3 smp2(tr.h);
    Fp3 rho_x = smp2.field(), rho_y = smp2.field();
    vector<Fp3> bus_link_w(rel.bus.links.size()), gamma_bus(m.num_ports);
    for (auto &w : bus_link_w) w = smp2.field();
    for (auto &w : gamma_bus) w = smp2.field();

    vector<Fp3> m_v8(T);
    for (int t = 0; t < T; ++t) m_v8[t] = rho_x * mix_a[t] + rho_y * mix_d[t];

    Fp3 bus_fold_claim = Fp3::zero();
    for (int p = 0; p < m.num_ports; ++p)
        for (int a = 0; a < K; ++a) {
            DotFp3 st;
            for (int t = 0; t < T; ++t) st.add(m_v8[t], folder.alpha[a * T + t]);
            bus_fold_claim = bus_fold_claim + gamma_bus[p] * st.sum() * bus_P[p * K + a];
        }
    Fp3 raw_s2_claim = rho_x * (rhs_x - c_mp1 * mask_P1) + rho_y * (rhs_y - c_mq1 * mask_Q1) +
                       bus_fold_claim + mask_P2;
    proof.stage2_masked_claim = raw_s2_claim + lib_s2_sum;
    tr.h.put(proof.stage2_masked_claim);

    vector<vector<std::pair<u16, Fp3>>> bus_by_blk(B);
    for (int p = 0; p < m.num_ports; ++p)
        for (size_t i = 0; i < rel.bus.rows[p].size(); ++i) {
            int row = rel.bus.rows[p][i];
            bus_by_blk[row >> 16].push_back({u16(row & 65535), gamma_bus[p] * bus_w[i]});
        }

    const int n_s2_base = 16 + m.d_B;
    vector<Fp3> r_s2(m.n_s2_rounds);
    Fp3 running_s2 = proof.stage2_masked_claim;
    {
        proof.stage2_rounds.resize(m.n_s2_rounds);
        Fp3 m_zk_cur = Fp3::zero();
        auto send_s2_round = [&](int rnd, RoundFp3 data_poly) {
            if (rnd == 0) {
                data_poly.at0 = data_poly.at0 + (mask_P2 - mask_Q2);
                data_poly.at1 = data_poly.at1 + mask_Q2;
            } else if (rnd == 1) {
                Fp3 om0 = Fp3::one() - r_s2[0];
                data_poly.at0 = data_poly.at0 + om0 * mask_P2 + r_s2[0] * mask_Q2;
                data_poly.at1 = data_poly.at1 - om0 * mask_Q2;
            } else {
                data_poly.at0 = data_poly.at0 + m_zk_cur;
            }
            RoundFp3 msg = sub_round_poly(m.n_s1_rounds, m.n_s2_rounds, rnd,
                                          std::span<const Fp3>(r_s2.data(), rnd));
            msg.at0 = msg.at0 + data_poly.at0;
            msg.at1 = msg.at1 + data_poly.at1;
            msg.leading = msg.leading + data_poly.leading;
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s2);
            proof.stage2_rounds[rnd] = msg;
            tr.h.put(1000 + rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s2[rnd] = ri;
            running_s2 = msg.eval(ri);
            if (rnd == 1) {
                Fp3 om0 = Fp3::one() - r_s2[0], om1 = Fp3::one() - r_s2[1];
                m_zk_cur = om0 * om1 * mask_P2 + (r_s2[0] - r_s2[1]) * mask_Q2;
            } else if (rnd >= 2) {
                m_zk_cur = m_zk_cur * (Fp3::one() - ri);
            }
            return ri;
        };

        const int k_s2 = (n_s2_base <= 17) ? 0 : 8;
        const int grp2 = 1 << k_s2;
        const int nt = std::max(1, std::min(12, g_max_threads));
        SharedBuf<u32> w_bits(size_t(K) * 2048, ws.use_metal);
        SharedBuf<i32> z_blk(size_t(sh.H_blk) * T, ws.use_metal);
        SharedBuf<PairFp3> s2_rows(65536, ws.use_metal);
        vector<Fp3> u_blk(65536);

        auto load_s2_block = [&](int b) {
            double fs = now_ms();
            read(false, b, {w_bits.p, w_bits.n});
            folder.fold_bits(w_bits, z_blk, sh.H_blk, cpu);
            tm.fold_ms += now_ms() - fs;
            adj_ev.fill_block(b, scale_data1, u_blk);
            for (const auto &[off, wt] : bus_by_blk[b])
                u_blk[off] = u_blk[off] + wt;
            par_for(256, [&](int tile_i) {
                for (int idx = tile_i * 256; idx < (tile_i + 1) * 256; ++idx) {
                    const i32 *zf = &z_blk[size_t(idx) * T];
                    DotFp3 d1;
                    for (int t = 0; t < T; ++t) d1.add(m_v8[t], zf[t]);
                    s2_rows[idx] = {u_blk[idx], d1.sum()};
                }
            });
        };

        if (k_s2 > 0) {
            vector<Fp3> mat(size_t(grp2) * grp2, Fp3::zero());
#ifdef SPLIFF_ENABLE_METAL
            SharedBuf<Fp3> d_mat(!cpu ? size_t(grp2) * grp2 : 0, true);
            if (d_mat.n) std::fill_n(d_mat.p, d_mat.n, Fp3::zero());
#endif
            for (int b = 0; b < B; ++b) {
                load_s2_block(b);
#ifdef SPLIFF_ENABLE_METAL
                if (d_mat.n) {
                    @autoreleasepool {
                        auto &ctx = metal_ctx();
                        u32 cfg[4] = {65536u, u32(grp2), 1u, 1u};
                        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:ctx.pipeline("leaf_gram_tile")];
                        [enc setBuffer:s2_rows.mtl offset:0 atIndex:0];
                        [enc setBuffer:d_mat.mtl offset:0 atIndex:1];
                        [enc setBytes:cfg length:16 atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(grp2, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(grp2, 1, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        SPLIFF_CHECK(cb.status == MTLCommandBufferStatusCompleted);
                    }
                    continue;
                }
#endif
                int n_chunks = 65536 / grp2;
                par_for(grp2, [&](int i) {
                    for (int j = 0; j < grp2; ++j) {
                        Fp3 acc = Fp3::zero();
                        for (int c = 0; c < n_chunks; ++c)
                            acc = acc + s2_rows[c * grp2 + i].x * s2_rows[c * grp2 + j].y;
                        mat[i * grp2 + j] = mat[i * grp2 + j] + acc;
                    }
                });
            }
#ifdef SPLIFF_ENABLE_METAL
            if (d_mat.n) std::copy_n(d_mat.p, mat.size(), mat.data());
#endif
            for (int width = grp2, rnd = 0; width > 1; width >>= 1, ++rnd) {
                RoundFp3 data{};
                for (int j = 0; j < width; j += 2) {
                    data.at0 = data.at0 + mat[j * width + j];
                    data.at1 = data.at1 + mat[(j + 1) * width + (j + 1)];
                    data.leading = data.leading + mat[(j + 1) * width + (j + 1)] - mat[(j + 1) * width + j] -
                                   mat[j * width + (j + 1)] + mat[j * width + j];
                }
                Fp3 ri = send_s2_round(rnd, data), ni = Fp3::one() - ri;
                Fp3 w00 = ni * ni, w01 = ni * ri, w11 = ri * ri;
                int hw = width >> 1;
                vector<Fp3> nxt(size_t(hw) * hw);
                for (int i = 0; i < hw; ++i)
                    for (int j = 0; j < hw; ++j)
                        nxt[i * hw + j] = w00 * mat[(2 * i) * width + (2 * j)] +
                                          w01 * (mat[(2 * i) * width + (2 * j + 1)] + mat[(2 * i + 1) * width + (2 * j)]) +
                                          w11 * mat[(2 * i + 1) * width + (2 * j + 1)];
                mat.swap(nxt);
            }
        }

        size_t cells = size_t(1) << (n_s2_base - k_s2);
        vector<PairFp3> tab1(cells, {Fp3::zero(), Fp3::zero()});
        {
            auto eq_sw = build_eq_fp3(std::span<const Fp3>(r_s2.data(), k_s2));
            int per_blk = 65536 / grp2;
            for (int b = 0; b < B; ++b) {
                load_s2_block(b);
                par_for(per_blk, [&](int g) {
                    PairFp3 acc1{};
                    for (int u = 0; u < grp2; ++u)
                        acc1 = acc1 + s2_rows[g * grp2 + u] * eq_sw[u];
                    tab1[size_t(b) * per_blk + g] = acc1;
                });
            }
        }
        w_bits = {};
        z_blk = {};
        s2_rows = {};
        vector<Fp3>().swap(u_blk);

        for (int rnd = k_s2; rnd < n_s2_base; ++rnd) {
            size_t half = cells >> 1;
            vector<RoundFp3> parts(nt);
            par_for(nt, [&](int tid) {
                RoundFp3 loc{};
                for (size_t j = half * tid / nt; j < half * (tid + 1) / nt; ++j) {
                    PairFp3 x1 = tab1[2 * j], y1 = tab1[2 * j + 1];
                    loc.at0 = loc.at0 + x1.prod();
                    loc.at1 = loc.at1 + y1.prod();
                    loc.leading = loc.leading + (y1 - x1).prod();
                }
                parts[tid] = loc;
            });
            RoundFp3 data{};
            for (const auto &loc : parts) {
                data.at0 = data.at0 + loc.at0;
                data.at1 = data.at1 + loc.at1;
                data.leading = data.leading + loc.leading;
            }
            Fp3 ri = send_s2_round(rnd, data);
            size_t pref = std::min(half, size_t(1024));
            for (size_t j = 0; j < pref; ++j)
                tab1[j] = tab1[2 * j] + (tab1[2 * j + 1] - tab1[2 * j]) * ri;
            for (size_t lo = pref; lo < half; lo *= 2)
                par_for(nt, [&](int tid) {
                    for (size_t j = lo + lo * tid / nt; j < lo + lo * (tid + 1) / nt; ++j)
                        tab1[j] = tab1[2 * j] + (tab1[2 * j + 1] - tab1[2 * j]) * ri;
                });
            cells = half;
        }
        {
            int rnd = n_s2_base;
            Fp3 data_end = tab1[0].prod();
            RoundFp3 msg = sub_round_poly(m.n_s1_rounds, m.n_s2_rounds, rnd,
                                          std::span<const Fp3>(r_s2.data(), rnd));
            msg.at0 = msg.at0 + data_end;
            msg.at1 = msg.at1 + m_zk_cur;
            SPLIFF_CHECK(msg.at0 + msg.at1 == running_s2);
            proof.stage2_rounds[rnd] = msg;
            tr.h.put(1000 + rnd);
            tr.h.put(msg.at0);
            tr.h.put(msg.leading);
            Fp3 ri = SampleFp3(tr.h).field();
            r_s2[rnd] = ri;
            running_s2 = msg.eval(ri);
            proof.stage2_end = (Fp3::one() - ri) * data_end + ri * m_zk_cur;
        }
    }
    Fp3 exp_lib2 = running_s2 - proof.stage2_end;
    SPLIFF_CHECK(sub_eval(m.n_s1_rounds, m.n_s2_rounds, r_s2) == exp_lib2);
    tr.h.put(proof.stage2_end);

    // Reconstruct `m_star[0..T-1]` using `eval_mle` (identical to Verifier!) and release `adj_ev`:
    std::span<const Fp3> r_in(r_s2.data(), 16);
    std::span<const Fp3> r_blk(r_s2.data() + 16, m.d_B);
    Fp3 u1_mle = adj_ev.eval_mle(r_in, r_blk, scale_data1);
    adj_ev = {};
    Fp3 u2_mle = Fp3::zero();
    if (m.num_ports > 0) {
        auto eq_lo8 = build_eq_fp3(r_in.first(8));
        auto eq_hi8 = build_eq_fp3(r_in.subspan(8));
        vector<Fp3> eq_b = r_blk.empty() ? vector<Fp3>{Fp3::one()} : build_eq_fp3(r_blk);
        for (int p = 0; p < m.num_ports; ++p) {
            Fp3 acc = Fp3::zero();
            for (size_t i = 0; i < rel.bus.rows[p].size(); ++i) {
                int row = rel.bus.rows[p][i];
                acc = acc + bus_w[i] * (eq_b[row >> 16] * eq_hi8[(row >> 8) & 255] * eq_lo8[row & 255]);
            }
            u2_mle = u2_mle + gamma_bus[p] * acc;
        }
    }
    Fp3 u_comb_mle = u1_mle + u2_mle;
    vector<Fp3> m_star(T);
    for (int t = 0; t < T; ++t)
        m_star[t] = u_comb_mle * m_v8[t];

    Fp3 r_top2, c_mp2, c_mq2;
    compute_stage2_mask_coeffs(r_s2, r_top2, c_mp2, c_mq2);
    auto v5_chal = BlockFoldV5Challenges::sample(tr.h, T);
    BlockFoldV5SlotAdjoints v5_adj(ws.bin1_key, v5_chal);
    lap(tm.sumcheck_ms);

    // 6. Compute `(E^{(V8)}_b, E^{(V5)}_b, F^{(Y)}_b)` + `12` pre-`c_b` `PRIME61` carries -> Commit `u3_post_s1`!
    {
        const auto &ring = ring36();
        auto eq_v = build_eq_fp3(r_in.subspan(0, 2));
        auto eq_u = build_eq_fp3(r_in.subspan(2, 6));
        auto eq_b4 = build_eq_fp3(r_in.subspan(8, 8));
        vector<Fp3> eq_g(1024);
        for (int g = 0; g < 1024; ++g) eq_g[g] = eq_b4[g >> 2] * eq_v[g & 3];
        array<Fp3, 64> chk_u;
        chk_u[0] = eq_u[0];
        for (int u = 1; u < 64; ++u) chk_u[u] = Fp3::zero() - eq_u[64 - u];

        array<vector<u64>, 5> v5_a;
        for (int rep = 0; rep < 5; ++rep) {
            v5_a[rep].assign(K, 0ULL);
            for (int a = 0; a < K; ++a) {
                u128 s = 0;
                for (int t = 0; t < T; ++t)
                    s += u128(v5_chal.v5_t[rep][t]) * q36_from_signed(folder.alpha[a * T + t]);
                v5_a[rep][a] = q36_reduce(s);
            }
        }

        SharedBuf<u32> w_bits(size_t(K) * 2048, ws.use_metal);
        SharedBuf<i32> z_blk(size_t(sh.H_blk) * T, ws.use_metal);
        SharedBuf<i32> y_blk(size_t(K) * 256, ws.use_metal);

        for (int b = 0; b < B; ++b) {
            double fs = now_ms();
            read(false, b, {w_bits.p, w_bits.n});
            folder.fold_bits(w_bits, z_blk, sh.H_blk, cpu);
            ws.bin1_key.project_blocks(w_bits, K, y_blk, cpu);

            // `E^{(V8)}_b(Y) = chk_u(Y) * S_b(Y) mod (Y^64 + 1)`:
            array<Fp3, 64> S_b, E_b;
            par_for(64, [&](int u) {
                Fp3 acc_u = Fp3::zero();
                for (int g = 0; g < 1024; ++g) {
                    int idx = bf_stride4_idx(g, u);
                    const i32 *zf = &z_blk[size_t(idx) * T];
                    DotFp3 dt;
                    for (int t = 0; t < T; ++t) dt.add(m_star[t], zf[t]);
                    acc_u = acc_u + eq_g[g] * dt.sum();
                }
                S_b[u] = acc_u;
            });
            for (int w = 0; w < 64; ++w) {
                Fp3 acc = Fp3::zero();
                for (int k = 0; k <= w; ++k) acc = acc + chk_u[k] * S_b[w - k];
                for (int k = w + 1; k < 64; ++k) acc = acc - chk_u[k] * S_b[64 + w - k];
                E_b[w] = acc;
            }
            i64 ev8_limbs[6][64];
            for (int u = 0; u < 64; ++u) {
                i64 l6[6];
                split_fp3_6limbs(E_b[u], l6);
                for (int cl = 0; cl < 6; ++cl) ev8_limbs[cl][u] = l6[cl];
            }
            for (int cl = 0; cl < 6; ++cl)
                pack_ring_planar_i64(ev8_limbs[cl], 5, &w0[size_t(m.off_ev8 + b * 30 + cl * 5) * 64]);

            // `E^{(V5)}_{b, rep}(Y)` and `F^{(Y)}_{b, rep}(Y)`:
            array<array<K0Dot, 8>, 5> ez_dots{};
            for (int g = 0; g < 1024; ++g) {
                u64 z_mix[5][64];
                for (int u = 0; u < 64; ++u) {
                    const i32 *zf = &z_blk[size_t(bf_stride4_idx(g, u)) * T];
                    for (int rep = 0; rep < 5; ++rep) {
                        u128 s = 0;
                        for (int t = 0; t < T; ++t)
                            s += u128(v5_chal.v5_t[rep][t]) * q36_from_signed(zf[t]);
                        z_mix[rep][u] = q36_reduce(s);
                    }
                }
                for (int rep = 0; rep < 5; ++rep) {
                    auto z_sl = ring.poly_to_slots_k0(z_mix[rep]);
                    for (int s = 0; s < 8; ++s)
                        ez_dots[rep][s].add(v5_adj.hat_J[rep][g][s], z_sl[s]);
                }
            }
            array<array<K0Dot, 8>, 5> fy_dots{};
            for (int rg = 0; rg < 4; ++rg) {
                u64 y_mix[5][64];
                for (int u = 0; u < 64; ++u)
                    for (int rep = 0; rep < 5; ++rep) {
                        u128 s = 0;
                        for (int a = 0; a < K; ++a)
                            s += u128(v5_a[rep][a]) * q36_from_signed(y_blk[size_t(a) * 256 + rg * 64 + u]);
                        y_mix[rep][u] = q36_reduce(s);
                    }
                for (int rep = 0; rep < 5; ++rep) {
                    auto y_sl = ring.poly_to_slots_k0(y_mix[rep]);
                    for (int s = 0; s < 8; ++s)
                        fy_dots[rep][s].add(v5_adj.hat_V[rep][rg][s], y_sl[s]);
                }
            }
            for (int rep = 0; rep < 5; ++rep) {
                array<K0_36, 8> ez_sl, fy_sl;
                for (int s = 0; s < 8; ++s) {
                    ez_sl[s] = ez_dots[rep][s].sum();
                    fy_sl[s] = fy_dots[rep][s].sum();
                }
                u64 ez_p[64], fy_p[64];
                ring.k0_slots_to_poly(ez_sl, ez_p);
                ring.k0_slots_to_poly(fy_sl, fy_p);
                SPLIFF_CHECK(ez_p[0] == fy_p[0]);
                i64 ez_c[64], fy_c[64];
                for (int u = 0; u < 64; ++u) {
                    ez_c[u] = (ez_p[u] > (Q36 >> 1)) ? (i64(ez_p[u]) - i64(Q36)) : i64(ez_p[u]);
                    fy_c[u] = (fy_p[u] > (Q36 >> 1)) ? (i64(fy_p[u]) - i64(Q36)) : i64(fy_p[u]);
                }
                pack_ring_planar_i64(ez_c, 6, &w0[size_t(m.off_ev5 + (b * 10 + rep) * 6) * 64]);
                pack_ring_planar_i64(fy_c, 6, &w0[size_t(m.off_ev5 + (b * 10 + 5 + rep) * 6) * 64]);
            }
            tm.fold_ms += now_ms() - fs;
        }
    }

    // Pack the `12` pre-`c_b` `PRIME61` carry chains (`off_p61_pre`):
    {
        const u128 p85[5] = {1ULL, 85ULL, 7225ULL, 614125ULL, 52200625ULL};
        // Eqs 0..2: Gram claim
        array<array<i128, 60>, 3> l_gram = {};
        accum_fp3_6limbs_prover(m.off_u1_masks, 0, Fp3::one(), w0, l_gram);
        int idx = 0;
        for (int a = 0; a < K; ++a)
            for (int b = a; b < K; ++b, ++idx) {
                Fp3 wg = (a == b) ? (A_ma[a] * A_md[a] + A_mg[a])
                                  : (A_ma[a] * A_md[b] + A_ma[b] * A_md[a]);
                u64 g3[3] = {wg.a, wg.b, wg.c};
                for (int l = 0; l < 5; ++l) {
                    i64 d = w0[size_t(m.off_u2_g + (idx / 64) * 5 + l) * 64 + (idx % 64)];
                    for (int c = 0; c < 3; ++c)
                        accumulate_radix4_limbs(l_gram[c].data(), u128(g3[c]) * p85[l], d);
                }
            }
        u64 r0[3] = {proof.stage1_masked_claim.a, proof.stage1_masked_claim.b, proof.stage1_masked_claim.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(l_gram[c], PRIME61, r0[c], &w0[size_t(m.off_p61_pre + c * 5) * 64]);

        // Eqs 3..5: Bus link/pin
        array<array<i128, 60>, 3> l_bus = {};
        Fp3 pin_rhs = Fp3::zero();
        vector<Fp3> port_a(size_t(m.num_ports) * K, Fp3::zero());
        for (size_t li = 0; li < rel.bus.links.size(); ++li) {
            auto [p, a, q, b] = rel.bus.links[li];
            port_a[p * K + a] = port_a[p * K + a] + bus_link_w[li];
            if (q >= 0) port_a[q * K + b] = port_a[q * K + b] - bus_link_w[li];
            else pin_rhs = pin_rhs + bus_link_w[li] * bus_pins[b];
        }
        for (int pa = 0; pa < m.num_ports * K; ++pa)
            if (!(port_a[pa] == Fp3::zero()))
                accum_fp3_6limbs_prover(m.off_u2_g, m.n_g_tri + pa * 6, port_a[pa], w0, l_bus);
        u64 r1[3] = {pin_rhs.a, pin_rhs.b, pin_rhs.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(l_bus[c], PRIME61, r1[c], &w0[size_t(m.off_p61_pre + (3 + c) * 5) * 64]);

        // Eqs 6..8: Stage-2 claim
        array<array<i128, 60>, 3> l_s2c = {};
        accum_fp3_6limbs_prover(m.off_u1_masks, 6,  Fp3::zero() - rho_x * c_mp1, w0, l_s2c);
        accum_fp3_6limbs_prover(m.off_u1_masks, 12, Fp3::zero() - rho_y * c_mq1, w0, l_s2c);
        accum_fp3_6limbs_prover(m.off_u1_masks, 18, Fp3::one(), w0, l_s2c);
        accum_fp3_6limbs_prover(m.off_u1_masks, 24, Fp3::one(), w0, l_s2c);
        for (int p = 0; p < m.num_ports; ++p)
            for (int a = 0; a < K; ++a) {
                DotFp3 st;
                for (int t = 0; t < T; ++t) st.add(m_v8[t], folder.alpha[a * T + t]);
                Fp3 cf = gamma_bus[p] * st.sum();
                if (!(cf == Fp3::zero()))
                    accum_fp3_6limbs_prover(m.off_u2_g, m.n_g_tri + (p * K + a) * 6, cf, w0, l_s2c);
            }
        Fp3 s2_cl_rhs = proof.stage2_masked_claim - (rho_x * rhs_x + rho_y * rhs_y);
        u64 r2[3] = {s2_cl_rhs.a, s2_cl_rhs.b, s2_cl_rhs.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(l_s2c[c], PRIME61, r2[c], &w0[size_t(m.off_p61_pre + (6 + c) * 5) * 64]);

        // Eqs 9..11: Stage-2 end tie to `E^{(V8)}_b[0]`
        array<array<i128, 60>, 3> l_s2e = {};
        accum_fp3_6limbs_prover(m.off_u1_masks, 24, c_mp2, w0, l_s2e);
        accum_fp3_6limbs_prover(m.off_u1_masks, 30, c_mq2, w0, l_s2e);
        vector<Fp3> eq_b = r_blk.empty() ? vector<Fp3>{Fp3::one()} : build_eq_fp3(r_blk);
        Fp3 scale2 = Fp3::one() - r_top2, two31_f = Fp3::from(1LL << 31);
        for (int b = 0; b < B; ++b) {
            Fp3 cf = scale2 * eq_b[b];
            if (cf == Fp3::zero()) continue;
            Fp3 c_hi = cf * two31_f;
            Fp3 b_lo[3] = {cf, {fp61_reduce(u128(5) * cf.c), cf.a, cf.b},
                           {fp61_reduce(u128(5) * cf.b), fp61_reduce(u128(5) * cf.c), cf.a}};
            Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                           {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};
            int br0 = m.off_ev8 + b * 30;
            for (int coord = 0; coord < 3; ++coord) {
                u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                for (int l = 0; l < 5; ++l) {
                    i64 dl = w0[size_t(br0 + (2 * coord + 0) * 5 + l) * 64 + 0];
                    i64 dh = w0[size_t(br0 + (2 * coord + 1) * 5 + l) * 64 + 0];
                    for (int oc = 0; oc < 3; ++oc) {
                        accumulate_radix4_limbs(l_s2e[oc].data(), u128(blo3[oc]) * p85[l], dl);
                        accumulate_radix4_limbs(l_s2e[oc].data(), u128(bhi3[oc]) * p85[l], dh);
                    }
                }
            }
        }
        u64 r3[3] = {proof.stage2_end.a, proof.stage2_end.b, proof.stage2_end.c};
        for (int c = 0; c < 3; ++c)
            pack_exact_radix4_carries(l_s2e[c], PRIME61, r3[c], &w0[size_t(m.off_p61_pre + (9 + c) * 5) * 64]);
    }

    commit_two_tier_planar(pk.root_u3_blk, pk.root_u3, m.h0.r_u3_start, m.h0.r_u3_raw, m.h0.n_u3_blks,
                           m.h0.r_u3_mid, m.h0.r_u3_top_tot, PC_WIRE_PREFIX "/u3_lhl/v3",
                           zk_seed, w0, proof.u3_post_s1);
    pk.root_u3_blk.release_pages();
    pk.root_u3.release_pages();
    tr.h.bytes(proof.u3_post_s1.data(), sizeof(proof.u3_post_s1));

    // 7. Sample block-fold challenges `c_0(Y) .. c_{B-1}(Y)` STRICTLY AFTER `u3_post_s1`,
    //    plus `v4_rlc` (`B_term = 1`!) and `theta_v8[0..1]`!
    vector<array<i8, 64>> c_blk(B);
    vector<array<K0_36, 8>> c_blk_slots(B);
    {
        const auto &ring = ring36();
        for (int b = 0; b < B; ++b) {
            c_blk[b] = sample_challenge_c64(tr.h, "bf_c64", b);
            u64 p64[64];
            for (int u = 0; u < 64; ++u) p64[u] = q36_from_signed(c_blk[b][u]);
            c_blk_slots[b] = ring.poly_to_slots_k0(p64);
        }
    }
    auto v4_rlc = V4FullRlcChallenges::sample(tr.h, 1 /* B_term = 1! */, T, Rank);
    array<Fp3, 2> theta_v8;
    {
        SampleFp3 sth(tr.h);
        theta_v8[0] = sth.field();
        theta_v8[1] = sth.field();
    }

    // 8. Final Block-Fold Accumulation Sweep -> Single Terminal `65,536`-Row Block!
    w0.alloc_post_and_z();
    {
        double fs = now_ms();
        // Fold `E^*_{V8}(Y) = sum_{b=0}^{B-1} c_b(Y) * E^{(V8)}_b(Y)` directly from `w0[off_ev8 ..]`:
        par_for(30, [&](int idx30) {
            i64 acc64[64] = {};
            for (int b = 0; b < B; ++b) {
                i64 d64[64];
                const i8 *src = &w0[size_t(m.off_ev8 + b * 30 + idx30) * 64];
                for (int u = 0; u < 64; ++u) d64[u] = src[u];
                negacyclic_mul64_i64(c_blk[b].data(), d64, acc64);
            }
            pack_ring_planar_i64(acc64, 4, &w0[size_t(m.off_ev8_star + idx30 * 4) * 64]);
        });

        vector<i32> r0_mlwe;
        sample_r0_coins(r0_mlwe);

        // Fold `R^*_t(Y) = c_0(Y) * R_{0, t}(Y)` directly from `r0_mlwe` (`r_{b, a} == 0` for `b >= 1`!):
        par_for(T, [&](int t) {
            vector<i64> rf(size_t(blind_rings) * 256, 0LL);
            for (int a = 0; a < K; ++a) {
                i64 al = folder.alpha[a * T + t];
                const i32 *rm = &r0_mlwe[size_t(a) * blind_rings * 256];
                for (int j = 0; j < blind_rings * 256; ++j) rf[j] += al * rm[j];
            }
            for (int rg = 0; rg < 8 * Rank; ++rg) {
                i64 d64[64], acc64[64] = {};
                for (int u = 0; u < 64; ++u) d64[u] = rf[bf_stride4_idx(rg, u)];
                negacyclic_mul64_i64(c_blk[0].data(), d64, acc64);
                pack_ring_planar_i64(acc64, 7, &w0[size_t(m.off_r_star + (t * 8 * Rank + rg) * 7) * 64]);
            }
        });

        const bool split_low_ram = (K == 1024);
        if (split_low_ram) {
            // Step 8A (`K == 1024` low-RAM split): fold `Z^*`, `Y^*`, `Y^*_mid`, then free `bin1_key` (`-4.0 MiB`)
            // BEFORE allocating `m1_star` (`12.3 MiB`) + `dc_fold` (`3.0 MiB`)!
            SharedBuf<u32> w_bits(size_t(K) * 2048, ws.use_metal);
            SharedBuf<i32> z_blk(size_t(sh.H_blk) * T, ws.use_metal);
            SharedBuf<i32> y_blk(size_t(K) * 256, ws.use_metal);
            vector<i64> y_star_acc(size_t(K) * 12 * 64, 0LL);
            vector<i64> y_mid_acc(m.n_y_ch > 1 ? size_t(m.n_y_ch) * m.DIG_RINGS * 64 : 0, 0LL);

            for (int b = 0; b < B; ++b) {
                read(false, b, {w_bits.p, w_bits.n});
                const auto &cb = c_blk[b];
                folder.fold_bits(w_bits, z_blk, sh.H_blk, cpu);
                par_for(T, [&](int t) {
                    i32 *zdst = &w0.z_star[size_t(t) * 1024 * 64];
                    for (int g = 0; g < 1024; ++g) {
                        i64 d64[64], acc64[64] = {};
                        for (int u = 0; u < 64; ++u) d64[u] = z_blk[size_t(bf_stride4_idx(g, u)) * T + t];
                        negacyclic_mul64_i64(cb.data(), d64, acc64);
                        for (int u = 0; u < 64; ++u) zdst[g * 64 + u] += i32(acc64[u]);
                    }
                });
                ws.bin1_key.project_blocks(w_bits, K, y_blk, cpu);
                vector<i8> y_digits(size_t(K) * 12 * 64);
                par_for(K, [&](int a) {
                    for (int rg = 0; rg < 4; ++rg) {
                        i64 vals[64];
                        std::copy_n(y_blk.p + size_t(a) * 256 + rg * 64, 64, vals);
                        pack_ring_planar_i64(vals, 3, &y_digits[size_t(a * 12 + rg * 3) * 64]);
                    }
                    for (int r = 0; r < 12; ++r) {
                        i64 d64[64];
                        const i8 *src = &y_digits[size_t(a * 12 + r) * 64];
                        for (int u = 0; u < 64; ++u) d64[u] = src[u];
                        negacyclic_mul64_i64(cb.data(), d64, &y_star_acc[size_t(a * 12 + r) * 64]);
                    }
                });
                if (m.n_y_ch > 1) {
                    vector<u64> ym_slots;
                    int y_rings = K * 12;
                    bf_pk.y_mid.commit_rings([&](int ch, int r, i8 *dst) {
                        int idx = ch * m.PERIOD + r;
                        if (idx < y_rings) std::copy_n(&y_digits[size_t(idx) * 64], 64, dst);
                        else std::fill_n(dst, 64, i8(0));
                    }, m.n_y_ch, std::min(m.PERIOD, y_rings), m.KB_BLK, ym_slots);
                    for (int ck = 0; ck < m.n_y_ch * m.KB_BLK; ++ck) {
                        i8 r6[6 * 64];
                        pack_ring_planar_u36_slots(&ym_slots[size_t(ck) * 64], r6);
                        for (int l = 0; l < 6; ++l) {
                            i64 d64[64];
                            for (int u = 0; u < 64; ++u) d64[u] = r6[l * 64 + u];
                            negacyclic_mul64_i64(cb.data(), d64, &y_mid_acc[size_t(ck * 6 + l) * 64]);
                        }
                    }
                }
            }
            for (int r = 0; r < K * 12; ++r)
                pack_ring_planar_i64(&y_star_acc[size_t(r) * 64], 4, &w0[size_t(m.off_y_star + r * 4) * 64]);
            if (m.n_y_ch > 1)
                for (int r = 0; r < m.n_y_ch * m.DIG_RINGS; ++r)
                    pack_ring_planar_i64(&y_mid_acc[size_t(r) * 64], 4, &w0[size_t(m.off_y_mid_star + r * 4) * 64]);
            bf_pk.release_pages();
            ws.bin1_key.release();
        }

        w0.alloc_fold_accumulators();
        bf_pk.c_mid.max_retained_polys = (split_low_ram || cpu) ? 4096 : 36864;

        const int col_tile = split_low_ram ? 128 : K;
        SharedBuf<u32> w_bits(size_t(K) * 2048, ws.use_metal);
        SharedBuf<u32> c_tile(size_t(col_tile) * cw, ws.use_metal);
        SharedBuf<u32> wt_scratch(ws.b4_key.column_kernel ? 0 : size_t(2048) * col_tile, ws.use_metal);
        SharedBuf<i32> z_blk(split_low_ram ? 0 : size_t(sh.H_blk) * T, ws.use_metal);
        SharedBuf<i32> y_blk(split_low_ram ? 0 : size_t(K) * 256, ws.use_metal);

        vector<i64> m1_mid_acc(size_t(m.n_m1_ch) * m.DIG_RINGS * 64, 0LL);
        vector<i64> y_star_acc(split_low_ram ? 0 : size_t(K) * 12 * 64, 0LL);
        vector<i64> y_mid_acc((!split_low_ram && m.n_y_ch > 1) ? size_t(m.n_y_ch) * m.DIG_RINGS * 64 : 0, 0LL);
        vector<i8> m1_blk(size_t(K) * m.M1_RINGS_COL * 64);

        for (int b = 0; b < B; ++b) {
            read(false, b, {w_bits.p, w_bits.n});
            const auto &cb = c_blk[b];

            if (!split_low_ram) {
                folder.fold_bits(w_bits, z_blk, sh.H_blk, cpu);
                par_for(T, [&](int t) {
                    i32 *zdst = &w0.z_star[size_t(t) * 1024 * 64];
                    for (int g = 0; g < 1024; ++g) {
                        i64 d64[64], acc64[64] = {};
                        for (int u = 0; u < 64; ++u) d64[u] = z_blk[size_t(bf_stride4_idx(g, u)) * T + t];
                        negacyclic_mul64_i64(cb.data(), d64, acc64);
                        for (int u = 0; u < 64; ++u) zdst[g * 64 + u] += i32(acc64[u]);
                    }
                });

                ws.bin1_key.project_blocks(w_bits, K, y_blk, cpu);
                vector<i8> y_digits(size_t(K) * 12 * 64);
                par_for(K, [&](int a) {
                    for (int rg = 0; rg < 4; ++rg) {
                        i64 vals[64];
                        std::copy_n(y_blk.p + size_t(a) * 256 + rg * 64, 64, vals);
                        pack_ring_planar_i64(vals, 3, &y_digits[size_t(a * 12 + rg * 3) * 64]);
                    }
                    for (int r = 0; r < 12; ++r) {
                        i64 d64[64];
                        const i8 *src = &y_digits[size_t(a * 12 + r) * 64];
                        for (int u = 0; u < 64; ++u) d64[u] = src[u];
                        negacyclic_mul64_i64(cb.data(), d64, &y_star_acc[size_t(a * 12 + r) * 64]);
                    }
                });
                if (m.n_y_ch > 1) {
                    vector<u64> ym_slots;
                    int y_rings = K * 12;
                    bf_pk.y_mid.commit_rings([&](int ch, int r, i8 *dst) {
                        int idx = ch * m.PERIOD + r;
                        if (idx < y_rings) std::copy_n(&y_digits[size_t(idx) * 64], 64, dst);
                        else std::fill_n(dst, 64, i8(0));
                    }, m.n_y_ch, std::min(m.PERIOD, y_rings), m.KB_BLK, ym_slots);
                    for (int ck = 0; ck < m.n_y_ch * m.KB_BLK; ++ck) {
                        i8 r6[6 * 64];
                        pack_ring_planar_u36_slots(&ym_slots[size_t(ck) * 64], r6);
                        for (int l = 0; l < 6; ++l) {
                            i64 d64[64];
                            for (int u = 0; u < 64; ++u) d64[u] = r6[l * 64 + u];
                            negacyclic_mul64_i64(cb.data(), d64, &y_mid_acc[size_t(ck * 6 + l) * 64]);
                        }
                    }
                }
            }

            vector<i64> dcz_blk(size_t(T) * m.rc_col * 64, 0LL);
            for (int a0 = 0; a0 < K; a0 += col_tile) {
                if (!cpu && col_tile == K) {
                    ws.b4_key.commit_blocks(w_bits, col_tile, c_tile, false, wt_scratch);
                } else if (!cpu) {
                    SharedBuf<u32> w_sub(size_t(col_tile) * 2048, true);
                    std::copy_n(w_bits.p + size_t(a0) * 2048, w_sub.n, w_sub.p);
                    ws.b4_key.commit_blocks(w_sub, col_tile, c_tile, false, wt_scratch);
                } else {
                    SharedBuf<u32> w_slice;
                    w_slice.p = w_bits.p + size_t(a0) * 2048;
                    w_slice.n = size_t(col_tile) * 2048;
                    ws.b4_key.commit_blocks(w_slice, col_tile, c_tile, true, wt_scratch);
                }
                if (b == 0) {
                    par_for(col_tile, [&](int loc) {
                        ws.b4_key.add_mlwe_blinding(&r0_mlwe[size_t(a0 + loc) * blind_rings * 256],
                                                    &c_tile[size_t(loc) * cw]);
                    });
                }
                b4_intt_cols(c_tile.p, col_tile);

                vector<i8> dc_tile(size_t(col_tile) * m.rc_col * 64);
                par_for(col_tile, [&](int loc) {
                    unpack_c_col_base85(&c_tile[size_t(loc) * cw], &dc_tile[size_t(loc) * m.rc_col * 64]);
                });

                par_for(T, [&](int t) {
                    i64 *dst_t = &dcz_blk[size_t(t) * m.rc_col * 64];
                    for (int loc = 0; loc < col_tile; ++loc) {
                        i64 al = folder.alpha[(a0 + loc) * T + t];
                        if (al == 0) continue;
                        const i8 *src = &dc_tile[size_t(loc) * m.rc_col * 64];
                        for (int j = 0; j < m.rc_col * 64; ++j)
                            dst_t[j] += al * src[j];
                    }
                });

                vector<u64> m1_slots;
                bf_pk.c_col.commit_cols_fast_slots(dc_tile, dc_tile.size(), col_tile, m.rc_col, m.KB_COL, m1_slots);
                par_for(col_tile, [&](int loc) {
                    int a = a0 + loc;
                    for (int k = 0; k < m.KB_COL; ++k) {
                        i8 *r6 = &m1_blk[size_t((a * m.KB_COL + k) * 6) * 64];
                        pack_ring_planar_u36_slots(&m1_slots[size_t(loc * m.KB_COL + k) * 64], r6);
                        for (int l = 0; l < 6; ++l) {
                            i64 d64[64], acc64[64] = {};
                            for (int u = 0; u < 64; ++u) d64[u] = r6[l * 64 + u];
                            negacyclic_mul64_i64(cb.data(), d64, acc64);
                            w0.m1_star.add_ring64(size_t(a * m.KB_COL + k) * 6 + l, acc64);
                        }
                    }
                });
            }
            if (b == 0) vector<i32>().swap(r0_mlwe);

            par_for(T * m.rc_col, [&](int trc) {
                negacyclic_mul64_i64(cb.data(), &dcz_blk[size_t(trc) * 64], &w0.dc_fold[size_t(trc) * 64]);
            });

            int m1_rings_tot = K * m.M1_RINGS_COL;
            vector<u64> mid_slots;
            bf_pk.c_mid.commit_rings([&](int ch, int r, i8 *dst) {
                int idx = ch * m.PERIOD + r;
                if (idx < m1_rings_tot) std::copy_n(&m1_blk[size_t(idx) * 64], 64, dst);
                else std::fill_n(dst, 64, i8(0));
            }, m.n_m1_ch, std::min(m.PERIOD, m1_rings_tot), m.KB_BLK, mid_slots);
            par_for(m.n_m1_ch * m.KB_BLK, [&](int ck) {
                i8 r6[6 * 64];
                pack_ring_planar_u36_slots(&mid_slots[size_t(ck) * 64], r6);
                for (int l = 0; l < 6; ++l) {
                    i64 d64[64];
                    for (int u = 0; u < 64; ++u) d64[u] = r6[l * 64 + u];
                    negacyclic_mul64_i64(cb.data(), d64, &m1_mid_acc[size_t(ck * 6 + l) * 64]);
                }
            });
        }

        for (int r = 0; r < m.n_m1_ch * m.DIG_RINGS; ++r)
            pack_ring_planar_i64(&m1_mid_acc[size_t(r) * 64], 4, &w0[size_t(m.off_m1_mid_star + r * 4) * 64]);
        if (!split_low_ram) {
            for (int r = 0; r < K * 12; ++r)
                pack_ring_planar_i64(&y_star_acc[size_t(r) * 64], 4, &w0[size_t(m.off_y_star + r * 4) * 64]);
            if (m.n_y_ch > 1)
                for (int r = 0; r < m.n_y_ch * m.DIG_RINGS; ++r)
                    pack_ring_planar_i64(&y_mid_acc[size_t(r) * 64], 4, &w0[size_t(m.off_y_mid_star + r * 4) * 64]);
            ws.bin1_key.release();
        }

        bf_pk.release_pages();
        tm.fold_ms += now_ms() - fs;
    }
    if (ws.on_trace_done)
        ws.on_trace_done();
    if (K == 1024)
        ws.b4_key.release_gpu();
    ws.b4_key.ensure_host_freq();

    // 9. Pack Single-Block `(V4)` (`B_term = 1`!) & `(V8)` Post-`c_b` Carries into `w0`:
    t0 = now_ms();
    FullCodewordV4Adjoints v4_adj(Rank, ws.b4_key, v4_rlc, true /* coeff_domain_c! */);
    ws.b4_key.release_host_freq();
    {
        constexpr int N_EQS = V4FullRlcChallenges::N_EQS;
        const auto &P85 = BlockFoldHop0Bridge::P85_U128;

        // 9a. `D_C_one[eq < 16, t < T, lc < 5, p < 6]`:
        vector<i64> dc_one(size_t(m.r_dc_one / 5) * 64, 0LL);
        par_for(T, [&](int t) {
            for (int pi = 0; pi < 2; ++pi)
                for (int cg_loc = 0; cg_loc < 4 * Rank; ++cg_loc) {
                    int cg = pi * 4 * Rank + cg_loc;
                    i32 cw_u[N_EQS / 2][64];
                    for (int em = 0; em < N_EQS / 2; ++em)
                        for (int u = 0; u < 64; ++u)
                            cw_u[em][u] = v4_rlc.cw_w[2 * em + pi][bf_stride4_idx(cg_loc, u)];
                    for (int lc = 0; lc < 5; ++lc)
                        for (int p = 0; p < 6; ++p) {
                            int f = (t * m.rc_col + cg * 5 + lc) * 6 + p;
                            i8 d64[64];
                            const i8 *rp = w0.ring(size_t(m.off_dc_fold + f), d64);
                            int lp = lc * 6 + p;
                            for (int em = 0; em < N_EQS / 2; ++em) {
                                i64 acc = 0;
                                for (int u = 0; u < 64; ++u) acc += i64(cw_u[em][u]) * rp[u];
                                dc_one[((2 * em + pi) * T + t) * 30 + lp] += acc;
                            }
                        }
                }
        });
        for (int gb = 0; gb < m.r_dc_one / 5; ++gb)
            pack_ring_planar_i64(&dc_one[gb * 64], 5, &w0[size_t(m.off_dc_one + gb * 5) * 64]);

        // 9b. `D_Z_v4_one[eq < 16, t < T, lz < 6, m4 < 4]` & `D_R_v4_one[eq < 16, t < T, lr < 7, m4 < 4]`:
        vector<i64> dz4_one(size_t(m.r_dz4_one / 5) * 64, 0LL);
        vector<i64> dr4_one(size_t(m.r_dr4_one / 5) * 64, 0LL);
        par_for(T, [&](int t) {
            for (int g = 0; g < 1024; ++g) {
                i8 zp[6][64];
                for (int lz = 0; lz < 6; ++lz) {
                    const i8 *rp = w0.ring(size_t(m.off_z_star + (t * 1024 + g) * 6 + lz), zp[lz]);
                    if (rp != zp[lz]) std::copy_n(rp, 64, zp[lz]);
                }
                for (int eq = 0; eq < N_EQS; ++eq) {
                    i64 sz[6][4] = {};
                    for (int u = 0; u < 64; ++u) {
                        u32 v = v4_adj.a_adj[eq][bf_stride4_idx(g, u)];
                        i64 m0 = v & 511u, m1 = (v >> 9) & 511u, m2 = (v >> 18) & 511u, m3 = v >> 27;
                        for (int lz = 0; lz < 6; ++lz) {
                            i64 d = zp[lz][u];
                            sz[lz][0] += m0 * d; sz[lz][1] += m1 * d;
                            sz[lz][2] += m2 * d; sz[lz][3] += m3 * d;
                        }
                    }
                    for (int lz = 0; lz < 6; ++lz)
                        for (int m4 = 0; m4 < 4; ++m4)
                            dz4_one[(eq * T + t) * 24 + lz * 4 + m4] += sz[lz][m4];
                }
            }
            for (int rg = 0; rg < 8 * Rank; ++rg)
                for (int lr = 0; lr < 7; ++lr) {
                    const i8 *rp = &w0[size_t(m.off_r_star + (t * 8 * Rank + rg) * 7 + lr) * 64];
                    for (int eq = 0; eq < N_EQS; ++eq) {
                        i64 sr[4] = {};
                        for (int u = 0; u < 64; ++u) {
                            u32 v = v4_adj.b_adj[eq][bf_stride4_idx(rg, u)];
                            i64 d = rp[u];
                            sr[0] += i64(v & 511u) * d;
                            sr[1] += i64((v >> 9) & 511u) * d;
                            sr[2] += i64((v >> 18) & 511u) * d;
                            sr[3] += i64(v >> 27) * d;
                        }
                        for (int m4 = 0; m4 < 4; ++m4)
                            dr4_one[(eq * T + t) * 28 + lr * 4 + m4] += sr[m4];
                    }
                }
        });
        for (int gb = 0; gb < m.r_dz4_one / 5; ++gb)
            pack_ring_planar_i64(&dz4_one[gb * 64], 5, &w0[size_t(m.off_dz4_one + gb * 5) * 64]);
        for (int gb = 0; gb < m.r_dr4_one / 5; ++gb)
            pack_ring_planar_i64(&dr4_one[gb * 64], 5, &w0[size_t(m.off_dr4_one + gb * 5) * 64]);

        par_for(N_EQS, [&](int eq) {
            u32 p = P_B4[eq & 1];
            array<i128, 60> limbs = {};
            for (int t = 0; t < T; ++t) {
                i128 w_bt = i128(v4_rlc.bt_w[eq][t]);
                for (int lz = 0; lz < 6; ++lz)
                    for (int m4 = 0; m4 < 4; ++m4)
                        accum_signed_5planes_prover(m.off_dz4_one, (eq * T + t) * 24 + lz * 4 + m4,
                                                    w_bt * i128(P85[lz]) * (i128(1) << (9 * m4)), w0, limbs.data());
                for (int lr = 0; lr < 7; ++lr)
                    for (int m4 = 0; m4 < 4; ++m4)
                        accum_signed_5planes_prover(m.off_dr4_one, (eq * T + t) * 28 + lr * 4 + m4,
                                                    w_bt * i128(P85[lr]) * (i128(1) << (9 * m4)), w0, limbs.data());
                for (int lc = 0; lc < 5; ++lc)
                    for (int p = 0; p < 6; ++p)
                        accum_signed_5planes_prover(m.off_dc_one, (eq * T + t) * 30 + lc * 6 + p,
                                                    -w_bt * i128(P85[lc + p]), w0, limbs.data());
            }
            pack_exact_radix4_carries_wide(limbs, p, 0ULL, &w0[size_t(m.off_v4_carries + eq * 5) * 64]);
        });

        // 9c. `D_Z_v8_one` & `6` post-`c_b` `PRIME61` carries (`off_dz_v8_one`, `off_p61_post`):
        auto eq_v = build_eq_fp3(r_in.subspan(0, 2));
        auto eq_u = build_eq_fp3(r_in.subspan(2, 6));
        auto eq_b4 = build_eq_fp3(r_in.subspan(8, 8));
        vector<Fp3> eq_g(1024);
        for (int g = 0; g < 1024; ++g) eq_g[g] = eq_b4[g >> 2] * eq_v[g & 3];
        array<Fp3, 64> chk_u;
        chk_u[0] = eq_u[0];
        for (int u = 1; u < 64; ++u) chk_u[u] = Fp3::zero() - eq_u[64 - u];

        array<vector<Fp3>, 2> phi_v8;
        for (int q = 0; q < 2; ++q) {
            array<Fp3, 64> psi_q;
            bf_eval_negacyclic_weights_fp3(chk_u.data(), theta_v8[q], psi_q);
            phi_v8[q].resize(1024 * 64);
            for (int g = 0; g < 1024; ++g)
                for (int u = 0; u < 64; ++u)
                    phi_v8[q][g * 64 + u] = eq_g[g] * psi_q[u];
        }

        vector<i64> dv8_one(size_t(m.r_dz_v8_one / 5) * 64, 0LL);
        par_for(T, [&](int t) {
            i64 acc[6][6][7] = {};
            for (int g = 0; g < 1024; ++g) {
                i8 zp[6][64];
                for (int lz = 0; lz < 6; ++lz) {
                    const i8 *rp = w0.ring(size_t(m.off_z_star + (t * 1024 + g) * 6 + lz), zp[lz]);
                    if (rp != zp[lz]) std::copy_n(rp, 64, zp[lz]);
                }
                for (int u = 0; u < 64; ++u) {
                    Fp3 p0 = phi_v8[0][g * 64 + u], p1 = phi_v8[1][g * 64 + u];
                    u64 coords[6] = {p0.a, p0.b, p0.c, p1.a, p1.b, p1.c};
                    for (int qc = 0; qc < 6; ++qc) {
                        u64 v = coords[qc];
                        for (int m9 = 0; m9 < 7 && v != 0; ++m9, v >>= 9) {
                            i64 wm = i64(v & 511ULL);
                            for (int lz = 0; lz < 6; ++lz)
                                acc[qc][lz][m9] += wm * zp[lz][u];
                        }
                    }
                }
            }
            for (int qc = 0; qc < 6; ++qc)
                for (int lz = 0; lz < 6; ++lz)
                    for (int m9 = 0; m9 < 7; ++m9)
                        dv8_one[(qc * T + t) * 42 + lz * 7 + m9] = acc[qc][lz][m9];
        });
        for (int gb = 0; gb < m.r_dz_v8_one / 5; ++gb)
            pack_ring_planar_i64(&dv8_one[gb * 64], 5, &w0[size_t(m.off_dz_v8_one + gb * 5) * 64]);

        Fp3 two31_f = Fp3::from(1LL << 31);
        for (int q = 0; q < 2; ++q) {
            array<array<i128, 60>, 3> lv8 = {};
            for (int coord = 0; coord < 3; ++coord)
                for (int t = 0; t < T; ++t)
                    for (int lz = 0; lz < 6; ++lz)
                        for (int m9 = 0; m9 < 7; ++m9) {
                            u64 basis3[3]{};
                            basis3[coord] = fp61_reduce(P85[lz] << (9 * m9));
                            Fp3 term = m_star[t] * Fp3{basis3[0], basis3[1], basis3[2]};
                            u64 t3[3] = {term.a, term.b, term.c};
                            int idx = ((q * 3 + coord) * T + t) * 42 + lz * 7 + m9;
                            int r0 = m.off_dz_v8_one + (idx / 64) * 5, e = idx % 64;
                            for (int pl = 0; pl < 5; ++pl) {
                                i64 d = w0[size_t(r0 + pl) * 64 + e];
                                for (int oc = 0; oc < 3; ++oc)
                                    accumulate_radix4_limbs(lv8[oc].data(), u128(t3[oc]) * P85[pl], d);
                            }
                        }

            array<Fp3, 64> tp;
            tp[0] = Fp3::one();
            for (int i = 1; i < 64; ++i) tp[i] = tp[i - 1] * theta_v8[q];
            for (int u = 0; u < 64; ++u) {
                Fp3 neg_t = Fp3::zero() - tp[u];
                if (neg_t == Fp3::zero()) continue;
                Fp3 c_hi = neg_t * two31_f;
                Fp3 b_lo[3] = {neg_t, {fp61_reduce(u128(5) * neg_t.c), neg_t.a, neg_t.b},
                               {fp61_reduce(u128(5) * neg_t.b), fp61_reduce(u128(5) * neg_t.c), neg_t.a}};
                Fp3 b_hi[3] = {c_hi, {fp61_reduce(u128(5) * c_hi.c), c_hi.a, c_hi.b},
                               {fp61_reduce(u128(5) * c_hi.b), fp61_reduce(u128(5) * c_hi.c), c_hi.a}};
                for (int coord = 0; coord < 3; ++coord) {
                    u64 blo3[3] = {b_lo[coord].a, b_lo[coord].b, b_lo[coord].c};
                    u64 bhi3[3] = {b_hi[coord].a, b_hi[coord].b, b_hi[coord].c};
                    for (int l = 0; l < 5; ++l)
                        for (int pb = 0; pb < 4; ++pb) {
                            int rl = m.off_ev8_star + ((2 * coord + 0) * 5 + l) * 4 + pb;
                            int rh = m.off_ev8_star + ((2 * coord + 1) * 5 + l) * 4 + pb;
                            i64 dl = w0[size_t(rl) * 64 + u];
                            i64 dh = w0[size_t(rh) * 64 + u];
                            u128 p85_lp = P85[l + pb];
                            for (int oc = 0; oc < 3; ++oc) {
                                accumulate_radix4_limbs(lv8[oc].data(), u128(blo3[oc]) * p85_lp, dl);
                                accumulate_radix4_limbs(lv8[oc].data(), u128(bhi3[oc]) * p85_lp, dh);
                            }
                        }
                }
            }
            for (int oc = 0; oc < 3; ++oc)
                pack_exact_radix4_carries_wide(lv8[oc], PRIME61, 0ULL,
                                               &w0[size_t(m.off_p61_post + (q * 3 + oc) * 5) * 64]);
        }
    }

    // 10. Run Causality-Sound `R_36` (`K0_36`) Outer Cascade on the Single Folded Terminal Block!
    std::unique_ptr<BlockFoldHop0Bridge> bridge;
    auto ensure_bridge = [&](const ScalarBridgeChallenges &sb_chal) -> BlockFoldHop0Bridge & {
        if (!bridge) {
            bridge = std::make_unique<BlockFoldHop0Bridge>(
                sh, rel, m, bf_pk, folder, v4_rlc, v4_adj, v5_chal, v5_adj,
                c_blk, c_blk_slots, mix_a, mix_d, gamma_v6, bus_link_w, bus_pins,
                gamma_bus, rho_x, rho_y, c_mp1, c_mq1, c_mp2, c_mq2, r_top2,
                proof.stage1_masked_claim, proof.stage2_masked_claim, proof.stage2_end,
                rhs_x, rhs_y, r_in, r_blk, m_star, theta_v8, sb_chal);
            bridge->init_prover_slots();
            bf_pk.release_pages();
        }
        return *bridge;
    };

    Hop0Tiling tiling;
    const auto &s0 = spec.steps[0];
    int vars0 = 3 + int(std::bit_width(unsigned(s0.r_col - 1))) + int(std::bit_width(unsigned(s0.m_cols - 1)));
    tiling.tile_rings = (ws.opening_tile_rings <= 0) ? 0 : std::min(ws.opening_tile_rings, 128);
    tiling.rounds = (ws.opening_tile_rings <= 0)
                        ? 0
                        : (ws.opening_rounds ? ws.opening_rounds
                                             : 3 * std::clamp((vars0 - 15 + 2) / 3, 2, 3));
    tiling.extra_slots = [&](const ScalarBridgeChallenges &sb_chal, int lo, int hi, K0_36 *q_range) {
        ensure_bridge(sb_chal).fill_extra_slots(lo, hi, q_range);
    };
    tiling.release = [&]() {
        w0.release();
        bridge.reset();
        bf_pk.release_pages();
    };

    // Pack combined Stage-1 + Stage-2 Libra evaluation carries over `(r_s1 || r_s2)`:
    // Since `r_s2` is drawn strictly after `r_s1` and `exp_lib1` are fixed, and `libra_s2` holds
    // independent degree-2 polynomials in `r_s2` committed in `u_libra` before `r_s1`,
    // `libra_s1(r_s1) + libra_s2(r_s2) == exp_lib1 + exp_lib2` has soundness error `<= 2 / |Fp3|`.
    vector<Fp3> r_s12;
    r_s12.reserve(m.n_s1_rounds + m.n_s2_rounds);
    r_s12.insert(r_s12.end(), r_s1.begin(), r_s1.end());
    r_s12.insert(r_s12.end(), r_s2.begin(), r_s2.end());
    Fp3 exp_lib12 = exp_lib1 + exp_lib2;
    pack_libra_s1_exact_carries(r_s12, 2, {}, ulibra_planar.data(), exp_lib12,
                                &ulibra_planar[size_t(spec.bank.committed()) * 64]);

    prove_hop0_and_cascade_zk(
        m.h0, 1 /* b_blks_for_sb = 1! */, T, K, spec, pk,
        [&](const ScalarBridgeChallenges &sb_chal, ProverHop0BridgeBuf &bridge_out) {
            ensure_bridge(sb_chal).fill_scalar(bridge_out);
        },
        r_s12, 2, exp_lib12, libras_k0, ulibra_planar, w0, zk_seed, tr.h, proof, tiling);

    lap(tm.outer_cap_ms);
    tm.total_prove_ms = now_ms() - t_all;
    if (timings_out) *timings_out = tm;
    return proof;
}

// ============================================================================
// Standalone Sub-10ms Zero-GPU Verifier: `verify_streamed_block_fold_zk`
// ============================================================================
template <class VerifierWs>
inline const char *verify_streamed_block_fold_zk(
    VerifierWs &vws, const PublicStatement &stmt, std::span<const u8> raw_proof_bytes,
    VerifyTimings *vt_out) {

    double t_start = now_ms();
    const StreamedRelation &rel = *vws.relation;
    const auto &cone = vws.cone;
    const auto &sh = vws.shape;
    const int K = sh.K, T = sh.T, B = sh.B_blks, Rank = sh.Rank;
    const auto m = rel.block_fold_meta();
    const auto &spec = vws.spec_spliff;
    const auto &pk = vws.pk_spliff;

    if (stmt.pub.size() != sh.pub_u64_count())
        return "public_statement_size_mismatch";
    if (raw_proof_bytes.size() < 64)
        return "truncated_header";
    if (raw_proof_bytes[5] != 3)
        return "invalid_arm_mode";

    SuccinctProofWire proof;
    if (!proof.deserialize(raw_proof_bytes, spec, m.n_s1_rounds, m.n_s2_rounds))
        return "wire_decode_or_canonical_residue";
    if (proof.arity_k != u16(K) || proof.total_instances != u32(sh.total_instances))
        return "shape_mismatch";
    if (proof.cone_sha256 != cone.cone_sha256)
        return "cone_sha256_mismatch";

    // 1. Replay Transcript up through Stage 1:
    TranscriptV2 tr;
    Hash j_seed = tr.bind_u1(cone, stmt, 3, proof.u1_pre_j, proof.u_libra);
    vws.bin1_key.expand(j_seed);
    auto bus_w = bf_bus_weights_fp3(j_seed, rel.bus.width());
    auto bus_pins = bf_bus_pin_values_fp3(rel.bus, bus_w);

    Int8Folder folder(K, T, sh.m_padded, false);
    tr.bind_u2_and_sample_alpha(proof.u2_post_j, folder);
    if (!rel.fits_field(folder))
        return "prime61_wrap_guard";
    vector<Fp3> mix_a, mix_d, gamma_out(sh.outputs), gamma_tie(sh.pub_ties);
    Fp3 gamma_v6 = Fp3::zero();
    tr.sample_stage1_mixers(T, mix_a, mix_d, gamma_v6, gamma_out, gamma_tie);

    if (!proof.stage1_masked_claim.valid() || !proof.stage1_end.x.valid() || !proof.stage1_end.y.valid())
        return "stage1_sumcheck";
    tr.h.put(proof.stage1_masked_claim);
    vector<Fp3> r_s1(m.n_s1_rounds);
    Fp3 claim1 = proof.stage1_masked_claim;
    for (int i = 0; i < m.n_s1_rounds; ++i) {
        RoundFp3 q = proof.stage1_rounds[i];
        q.at1 = claim1 - q.at0;
        if (!q.valid()) return "stage1_sumcheck";
        tr.h.put(i);
        tr.h.put(q.at0);
        tr.h.put(q.leading);
        r_s1[i] = SampleFp3(tr.h).field();
        claim1 = q.eval(r_s1[i]);
    }
    Fp3 exp_lib1 = claim1 - proof.stage1_end.prod();
    tr.h.put(proof.stage1_end);

    // 2. Replay Stage-2 (`V8` + `ColumnBus`) Sumcheck & Evaluate Streamed Verifier Claims:
    Hash tr_s1_end = tr.h;
    Fp3 r_top1, c_mp1, c_mq1;
    compute_disjoint_mask_coeffs(r_s1, r_top1, c_mp1, c_mq1);
    Fp3 scale_data1 = Fp3::one() - r_top1;

    tr.h.put(u32(0x42465332u)); // "BFS2"
    SampleFp3 smp2(tr.h);
    Fp3 rho_x = smp2.field(), rho_y = smp2.field();
    vector<Fp3> bus_link_w(rel.bus.links.size()), gamma_bus(m.num_ports);
    for (auto &w : bus_link_w) w = smp2.field();
    for (auto &w : gamma_bus) w = smp2.field();

    if (!proof.stage2_masked_claim.valid() || !proof.stage2_end.valid())
        return "stage2_sumcheck";
    tr.h.put(proof.stage2_masked_claim);
    vector<Fp3> r_s2(m.n_s2_rounds);
    Fp3 claim2 = proof.stage2_masked_claim;
    for (int i = 0; i < m.n_s2_rounds; ++i) {
        RoundFp3 q = proof.stage2_rounds[i];
        q.at1 = claim2 - q.at0;
        if (!q.valid()) return "stage2_sumcheck";
        tr.h.put(1000 + i);
        tr.h.put(q.at0);
        tr.h.put(q.leading);
        r_s2[i] = SampleFp3(tr.h).field();
        claim2 = q.eval(r_s2[i]);
    }
    Fp3 exp_lib2 = claim2 - proof.stage2_end;
    tr.h.put(proof.stage2_end);

    std::span<const Fp3> r_in(r_s2.data(), 16);
    std::span<const Fp3> r_blk(r_s2.data() + 16, m.d_B);
    auto vclaims = rel.eval_verifier_claims(
        std::span<const Fp3>(r_s1.data(), sh.bits), r_in, r_blk, scale_data1,
        folder, mix_a, mix_d, tr_s1_end);
    Fp3 rhs_x = proof.stage1_end.x - scale_data1 * vclaims.pub_terms.x;
    Fp3 rhs_y = proof.stage1_end.y - scale_data1 * (vclaims.pub_terms.y - gamma_v6 * vclaims.active_gate_sum);
    Fp3 u1_mle = vclaims.u1_mle;
    Fp3 u2_mle = Fp3::zero();
    if (m.num_ports > 0) {
        auto eq_lo8 = build_eq_fp3(r_in.first(8));
        auto eq_hi8 = build_eq_fp3(r_in.subspan(8));
        vector<Fp3> eq_b = r_blk.empty() ? vector<Fp3>{Fp3::one()} : build_eq_fp3(r_blk);
        for (int p = 0; p < m.num_ports; ++p) {
            Fp3 acc = Fp3::zero();
            for (size_t i = 0; i < rel.bus.rows[p].size(); ++i) {
                int row = rel.bus.rows[p][i];
                acc = acc + bus_w[i] * (eq_b[row >> 16] * eq_hi8[(row >> 8) & 255] * eq_lo8[row & 255]);
            }
            u2_mle = u2_mle + gamma_bus[p] * acc;
        }
    }
    Fp3 u_comb_mle = u1_mle + u2_mle;
    vector<Fp3> m_star(T);
    for (int t = 0; t < T; ++t)
        m_star[t] = u_comb_mle * (rho_x * mix_a[t] + rho_y * mix_d[t]);

    Fp3 r_top2, c_mp2, c_mq2;
    compute_stage2_mask_coeffs(r_s2, r_top2, c_mp2, c_mq2);
    auto v5_chal = BlockFoldV5Challenges::sample(tr.h, T);
    BlockFoldV5SlotAdjoints v5_adj(vws.bin1_key, v5_chal);

    // 3. Absorb `u3_post_s1` & Sample `c_0..c_{B-1}`, `v4_rlc` (`B_term = 1`!), `theta_v8[0..1]`:
    tr.h.bytes(proof.u3_post_s1.data(), sizeof(proof.u3_post_s1));
    vector<array<i8, 64>> c_blk(B);
    vector<array<K0_36, 8>> c_blk_slots(B);
    {
        const auto &ring = ring36();
        for (int b = 0; b < B; ++b) {
            c_blk[b] = sample_challenge_c64(tr.h, "bf_c64", b);
            u64 p64[64];
            for (int u = 0; u < 64; ++u) p64[u] = q36_from_signed(c_blk[b][u]);
            c_blk_slots[b] = ring.poly_to_slots_k0(p64);
        }
    }
    auto v4_rlc = V4FullRlcChallenges::sample(tr.h, 1 /* B_term = 1! */, T, Rank);
    array<Fp3, 2> theta_v8;
    {
        SampleFp3 sth(tr.h);
        theta_v8[0] = sth.field();
        theta_v8[1] = sth.field();
    }
    FullCodewordV4Adjoints v4_adj(Rank, vws.b4_key, v4_rlc, true /* coeff_domain_c */, true /* 12-core parallel! */);

    BlockFoldPublicKeys bf_pk(false);
    std::unique_ptr<BlockFoldHop0Bridge> bridge;
    auto ensure_bridge = [&](const ScalarBridgeChallenges &sb_chal) -> const BlockFoldHop0Bridge & {
        if (!bridge) {
            bridge = std::make_unique<BlockFoldHop0Bridge>(
                sh, rel, m, bf_pk, folder, v4_rlc, v4_adj, v5_chal, v5_adj,
                c_blk, c_blk_slots, mix_a, mix_d, gamma_v6, bus_link_w, bus_pins,
                gamma_bus, rho_x, rho_y, c_mp1, c_mq1, c_mp2, c_mq2, r_top2,
                proof.stage1_masked_claim, proof.stage2_masked_claim, proof.stage2_end,
                rhs_x, rhs_y, r_in, r_blk, m_star, theta_v8, sb_chal);
        }
        return *bridge;
    };

    vector<Fp3> r_s12;
    r_s12.reserve(m.n_s1_rounds + m.n_s2_rounds);
    r_s12.insert(r_s12.end(), r_s1.begin(), r_s1.end());
    r_s12.insert(r_s12.end(), r_s2.begin(), r_s2.end());
    Fp3 exp_lib12 = exp_lib1 + exp_lib2;

    const char *err = verify_hop0_and_cascade_zk(
        m.h0, 1 /* b_blks_for_sb = 1! */, T, K, spec, pk,
        [&](const ScalarBridgeChallenges &sb_chal) {
            return ensure_bridge(sb_chal).rhs;
        },
        [&](const ScalarBridgeChallenges &sb_chal, int s0_r_col, const vector<K0_36> &eq_c,
            const vector<K0_36> &eq_r, const array<array<K0_36, 64>, 5> &eq_c64) {
            const auto &br = ensure_bridge(sb_chal);
            BlockFoldHop0Bridge::VerifierRingEval vre{s0_r_col - 3, eq_c, eq_r};
            return br.contract_verifier_scalar(vre, eq_c64);
        },
        r_s12, 2, exp_lib12, tr.h, proof,
        [&](const ScalarBridgeChallenges &sb_chal, int s0_r_col, const vector<K0_36> &eq_slot,
            const vector<K0_36> &eq_c, const vector<K0_36> &eq_r) {
            BlockFoldHop0Bridge::VerifierRingEval vre{s0_r_col - 3, eq_c, eq_r};
            return ensure_bridge(sb_chal).contract_verifier_extra_slots(vre, eq_slot);
        });
    if (err != nullptr)
        return err;

    double total_dt = now_ms() - t_start;
    if (vt_out) {
        vt_out->pub_fold_ms = 0.0;
        vt_out->core_verify_ms = total_dt;
        vt_out->total_verify_ms = total_dt;
    }
    return nullptr;
}

} // namespace spliff
