#pragma once
#ifdef __APPLE__
#ifdef PROVER
#ifndef SPLIFF_ENABLE_METAL
#define SPLIFF_ENABLE_METAL
#endif
#endif
#include "../../../prover/libspliff/include/spliff/stage1.hpp"
#else
#include "stage1_x86.hpp"
#endif
#include "cone_ir.hpp"
#include <fcntl.h>

namespace zkevm {

// ============================================================================
// Single-Source Osaka zkEVM — Certified Stage-1 `SharedBlockB4Key(Rank = 7)`
// ($n_{\mathrm{SIS}} = 1{,}792$) + `SharedBlockBin1(R = 256)` + Multi-Hop `R_36`
// (`Q36 = 2^36 - 303`, `K0_36 = F_{Q36^8}`) Split-Fold Outer Cascade & 128-Bit
// Integer CDT-11 Discrete-Gaussian Rejection Cap
// ============================================================================

static_assert(spliff::P_B4[0] == 2147483137u && spliff::P_B4[1] == 2147478017u);

constexpr u64 PROOF_MAGIC = 0x3256454b5a4b534fULL; // "OSKZKEV2"
constexpr u8 PROOF_VERSION = 6;
// Fiat-Shamir domain of the main transcript. The prover, the verifier and the
// forgery shells must agree on it, so each of them names this constant.
constexpr const char *TRANSCRIPT_DOMAIN = "osaka/zk_spliff_protocol/v6";

// Cubic univariate round polynomial g(X) = c0 + c1*X + c2*X^2 + c3*X^3 over Fp3.
// Wire elides c1 (reconstructed via c1 = claim - 2*c0 - c2 - c3 since g(0) + g(1) == claim).
struct CubicRound {
    Fp3 c0{}, c1{}, c2{}, c3{};
    bool valid() const { return c0.valid() && c1.valid() && c2.valid() && c3.valid(); }
    Fp3 eval(Fp3 r) const { return c0 + r * (c1 + r * (c2 + r * c3)); }
};

// ============================================================================
// 1. 36-Bit Crandall Cyclotomic Ring R_36 = Z_{Q36}[X]/(X^64 + 1) & K0_36 = F_{Q36^8}
// ============================================================================
constexpr u64 Q36 = (1ULL << 36) - 303ULL; // 68719476433ULL (prime, = 1 mod 128)
constexpr u64 OMEGA36 = 56092626265ULL;    // OMEGA36^8 == -1 (mod Q36)

inline u64 q36_reduce(u128 x) {
    u128 y = u128(u64(x) & ((1ULL << 36) - 1ULL)) + (x >> 36) * 303ULL;
    u64 z = u64(y & ((1ULL << 36) - 1ULL)) + u64(y >> 36) * 303ULL;
    if (z >= 2 * Q36)
        z -= 2 * Q36;
    return z >= Q36 ? z - Q36 : z;
}
inline u64 q36_add(u64 a, u64 b) {
    u64 s = a + b;
    return s >= Q36 ? s - Q36 : s;
}
inline u64 q36_sub(u64 a, u64 b) {
    return a >= b ? a - b : (Q36 - b) + a;
}
inline u64 q36_mul(u64 a, u64 b) {
    return q36_reduce(u128(a) * u128(b));
}
inline u64 q36_from_i64(i64 v) {
    i64 r = v % i64(Q36);
    return r < 0 ? u64(r + i64(Q36)) : u64(r);
}
inline u64 q36_from_i128(i128 v) {
    i128 r = v % i128(Q36);
    return r < 0 ? u64(r + i128(Q36)) : u64(r);
}

struct K0_36 {
    array<u64, 8> c{};
    bool valid() const {
        for (u64 x : c)
            if (x >= Q36)
                return false;
        return true;
    }
    bool operator==(const K0_36 &) const = default;
    static K0_36 zero() { return {}; }
    static K0_36 one() { return {{1, 0, 0, 0, 0, 0, 0, 0}}; }
    static K0_36 from_i64(i64 v) { return {{q36_from_i64(v), 0, 0, 0, 0, 0, 0, 0}}; }
    K0_36 operator+(const K0_36 &y) const {
        K0_36 r;
        for (int i = 0; i < 8; i++)
            r.c[i] = q36_add(c[i], y.c[i]);
        return r;
    }
    K0_36 operator-(const K0_36 &y) const {
        K0_36 r;
        for (int i = 0; i < 8; i++)
            r.c[i] = q36_sub(c[i], y.c[i]);
        return r;
    }
    K0_36 scale(u64 s) const {
        K0_36 r;
        for (int i = 0; i < 8; i++)
            r.c[i] = q36_mul(c[i], s);
        return r;
    }
    K0_36 operator*(const K0_36 &y) const {
        u128 lo[8] = {}, hi[7] = {};
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++) {
                u128 prod = u128(c[i]) * u128(y.c[j]);
                if (i + j < 8)
                    lo[i + j] += prod;
                else
                    hi[i + j - 8] += prod;
            }
        K0_36 r;
        for (int k = 0; k < 7; k++) {
            u64 hr = q36_reduce(hi[k]);
            r.c[k] = q36_reduce(lo[k] + u128(OMEGA36) * hr);
        }
        r.c[7] = q36_reduce(lo[7]);
        return r;
    }
};

// A key row contributes at most 19 ranks times eight slots to a
// contraction. Delay reduction until the whole row is accumulated.
// Each coefficient is below 19 * 8 * 8 * Q36^2 < 2^83.
struct SlotDot36 {
#ifdef __AVX512IFMA__
    // Each lane adds up to eight 52-bit low halves per input. Carry
    // every 256 inputs, well before a 64-bit lane can overflow.
    unsigned pending = 0;
    __m512i low{}, high{}, wrapLow{}, wrapHigh{};
    template<int I> void lane(const K0_36 &x, __m512i y) {
        auto v = _mm512_set1_epi64(x.c[I]);
        auto a = I == 0 ? y : _mm512_alignr_epi64(y,_mm512_setzero_si512(),8-I);
        low = _mm512_madd52lo_epu64(low,v,a);
        high = _mm512_madd52hi_epu64(high,v,a);
        if constexpr (I > 0) {
            auto b = _mm512_alignr_epi64(_mm512_setzero_si512(),y,8-I);
            wrapLow = _mm512_madd52lo_epu64(wrapLow,v,b);
            wrapHigh = _mm512_madd52hi_epu64(wrapHigh,v,b);
        }
    }
    void add(const K0_36 &x, const u64 *y) {
        if (++pending == 256) {
            carry();
            pending = 0;
        }
        auto v = _mm512_loadu_si512(y);
        lane<0>(x,v); lane<1>(x,v); lane<2>(x,v); lane<3>(x,v);
        lane<4>(x,v); lane<5>(x,v); lane<6>(x,v); lane<7>(x,v);
    }
    void carry() {
        high += _mm512_srli_epi64(low,52);
        wrapHigh += _mm512_srli_epi64(wrapLow,52);
        low &= _mm512_set1_epi64((1ULL<<52)-1);
        wrapLow &= _mm512_set1_epi64((1ULL<<52)-1);
    }
    K0_36 finish() const {
        K0_36 r;
        for (int i = 0; i < 8; ++i) {
            u128 a = u64(low[i])+(u128(high[i])<<52);
            u128 b = u64(wrapLow[i])+(u128(wrapHigh[i])<<52);
            r.c[i] = q36_reduce(a+u128(OMEGA36)*q36_reduce(b));
        }
        return r;
    }
#else
    u128 coeff[15]{};
    void add(const K0_36 &x, const u64 *y) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j)
                coeff[i+j] += u128(x.c[i])*y[j];
    }
    K0_36 finish() const {
        K0_36 r;
        for (int i = 0; i < 7; ++i)
            r.c[i] = q36_reduce(coeff[i]+u128(OMEGA36)*q36_reduce(coeff[i+8]));
        r.c[7] = q36_reduce(coeff[7]);
        return r;
    }
#endif
};

struct RoundK0_36 {
    K0_36 at0{}, at1{}, leading{};
    bool valid() const { return at0.valid() && at1.valid() && leading.valid(); }
    K0_36 eval(const K0_36 &r) const {
        return at0 + r * (at1 - at0 + (r - K0_36::one()) * leading);
    }
};

struct TailRing36 {
    static constexpr int EXP[8] = {1, 9, 5, 13, 3, 11, 7, 15};
    u64 w_pow[16]{};
    TailRing36() {
        w_pow[0] = 1;
        for (int k = 1; k < 16; k++)
            w_pow[k] = q36_mul(w_pow[k - 1], OMEGA36);
        require(w_pow[8] == Q36 - 1, "TailRing36 root check");
    }
    inline void partial_ntt(u64 *a) const {
        for (int j = 0; j < 32; j++) {
            u64 u = a[j], v = q36_mul(a[j + 32], w_pow[4]);
            a[j] = q36_add(u, v);
            a[j + 32] = q36_sub(u, v);
        }
        for (int b = 0; b < 2; b++) {
            u64 r = w_pow[b == 0 ? 2 : 6];
            u64 *p = a + b * 32;
            for (int j = 0; j < 16; j++) {
                u64 u = p[j], v = q36_mul(p[j + 16], r);
                p[j] = q36_add(u, v);
                p[j + 16] = q36_sub(u, v);
            }
        }
        for (int b = 0; b < 4; b++) {
            u64 r = w_pow[b == 0 ? 1 : b == 1 ? 5 : b == 2 ? 3 : 7];
            u64 *p = a + b * 16;
            for (int j = 0; j < 8; j++) {
                u64 u = p[j], v = q36_mul(p[j + 8], r);
                p[j] = q36_add(u, v);
                p[j + 8] = q36_sub(u, v);
            }
        }
    }
    inline void inv_partial_ntt(u64 *a) const {
        const u64 inv2 = (Q36 + 1) / 2;
        for (int b = 0; b < 4; b++) {
            u64 r_inv = w_pow[16 - (b == 0 ? 1 : b == 1 ? 5 : b == 2 ? 3 : 7)];
            u64 *p = a + b * 16;
            for (int j = 0; j < 8; j++) {
                u64 x = p[j], y = p[j + 8];
                p[j] = q36_mul(q36_add(x, y), inv2);
                p[j + 8] = q36_mul(q36_mul(q36_sub(x, y), inv2), r_inv);
            }
        }
        for (int b = 0; b < 2; b++) {
            u64 r_inv = w_pow[16 - (b == 0 ? 2 : 6)];
            u64 *p = a + b * 32;
            for (int j = 0; j < 16; j++) {
                u64 x = p[j], y = p[j + 16];
                p[j] = q36_mul(q36_add(x, y), inv2);
                p[j + 16] = q36_mul(q36_mul(q36_sub(x, y), inv2), r_inv);
            }
        }
        for (int j = 0; j < 32; j++) {
            u64 x = a[j], y = a[j + 32];
            a[j] = q36_mul(q36_add(x, y), inv2);
            a[j + 32] = q36_mul(q36_mul(q36_sub(x, y), inv2), w_pow[12]);
        }
    }
    inline K0_36 slot_to_k0(int s, const u64 *slot8) const {
        int e = EXP[s];
        K0_36 out{};
        for (int j = 0; j < 8; j++) {
            int je = j * e;
            out.c[je & 7] = q36_mul(slot8[j], w_pow[(je >> 3) & 15]);
        }
        return out;
    }
    inline void k0_to_slot(int s, const K0_36 &in, u64 *slot8) const {
        int e = EXP[s];
        for (int j = 0; j < 8; j++) {
            int je = j * e;
            int q = (je >> 3) & 15;
            u64 wInv = (q == 0) ? 1ULL : w_pow[16 - q];
            slot8[j] = q36_mul(in.c[je & 7], wInv);
        }
    }
    inline array<K0_36, 8> poly_to_slots_k0(const u64 *poly64) const {
        u64 tmp[64];
        std::copy_n(poly64, 64, tmp);
        partial_ntt(tmp);
        array<K0_36, 8> out;
        for (int s = 0; s < 8; s++)
            out[s] = slot_to_k0(s, tmp + s * 8);
        return out;
    }
    inline void k0_slots_to_poly(const array<K0_36, 8> &sl, u64 *poly64) const {
        for (int s = 0; s < 8; s++)
            k0_to_slot(s, sl[s], poly64 + s * 8);
        inv_partial_ntt(poly64);
    }
};

inline const TailRing36 &ring36() {
    static const TailRing36 r;
    return r;
}

inline void negacyclic_mul64_i64(const i8 *c, const i64 *d, i64 *acc) {
    for (int i = 0; i < 64; i++) {
        i64 ci = c[i];
        if (!ci)
            continue;
        for (int j = 0; j < 64 - i; j++)
            acc[i + j] += ci * d[j];
        for (int j = 64 - i; j < 64; j++)
            acc[i + j - 64] -= ci * d[j];
    }
}

// Exact non-degenerate degree-0 pairing over R_36 (`(sum_s alpha[s] * Psi(w)[s]).c[0] == <v, w> mod Q36`)!
inline array<K0_36, 8> vec64ToK0Dual36(const TailRing36 &ring, const u64 *v64) {
    u64 g[64];
    std::copy_n(v64, 64, g);
    const u64 inv2 = (Q36 + 1) / 2;
    {
        u64 r_inv = ring.w_pow[12];
        for (int j = 0; j < 32; j++) {
            u64 u = g[j], v = q36_mul(g[j + 32], r_inv);
            g[j] = q36_mul(q36_add(u, v), inv2);
            g[j + 32] = q36_mul(q36_sub(u, v), inv2);
        }
    }
    for (int b = 0; b < 2; b++) {
        u64 r_inv = ring.w_pow[16 - (b == 0 ? 2 : 6)];
        u64 *p = g + b * 32;
        for (int j = 0; j < 16; j++) {
            u64 u = p[j], v = q36_mul(p[j + 16], r_inv);
            p[j] = q36_mul(q36_add(u, v), inv2);
            p[j + 16] = q36_mul(q36_sub(u, v), inv2);
        }
    }
    for (int b = 0; b < 4; b++) {
        u64 r_inv = ring.w_pow[16 - (b == 0 ? 1 : b == 1 ? 5 : b == 2 ? 3 : 7)];
        u64 *p = g + b * 16;
        for (int j = 0; j < 8; j++) {
            u64 u = p[j], v = q36_mul(p[j + 8], r_inv);
            p[j] = q36_mul(q36_add(u, v), inv2);
            p[j + 8] = q36_mul(q36_sub(u, v), inv2);
        }
    }
    const u64 invOmega = q36_sub(0, ring.w_pow[7]);
    array<K0_36, 8> alpha{};
    for (int s = 0; s < 8; s++) {
        int e = TailRing36::EXP[s];
        u64 cDual[8] = {};
        for (int j = 0; j < 8; j++) {
            int je = j * e;
            int deg = je & 7;
            int q = (je >> 3) & 15;
            u64 wInv = (q == 0) ? 1 : ring.w_pow[16 - q];
            cDual[deg] = q36_mul(g[s * 8 + j], wInv);
        }
        alpha[s].c[0] = cDual[0];
        for (int deg = 1; deg < 8; deg++)
            alpha[s].c[8 - deg] = q36_mul(cDual[deg], invOmega);
    }
    return alpha;
}

inline const auto &slotBasis36(const TailRing36 &ring) {
    struct BasisTable36 {
        array<array<K0_36, 8>, 64> img;
        explicit BasisTable36(const TailRing36 &r) {
            for (int j = 0; j < 64; j++) {
                u64 ej[64] = {};
                ej[j] = 1;
                img[j] = vec64ToK0Dual36(r, ej);
            }
        }
    };
    static const BasisTable36 tbl(ring);
    return tbl.img;
}

inline array<K0_36, 64> k0SlotWeightsToCoeff64(const TailRing36 &ring, const K0_36 *eqSlot) {
    const auto &basis = slotBasis36(ring);
    array<K0_36, 64> out{};
    for (int j = 0; j < 64; j++) {
        K0_36 acc = K0_36::zero();
        for (int s = 0; s < 8; s++)
            acc = acc + eqSlot[s] * basis[j][s];
        out[j] = acc;
    }
    return out;
}

inline void decompBase85(i128 x, int digits, i8 *out) {
    for (int l = 0; l < digits; l++) {
        i64 r = i64(x % 85);
        if (r < 0)
            r += 85;
        if (r > 42)
            r -= 85;
        out[l] = i8(r);
        x = (x - r) / 85;
    }
    require(x == 0, "decompBase85 residual overflow");
}

inline void pack_ring_planar_i64(const i64 *vals64, int nPlanes, i8 *dstRings) {
    for (int j = 0; j < 64; j++) {
        i8 dig[14];
        decompBase85(i128(vals64[j]), nPlanes, dig);
        for (int l = 0; l < nPlanes; l++)
            dstRings[size_t(l) * 64 + j] = dig[l];
    }
}

inline void pack_ring_planar_i128(const i128 *vals64, int nPlanes, i8 *dstRings) {
    for (int j = 0; j < 64; j++) {
        i8 dig[18];
        decompBase85(vals64[j], nPlanes, dig);
        for (int l = 0; l < nPlanes; l++)
            dstRings[size_t(l) * 64 + j] = dig[l];
    }
}

inline void pack_ring_planar_u36_slots(const u64 *slotsU36 /* [64] = 8 K0_36 elems */, i8 *dstRings6) {
    array<K0_36, 8> sl;
    for (int s = 0; s < 8; s++)
        std::copy_n(slotsU36 + s * 8, 8, sl[s].c.data());
    u64 poly64[64];
    ring36().k0_slots_to_poly(sl, poly64);
    i64 centered[64];
    for (int j = 0; j < 64; j++)
        centered[j] = (poly64[j] > (Q36 >> 1)) ? (i64(poly64[j]) - i64(Q36)) : i64(poly64[j]);
    pack_ring_planar_i64(centered, 6, dstRings6);
}

// ============================================================================
// 2. Hardware AES-CTR Streamed R_36 Matrix Key (`StreamKey36`)
//    Slot-space commitment with pre-expanded shared `a_slots` + lazy u128!
// ============================================================================
struct AesCtr128 {
#ifdef __APPLE__
    uint8x16_t rk[11];
    explicit AesCtr128(const Digest &seed) {
        Hash h("osaka/aes128_key_schedule/v2");
        h.bytes(seed.data(), 32);
        u8 raw[176];
        h.get(raw, sizeof(raw), 0);
        for (int i = 0; i < 11; i++)
            rk[i] = vld1q_u8(raw + i * 16);
    }
    inline void blocks4(u64 ctr, u64 dom, uint8x16_t &b0, uint8x16_t &b1, uint8x16_t &b2,
                        uint8x16_t &b3) const {
        u64 p0[2] = {ctr + 0, dom}, p1[2] = {ctr + 1, dom};
        u64 p2[2] = {ctr + 2, dom}, p3[2] = {ctr + 3, dom};
        b0 = vreinterpretq_u8_u64(vld1q_u64(p0));
        b1 = vreinterpretq_u8_u64(vld1q_u64(p1));
        b2 = vreinterpretq_u8_u64(vld1q_u64(p2));
        b3 = vreinterpretq_u8_u64(vld1q_u64(p3));
        for (int r = 0; r < 9; r++) {
            b0 = vaesmcq_u8(vaeseq_u8(b0, rk[r]));
            b1 = vaesmcq_u8(vaeseq_u8(b1, rk[r]));
            b2 = vaesmcq_u8(vaeseq_u8(b2, rk[r]));
            b3 = vaesmcq_u8(vaeseq_u8(b3, rk[r]));
        }
        b0 = veorq_u8(vaeseq_u8(b0, rk[9]), rk[10]);
        b1 = veorq_u8(vaeseq_u8(b1, rk[9]), rk[10]);
        b2 = veorq_u8(vaeseq_u8(b2, rk[9]), rk[10]);
        b3 = veorq_u8(vaeseq_u8(b3, rk[9]), rk[10]);
    }
#elif !defined(__VAES__) || !defined(__AVX512F__)
    __m128i rk[11];
    explicit AesCtr128(const Digest &seed) {
        Hash h("osaka/aes128_key_schedule/v2");
        h.bytes(seed.data(),32);
        h.get(rk,sizeof(rk));
    }
    __m128i block(u64 ctr, u64 dom) const {
        auto v = _mm_xor_si128(_mm_set_epi64x(dom,ctr),rk[0]);
        for (int i = 1; i < 10; ++i) v = _mm_aesenc_si128(v,rk[i]);
        return _mm_aesenclast_si128(v,rk[10]);
    }
#else
    __m512i rk[11];
    explicit AesCtr128(const Digest &seed) {
        Hash h("osaka/aes128_key_schedule/v2");
        h.bytes(seed.data(), 32);
        u8 raw[176];
        h.get(raw, sizeof(raw));
        for (int i = 0; i < 11; ++i)
            rk[i] = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)(raw+16*i)));
    }
    __m512i blocks4(u64 ctr, u64 dom) const {
        auto v = _mm512_set_epi64(dom,ctr+3,dom,ctr+2,dom,ctr+1,dom,ctr);
        v = _mm512_xor_si512(v,rk[0]);
        for (int i = 1; i < 10; ++i) v = _mm512_aesenc_epi128(v,rk[i]);
        return _mm512_aesenclast_epi128(v,rk[10]);
    }
#endif
};

struct StreamKey36 {
    Digest seed{};
    StreamKey36() = default;
    StreamKey36(const char *domain, int stepId) {
        Hash h(domain);
        h.put(stepId);
        seed = h.digest();
    }

    static constexpr int CHUNK = 2048;

    // Independent key for each chunk. Within a chunk, local ring, matrix
    // row and rejection-sampling counter occupy disjoint counter bits.
    inline void expand_poly(int row, int r, u64 *out64) const {
        struct Cache {
            Digest base{};
            int chunk = -1;
            AesCtr128 aes{base};
        };
        thread_local Cache cache;
        if (cache.chunk != r / CHUNK || cache.base != seed) {
            cache.base = seed;
            cache.chunk = r / CHUNK;
            Hash h("osaka/r36/chunk/v4");
            h.put(seed);
            h.put(u64(cache.chunk));
            cache.aes = AesCtr128(h.digest());
        }
        const auto &aes = cache.aes;
        u64 dom = (u64(row) << 32) | 0x4f534b36ULL;
        int filled = 0;
        for (u64 ctr = u64(r % CHUNK) << 32; filled < 64; ctr += 4) {
#ifdef __APPLE__
            uint8x16_t b0, b1, b2, b3;
            aes.blocks4(ctr, dom, b0, b1, b2, b3);
            // The common case accepts all eight outputs. Keep the
            // original rejection order when any candidate exceeds Q36.
            auto mask = vdupq_n_u64((1ULL<<36)-1);
            uint64x2_t a = vreinterpretq_u64_u8(b0)&mask;
            uint64x2_t b = vreinterpretq_u64_u8(b1)&mask;
            uint64x2_t c = vreinterpretq_u64_u8(b2)&mask;
            uint64x2_t d = vreinterpretq_u64_u8(b3)&mask;
            auto limit = vdupq_n_u64(Q36);
            auto reject = vcgeq_u64(a,limit)|vcgeq_u64(b,limit)|
                          vcgeq_u64(c,limit)|vcgeq_u64(d,limit);
            if (filled <= 56 && !(reject[0]|reject[1])) {
                vst1q_u64(out64+filled,a);
                vst1q_u64(out64+filled+2,b);
                vst1q_u64(out64+filled+4,c);
                vst1q_u64(out64+filled+6,d);
                filled += 8;
            } else {
                for (auto pair : {a,b,c,d})
                    for (int i = 0; i < 2 && filled < 64; ++i)
                        if (pair[i] < Q36) out64[filled++] = pair[i];
            }
#elif !defined(__VAES__) || !defined(__AVX512F__)
            for (int i = 0; i < 4; ++i) {
                u64 candidates[2];
                _mm_storeu_si128((__m128i *)candidates,aes.block(ctr+i,dom));
                for (auto x : candidates) {
                    x &= (1ULL<<36)-1;
                    if (x < Q36 && filled < 64) out64[filled++] = x;
                }
            }
#else
            auto v = _mm512_and_si512(aes.blocks4(ctr,dom),_mm512_set1_epi64((1ULL<<36)-1));
            unsigned keep = _mm512_cmplt_epi64_mask(v,_mm512_set1_epi64(Q36));
            if (keep == 255 && filled <= 56) {
                _mm512_storeu_si512(out64+filled,v);
                filled += 8;
            } else {
                alignas(64) u64 tmp[8];
                _mm512_store_si512(tmp,v);
                for (; keep && filled < 64; keep &= keep-1)
                    out64[filled++] = tmp[std::countr_zero(keep)];
            }
#endif
        }
    }

    // Pre-expand the shared matrix for wide batches. Single-column roots
    // stream their key, including roots spanning many chunks.
    template <class TIn>
    void commit_cols_fast_slots(const TIn *w, size_t wLen, int mCols, int rCol, int kb,
                                vector<u64> &tOut) const {
        const auto &ring = ring36();
        tOut.assign(size_t(mCols) * kb * 64, 0ULL);

#ifdef __AVX512IFMA__
        // Partition the ring axis for narrow commitments. Wide ones
        // partition the columns and reuse the shared matrix.
        const int tiles = mCols >= 12 ? 1 : std::clamp(rCol/64,1,omp_get_max_threads());
        vector<u64> sums(size_t(tiles)*tOut.size());
        vector<u64> matrix;
        if (mCols >= 12) {
            matrix.resize(size_t(rCol)*kb*64);
            par(rCol,[&](int r) {
                for (int k = 0; k < kb; ++k)
                    expand_poly(k,r,matrix.data()+(size_t(r)*kb+k)*64);
            });
        }
        par(tiles*mCols,[&](int task) {
            int col = task%mCols, tile = task/mCols;
            vector<SlotDot36> acc(kb*8);
            u64 raw[64];
            int begin = rCol*tile/tiles, end = rCol*(tile+1)/tiles;
            for (int r = begin; r < end; ++r) {
                size_t offset = (size_t(col)*rCol+r)*64;
                bool live = false;
                for (int i = 0; i < 64; ++i) {
                    i64 v = offset+i < wLen ? w[offset+i] : 0;
                    live |= v != 0;
                    raw[i] = q36_from_i64(v);
                }
                if (!live) continue;
                auto sl = ring.poly_to_slots_k0(raw);
                for (int k = 0; k < kb; ++k) {
                    if (matrix.empty()) expand_poly(k,r,raw);
                    auto a = matrix.empty() ? raw : matrix.data()+(size_t(r)*kb+k)*64;
                    for (int s = 0; s < 8; ++s)
                        acc[k*8+s].add(sl[s],a+s*8);
                }
            }
            for (int i = 0; i < kb*8; ++i)
                std::copy_n(acc[i].finish().c.data(),8,sums.data()+(size_t(task)*kb*8+i)*8);
        });
        for (size_t i = 0; i < sums.size(); ++i)
            tOut[i%tOut.size()] = q36_add(tOut[i%tOut.size()],sums[i]);
#else
        if (mCols >= 12) {
            vector<K0_36> aSlots(size_t(rCol) * kb * 8);
            par(std::min(12, std::max(1, rCol / 32)), [&](int tid) {
                int nt = std::min(12, std::max(1, rCol / 32));
                int r0 = (rCol * tid) / nt, r1 = (rCol * (tid + 1)) / nt;
                u64 raw64[64];
                for (int r = r0; r < r1; r++) {
                    for (int k = 0; k < kb; k++) {
                        expand_poly(k, r, raw64);
                        for (int s = 0; s < 8; s++)
                            std::copy_n(raw64 + s * 8, 8, aSlots[(size_t(r) * kb + k) * 8 + s].c.data());
                    }
                }
            });

            int nt = std::min(12, mCols);
            par(nt, [&](int tid) {
                int c0 = (mCols * tid) / nt, c1 = (mCols * (tid + 1)) / nt;
                vector<array<u128, 8>> accLo(size_t(kb) * 8);
                vector<array<u128, 7>> accHi(size_t(kb) * 8);
                u64 raw64[64];
                for (int col = c0; col < c1; col++) {
                    for (auto &x : accLo)
                        x.fill(0);
                    for (auto &x : accHi)
                        x.fill(0);
                    for (int r = 0; r < rCol; r++) {
                        size_t base = (size_t(col) * rCol + r) * 64;
                        bool anyNz = false;
                        for (int j = 0; j < 64; j++) {
                            i64 v = (base + j < wLen) ? i64(w[base + j]) : 0;
                            anyNz |= (v != 0);
                            raw64[j] = q36_from_i64(v);
                        }
                        if (!anyNz)
                            continue;
                        auto wSl = ring.poly_to_slots_k0(raw64);
                        const K0_36 *ar = &aSlots[size_t(r) * kb * 8];
                        for (int k = 0; k < kb; k++) {
                            for (int s = 0; s < 8; s++) {
                                const u64 *pa = ar[k * 8 + s].c.data();
                                const u64 *pw = wSl[s].c.data();
                                u128 *lo = accLo[k * 8 + s].data();
                                u128 *hi = accHi[k * 8 + s].data();
                                for (int i = 0; i < 8; i++) {
                                    u128 ai = pa[i];
                                    for (int j = 0; j < 8; j++) {
                                        u128 p = ai * pw[j];
                                        if (i + j < 8)
                                            lo[i + j] += p;
                                        else
                                            hi[i + j - 8] += p;
                                    }
                                }
                            }
                        }
                    }
                    for (int k = 0; k < kb; k++) {
                        u64 *dst = &tOut[(size_t(col) * kb + k) * 64];
                        for (int s = 0; s < 8; s++) {
                            for (int d = 0; d < 7; d++) {
                                u64 hr = q36_reduce(accHi[k * 8 + s][d]);
                                dst[s * 8 + d] = q36_reduce(accLo[k * 8 + s][d] + u128(OMEGA36) * hr);
                            }
                            dst[s * 8 + 7] = q36_reduce(accLo[k * 8 + s][7]);
                        }
                    }
                }
            });
        } else {
            int nt = (rCol >= 64) ? 12 : 1;
            vector<vector<u64>> parts(nt, vector<u64>(tOut.size(), 0ULL));
            par(nt, [&](int tid) {
                int r0 = (rCol * tid) / nt, r1 = (rCol * (tid + 1)) / nt;
                if (r0 >= r1)
                    return;
                vector<K0_36> acc(size_t(mCols) * kb * 8, K0_36::zero());
                u64 raw64[64];
                vector<K0_36> ar(size_t(kb) * 8);
                for (int r = r0; r < r1; r++) {
                    for (int k = 0; k < kb; ++k) {
                        expand_poly(k, r, raw64);
                        for (int s = 0; s < 8; ++s)
                            std::copy_n(raw64 + s*8, 8, ar[k*8+s].c.data());
                    }
                    for (int col = 0; col < mCols; col++) {
                        size_t base = (size_t(col) * rCol + r) * 64;
                        for (int j = 0; j < 64; j++) {
                            i64 v = (base + j < wLen) ? i64(w[base + j]) : 0;
                            raw64[j] = q36_from_i64(v);
                        }
                        auto wSl = ring.poly_to_slots_k0(raw64);
                        for (int k = 0; k < kb; k++) {
                            size_t ib = (size_t(col) * kb + k) * 8;
                            for (int s = 0; s < 8; s++)
                                acc[ib + s] = acc[ib + s] + ar[k * 8 + s] * wSl[s];
                        }
                    }
                }
                for (int col = 0; col < mCols; col++)
                    for (int k = 0; k < kb; k++) {
                        size_t ib = (size_t(col) * kb + k) * 8;
                        u64 *dst = &parts[tid][(size_t(col) * kb + k) * 64];
                        for (int s = 0; s < 8; s++)
                            std::copy_n(acc[ib + s].c.data(), 8, dst + s * 8);
                    }
            });
            for (int tid = 0; tid < nt; tid++)
                for (size_t i = 0; i < tOut.size(); i++)
                    tOut[i] = q36_add(tOut[i], parts[tid][i]);
        }
#endif
    }

    void build_slot_functional(int rCol, int kb, const vector<array<K0_36, 8>> &alphaKs,
                               K0_36 *qSlotsOut /* [rCol * 8] */) const {
        int nt = std::min(12, std::max(1, rCol / 32));
        par(nt, [&](int tid) {
            int r0 = (rCol * tid) / nt, r1 = (rCol * (tid + 1)) / nt;
            u64 raw64[64];
            for (int r = r0; r < r1; r++) {
                array<K0_36, 8> sumS{};
                for (int k = 0; k < kb; k++) {
                    expand_poly(k, r, raw64);
                    for (int s = 0; s < 8; s++) {
                        K0_36 aks;
                        std::copy_n(raw64 + s * 8, 8, aks.c.data());
                        sumS[s] = sumS[s] + alphaKs[k][s] * aks;
                    }
                }
                for (int s = 0; s < 8; s++)
                    qSlotsOut[size_t(r) * 8 + s] = qSlotsOut[size_t(r) * 8 + s] + sumS[s];
            }
        });
    }

    K0_36 contract_verifier_fast_slots(int rCol, int kb, const K0_36 *eqR, const K0_36 *eqSlot8,
                                       const vector<array<K0_36, 8>> &alphaKs) const {
        require(kb > 0 && kb <= 19,"slot contraction rank");
        vector<array<K0_36, 8>> wKs(kb);
        for (int k = 0; k < kb; k++)
            for (int s = 0; s < 8; s++)
                wKs[k][s] = alphaKs[k][s] * eqSlot8[s];

        int nt = (rCol >= 256) ? 12 : 1;
        vector<K0_36> parts(nt, K0_36::zero());
        par(nt, [&](int tid) {
            int r0 = (rCol * tid) / nt, r1 = (rCol * (tid + 1)) / nt;
            K0_36 acc = K0_36::zero();
            u64 raw64[64];
            for (int r = r0; r < r1; r++) {
                SlotDot36 dot;
                for (int k = 0; k < kb; k++) {
                    expand_poly(k, r, raw64);
                    for (int s = 0; s < 8; s++)
                        dot.add(wKs[k][s],raw64+s*8);
                }
                acc = acc + eqR[r] * dot.finish();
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
// 3. Certified 128-Bit Integer CDT Discrete-Gaussian & Q192 Taylor Rejection
// ============================================================================
inline Digest osUrandom32() {
    Digest out{};
#ifdef _WIN32
    require(BCryptGenRandom(nullptr,out.data(),32,BCRYPT_USE_SYSTEM_PREFERRED_RNG)==0,"system RNG");
#else
    int fd = open("/dev/urandom", O_RDONLY);
    require(fd >= 0, "open /dev/urandom failed");
    ssize_t n = read(fd, out.data(), 32);
    close(fd);
    require(n == 32, "read /dev/urandom failed");
#endif
    return out;
}

// ============================================================================
// 4. Strict Non-Malleable Bit-Level Codec (`BitWriter` / `BitReader`)
// ============================================================================
inline int computeOptimalGolombK(const i64 *v, size_t n) {
    u64 maxZz = 0;
    for (size_t i = 0; i < n; i++) {
        u64 zz = v[i] >= 0 ? (u64(v[i]) << 1) : ((u64(-(v[i] + 1)) << 1) | 1ULL);
        maxZz = std::max(maxZz, zz);
    }
    int bestK = 0;
    u64 bestCost = ~0ULL;
    for (int k = 0; k <= 44; k++) {
        if ((maxZz >> k) > 4096)
            continue;
        u64 cost = 0;
        for (size_t i = 0; i < n; i++) {
            u64 zz = v[i] >= 0 ? (u64(v[i]) << 1) : ((u64(-(v[i] + 1)) << 1) | 1ULL);
            cost += (zz >> k) + 1 + u64(k);
        }
        if (cost < bestCost) {
            bestCost = cost;
            bestK = k;
        }
    }
    return bestK;
}

struct BitWriter {
    vector<u8> buf;
    u64 acc = 0;
    int bits = 0;

    void flushBits() {
        if (bits > 0) {
            buf.push_back(u8(acc & 0xff));
            acc = 0;
            bits = 0;
        }
    }
    void putByte(u8 b) {
        require(bits == 0, "BitWriter byte unaligned");
        buf.push_back(b);
    }
    void putBytes(const void *p, size_t n) {
        require(bits == 0, "BitWriter bytes unaligned");
        const u8 *s = static_cast<const u8 *>(p);
        buf.insert(buf.end(), s, s + n);
    }
    template <class U> void putPod(const U &x) { putBytes(&x, sizeof(x)); }

    inline void putBits(u64 val, int nb) {
        if (nb == 0)
            return;
        if (nb < 64)
            val &= (1ULL << nb) - 1ULL;
        int rem = nb;
        while (rem > 0) {
            int take = std::min(rem, 64 - bits);
            if (take == 64)
                acc = val;
            else
                acc |= (val & ((1ULL << take) - 1ULL)) << bits;
            bits += take;
            val >>= take;
            rem -= take;
            while (bits >= 8) {
                buf.push_back(u8(acc & 0xff));
                acc >>= 8;
                bits -= 8;
            }
        }
    }
    void putU36Vec(const u64 *v, size_t n) {
        flushBits();
        for (size_t i = 0; i < n; i++) {
            require(v[i] < Q36, "putU36Vec range");
            putBits(v[i], 36);
        }
        flushBits();
    }
    void putFp3Vec(const Fp3 *v, size_t n) {
        flushBits();
        for (size_t i = 0; i < n; i++) {
            require(v[i].valid(), "putFp3Vec invalid limb");
            putBits(v[i].a, 61);
            putBits(v[i].b, 61);
            putBits(v[i].c, 61);
        }
        flushBits();
    }
    void putRoundFp3Elided(const QuadRound &r) {
        Fp3 pair[2] = {r.at0, r.quad};
        putFp3Vec(pair, 2);
    }
    void putRoundFp3CubicElided(const CubicRound &r) {
        Fp3 tri[3] = {r.c0, r.c2, r.c3};
        putFp3Vec(tri, 3);
    }
    void putRoundK0Elided(const RoundK0_36 &r) {
        u64 tmp[16];
        std::copy_n(r.at0.c.data(), 8, tmp);
        std::copy_n(r.leading.c.data(), 8, tmp + 8);
        putU36Vec(tmp, 16);
    }
    void putGolombRice(const i64 *v, size_t n) {
        flushBits();
        int bestK = computeOptimalGolombK(v, n);
        putByte(u8(bestK));
        for (size_t i = 0; i < n; i++) {
            u64 zz = v[i] >= 0 ? (u64(v[i]) << 1) : ((u64(-(v[i] + 1)) << 1) | 1ULL);
            u64 q = zz >> bestK;
            u64 r = bestK > 0 ? (zz & ((1ULL << bestK) - 1ULL)) : 0;
            while (q >= 32) {
                putBits(0xffffffffULL, 32);
                q -= 32;
            }
            if (q > 0)
                putBits((1ULL << q) - 1ULL, int(q));
            putBits(0, 1);
            if (bestK > 0)
                putBits(r, bestK);
        }
        flushBits();
    }
};

struct BitReader {
    const u8 *data = nullptr;
    size_t len = 0;
    size_t bytePos = 0;
    int bitPos = 0;
    bool ok = true;

    BitReader(const u8 *d, size_t l) : data(d), len(l) {}

    bool getByte(u8 &out) {
        if (!ok || bitPos != 0 || bytePos >= len)
            return (ok = false);
        out = data[bytePos++];
        return true;
    }
    bool getBytes(void *dst, size_t n) {
        if (!ok || bitPos != 0 || bytePos + n > len)
            return (ok = false);
        memcpy(dst, data + bytePos, n);
        bytePos += n;
        return true;
    }
    template <class U> bool getPod(U &x) { return getBytes(&x, sizeof(x)); }

    inline bool getBit(int &b) {
        if (bytePos >= len)
            return (ok = false);
        b = (data[bytePos] >> bitPos) & 1;
        if (++bitPos == 8) {
            bitPos = 0;
            ++bytePos;
        }
        return true;
    }
    inline bool getBits(u64 &out, int nb) {
        out = 0;
        int shift = 0;
        while (shift < nb) {
            if (bytePos >= len)
                return (ok = false);
            int avail = 8 - bitPos;
            int take = std::min(nb - shift, avail);
            u64 chunk = (data[bytePos] >> bitPos) & ((1u << take) - 1u);
            out |= chunk << shift;
            shift += take;
            bitPos += take;
            if (bitPos == 8) {
                bitPos = 0;
                ++bytePos;
            }
        }
        return true;
    }
    bool alignByteCanonical() {
        if (!ok)
            return false;
        if (bitPos == 0)
            return true;
        if (bytePos >= len)
            return (ok = false);
        u8 highMask = u8(0xffu << bitPos);
        if ((data[bytePos] & highMask) != 0)
            return (ok = false);
        bitPos = 0;
        ++bytePos;
        return true;
    }
    bool getU36Vec(u64 *out, size_t n) {
        if (bitPos != 0)
            return (ok = false);
        for (size_t i = 0; i < n; i++) {
            u64 v = 0;
            if (!getBits(v, 36) || v >= Q36)
                return (ok = false);
            out[i] = v;
        }
        return alignByteCanonical();
    }
    bool getFp3Vec(Fp3 *out, size_t n) {
        if (bitPos != 0)
            return (ok = false);
        for (size_t i = 0; i < n; i++) {
            u64 a = 0, b = 0, c = 0;
            if (!getBits(a, 61) || a >= PRIME_P || !getBits(b, 61) || b >= PRIME_P ||
                !getBits(c, 61) || c >= PRIME_P)
                return (ok = false);
            out[i] = {a, b, c};
        }
        return alignByteCanonical();
    }
    bool getRoundFp3Elided(QuadRound &r) {
        Fp3 pair[2];
        if (!getFp3Vec(pair, 2))
            return false;
        r.at0 = pair[0];
        r.quad = pair[1];
        return true;
    }
    bool getRoundFp3CubicElided(CubicRound &r) {
        Fp3 tri[3];
        if (!getFp3Vec(tri, 3))
            return false;
        r.c0 = tri[0];
        r.c2 = tri[1];
        r.c3 = tri[2];
        return true;
    }
    bool getRoundK0Elided(RoundK0_36 &r) {
        u64 tmp[16];
        if (!getU36Vec(tmp, 16))
            return false;
        std::copy_n(tmp, 8, r.at0.c.data());
        std::copy_n(tmp + 8, 8, r.leading.c.data());
        return true;
    }
    bool getGolombRice(i64 *out, size_t n) {
        u8 kU8 = 0;
        if (!getByte(kU8) || kU8 > 44)
            return (ok = false);
        int k = int(kU8);
        // Cost(k) - cost(k+1) = sum ceil(q/2) - n, nonincreasing
        // in k. Feasible k form a suffix because the quotient is bounded.
        // The first minimum wins ties. Only the two neighbors matter.
        u64 left = 0, right = 0;
        bool leftFeasible = k > 0;
        for (size_t i = 0; i < n; i++) {
            u64 q = 0;
            for (;;) {
                int b = 0;
                if (!getBit(b))
                    return false;
                if (b == 0)
                    break;
                if (++q > 4096)
                    return (ok = false);
            }
            u64 r = 0;
            if (k > 0 && !getBits(r, k))
                return false;
            right += (q+1)/2;
            if (k) {
                u64 prev = 2*q + (r >> (k-1));
                leftFeasible &= prev <= 4096;
                left += prev-q;
            }
            u64 zz = (q << k) | r;
            out[i] = (zz & 1ULL) ? -i64(zz >> 1) - 1 : i64(zz >> 1);
        }
        if (!alignByteCanonical())
            return false;
        if ((leftFeasible && left <= n) || (k < 44 && right > n))
            return (ok = false);
        return true;
    }
    bool atExactEnd() const { return ok && bitPos == 0 && bytePos == len; }
};

// ============================================================================
// 5. Libra Univariate-Sum HVZK Masks (`Fp3` Degree-2, `Fp3` Degree-3, `K0_36` Zero-Sum)
// ============================================================================
struct LibraMaskFp3 {
    int depth = 0;
    vector<array<Fp3, 3>> coeffs;

    void sampleRandom(int d, const Digest &seed, const char *tag) {
        depth = d;
        coeffs.resize(d);
        Hash h(tag);
        h.bytes(seed.data(), 32);
        Sample s(h);
        for (int k = 0; k < d; k++)
            coeffs[k] = {s.field(), s.field(), s.field()};
    }
    static Fp3 pow2Fp3(int e) {
        return e <= 0 ? Fp3::one() : Fp3{powFp(2, u64(e)), 0, 0};
    }
    Fp3 hypercubeSum() const {
        if (depth == 0)
            return Fp3::zero();
        Fp3 acc = Fp3::zero();
        for (int k = 0; k < depth; k++)
            acc = acc + coeffs[k][0] + coeffs[k][0] + coeffs[k][1] + coeffs[k][2];
        return acc * pow2Fp3(depth - 1);
    }
    QuadRound roundPoly(int k, const vector<Fp3> &fixedPrefix) const {
        Fp3 prefixVal = Fp3::zero();
        for (int j = 0; j < k; j++) {
            Fp3 rj = fixedPrefix[j];
            prefixVal = prefixVal + coeffs[j][0] + rj * (coeffs[j][1] + rj * coeffs[j][2]);
        }
        Fp3 tailC0 = Fp3::zero(), tailC12 = Fp3::zero();
        for (int j = k + 1; j < depth; j++) {
            tailC0 = tailC0 + coeffs[j][0];
            tailC12 = tailC12 + coeffs[j][1] + coeffs[j][2];
        }
        Fp3 pHi = pow2Fp3(depth - 1 - k);
        Fp3 cBase = (prefixVal + tailC0) * pHi;
        if (k + 1 < depth)
            cBase = cBase + tailC12 * pow2Fp3(depth - 2 - k);
        return {cBase + coeffs[k][0] * pHi,
                cBase + (coeffs[k][0] + coeffs[k][1] + coeffs[k][2]) * pHi,
                coeffs[k][2] * pHi};
    }
    Fp3 evalPoint(const vector<Fp3> &r) const {
        Fp3 acc = Fp3::zero();
        for (int k = 0; k < depth; k++)
            acc = acc + coeffs[k][0] + r[k] * (coeffs[k][1] + r[k] * coeffs[k][2]);
        return acc;
    }
};

struct LibraCubicMaskFp3 {
    int depth = 0;
    vector<array<Fp3, 4>> coeffs;

    void sampleRandom(int d, const Digest &seed, const char *tag) {
        depth = d;
        coeffs.resize(d);
        Hash h(tag);
        h.bytes(seed.data(), 32);
        Sample s(h);
        for (int k = 0; k < d; k++)
            coeffs[k] = {s.field(), s.field(), s.field(), s.field()};
    }
    Fp3 hypercubeSum() const {
        if (depth == 0)
            return Fp3::zero();
        Fp3 acc = Fp3::zero();
        for (int k = 0; k < depth; k++)
            acc = acc + coeffs[k][0] + coeffs[k][0] + coeffs[k][1] + coeffs[k][2] + coeffs[k][3];
        return acc * LibraMaskFp3::pow2Fp3(depth - 1);
    }
    CubicRound roundPoly(int k, const vector<Fp3> &fixedPrefix) const {
        Fp3 prefixVal = Fp3::zero();
        for (int j = 0; j < k; j++) {
            Fp3 rj = fixedPrefix[j];
            prefixVal = prefixVal + coeffs[j][0] +
                        rj * (coeffs[j][1] + rj * (coeffs[j][2] + rj * coeffs[j][3]));
        }
        Fp3 tailC0 = Fp3::zero(), tailC123 = Fp3::zero();
        for (int j = k + 1; j < depth; j++) {
            tailC0 = tailC0 + coeffs[j][0];
            tailC123 = tailC123 + coeffs[j][1] + coeffs[j][2] + coeffs[j][3];
        }
        Fp3 pHi = LibraMaskFp3::pow2Fp3(depth - 1 - k);
        Fp3 cBase = (prefixVal + tailC0) * pHi;
        if (k + 1 < depth)
            cBase = cBase + tailC123 * LibraMaskFp3::pow2Fp3(depth - 2 - k);
        return {cBase + coeffs[k][0] * pHi, coeffs[k][1] * pHi, coeffs[k][2] * pHi,
                coeffs[k][3] * pHi};
    }
    Fp3 evalPoint(const vector<Fp3> &r) const {
        Fp3 acc = Fp3::zero();
        for (int k = 0; k < depth; k++)
            acc = acc + coeffs[k][0] +
                  r[k] * (coeffs[k][1] + r[k] * (coeffs[k][2] + r[k] * coeffs[k][3]));
        return acc;
    }
};

inline Fp3 squeezeFp3(Hash &tr, const char *tag) {
    tr.bytes(tag, strlen(tag) + 1);
    Sample s(tr);
    Fp3 f = s.field();
    tr.put(f);
    return f;
}

inline K0_36 sample_k0_36(const Hash &src, const char *tag, u64 idx) {
    Hash h("osaka/sample_k0_36/v2");
    Digest d = src.digest();
    h.bytes(d.data(), 32);
    h.bytes(tag, strlen(tag) + 1);
    h.put(idx);
    u64 buf[24];
    u64 off = 0;
    K0_36 out{};
    int got = 0;
    while (got < 8) {
        h.get(buf, sizeof(buf), off);
        off += sizeof(buf);
        for (int i = 0; i < 24 && got < 8; i++) {
            u64 v = buf[i] & ((1ULL << 36) - 1ULL);
            if (v < Q36)
                out.c[got++] = v;
        }
    }
    return out;
}

inline array<i8, 64> sample_challenge_c64(const Hash &src, const char *tag, int idx, int bound = 2) {
    Hash h("osaka/sample_c64/v2");
    Digest d = src.digest();
    h.bytes(d.data(), 32);
    h.bytes(tag, strlen(tag) + 1);
    h.put(idx);
    Sample s(h);
    array<i8, 64> out{};
    s.sampleSmallMatrix(out.data(), 64, bound);
    return out;
}

inline vector<K0_36> buildEqK0_36(std::span<const K0_36> r) {
    int bits = int(r.size());
    vector<K0_36> w(size_t(1) << bits);
    w[0] = K0_36::one();
    for (int k = 0; k < bits; k++) {
        size_t step = size_t(1) << k;
        const K0_36 &rk = r[k];
        for (size_t i = 0; i < step; i++) {
            K0_36 t = w[i] * rk;
            w[i + step] = t;
            w[i] = w[i] - t;
        }
    }
    return w;
}

struct LibraMaskK0 {
    int n_vars = 0;
    vector<array<K0_36, 3>> coeffs; // zero-sum: 2*c0 + c1 + c2 == 0!

    LibraMaskK0() = default;
    LibraMaskK0(int vars, const Digest &seed, int stepId) : n_vars(vars), coeffs(vars) {
        Hash h("osaka/libra_k0_zerosum/v2");
        h.bytes(seed.data(), 32);
        h.put(stepId);
        const u64 negInv2 = Q36 - ((Q36 + 1ULL) >> 1);
        for (int k = 0; k < vars; k++) {
            coeffs[k][1] = sample_k0_36(h, "c1", u64(k));
            coeffs[k][2] = sample_k0_36(h, "c2", u64(k));
            coeffs[k][0] = (coeffs[k][1] + coeffs[k][2]).scale(negInv2);
        }
    }
    RoundK0_36 round_poly(int i, std::span<const K0_36> rPrefix) const {
        K0_36 prefixVal = K0_36::zero();
        for (int k = 0; k < i; k++) {
            const K0_36 &rk = rPrefix[k];
            prefixVal = prefixVal + coeffs[k][0] + (coeffs[k][1] + coeffs[k][2] * rk) * rk;
        }
        K0_36 suffixSum = K0_36::zero();
        for (int k = i + 1; k < n_vars; k++)
            suffixSum = suffixSum + coeffs[k][0] + coeffs[k][0] + coeffs[k][1] + coeffs[k][2];
        int rem = n_vars - 1 - i;
        u64 powRem = q36_reduce(u128(1) << rem);
        K0_36 base = prefixVal.scale(powRem);
        if (rem >= 1)
            base = base + suffixSum.scale(q36_reduce(u128(1) << (rem - 1)));
        return {
            base + coeffs[i][0].scale(powRem),
            base + (coeffs[i][0] + coeffs[i][1] + coeffs[i][2]).scale(powRem),
            coeffs[i][2].scale(powRem),
        };
    }
    K0_36 eval_at_point(std::span<const K0_36> r) const {
        K0_36 s = K0_36::zero();
        for (int k = 0; k < n_vars; k++) {
            const K0_36 &rk = r[k];
            s = s + coeffs[k][0] + (coeffs[k][1] + coeffs[k][2] * rk) * rk;
        }
        return s;
    }
};

// ============================================================================
// 6. Multi-Hop `R_36` (`K0_36`) Outer Cascade Layout & Wire Format
// ============================================================================
struct OuterStepSpec {
    int m_cols = 0;
    int r_col = 0;  // includes +1 LHL blinding ring per column!
    int kb = 0;     // MSIS column commitment rank over R_36
    int dz = 3;     // Base-85 planes for folded z
};

struct PlanarStepInputLayout {
    int r_z_prev = 0;
    int off_t_prev = 0, r_t_prev = 0;
    int r_pre0_blind = 0;
    int pre0_root_rings = 0;
    int off_zev_prev = 0, r_zev_prev = 0;
    int off_u_blind = 0, r_u_blind = 6;
    int u_root_rings = 0;
    int total_active_rings = 0;

    PlanarStepInputLayout(int mPrev, int rPrev, int kbPrev, int dzPrev, bool hasPre0 = false) {
        r_z_prev = rPrev * dzPrev;
        off_t_prev = r_z_prev;
        r_t_prev = mPrev * kbPrev * 6;
        r_pre0_blind = hasPre0 ? 6 : 0;
        pre0_root_rings = r_t_prev + r_pre0_blind;
        off_zev_prev = off_t_prev + pre0_root_rings;
        r_zev_prev = mPrev * 6;
        off_u_blind = off_zev_prev + r_zev_prev;
        u_root_rings = pre0_root_rings + r_zev_prev + r_u_blind;
        total_active_rings = r_z_prev + u_root_rings;
    }
};

// Two cubic masks and one quadratic mask. Each coefficient needs six
// 31-bit limbs, stored in groups of 64 with five balanced planes.
struct PlanarOsakaLibraLayout {
    static constexpr int MAX_BP_VARS = 32;
    static constexpr int MAX_LF_VARS = 32;
    static constexpr int MAX_OUTER_STEPS = 8;
    static constexpr int MAX_K0_VARS = 32;
    static constexpr int R_LIBRA1 = ((MAX_BP_VARS * 4 * 6 + 63) / 64) * 5;
    static constexpr int OFF_LIBRA2 = R_LIBRA1;
    static constexpr int R_LIBRA2 = ((MAX_LF_VARS * 4 * 6 + 63) / 64) * 5;
    static constexpr int MAX_BLOCK_VARS = 34;
    static constexpr int OFF_BLOCK = OFF_LIBRA2 + R_LIBRA2;
    static constexpr int R_BLOCK = ((MAX_BLOCK_VARS * 3 * 6 + 63) / 64) * 5;
    static constexpr int OFF_K0 = OFF_BLOCK + R_BLOCK;
    // Two separately committed mask banks. The first is used at the
    // first four ties, including the scalar bridge at the first tie.
    // The remaining three masks travel with the smaller tables.
    static constexpr int EARLY = 4;
    static constexpr int GROUPS[] = {7,6,5,5,4,4,4};
    static constexpr int maskStart(int step) {
        int r = step < EARLY ? OFF_K0 : 0;
        for (int i = step < EARLY ? 0 : EARLY; i < step; ++i) r += GROUPS[i]*6;
        return r;
    }
    static constexpr int OFF_BLIND = OFF_K0 + (7+6+5+5)*6;
    static constexpr int R_BLIND = 16;
    static constexpr int U_LIBRA_RINGS = OFF_BLIND + R_BLIND + 2;
    static constexpr int U_LATE_RINGS = (4+4+4)*6 + R_BLIND;
    static constexpr int bankSize(int step) {
        return step < EARLY ? U_LIBRA_RINGS : U_LATE_RINGS;
    }
};

struct PlanarQuoBankLayout {
    static constexpr int NUM_V4_SAMPLES = 8;
    static constexpr int NUM_P61_QUOS = 30;
    static constexpr int NUM_QUO_SCALARS = NUM_V4_SAMPLES + NUM_P61_QUOS;
    static constexpr int SEGMENT_DIGITS = 2000000;
    static constexpr int SEGMENT_AUX = 66;
};

// The bound in ZkEvm.osaka_table_height_iff applies to one Gram
// identity. Every epoch begins on a block boundary, including the tail.
struct GramEpoch {
    static constexpr int LOG_ROWS = 21;
    static constexpr int ROWS = 1 << LOG_ROWS;
    static constexpr int BLOCKS = ROWS / H_BLK;
    static constexpr int UPPER = K_COLS * (K_COLS + 1) / 2;
    static constexpr int PLANES = 4;
    static constexpr int RINGS = ((UPPER + 63) / 64) * PLANES;
    static constexpr u64 MAX_HEIGHT = (PRIME_P - 1) /
        (2ULL * (16 * 16 + 1) * K_COLS * K_COLS * 127 * 127);
    static_assert(BLOCKS == 32 && BLOCKS * H_BLK == ROWS);
    static_assert(MAX_HEIGHT == 4244037 && 2 * ROWS <= MAX_HEIGHT);
    static_assert(ROWS <= (85 * 85 * 85 * 85 - 1) / 2);

    static constexpr int count(size_t rows) { return int((rows + ROWS - 1) / ROWS); }
};

// Deterministic 2-Tier `u_1` / `u_2` + Block-Aligned `Z` Hop-0 Layout:
struct PlanarOsakaHop0Layout {
    // Keep whole 5- and 6-plane groups together in the data region.
    static constexpr int H0_DPC = 7680;
    static constexpr int H0_R_COL = H0_DPC + 1;

    array<int, OsakaVk::NUM_TABLES> nBlks{};
    array<int, OsakaVk::NUM_TABLES> blkOff{};
    int totalBlocks = 0;
    int blockDepth() const { return 16 + int(std::bit_width(unsigned(totalBlocks-1))); }
    array<int, OsakaVk::NUM_TABLES> nEpochs{}, epochOff{};
    int totalEpochs = 0;

    int gramRing(int t, int epoch) const {
        return off_g_ring + (epochOff[t] + epoch) * GramEpoch::RINGS;
    }

    // One hidden R36 image of the entire B4 commitment per block.
    // After the ordered root has been absorbed, open a short linear
    // combination of the *digits*, retaining every block image in the metadata columns.
    static constexpr int U1_DATA = K_COLS * (B4_CW / 64) * 5;
    static constexpr int U1_RINGS = U1_DATA + 8;
    static constexpr int U1_RANK = 8;
    static constexpr int RF_PLANES = 9;
    static constexpr int BETA_BOUND = 511;
    int u1Planes = 0, zPlanes = 0;

    int u1Ring(int j, int ring, int plane) const {
        return (j * U1_RINGS + ring) * u1Planes + plane;
    }
    int u1Tag(int block, int k) const { return (block * U1_RANK + k) * 6; }
    int r_u1_c = 0;
    int m_u1_cols = 0;
    int imgBegin = 0, imgCols = 0;
    int u1_root_in_rings = 0;

    int off_y_ring = 0, r_u2_y = 0;
    int off_g_ring = 0, r_u2_g = 0;
    int off_ye_ring = 0, r_u2_ye = 0;
    int off_otp_ring = 0, r_u2_otp = 6;
    int r_u2_data = 0;
    int m_u2_cols = 0;
    int u2_col_begin = 0;
    int u2_root_in_rings = 0;

    int evalBegin = 0, evalCols = 0;
    int offEvalRoot = 0, evalRootRings = 0;

    // The three ordered roots each end in six independent hiding rings.
    int metadataCols() const { return imgCols + m_u2_cols + evalCols; }
    int metaTag(int c, int k) const {
        int preceding = (c >= imgCols) + (c >= imgCols + m_u2_cols);
        return off_tu1_ring + (c*8 + k + preceding)*6;
    }
    int z_col_begin = 0;
    int m_z_cols = 0;

    int aux_col_begin = 0;
    int off_rfold_ring = 0, r_rfold = 0;
    int off_tu1_ring = 0;
    int off_tu2_ring = 0;
    int r_aux_tot = 0;
    int m_aux_cols = 0;

    int carryBegin = 0, carryCols = 0, segments = 0;
    int m0_total_cols = 0;

    size_t carryRing() const { return size_t(carryBegin) * H0_R_COL; }
    int carryRings() const { return carryCols * H0_R_COL; }

    void init(const OsakaVk &vk, const array<u8, OsakaVk::NUM_TABLES> &log2Lanes) {
        totalBlocks = totalEpochs = 0;
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            blkOff[t] = totalBlocks;
            size_t mRows = size_t(vk.tables[t].n) << int(log2Lanes[t]);
            nBlks[t] = int((mRows + H_BLK - 1) / H_BLK);
            require(nBlks[t] >= 1, "table must have >= 1 block");
            totalBlocks += nBlks[t];
            epochOff[t] = totalEpochs;
            nEpochs[t] = GramEpoch::count(mRows);
            totalEpochs += nEpochs[t];
        }

        auto planes = [](i64 bound) {
            int n = 1;
            for (i64 range = 42; range < bound; range = range*85+42) ++n;
            return n;
        };
        i64 weightBound = i64(BETA_BOUND)*totalBlocks;
        u1Planes = planes(42*weightBound);
        zPlanes = planes(K_COLS*127*weightBound);
        require(u1Planes <= 6 && zPlanes <= 8, "block opening width");
        r_u1_c = T_FOLD * u1Planes * U1_RINGS;
        m_u1_cols = (r_u1_c + H0_DPC - 1) / H0_DPC;
        imgBegin = m_u1_cols;
        imgCols = (u1Tag(totalBlocks, 0) + H0_DPC - 1) / H0_DPC;
        u1_root_in_rings = imgCols * 8 * 6 + 6;

        u2_col_begin = imgBegin + imgCols;
        off_y_ring = 0;
        r_u2_y = OsakaVk::NUM_TABLES * K_COLS * (BIN1_ROWS / 64) * 5;
        off_g_ring = r_u2_y;
        r_u2_g = totalEpochs * GramEpoch::RINGS;
        off_ye_ring = off_g_ring + r_u2_g;
        const int yeLimbs = OsakaVk::NUM_TABLES * K_COLS * 6;
        r_u2_ye = ((yeLimbs + 63) / 64) * 5;
        off_otp_ring = off_ye_ring + r_u2_ye;
        r_u2_data = off_otp_ring + r_u2_otp;
        m_u2_cols = (r_u2_data + H0_DPC - 1) / H0_DPC;
        u2_root_in_rings = m_u2_cols * 8 * 6 + 6;

        evalBegin = u2_col_begin + m_u2_cols;
        // Six limbs per block/column evaluation and six hiding rings.
        int evalData = totalBlocks * K_COLS / 64 * 6 * 5 + 6;
        evalCols = (evalData + H0_DPC - 1) / H0_DPC;
        evalRootRings = evalCols * 8 * 6 + 6;
        z_col_begin = evalBegin + evalCols;
        m_z_cols = (T_FOLD*(H_BLK/64)*zPlanes + H0_DPC-1)/H0_DPC;

        aux_col_begin = z_col_begin + m_z_cols;
        off_rfold_ring = 0;
        r_rfold = T_FOLD * (B4_BLIND_RINGS * 4) * RF_PLANES;
        off_tu1_ring = r_rfold;
        off_tu2_ring = off_tu1_ring + u1_root_in_rings;
        offEvalRoot = off_tu2_ring + u2_root_in_rings;
        r_aux_tot = offEvalRoot + evalRootRings;
        m_aux_cols = (r_aux_tot + H0_DPC - 1) / H0_DPC;

        carryBegin = aux_col_begin + m_aux_cols;
        // At most one coefficient per input digit per scalar equation.
        using Bank = PlanarQuoBankLayout;
        size_t terms = (size_t(carryBegin) * H0_DPC + PlanarOsakaLibraLayout::OFF_K0) * 64;
        segments = int(terms / Bank::SEGMENT_DIGITS) + 1;
        size_t aux = size_t(segments) * Bank::NUM_QUO_SCALARS * Bank::SEGMENT_AUX;
        carryCols = int((aux + 64*8 + H0_DPC*64-1) / (H0_DPC*64));
        m0_total_cols = carryBegin + carryCols;
    }
};

struct OuterCascadeSpec {
    vector<OuterStepSpec> steps;
    int m_leaf = 4;
    int r_leaf = 0;
    int kb_leaf = 19;
    int cdt_level = 11;
    u64 leaf_var = 0;
    i64 leaf_linf_bound = 14500000;
    u128 leaf_l2_sq_bound = 0;

    void init(const PlanarOsakaHop0Layout &h0) {
        steps.clear();
        steps.push_back({h0.m0_total_cols, PlanarOsakaHop0Layout::H0_R_COL, 9, 5});
        PlanarStepInputLayout nxt0(steps[0].m_cols, steps[0].r_col, steps[0].kb, steps[0].dz, true);
        int rcCur = nxt0.total_active_rings + PlanarOsakaLibraLayout::bankSize(0);

        // Match the library's base-85 split widths and ranks at the
        // small hops. Keep the wide first opening on five planes.
        const int ms[6]  = {75,20,10,5,5,5};
        const int kbs[6] = {17,17,17,10,10,10};
        const int dzs[6] = { 3, 3, 3, 2, 2, 2};
        for (int i = 0; i < 6; i++) {
            int mS = ms[i];
            int rCol = (rcCur + mS - 1) / mS + 1;
            steps.push_back({mS, rCol, kbs[i], dzs[i]});
            PlanarStepInputLayout nxt(mS, rCol, kbs[i], dzs[i]);
            rcCur = nxt.total_active_rings + PlanarOsakaLibraLayout::bankSize(i+1);
        }

        m_leaf = 4;
        r_leaf = (rcCur + m_leaf - 1) / m_leaf + 24;
        kb_leaf = 19;
        leaf_var = spliff::CdtGaussianSampler::variance_for_level(cdt_level);
        size_t nLeafScalars = size_t(r_leaf) * 64;
        leaf_l2_sq_bound = (u128(leaf_var) * u128(nLeafScalars) * 135ULL) / 100ULL;
    }
};

struct OuterPublicKeys {
    StreamKey36 col_u1{"osaka/col_u1/v2", 11};
    StreamKey36 root_u1{"osaka/root_u1/v2", 12};
    StreamKey36 root_ulibra{"osaka/root_ulibra/v2", 13};
    StreamKey36 col_u2{"osaka/col_u2/v2", 14};
    StreamKey36 root_u2{"osaka/root_u2/v2", 15};
    StreamKey36 root_uquo{"osaka/root_uquo/v2", 16};
    StreamKey36 root_eval{"osaka/root_eval/v5", 19};
    StreamKey36 root_carry{"osaka/root_carry/v4", 18};
    StreamKey36 root_pre0{"osaka/root_pre0/v2", 17};
    vector<StreamKey36> hop_keys;
    vector<StreamKey36> hop_roots;
    StreamKey36 leaf_key{"osaka/leaf_key/v2", 300};

    explicit OuterPublicKeys(size_t nHops) {
        hop_keys.reserve(nHops);
        hop_roots.reserve(nHops);
        for (size_t i = 0; i < nHops; i++) {
            hop_keys.emplace_back("osaka/hop_key/v2", int(200 + i));
            hop_roots.emplace_back("osaka/hop_root/v2", int(250 + i));
        }
    }
};

struct OuterHopWire {
    array<u64, 6 * 64> u_root{};
    vector<RoundK0_36> rounds;
};

struct OsakaZkProof {
    array<u8, OsakaVk::NUM_TABLES> log2Lanes{};

    array<u64, 6 * 64> u1_pre_j{};
    array<u64, 8 * 64> u_libra{};

    Fp3 bpMaskedClaim{};
    vector<CubicRound> bpRounds;
    vector<Fp3> bpPortEvals;

    array<u64, 6 * 64> u2_post_j{};

    Fp3 leafMaskedClaim{};
    vector<CubicRound> leafRounds;
    array<Fp3, OsakaVk::NUM_TABLES * 2 + 1> leafEndValues{};

    Fp3 blockMaskedClaim{};
    vector<QuadRound> blockRounds;
    array<u64, 6 * 64> u_eval{};
    array<u64, 6 * 64> u_pre0_root{};
    // The former quotient field now binds the last three masks.
    array<u64, 6 * 64> u_quo{}, u_carry{};
    array<u64, 40> hop0_bridge_evals{};
    array<u64, 35> leaf_lq_lifts{};

    vector<OuterHopWire> hops;

    Digest terminalSeed{};
    vector<u64> leaf_t;
    vector<u64> leaf_u_cross;
    vector<i64> z_terminal;

    static int portBits(const OsakaVk &vk) {
        size_t width = 1;
        for (const auto &t : vk.tables) width = std::max(width,t.busPorts.size());
        return int(std::bit_width(width-1));
    }

    static void computeExpectedDepths(const OsakaVk &vk, const array<u8, OsakaVk::NUM_TABLES> &bLanes,
                                      int &outBpDepth, int &outLeafDepth, int &outTotalPortEvals) {
        int maxBp = 10, maxLf = 10;
        int portEvals = 1;
        for (int t = 0; t < OsakaVk::NUM_TABLES; t++) {
            int b = int(bLanes[t]);
            maxBp = std::max(maxBp, LOG2_K_COLS + b);
            int wBits = int(std::bit_width(unsigned(std::max<u32>(1, vk.tables[t].n - 1))));
            maxLf = std::max(maxLf, b + wBits);
            portEvals += 3 + int(vk.tables[t].polyPorts.size()) * 3;
        }
        outBpDepth = maxBp+portBits(vk);
        outLeafDepth = maxLf;
        outTotalPortEvals = portEvals;
    }

    vector<u8> serialize() const {
        BitWriter bw;
        bw.putPod(PROOF_MAGIC);
        bw.putByte(PROOF_VERSION);
        bw.putBytes(log2Lanes.data(), log2Lanes.size());

        bw.putU36Vec(u1_pre_j.data(), u1_pre_j.size());
        bw.putU36Vec(u_libra.data(), u_libra.size());

        bw.putFp3Vec(&bpMaskedClaim, 1);
        for (const auto &r : bpRounds)
            bw.putRoundFp3CubicElided(r);
        bw.putFp3Vec(bpPortEvals.data(), bpPortEvals.size());

        bw.putU36Vec(u2_post_j.data(), u2_post_j.size());

        bw.putFp3Vec(&leafMaskedClaim, 1);
        for (const auto &r : leafRounds)
            bw.putRoundFp3CubicElided(r);
        bw.putFp3Vec(leafEndValues.data(), leafEndValues.size());

        bw.putFp3Vec(&blockMaskedClaim,1);
        for (const auto &r : blockRounds) bw.putRoundFp3Elided(r);
        bw.putU36Vec(u_eval.data(),u_eval.size());
        require(!hops.empty(), "hops empty");
        bw.putU36Vec(u_pre0_root.data(), u_pre0_root.size());
        bw.putU36Vec(u_carry.data(), u_carry.size());
        bw.putU36Vec(u_quo.data(), u_quo.size());
        bw.putU36Vec(hop0_bridge_evals.data(), hop0_bridge_evals.size());
        bw.putU36Vec(leaf_lq_lifts.data(), leaf_lq_lifts.size());

        for (size_t i = 0; i < hops.size(); i++) {
            for (const auto &kr : hops[i].rounds)
                bw.putRoundK0Elided(kr);
            bw.putU36Vec(hops[i].u_root.data(), hops[i].u_root.size());
        }

        bw.putPod(terminalSeed);
        bw.putU36Vec(leaf_t.data(), leaf_t.size());
        bw.putU36Vec(leaf_u_cross.data(), leaf_u_cross.size());
        bw.putGolombRice(z_terminal.data(), z_terminal.size());
        return bw.buf;
    }

    bool deserialize(const OsakaVk &vk, const u8 *raw, size_t rawLen,
                     PlanarOsakaHop0Layout &h0Out, OuterCascadeSpec &specOut) {
        BitReader br(raw, rawLen);
        u64 mag = 0;
        u8 ver = 0;
        if (!br.getPod(mag) || mag != PROOF_MAGIC)
            return false;
        if (!br.getByte(ver) || ver != PROOF_VERSION)
            return false;
        if (!br.getBytes(log2Lanes.data(), log2Lanes.size()))
            return false;
        for (u8 b : log2Lanes)
            if (b > 16)
                return false;

        int bpD = 0, lfD = 0, nPortEv = 0;
        computeExpectedDepths(vk, log2Lanes, bpD, lfD, nPortEv);
        h0Out.init(vk, log2Lanes);
        specOut.init(h0Out);

        if (!br.getU36Vec(u1_pre_j.data(), u1_pre_j.size()))
            return false;
        if (!br.getU36Vec(u_libra.data(), u_libra.size()))
            return false;

        if (!br.getFp3Vec(&bpMaskedClaim, 1))
            return false;
        bpRounds.resize(bpD);
        for (auto &r : bpRounds)
            if (!br.getRoundFp3CubicElided(r))
                return false;
        bpPortEvals.resize(nPortEv);
        if (!br.getFp3Vec(bpPortEvals.data(), bpPortEvals.size()))
            return false;

        if (!br.getU36Vec(u2_post_j.data(), u2_post_j.size()))
            return false;

        if (!br.getFp3Vec(&leafMaskedClaim, 1))
            return false;
        leafRounds.resize(lfD);
        for (auto &r : leafRounds)
            if (!br.getRoundFp3CubicElided(r))
                return false;
        if (!br.getFp3Vec(leafEndValues.data(), leafEndValues.size()))
            return false;

        if (h0Out.blockDepth() > PlanarOsakaLibraLayout::MAX_BLOCK_VARS ||
            !br.getFp3Vec(&blockMaskedClaim,1)) return false;
        blockRounds.resize(h0Out.blockDepth());
        for (auto &r : blockRounds)
            if (!br.getRoundFp3Elided(r)) return false;
        if (!br.getU36Vec(u_eval.data(),u_eval.size())) return false;

        hops.resize(specOut.steps.size());
        auto nVarsOf = [](const OuterStepSpec &sp) {
            return 3 + int(std::bit_width(unsigned(std::max(1, sp.r_col - 1)))) +
                   int(std::bit_width(unsigned(std::max(1, sp.m_cols - 1))));
        };

        if (!br.getU36Vec(u_pre0_root.data(), u_pre0_root.size()))
            return false;
        if (!br.getU36Vec(u_carry.data(), u_carry.size()))
            return false;
        if (!br.getU36Vec(u_quo.data(), u_quo.size()))
            return false;
        if (!br.getU36Vec(hop0_bridge_evals.data(), hop0_bridge_evals.size()))
            return false;
        if (!br.getU36Vec(leaf_lq_lifts.data(), leaf_lq_lifts.size()))
            return false;

        for (size_t i = 0; i < specOut.steps.size(); i++) {
            int depth = nVarsOf(specOut.steps[i]);
            if (depth > 4*PlanarOsakaLibraLayout::GROUPS[i]) return false;
            hops[i].rounds.resize(depth);
            for (auto &kr : hops[i].rounds)
                if (!br.getRoundK0Elided(kr))
                    return false;
            if (!br.getU36Vec(hops[i].u_root.data(), hops[i].u_root.size()))
                return false;
        }

        if (!br.getPod(terminalSeed)) return false;
        leaf_t.resize(size_t(specOut.m_leaf) * specOut.kb_leaf * 64);
        if (!br.getU36Vec(leaf_t.data(), leaf_t.size()))
            return false;
        leaf_u_cross.resize(size_t(specOut.m_leaf) * specOut.m_leaf * 64);
        if (!br.getU36Vec(leaf_u_cross.data(), leaf_u_cross.size()))
            return false;
        z_terminal.resize(size_t(specOut.r_leaf) * 64);
        if (!br.getGolombRice(z_terminal.data(), z_terminal.size()))
            return false;
        return br.atExactEnd();
    }
};

} // namespace zkevm
