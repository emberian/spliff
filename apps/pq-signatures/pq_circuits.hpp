#pragma once
#include "opt_dag.hpp"
#include "pq_crypto_native.hpp"

// ============================================================================
// Templated Lockstep Positive-Cone Circuits (run identically on IrBackend
// and native -O3 64-lane bit-sliced PackedBackend!):
//   1. leanXMSSSegmentCircuit<B> (BLAKE3 and SHA-256, 2-layer h=16 WOTS+ C)
//   2. slhDsaSegmentCircuit<B>   (FIPS 205 SLH-DSA-SHA2-128s, 8-segment shared
//                                 544-SHA-256 core FORS + 7-layer Hypertree)
// ============================================================================

namespace pq_circuits {

template <class X>
static inline array<X, 32> bytesToLeW32(const X *byte_bits) {
    array<X, 32> w;
    for (int b = 0; b < 4; b++)
        for (int k = 0; k < 8; k++)
            w[b * 8 + k] = byte_bits[b * 8 + k];
    return w;
}

template <class X>
static inline void leW32ToBytes(const array<X, 32> &w, X *byte_bits) {
    for (int b = 0; b < 4; b++)
        for (int k = 0; k < 8; k++)
            byte_bits[b * 8 + k] = w[b * 8 + k];
}

template <class X>
static inline array<X, 32> bytesToBeW32(const X *byte_bits) {
    array<X, 32> w;
    for (int b = 0; b < 4; b++)
        for (int k = 0; k < 8; k++)
            w[(3 - b) * 8 + k] = byte_bits[b * 8 + k];
    return w;
}

template <class X>
static inline void beW32ToBytes(const array<X, 32> &w, X *byte_bits) {
    for (int b = 0; b < 4; b++)
        for (int k = 0; k < 8; k++)
            byte_bits[b * 8 + k] = w[(3 - b) * 8 + k];
}

template <class B, class X>
static inline vector<X> addBits(B &ir, const vector<X> &a, const vector<X> &b) {
    size_t len = std::max(a.size(), b.size());
    vector<X> out(len + 1, ir.zero());
    X c = ir.zero();
    for (size_t i = 0; i < len; i++) {
        X ai = i < a.size() ? a[i] : ir.zero();
        X bi = i < b.size() ? b[i] : ir.zero();
        auto [co, so] = ir.gate3(ai, bi, c);
        out[i] = so;
        c = co;
    }
    out[len] = c;
    return out;
}

struct LeanXmssCircuitLayout {
    static constexpr int LINK_BITS = 128;
    static constexpr int LINK_MAN_BITS = 2 * LINK_BITS; // 256
    static constexpr int PUB_BITS = 548;
    static constexpr int PRIV_BITS = 10228;
    static constexpr int OFF_R_EVEN = 0;
    static constexpr int OFF_R_ODD = 256;
    static constexpr int OFF_RHO = 512;
    static constexpr int OFF_DSEL = 640;  // 116 bits
    static constexpr int OFF_Y = 756;     // 7424 bits
    static constexpr int OFF_PATH = 8180; // 2048 bits
};

template <class B, class X>
static inline array<X, 128> lxMakeAddrBits(B &ir, u8 tau, u8 mu, X layer_bit,
                                           const array<X, 23> &a_bits,
                                           const array<X, 32> &lo_bits) {
    array<X, 128> ad;
    ad.fill(ir.zero());
    for (int i = 0; i < 32; i++)
        ad[i] = lo_bits[i];
    for (int i = 0; i < 23; i++)
        ad[32 + i] = a_bits[i];
    ad[32 + 23] = layer_bit;
    u8 tbyte = u8(tau + 32u * mu);
    for (int k = 0; k < 8; k++)
        ad[56 + k] = ir.bit(((tbyte >> k) & 1u) != 0);
    return ad;
}

// Stack-only 1-block Th(P, ad, msg256) for 32-byte payloads (chains & Merkle nodes - zero heap alloc!)
template <class B, class X>
static inline array<X, 128> lxThCircuit256(
    B &ir, bool use_sha256, const array<X, 128> &P_bits,
    const array<array<X, 32>, 8> &sha_iv_p, const array<X, 128> &ad_bits,
    const array<X, 256> &msg256) {
    using W = array<X, 32>;
    array<X, 128> out;
    if (!use_sha256) {
        array<X, 512> blk;
        for (int i = 0; i < 128; i++) {
            blk[i] = P_bits[i];
            blk[128 + i] = ad_bits[i];
        }
        for (int i = 0; i < 256; i++)
            blk[256 + i] = msg256[i];
        array<W, 16> m;
        for (int w = 0; w < 16; w++)
            m[w] = bytesToLeW32(&blk[w * 32]);
        array<W, 8> cv;
        for (int i = 0; i < 8; i++)
            cv[i] = ir.template constW32<X>(pq_native::BLAKE3_IV[i]);
        cv = ir.blake3Compress(cv, m, ir.template constW32<X>(64u),
                               ir.template constW32<X>(11u), 4);
        for (int w = 0; w < 4; w++)
            leW32ToBytes(cv[w], &out[w * 32]);
        return out;
    } else {
        // After 64B P-block: ad(16B) + msg(32B) = 48B -> byte 48 = 0x80, bit_len = 112*8 = 896 = 0x0380
        array<X, 512> blk;
        blk.fill(ir.zero());
        for (int i = 0; i < 128; i++)
            blk[i] = ad_bits[i];
        for (int i = 0; i < 256; i++)
            blk[128 + i] = msg256[i];
        blk[48 * 8 + 7] = ir.one(); // 0x80
        blk[62 * 8 + 0] = ir.one(); // 0x03
        blk[62 * 8 + 1] = ir.one();
        blk[63 * 8 + 7] = ir.one(); // 0x80
        array<W, 16> m;
        for (int w = 0; w < 16; w++)
            m[w] = bytesToBeW32(&blk[w * 32]);
        auto st = ir.sha256Compress(sha_iv_p, m, 4);
        for (int w = 0; w < 4; w++)
            beW32ToBytes(st[w], &out[w * 32]);
        return out;
    }
}

template <class B, class X>
static inline array<X, 128> lxThCircuit(
    B &ir, bool use_sha256, const array<X, 128> &P_bits,
    const array<array<X, 32>, 8> &sha_iv_p, const array<X, 128> &ad_bits,
    const vector<X> &msg_bits, bool has_dyn_80 = false, X is80 = {}) {
    using W = array<X, 32>;
    array<X, 128> out;
    out.fill(ir.zero());

    if (!use_sha256) {
        if (!has_dyn_80) {
            size_t total_bytes = 32 + msg_bits.size() / 8;
            size_t num_blocks = total_bytes / 64;
            vector<X> stream(total_bytes * 8, ir.zero());
            for (int i = 0; i < 128; i++) {
                stream[i] = P_bits[i];
                stream[128 + i] = ad_bits[i];
            }
            for (size_t i = 0; i < msg_bits.size(); i++)
                stream[256 + i] = msg_bits[i];

            array<W, 8> cv;
            for (int i = 0; i < 8; i++)
                cv[i] = ir.template constW32<X>(pq_native::BLAKE3_IV[i]);
            for (size_t b = 0; b < num_blocks; b++) {
                array<W, 16> m;
                for (int w = 0; w < 16; w++)
                    m[w] = bytesToLeW32(&stream[b * 512 + w * 32]);
                u32 fl = (b == 0 ? 1u : 0u) | (b + 1 == num_blocks ? 10u : 0u);
                int out_w = (b + 1 == num_blocks) ? 4 : 8;
                cv = ir.blake3Compress(cv, m, ir.template constW32<X>(64u),
                                       ir.template constW32<X>(fl), out_w);
            }
            for (int w = 0; w < 4; w++)
                leW32ToBytes(cv[w], &out[w * 32]);
            return out;
        } else {
            array<X, 512> blk0;
            blk0.fill(ir.zero());
            for (int i = 0; i < 128; i++) {
                blk0[i] = P_bits[i];
                blk0[128 + i] = ad_bits[i];
            }
            for (int i = 0; i < 256; i++)
                blk0[256 + i] = msg_bits[i];
            array<W, 16> m0;
            for (int w = 0; w < 16; w++)
                m0[w] = bytesToLeW32(&blk0[w * 32]);
            W fl0 = ir.template constW32<X>(0u);
            fl0[0] = ir.one();
            fl0[1] = ir.neg(is80);
            fl0[3] = ir.neg(is80);
            array<W, 8> cv0;
            for (int i = 0; i < 8; i++)
                cv0[i] = ir.template constW32<X>(pq_native::BLAKE3_IV[i]);
            cv0 = ir.blake3Compress(cv0, m0, ir.template constW32<X>(64u), fl0,
                                    8);

            array<X, 512> blk1;
            blk1.fill(ir.zero());
            for (int i = 0; i < 128; i++)
                blk1[i] = msg_bits[256 + i];
            array<W, 16> m1;
            for (int w = 0; w < 16; w++)
                m1[w] = bytesToLeW32(&blk1[w * 32]);
            auto cv1 = ir.blake3Compress(cv0, m1, ir.template constW32<X>(16u),
                                         ir.template constW32<X>(10u), 4);
            for (int w = 0; w < 4; w++) {
                W chosen;
                for (int b = 0; b < 32; b++)
                    chosen[b] = ir.mux(is80, cv1[w][b], cv0[w][b]);
                leW32ToBytes(chosen, &out[w * 32]);
            }
            return out;
        }
    } else {
        if (!has_dyn_80) {
            size_t rem_bytes = 16 + msg_bits.size() / 8;
            size_t total_padded = ((rem_bytes + 9 + 63) / 64) * 64;
            size_t num_blocks = total_padded / 64;
            vector<X> stream(total_padded * 8, ir.zero());
            for (int i = 0; i < 128; i++)
                stream[i] = ad_bits[i];
            for (size_t i = 0; i < msg_bits.size(); i++)
                stream[128 + i] = msg_bits[i];
            stream[rem_bytes * 8 + 7] = ir.one();
            u64 bit_len = u64(64 + rem_bytes) * 8ull;
            for (int i = 0; i < 8; i++) {
                u8 bval = u8(bit_len >> (8 * (7 - i)));
                size_t byte_pos = total_padded - 8 + i;
                for (int k = 0; k < 8; k++)
                    stream[byte_pos * 8 + k] = ir.bit(((bval >> k) & 1u) != 0);
            }
            array<W, 8> st = sha_iv_p;
            for (size_t b = 0; b < num_blocks; b++) {
                array<W, 16> m;
                for (int w = 0; w < 16; w++)
                    m[w] = bytesToBeW32(&stream[b * 512 + w * 32]);
                int out_w = (b + 1 == num_blocks) ? 4 : 8;
                st = ir.sha256Compress(st, m, out_w);
            }
            for (int w = 0; w < 4; w++)
                beW32ToBytes(st[w], &out[w * 32]);
            return out;
        } else {
            array<X, 512> blk0;
            blk0.fill(ir.zero());
            for (int i = 0; i < 128; i++)
                blk0[i] = ad_bits[i];
            for (int i = 0; i < 256; i++)
                blk0[128 + i] = msg_bits[i];
            for (int i = 0; i < 128; i++) {
                X pad_bit = ir.zero();
                int byte_idx = 48 + (i / 8), bit_k = i % 8;
                if (byte_idx == 48 && bit_k == 7)
                    pad_bit = ir.one();
                if (byte_idx == 62 && (bit_k == 0 || bit_k == 1))
                    pad_bit = ir.one();
                if (byte_idx == 63 && bit_k == 7)
                    pad_bit = ir.one();
                blk0[384 + i] = ir.mux(is80, msg_bits[256 + i], pad_bit);
            }
            array<W, 16> m0;
            for (int w = 0; w < 16; w++)
                m0[w] = bytesToBeW32(&blk0[w * 32]);
            auto st0 = ir.sha256Compress(sha_iv_p, m0, 8);

            array<X, 512> blk1;
            blk1.fill(ir.zero());
            blk1[0 * 8 + 7] = ir.one();
            blk1[62 * 8 + 2] = ir.one();
            array<W, 16> m1;
            for (int w = 0; w < 16; w++)
                m1[w] = bytesToBeW32(&blk1[w * 32]);
            auto st1 = ir.sha256Compress(st0, m1, 4);

            for (int w = 0; w < 4; w++) {
                W chosen;
                for (int b = 0; b < 32; b++)
                    chosen[b] = ir.mux(is80, st1[w][b], st0[w][b]);
                beW32ToBytes(chosen, &out[w * 32]);
            }
            return out;
        }
    }
}

template <class B, class X>
static inline void lxRunCompactedChainStep(
    B &ir, bool use_sha256, const array<X, 128> &P_bits,
    const array<array<X, 32>, 8> &sha_iv_p, X layer_bit,
    const array<X, 32> &e_bits, u8 mu, int max_active,
    const array<X, 58> &act, vector<array<X, 128>> &cur_vals) {
    vector<array<X, 6>> pref(58), d(58);
    for (int i = 0; i < 58; i++) {
        pref[i].fill(ir.zero());
        d[i].fill(ir.zero());
    }
    for (int i = 0; i < 57; i++) {
        X carry = act[i];
        for (int b = 0; b < 6; b++) {
            auto [co, so] = ir.gate2(pref[i][b], carry);
            pref[i + 1][b] = so;
            carry = co;
        }
    }
    for (int i = 0; i < 58; i++) {
        u32 cval = u32(i + 1) & 63u;
        X carry = ir.zero();
        for (int b = 0; b < 6; b++) {
            auto [co, so] = ir.gate3(ir.neg(pref[i][b]),
                                     ir.bit(((cval >> b) & 1u) != 0), carry);
            d[i][b] = so;
            carry = co;
        }
    }

    array<array<X, 58>, 6> move_bit;
    for (int k = 0; k < 6; k++)
        move_bit[k].fill(ir.zero());
    array<X, 58> live = act;
    vector<array<X, 6>> rem_d = d, cid(58);
    for (int i = 0; i < 58; i++)
        for (int b = 0; b < 6; b++)
            cid[i][b] = ir.bit(((u32(i) >> b) & 1u) != 0);
    vector<array<X, 128>> val = cur_vals;

    for (int k = 0; k < 6; k++) {
        int S = 1 << k;
        for (int q = 0; q < 58; q++)
            move_bit[k][q] =
                (q >= S) ? ir.band(live[q], rem_d[q][k]) : ir.zero();

        array<X, 58> n_live;
        n_live.fill(ir.zero());
        auto n_rem = rem_d, n_cid = cid;
        auto n_val = val;
        for (int p = 0; p < 58; p++) {
            X stay = ir.band(live[p], ir.neg(move_bit[k][p]));
            if (p + S < 58) {
                X tr = move_bit[k][p + S];
                n_live[p] = ir.disjOr(tr, stay);
                for (int b = k + 1; b < 6; b++)
                    n_rem[p][b] = ir.mux(tr, rem_d[p + S][b], rem_d[p][b]);
                for (int b = 0; b < 6; b++)
                    n_cid[p][b] = ir.mux(tr, cid[p + S][b], cid[p][b]);
                for (int b = 0; b < 128; b++)
                    n_val[p][b] = ir.mux(tr, val[p + S][b], val[p][b]);
            } else {
                n_live[p] = stay;
            }
        }
        live = n_live;
        rem_d = std::move(n_rem);
        cid = std::move(n_cid);
        val = std::move(n_val);
    }

    array<X, 23> zero23;
    zero23.fill(ir.zero());
    auto ad = lxMakeAddrBits(ir, 1, mu, layer_bit, zero23, e_bits);
    vector<array<X, 128>> out_val(58);
    for (int i = 0; i < 58; i++)
        out_val[i].fill(ir.zero());
    for (int s = 0; s < max_active; s++) {
        array<X, 256> m_in;
        m_in.fill(ir.zero());
        for (int b = 0; b < 128; b++)
            m_in[b] = val[s][b];
        for (int b = 0; b < 6; b++)
            m_in[128 + b] = cid[s][b];
        out_val[s] = lxThCircuit256(ir, use_sha256, P_bits, sha_iv_p, ad, m_in);
    }

    for (int k = 5; k >= 0; k--) {
        int S = 1 << k;
        vector<array<X, 128>> prev_out(58);
        for (int q = 0; q < 58; q++) {
            if (q >= S) {
                X mv = move_bit[k][q];
                for (int b = 0; b < 128; b++)
                    prev_out[q][b] =
                        ir.mux(mv, out_val[q - S][b], out_val[q][b]);
            } else {
                prev_out[q] = out_val[q];
            }
        }
        out_val = std::move(prev_out);
    }

    for (int i = 0; i < 58; i++)
        for (int b = 0; b < 128; b++)
            cur_vals[i][b] = ir.mux(act[i], out_val[i][b], cur_vals[i][b]);
}

template <class B>
static inline void runLeanXmssSegmentCircuit(B &ir, bool use_sha256) {
    using X = typename B::X;
    using W = array<X, 32>;
    using B16 = array<X, 128>;

    // 1. Public inputs FIRST (548 bits)
    X col_is_odd = ir.pubInput();
    X has_next_seg = ir.pubInput();
    X is_last_seg = ir.pubInput();
    X layer_bit = ir.pubInput();
    X is_layer0 = ir.neg(layer_bit);

    B16 P_bits;
    for (int i = 0; i < 128; i++)
        P_bits[i] = ir.pubInput();
    array<X, 32> e_bits;
    for (int i = 0; i < 32; i++)
        e_bits[i] = ir.pubInput();
    array<X, 256> pub_msg;
    for (int i = 0; i < 256; i++)
        pub_msg[i] = ir.pubInput();
    B16 pk_root;
    for (int i = 0; i < 128; i++)
        pk_root[i] = ir.pubInput();

    // 2. Pinned front Manchester link wires at w[0..511]: r_even (256) + r_odd (256)
    B16 r_even_raw, r_even_inv, r_odd_raw, r_odd_inv;
    for (int i = 0; i < 128; i++)
        r_even_raw[i] = ir.privBit();
    for (int i = 0; i < 128; i++)
        r_even_inv[i] = ir.privBit();
    for (int i = 0; i < 128; i++)
        r_odd_raw[i] = ir.privBit();
    for (int i = 0; i < 128; i++)
        r_odd_inv[i] = ir.privBit();
    for (int i = 0; i < 128; i++) {
        ir.assertEq(r_even_inv[i], ir.neg(r_even_raw[i]));
        ir.assertEq(r_odd_inv[i], ir.neg(r_odd_raw[i]));
    }

    // 3. Remaining private witness inputs
    B16 rho;
    for (int i = 0; i < 128; i++)
        rho[i] = ir.privBit();
    array<array<X, 2>, 58> d_sel;
    for (int i = 0; i < 58; i++) {
        d_sel[i][0] = ir.privBit();
        d_sel[i][1] = ir.privBit();
    }
    vector<B16> y_chains(58);
    for (int i = 0; i < 58; i++)
        for (int b = 0; b < 128; b++)
            y_chains[i][b] = ir.privBit();
    vector<B16> auth_path(16);
    for (int lam = 0; lam < 16; lam++)
        for (int b = 0; b < 128; b++)
            auth_path[lam][b] = ir.privBit();

    B16 link_in;
    for (int b = 0; b < 128; b++)
        link_in[b] = ir.mux(col_is_odd, r_even_raw[b], r_odd_raw[b]);

    array<W, 8> sha_iv_p{};
    if (use_sha256) {
        array<W, 8> iv0;
        for (int i = 0; i < 8; i++)
            iv0[i] = ir.template constW32<X>(pq_native::SHA256_IV[i]);
        array<W, 16> blk_p;
        for (int w = 0; w < 4; w++)
            blk_p[w] = bytesToBeW32(&P_bits[w * 32]);
        for (int w = 4; w < 16; w++)
            blk_p[w] = ir.template constW32<X>(0u);
        sha_iv_p = ir.sha256Compress(iv0, blk_p, 8);
    }

    vector<X> m_rho(384, ir.zero());
    for (int b = 0; b < 128; b++)
        m_rho[b] = ir.mux(is_layer0, pub_msg[b], link_in[b]);
    for (int b = 0; b < 128; b++)
        m_rho[128 + b] = ir.mux(is_layer0, pub_msg[128 + b], rho[b]);
    for (int b = 0; b < 128; b++)
        m_rho[256 + b] = rho[b];

    array<X, 23> zero23;
    zero23.fill(ir.zero());
    B16 ad_msg = lxMakeAddrBits(ir, 12, 0, layer_bit, zero23, e_bits);
    B16 D = lxThCircuit(ir, use_sha256, P_bits, sha_iv_p, ad_msg, m_rho, true,
                        is_layer0);

    for (int b = 116; b < 128; b++)
        ir.assertZero(D[b]);
    for (int i = 0; i < 58; i++) {
        ir.assertEq(d_sel[i][0], D[2 * i]);
        ir.assertEq(d_sel[i][1], D[2 * i + 1]);
    }
    vector<vector<X>> terms;
    for (int i = 0; i < 58; i++)
        terms.push_back({d_sel[i][0], d_sel[i][1]});
    while (terms.size() > 1) {
        vector<vector<X>> next;
        for (size_t i = 0; i < terms.size(); i += 2) {
            if (i + 1 < terms.size())
                next.push_back(addBits(ir, terms[i], terms[i + 1]));
            else
                next.push_back(terms[i]);
        }
        terms = std::move(next);
    }
    const auto &sum_bits = terms[0];
    for (size_t b = 0; b < sum_bits.size(); b++)
        ir.assertEq(sum_bits[b],
                    ir.bit(((u32(pq_native::LX_T) >> b) & 1u) != 0));

    auto cur_chains = y_chains;
    array<X, 58> act0, act1, act2;
    for (int i = 0; i < 58; i++) {
        act0[i] = ir.band(ir.neg(d_sel[i][1]), ir.neg(d_sel[i][0]));
        act1[i] = ir.neg(d_sel[i][1]);
        act2[i] = ir.neg(ir.band(d_sel[i][1], d_sel[i][0]));
    }
    lxRunCompactedChainStep(ir, use_sha256, P_bits, sha_iv_p, layer_bit, e_bits,
                            0, 22, act0, cur_chains);
    lxRunCompactedChainStep(ir, use_sha256, P_bits, sha_iv_p, layer_bit, e_bits,
                            1, 34, act1, cur_chains);
    B16 ad_c2 = lxMakeAddrBits(ir, 1, 2, layer_bit, zero23, e_bits);
    for (int i = 0; i < 58; i++) {
        array<X, 256> m_in;
        m_in.fill(ir.zero());
        for (int b = 0; b < 128; b++)
            m_in[b] = cur_chains[i][b];
        for (int b = 0; b < 6; b++)
            m_in[128 + b] = ir.bit(((u32(i) >> b) & 1u) != 0);
        B16 h2 = lxThCircuit256(ir, use_sha256, P_bits, sha_iv_p, ad_c2, m_in);
        for (int b = 0; b < 128; b++)
            cur_chains[i][b] = ir.mux(act2[i], h2[b], cur_chains[i][b]);
    }

    B16 ad_leaf = lxMakeAddrBits(ir, 2, 0, layer_bit, zero23, e_bits);
    vector<X> ends_flat(58 * 128);
    for (int i = 0; i < 58; i++)
        for (int b = 0; b < 128; b++)
            ends_flat[i * 128 + b] = cur_chains[i][b];
    B16 V = lxThCircuit(ir, use_sha256, P_bits, sha_iv_p, ad_leaf, ends_flat);

    for (int lam = 0; lam < 16; lam++) {
        X swap_bit = e_bits[lam];
        array<X, 256> lr;
        for (int b = 0; b < 128; b++) {
            auto [L, R] = ir.condSwap(swap_bit, V[b], auth_path[lam][b]);
            lr[b] = L;
            lr[128 + b] = R;
        }
        array<X, 23> lam_bits;
        lam_bits.fill(ir.zero());
        u32 lv = u32(lam + 1);
        for (int b = 0; b < 5; b++)
            lam_bits[b] = ir.bit(((lv >> b) & 1u) != 0);
        array<X, 32> parent_j;
        parent_j.fill(ir.zero());
        for (int b = 0; b < 32 - (lam + 1); b++)
            parent_j[b] = e_bits[b + lam + 1];
        B16 ad_node = lxMakeAddrBits(ir, 3, 0, layer_bit, lam_bits, parent_j);
        V = lxThCircuit256(ir, use_sha256, P_bits, sha_iv_p, ad_node, lr);
    }

    for (int b = 0; b < 128; b++) {
        X out_slot = ir.mux(col_is_odd, r_odd_raw[b], r_even_raw[b]);
        ir.assertZero(ir.band(has_next_seg, ir.bxor(V[b], out_slot)));
        ir.assertZero(ir.band(is_last_seg, ir.bxor(V[b], pk_root[b])));
    }
}

static inline CompiledDag buildLeanXmssSegmentDag(bool use_sha256) {
    IrBackend ir;
    ir.link_man_bits = LeanXmssCircuitLayout::LINK_MAN_BITS;
    runLeanXmssSegmentCircuit(ir, use_sha256);
    CHECK(ir.pub_bits == LeanXmssCircuitLayout::PUB_BITS);
    CHECK(ir.priv_bits == LeanXmssCircuitLayout::PRIV_BITS);
    return ir.finalize();
}

// ============================================================================
// 2. Templated NIST FIPS 205 SLH-DSA-SHA2-128s Unified 8-Segment Circuit
// ============================================================================
struct SlhCircuitLayout {
    static constexpr int LINK_BITS = 448;
    static constexpr int LINK_MAN_BITS = 2 * LINK_BITS; // 896
    static constexpr int PUB_BITS = 520;
    static constexpr int OFF_R_EVEN = 0;
    static constexpr int OFF_R_ODD = 896;
    static constexpr int OFF_R_RAND = 1792;
    static constexpr int OFF_FORS_SK = 1920;    // 1792
    static constexpr int OFF_FORS_AUTH = 3712;  // 21504
    static constexpr int OFF_WOTS_DSEL = 25216; // 140
    static constexpr int OFF_WOTS_SIG = 25356;  // 4480
    static constexpr int OFF_XMSS_AUTH = 29836; // 1152
    static constexpr int PRIV_BITS = 30988;
};

template <class B, class X>
static inline array<X, 176> slhMakeAdrsCBitsArr(
    B &ir, const array<X, 4> &layer4, const array<X, 54> &tree54, u8 type,
    const array<X, 9> &kp9, u32 f1_const, const X *f2_le_bits, size_t f2_len) {
    array<X, 176> a;
    a.fill(ir.zero());
    for (int k = 0; k < 4; k++)
        a[k] = layer4[k];
    for (int bit = 0; bit < 54; bit++) {
        int be_byte = 1 + (7 - (bit / 8));
        a[be_byte * 8 + (bit % 8)] = tree54[bit];
    }
    for (int k = 0; k < 8; k++)
        a[9 * 8 + k] = ir.bit(((type >> k) & 1u) != 0);
    for (int bit = 0; bit < 9; bit++) {
        int be_byte = 10 + (3 - (bit / 8));
        a[be_byte * 8 + (bit % 8)] = kp9[bit];
    }
    for (int b = 0; b < 4; b++) {
        u8 bv = u8(f1_const >> (24 - 8 * b));
        for (int k = 0; k < 8; k++)
            a[(14 + b) * 8 + k] = ir.bit(((bv >> k) & 1u) != 0);
    }
    for (size_t bit = 0; bit < f2_len && bit < 32; bit++) {
        int be_byte = 18 + (3 - int(bit / 8));
        a[be_byte * 8 + int(bit % 8)] = f2_le_bits[bit];
    }
    return a;
}

// Stack-only 1-block SLH-DSA SHA-256 block builder (for MBITS == 128 or 256, zero heap alloc!)
template <size_t MBITS, class B, class X>
static inline array<array<X, 32>, 16> slhMake1Block(
    B &ir, const array<X, 176> &adrs, const array<X, MBITS> &msg_bits) {
    constexpr size_t rem_bytes = 22 + MBITS / 8;
    static_assert(rem_bytes + 9 <= 64);
    array<X, 512> stream;
    stream.fill(ir.zero());
    for (int i = 0; i < 176; i++)
        stream[i] = adrs[i];
    for (size_t i = 0; i < MBITS; i++)
        stream[176 + i] = msg_bits[i];
    stream[rem_bytes * 8 + 7] = ir.one();
    constexpr u64 bit_len = u64(64 + rem_bytes) * 8ull;
    for (int i = 0; i < 8; i++) {
        u8 bv = u8(bit_len >> (8 * (7 - i)));
        size_t pos = 56 + i;
        for (int k = 0; k < 8; k++)
            stream[pos * 8 + k] = ir.bit(((bv >> k) & 1u) != 0);
    }
    array<array<X, 32>, 16> blk;
    for (int w = 0; w < 16; w++)
        blk[w] = bytesToBeW32(&stream[w * 32]);
    return blk;
}

template <class B, class X>
static inline array<X, 176> slhMakeAdrsCBits(
    B &ir, const array<X, 4> &layer4, const array<X, 54> &tree54, u8 type,
    const array<X, 9> &kp9, u32 f1_const, const vector<X> &f2_le_bits) {
    array<X, 176> a;
    a.fill(ir.zero());
    for (int k = 0; k < 4; k++)
        a[k] = layer4[k];
    for (int bit = 0; bit < 54; bit++) {
        int be_byte = 1 + (7 - (bit / 8));
        a[be_byte * 8 + (bit % 8)] = tree54[bit];
    }
    for (int k = 0; k < 8; k++)
        a[9 * 8 + k] = ir.bit(((type >> k) & 1u) != 0);
    for (int bit = 0; bit < 9; bit++) {
        int be_byte = 10 + (3 - (bit / 8));
        a[be_byte * 8 + (bit % 8)] = kp9[bit];
    }
    for (int b = 0; b < 4; b++) {
        u8 bv = u8(f1_const >> (24 - 8 * b));
        for (int k = 0; k < 8; k++)
            a[(14 + b) * 8 + k] = ir.bit(((bv >> k) & 1u) != 0);
    }
    for (size_t bit = 0; bit < f2_le_bits.size() && bit < 32; bit++) {
        int be_byte = 18 + (3 - int(bit / 8));
        a[be_byte * 8 + int(bit % 8)] = f2_le_bits[bit];
    }
    return a;
}

template <class B, class X>
static inline vector<X> constLeBits(B &ir, u32 v, int nbits) {
    vector<X> b(nbits);
    for (int i = 0; i < nbits; i++)
        b[i] = ir.bit(((v >> i) & 1u) != 0);
    return b;
}

template <class B, class X>
static inline vector<array<array<X, 32>, 16>> slhMakePaddedBlocks(
    B &ir, const array<X, 176> &adrs, const vector<X> &msg_bits,
    size_t pre_bytes = 64) {
    size_t rem_bytes = 22 + msg_bits.size() / 8;
    size_t total_padded = ((rem_bytes + 9 + 63) / 64) * 64;
    size_t nb = total_padded / 64;
    vector<X> stream(total_padded * 8, ir.zero());
    for (int i = 0; i < 176; i++)
        stream[i] = adrs[i];
    for (size_t i = 0; i < msg_bits.size(); i++)
        stream[176 + i] = msg_bits[i];
    stream[rem_bytes * 8 + 7] = ir.one();
    u64 bit_len = u64(pre_bytes + rem_bytes) * 8ull;
    for (int i = 0; i < 8; i++) {
        u8 bv = u8(bit_len >> (8 * (7 - i)));
        size_t pos = total_padded - 8 + i;
        for (int k = 0; k < 8; k++)
            stream[pos * 8 + k] = ir.bit(((bv >> k) & 1u) != 0);
    }
    vector<array<array<X, 32>, 16>> blks(nb);
    for (size_t b = 0; b < nb; b++)
        for (int w = 0; w < 16; w++)
            blks[b][w] = bytesToBeW32(&stream[b * 512 + w * 32]);
    return blks;
}

template <class B, class X>
static inline vector<array<array<X, 32>, 16>> shaMakeRawPaddedBlocks(
    B &ir, const vector<X> &raw_bits) {
    size_t len = raw_bits.size() / 8;
    size_t total_padded = ((len + 9 + 63) / 64) * 64;
    size_t nb = total_padded / 64;
    vector<X> stream(total_padded * 8, ir.zero());
    for (size_t i = 0; i < raw_bits.size(); i++)
        stream[i] = raw_bits[i];
    stream[len * 8 + 7] = ir.one();
    u64 bit_len = u64(len) * 8ull;
    for (int i = 0; i < 8; i++) {
        u8 bv = u8(bit_len >> (8 * (7 - i)));
        size_t pos = total_padded - 8 + i;
        for (int k = 0; k < 8; k++)
            stream[pos * 8 + k] = ir.bit(((bv >> k) & 1u) != 0);
    }
    vector<array<array<X, 32>, 16>> blks(nb);
    for (size_t b = 0; b < nb; b++)
        for (int w = 0; w < 16; w++)
            blks[b][w] = bytesToBeW32(&stream[b * 512 + w * 32]);
    return blks;
}

template <class B> static inline void runSlhDsaSegmentCircuit(B &ir, pq_native::Context ctx = {}) {
    using X = typename B::X;
    using W = array<X, 32>;
    using B16 = array<X, 128>;
    using B32 = array<X, 256>;
    constexpr int LB = SlhCircuitLayout::LINK_BITS;

    // 1. Public inputs FIRST (520 bits)
    X col_is_odd = ir.pubInput();
    X has_next_seg = ir.pubInput();
    X is_last_seg = ir.pubInput();
    X is_fors = ir.pubInput();
    X is_xmss = ir.neg(is_fors);
    array<X, 4> layer4;
    for (int k = 0; k < 4; k++)
        layer4[k] = ir.pubInput();
    B16 pk_seed, pk_root;
    for (int i = 0; i < 128; i++)
        pk_seed[i] = ir.pubInput();
    for (int i = 0; i < 128; i++)
        pk_root[i] = ir.pubInput();
    B32 msg32;
    for (int i = 0; i < 256; i++)
        msg32[i] = ir.pubInput();

    // 2. Pinned front Manchester link wires at w[0..4*448-1]
    vector<X> r_even_raw(LB), r_even_inv(LB), r_odd_raw(LB), r_odd_inv(LB);
    for (int i = 0; i < LB; i++)
        r_even_raw[i] = ir.privBit();
    for (int i = 0; i < LB; i++)
        r_even_inv[i] = ir.privBit();
    for (int i = 0; i < LB; i++)
        r_odd_raw[i] = ir.privBit();
    for (int i = 0; i < LB; i++)
        r_odd_inv[i] = ir.privBit();
    for (int i = 0; i < LB; i++) {
        ir.assertEq(r_even_inv[i], ir.neg(r_even_raw[i]));
        ir.assertEq(r_odd_inv[i], ir.neg(r_odd_raw[i]));
    }

    // 3. Remaining private witness inputs
    B16 R_rand;
    for (int i = 0; i < 128; i++)
        R_rand[i] = ir.privBit();
    vector<B16> fors_sk(14);
    for (int t = 0; t < 14; t++)
        for (int b = 0; b < 128; b++)
            fors_sk[t][b] = ir.privBit();
    vector<array<B16, 12>> fors_auth(14);
    for (int t = 0; t < 14; t++)
        for (int h = 0; h < 12; h++)
            for (int b = 0; b < 128; b++)
                fors_auth[t][h][b] = ir.privBit();
    vector<array<X, 4>> wots_dsel(35);
    for (int i = 0; i < 35; i++)
        for (int b = 0; b < 4; b++)
            wots_dsel[i][b] = ir.privBit();
    vector<B16> wots_sig(35);
    for (int i = 0; i < 35; i++)
        for (int b = 0; b < 128; b++)
            wots_sig[i][b] = ir.privBit();
    vector<B16> xmss_auth(9);
    for (int h = 0; h < 9; h++)
        for (int b = 0; b < 128; b++)
            xmss_auth[h][b] = ir.privBit();

    vector<X> link_in(LB);
    for (int i = 0; i < LB; i++)
        link_in[i] = ir.mux(col_is_odd, r_even_raw[i], r_odd_raw[i]);
    B16 in_root;
    for (int i = 0; i < 128; i++)
        in_root[i] = link_in[i];
    array<W, 8> in_iv_seed;
    for (int w = 0; w < 8; w++)
        in_iv_seed[w] = bytesToBeW32(&link_in[128 + w * 32]);
    array<X, 54> in_tree54;
    for (int i = 0; i < 54; i++)
        in_tree54[i] = link_in[384 + i];
    array<X, 9> in_leaf9;
    for (int i = 0; i < 9; i++)
        in_leaf9[i] = link_in[438 + i];

    array<array<X, 4>, 35> calc_digits{};
    vector<vector<X>> csum_terms;
    for (int byte_i = 0; byte_i < 16; byte_i++) {
        array<X, 4> hi_nib = {in_root[byte_i * 8 + 4], in_root[byte_i * 8 + 5],
                              in_root[byte_i * 8 + 6], in_root[byte_i * 8 + 7]};
        array<X, 4> lo_nib = {in_root[byte_i * 8 + 0], in_root[byte_i * 8 + 1],
                              in_root[byte_i * 8 + 2], in_root[byte_i * 8 + 3]};
        calc_digits[2 * byte_i] = hi_nib;
        calc_digits[2 * byte_i + 1] = lo_nib;
        csum_terms.push_back(
            {ir.neg(hi_nib[0]), ir.neg(hi_nib[1]), ir.neg(hi_nib[2]),
             ir.neg(hi_nib[3])});
        csum_terms.push_back(
            {ir.neg(lo_nib[0]), ir.neg(lo_nib[1]), ir.neg(lo_nib[2]),
             ir.neg(lo_nib[3])});
    }
    while (csum_terms.size() > 1) {
        vector<vector<X>> nxt;
        for (size_t i = 0; i < csum_terms.size(); i += 2) {
            if (i + 1 < csum_terms.size())
                nxt.push_back(addBits(ir, csum_terms[i], csum_terms[i + 1]));
            else
                nxt.push_back(csum_terms[i]);
        }
        csum_terms = std::move(nxt);
    }
    auto csum_bits = csum_terms[0];
    while (csum_bits.size() < 12)
        csum_bits.push_back(ir.zero());
    calc_digits[32] = {csum_bits[8], csum_bits[9], csum_bits[10],
                       csum_bits[11]};
    calc_digits[33] = {csum_bits[4], csum_bits[5], csum_bits[6], csum_bits[7]};
    calc_digits[34] = {csum_bits[0], csum_bits[1], csum_bits[2], csum_bits[3]};

    for (int i = 0; i < 35; i++)
        for (int b = 0; b < 4; b++)
            ir.assertZero(
                ir.band(is_xmss, ir.bxor(wots_dsel[i][b], calc_digits[i][b])));

    array<array<X, 15>, 35> act_wots{};
    for (int i = 0; i < 35; i++) {
        const auto &d = wots_dsel[i];
        for (int s = 0; s < 15; s++) {
            u32 cval = u32(s + 1);
            X carry = ir.zero();
            for (int b = 0; b < 4; b++)
                carry = ir.gate3(ir.neg(d[b]),
                                 ir.bit(((cval >> b) & 1u) != 0), carry)
                            .first;
            act_wots[i][s] = carry;
        }
    }

    auto runSharedSha = [&](const array<W, 8> &f_iv, const array<W, 16> &f_blk,
                            const array<W, 8> &x_iv, const array<W, 16> &x_blk,
                            int out_w = 8) -> array<W, 8> {
        array<W, 8> iv;
        array<W, 16> blk;
        for (int w = 0; w < 8; w++)
            for (int b = 0; b < 32; b++)
                iv[w][b] = ir.mux(is_fors, f_iv[w][b], x_iv[w][b]);
        for (int w = 0; w < 16; w++)
            for (int b = 0; b < 32; b++)
                blk[w][b] = ir.mux(is_fors, f_blk[w][b], x_blk[w][b]);
        return ir.sha256Compress(iv, blk, out_w);
    };

    array<W, 8> sha_std_iv;
    for (int w = 0; w < 8; w++)
        sha_std_iv[w] = ir.template constW32<X>(pq_native::SHA256_IV[w]);

    auto xmss_chains = wots_sig;
    int x_core = 0;
    auto nextXmssWotsInput = [&](array<W, 8> &x_iv,
                                 array<W, 16> &x_blk) -> std::pair<int, int> {
        int ch = x_core / 15, st = x_core % 15;
        x_core++;
        x_iv = in_iv_seed;
        array<X, 4> st_bits = {ir.bit((st & 1) != 0), ir.bit((st & 2) != 0),
                               ir.bit((st & 4) != 0), ir.bit((st & 8) != 0)};
        auto ad = slhMakeAdrsCBitsArr(ir, layer4, in_tree54,
                                      pq_native::SLH_WOTS_HASH, in_leaf9,
                                      u32(ch), st_bits.data(), 4);
        x_blk = slhMake1Block<128>(ir, ad, xmss_chains[ch]);
        return {ch, st};
    };
    auto finishXmssWotsOutput = [&](int ch, int st,
                                    const array<W, 8> &sha_out) {
        B16 h16;
        for (int w = 0; w < 4; w++)
            beW32ToBytes(sha_out[w], &h16[w * 32]);
        X act = act_wots[ch][st];
        for (int b = 0; b < 128; b++)
            xmss_chains[ch][b] = ir.mux(act, h16[b], xmss_chains[ch][b]);
    };

    // Core 0: FORS IV_seed (needs all 8 words!)
    array<W, 16> f0_blk;
    for (int w = 0; w < 4; w++)
        f0_blk[w] = bytesToBeW32(&pk_seed[w * 32]);
    for (int w = 4; w < 16; w++)
        f0_blk[w] = ir.template constW32<X>(0u);
    array<W, 8> x_iv;
    array<W, 16> x_blk;
    auto [c0_ch, c0_st] = nextXmssWotsInput(x_iv, x_blk);
    auto fors_iv_seed = runSharedSha(sha_std_iv, f0_blk, x_iv, x_blk, 8);
    finishXmssWotsOutput(c0_ch, c0_st, fors_iv_seed);

    // Cores 1..4: H_msg (needs all 8 words!)
    auto framed = pq_native::slh_pure_message(array<u8,32>{}.data(), ctx);
    vector<X> hmsg_in1((48 + framed.size()) * 8);
    for (int b = 0; b < 128; b++) {
        hmsg_in1[b] = R_rand[b];
        hmsg_in1[128 + b] = pk_seed[b];
        hmsg_in1[256 + b] = pk_root[b];
    }
    for (size_t b = 0; b < (2 + ctx.size()) * 8; ++b)
        hmsg_in1[384 + b] = ir.bit((framed[b/8] >> (b % 8)) & 1u);
    std::copy(msg32.begin(), msg32.end(), hmsg_in1.end() - 256);
    auto h_st2 = sha_std_iv;
    for (const auto &block : shaMakeRawPaddedBlocks(ir, hmsg_in1)) {
        auto [ch, st] = nextXmssWotsInput(x_iv, x_blk);
        h_st2 = runSharedSha(h_st2, block, x_iv, x_blk, 8);
        finishXmssWotsOutput(ch, st, h_st2);
    }

    B32 seed32;
    for (int w = 0; w < 8; w++)
        beW32ToBytes(h_st2[w], &seed32[w * 32]);

    vector<X> mgf_in(68 * 8, ir.zero());
    for (int b = 0; b < 128; b++) {
        mgf_in[b] = R_rand[b];
        mgf_in[128 + b] = pk_seed[b];
    }
    for (int b = 0; b < 256; b++)
        mgf_in[256 + b] = seed32[b];
    auto mgf_blks = shaMakeRawPaddedBlocks(ir, mgf_in);

    auto [c3_ch, c3_st] = nextXmssWotsInput(x_iv, x_blk);
    auto m_st1 = runSharedSha(sha_std_iv, mgf_blks[0], x_iv, x_blk, 8);
    finishXmssWotsOutput(c3_ch, c3_st, m_st1);

    auto [c4_ch, c4_st] = nextXmssWotsInput(x_iv, x_blk);
    auto m_st2 = runSharedSha(m_st1, mgf_blks[1], x_iv, x_blk, 8);
    finishXmssWotsOutput(c4_ch, c4_st, m_st2);

    B32 dig32;
    for (int w = 0; w < 8; w++)
        beW32ToBytes(m_st2[w], &dig32[w * 32]);

    array<array<X, 12>, 14> fors_idx{};
    for (int t = 0; t < 14; t++) {
        int bit_off = t * 12;
        for (int b = 0; b < 12; b++) {
            int pos = bit_off + (11 - b);
            fors_idx[t][b] = dig32[(pos / 8) * 8 + (7 - (pos % 8))];
        }
    }
    array<X, 54> fors_tree54{};
    for (int b = 0; b < 54; b++)
        fors_tree54[b] = dig32[(27 - (b / 8)) * 8 + (b % 8)];
    array<X, 9> fors_leaf9{};
    for (int b = 0; b < 9; b++)
        fors_leaf9[b] = dig32[(29 - (b / 8)) * 8 + (b % 8)];

    // Cores 5..186: 14 FORS trees (both FORS F/H and XMSS WOTS F only use out_w = 4!)
    array<X, 4> zero4;
    zero4.fill(ir.zero());
    array<B16, 14> fors_roots{};
    for (int t = 0; t < 14; t++) {
        array<X, 16> node_idx_bits;
        node_idx_bits.fill(ir.zero());
        for (int b = 0; b < 12; b++)
            node_idx_bits[b] = fors_idx[t][b];
        for (int b = 0; b < 4; b++)
            node_idx_bits[12 + b] = ir.bit(((u32(t) >> b) & 1u) != 0);

        auto ad_f = slhMakeAdrsCBitsArr(ir, zero4, fors_tree54,
                                        pq_native::SLH_FORS_TREE, fors_leaf9,
                                        0u, node_idx_bits.data(), 16);
        auto f_blk = slhMake1Block<128>(ir, ad_f, fors_sk[t]);

        auto [ch_f, st_f] = nextXmssWotsInput(x_iv, x_blk);
        auto st_leaf = runSharedSha(fors_iv_seed, f_blk, x_iv, x_blk, 4);
        finishXmssWotsOutput(ch_f, st_f, st_leaf);

        B16 fnode;
        for (int w = 0; w < 4; w++)
            beW32ToBytes(st_leaf[w], &fnode[w * 32]);

        for (int h = 0; h < 12; h++) {
            X sw = fors_idx[t][h];
            array<X, 256> lr;
            for (int b = 0; b < 128; b++) {
                auto [L, R] = ir.condSwap(sw, fnode[b], fors_auth[t][h][b]);
                lr[b] = L;
                lr[128 + b] = R;
            }
            auto ad_h = slhMakeAdrsCBitsArr(
                ir, zero4, fors_tree54, pq_native::SLH_FORS_TREE, fors_leaf9,
                u32(h + 1), node_idx_bits.data() + (h + 1), 16 - (h + 1));
            auto h_blk = slhMake1Block<256>(ir, ad_h, lr);
            auto [ch_h, st_h] = nextXmssWotsInput(x_iv, x_blk);
            auto st_h_out = runSharedSha(fors_iv_seed, h_blk, x_iv, x_blk, 4);
            finishXmssWotsOutput(ch_h, st_h, st_h_out);
            for (int w = 0; w < 4; w++)
                beW32ToBytes(st_h_out[w], &fnode[w * 32]);
        }
        fors_roots[t] = fnode;
    }

    // Cores 187..190: T_k (blocks 0..2 need 8 chaining words, block 3 needs 4!)
    vector<X> froots_flat(14 * 128);
    for (int t = 0; t < 14; t++)
        for (int b = 0; b < 128; b++)
            froots_flat[t * 128 + b] = fors_roots[t][b];
    auto ad_tk = slhMakeAdrsCBits(
        ir, zero4, fors_tree54, pq_native::SLH_FORS_ROOTS, fors_leaf9, 0u, {});
    auto tk_blks = slhMakePaddedBlocks(ir, ad_tk, froots_flat);
    array<W, 8> tk_st = fors_iv_seed;
    for (int b = 0; b < 4; b++) {
        auto [ch_t, st_t] = nextXmssWotsInput(x_iv, x_blk);
        tk_st = runSharedSha(tk_st, tk_blks[b], x_iv, x_blk, b == 3 ? 4 : 8);
        finishXmssWotsOutput(ch_t, st_t, tk_st);
    }
    B16 pk_fors;
    for (int w = 0; w < 4; w++)
        beW32ToBytes(tk_st[w], &pk_fors[w * 32]);

    // Cores 191..524: Remaining XMSS WOTS+ steps (out_w = 4!)
    while (x_core < 35 * 15) {
        auto [ch, st] = nextXmssWotsInput(x_iv, x_blk);
        auto sha_out = ir.sha256Compress(x_iv, x_blk, 4);
        finishXmssWotsOutput(ch, st, sha_out);
    }

    // Cores 525..534: T_len (blocks 0..8 need 8 words, block 9 needs 4!)
    vector<X> wends_flat(35 * 128);
    for (int i = 0; i < 35; i++)
        for (int b = 0; b < 128; b++)
            wends_flat[i * 128 + b] = xmss_chains[i][b];
    auto ad_tw = slhMakeAdrsCBits(ir, layer4, in_tree54, pq_native::SLH_WOTS_PK,
                                  in_leaf9, 0u, {});
    auto tw_blks = slhMakePaddedBlocks(ir, ad_tw, wends_flat);
    array<W, 8> tw_st = in_iv_seed;
    for (int b = 0; b < 10; b++)
        tw_st = ir.sha256Compress(tw_st, tw_blks[b], b == 9 ? 4 : 8);
    B16 xnode;
    for (int w = 0; w < 4; w++)
        beW32ToBytes(tw_st[w], &xnode[w * 32]);

    // Cores 535..543: 9-level XMSS Merkle path (out_w = 4!)
    array<X, 9> zero_kp;
    zero_kp.fill(ir.zero());
    for (int h = 0; h < 9; h++) {
        X sw = in_leaf9[h];
        array<X, 256> lr;
        for (int b = 0; b < 128; b++) {
            auto [L, R] = ir.condSwap(sw, xnode[b], xmss_auth[h][b]);
            lr[b] = L;
            lr[128 + b] = R;
        }
        auto ad_xh = slhMakeAdrsCBitsArr(ir, layer4, in_tree54,
                                         pq_native::SLH_TREE, zero_kp,
                                         u32(h + 1), in_leaf9.data() + (h + 1),
                                         9 - (h + 1));
        auto xh_blk = slhMake1Block<256>(ir, ad_xh, lr);
        auto xh_st = ir.sha256Compress(in_iv_seed, xh_blk, 4);
        for (int w = 0; w < 4; w++)
            beW32ToBytes(xh_st[w], &xnode[w * 32]);
    }

    vector<X> calc_link_out(LB, ir.zero());
    for (int b = 0; b < 128; b++)
        calc_link_out[b] = ir.mux(is_fors, pk_fors[b], xnode[b]);
    B32 fors_iv_bytes;
    for (int w = 0; w < 8; w++)
        beW32ToBytes(fors_iv_seed[w], &fors_iv_bytes[w * 32]);
    for (int b = 0; b < 256; b++)
        calc_link_out[128 + b] =
            ir.mux(is_fors, fors_iv_bytes[b], link_in[128 + b]);
    for (int b = 0; b < 54; b++) {
        X shifted = (b + 9 < 54) ? in_tree54[b + 9] : ir.zero();
        calc_link_out[384 + b] = ir.mux(is_fors, fors_tree54[b], shifted);
    }
    for (int b = 0; b < 9; b++)
        calc_link_out[438 + b] = ir.mux(is_fors, fors_leaf9[b], in_tree54[b]);
    // bit 447 is zero pad (already zero)

    for (int i = 0; i < LB; i++) {
        X out_slot = ir.mux(col_is_odd, r_odd_raw[i], r_even_raw[i]);
        ir.assertZero(ir.band(has_next_seg, ir.bxor(calc_link_out[i], out_slot)));
    }
    for (int b = 0; b < 128; b++)
        ir.assertZero(ir.band(is_last_seg, ir.bxor(xnode[b], pk_root[b])));
}

static inline CompiledDag buildSlhDsaSegmentDag(pq_native::Context ctx = {}) {
    IrBackend ir;
    ir.link_man_bits = SlhCircuitLayout::LINK_MAN_BITS;
    runSlhDsaSegmentCircuit(ir, ctx);
    CHECK(ir.pub_bits == SlhCircuitLayout::PUB_BITS);
    CHECK(ir.priv_bits == SlhCircuitLayout::PRIV_BITS);
    return ir.finalize();
}

// ============================================================================
// Batch Witness & Statement Containers with Compiled Native PackedBackend!
// ============================================================================
enum class CircuitKind : u8 {
    LEANXMSS_BLAKE3 = 0,
    LEANXMSS_SHA256 = 1,
    SLH_DSA_SHA2_128S = 2,
};

// SLH-DSA uses seed || root with slot zero. leanXMSS uses P || root
// with the full unsigned 32-bit index, including its upper tree number.
struct PublicRecord {
    array<u8, 16> seed{}, root{};
    array<u8, 32> msg{};
    u32 slot = 0;
    PublicRecord() = default;
    PublicRecord(const pq_native::SlhPk &pk, const array<u8, 32> &m)
        : seed(std::to_array(pk.seed)), root(std::to_array(pk.root)), msg(m) {}
    PublicRecord(const pq_native::LeanXmssPk &pk, const array<u8, 32> &m, u32 idx)
        : seed(std::to_array(pk.P)), root(std::to_array(pk.root)), msg(m), slot(idx) {}
};

struct Statement {
    CircuitKind kind;
    vector<PublicRecord> records;
    vector<u8> context{};
    void validate() const {
        bool slh = kind == CircuitKind::SLH_DSA_SHA2_128S;
        if (!slh && kind != CircuitKind::LEANXMSS_BLAKE3 &&
            kind != CircuitKind::LEANXMSS_SHA256)
            throw std::invalid_argument("unknown circuit");
        size_t n = records.size();
        if (slh ? (n != 8 && n != 64) : (n != 32 && n != 1408))
            throw std::invalid_argument("unsupported signature count");
        if (context.size() > 255 || (!slh && !context.empty()))
            throw std::invalid_argument("invalid context");
        if (slh) for (const auto &rec : records)
            if (rec.slot) throw std::invalid_argument("SLH-DSA has no slot");
    }
    CompiledDag compile() const {
        validate();
        if (kind == CircuitKind::SLH_DSA_SHA2_128S)
            return buildSlhDsaSegmentDag(context);
        return buildLeanXmssSegmentDag(kind == CircuitKind::LEANXMSS_SHA256);
    }
};

inline CompiledDag descriptor(CircuitKind kind, pq_native::Context context = {}) {
    auto emit = [&](auto &ir) {
        if (kind == CircuitKind::SLH_DSA_SHA2_128S) {
            ir.link_man_bits = SlhCircuitLayout::LINK_MAN_BITS;
            runSlhDsaSegmentCircuit(ir, context);
        } else {
            ir.link_man_bits = LeanXmssCircuitLayout::LINK_MAN_BITS;
            runLeanXmssSegmentCircuit(ir, kind == CircuitKind::LEANXMSS_SHA256);
        }
        return ir.finalize();
    };
    Symbolic<Record::Count> counter;
    auto shape = emit(counter);
    Symbolic<Record::Digest> encoder(&shape);
    auto result = emit(encoder);
    CHECK(result.n == shape.n && result.nw == shape.nw && result.opCount == shape.opCount);
    return result;
}

static inline void putBytes(u8 *dst, int off, const u8 *bytes, int nbytes) {
    for (int b = 0; b < nbytes; b++)
        for (int k = 0; k < 8; k++)
            dst[off + b * 8 + k] = (bytes[b] >> k) & 1u;
}

struct WorkloadBatch {
    bool hash_test = false;
    string name;
    vector<u8> context;
    CircuitKind ckind = CircuitKind::LEANXMSS_BLAKE3;
    ProfileCfg cfg;
    int num_sigs = 0;
    int segs_per_sig = 2;
    int lanes_per_col = 1;
    int m = 0;
    int bits = 0;
    int cone_rows = 0;
    // The lane index is the low coordinate of the multilinear extension.
    // Eleven lanes occupy a virtual cube of sixteen. Store only live pairs.
    int laneBits() const { return std::bit_width(unsigned(lanes_per_col - 1)); }
    size_t pairsAt(int round) const {
        if (round < laneBits())
            return size_t(cone_rows) * (((lanes_per_col - 1) >> (round + 1)) + 1);
        return ((cone_rows - 1) >> (round + 1 - laneBits())) + 1;
    }
    size_t pairWidth(int round) const {
        return round < laneBits() ? size_t(((lanes_per_col - 1) >> round) + 1) : 0;
    }
    int link_man_rows = 0;
    vector<int> active_even_links;
    vector<int> active_odd_links;

    int pub_rows_col = 0;
    vector<u32> pub_cols;
    vector<vector<u8>> inst_pub_bits;
    vector<vector<u8>> inst_priv_bits;
    // Large batches store the private input (not gate traces) directly in
    // 64-instance words. Small tests need individually mutable witness bits.
    vector<vector<u64>> privateWords;
    u8 privateBit(int inst, int bit) const {
        if (privateWords.empty()) return inst_priv_bits[inst][bit];
        return u8((privateWords[inst/64][bit] >> (inst%64)) & 1);
    }

    void initDims(const CompiledDag &dag, bool private_inputs) {
        int raw_m = lanes_per_col * dag.n;
        m = ((raw_m + BLOCK_BITS - 1) / BLOCK_BITS) * BLOCK_BITS;
        cone_rows = dag.n;
        bits = laneBits() + std::bit_width(unsigned(cone_rows - 1));
        link_man_rows = lanes_per_col * dag.link_man_bits;
        pub_rows_col = ((lanes_per_col * dag.pub_bits + 31) / 32) * 32;
        pub_cols.assign(size_t(cfg.K) * (pub_rows_col / 32), 0u);
        inst_pub_bits.assign(size_t(cfg.K * lanes_per_col),
                             vector<u8>(dag.pub_bits, 0));
        inst_priv_bits.clear();
        privateWords.clear();
        if (private_inputs)
            inst_priv_bits.assign(size_t(cfg.K * lanes_per_col), vector<u8>(dag.priv_bits));
    }

    WorkloadBatch() = default;
    WorkloadBatch(const Statement &st, const CompiledDag &dag, bool private_inputs = false)
        : context(st.context), ckind(st.kind), num_sigs(int(st.records.size())) {
        st.validate();
        bool slh = ckind == CircuitKind::SLH_DSA_SHA2_128S;
        name = (slh ? "slh_dsa_sha2_128s_" :
                (ckind == CircuitKind::LEANXMSS_SHA256 ? "leanxmss_sha256_" :
                                                        "leanxmss_blake3_"))
             + std::to_string(num_sigs);
        segs_per_sig = slh ? 8 : 2;
        int K = num_sigs * segs_per_sig == 64 ? 64 : 256;
        cfg = {K, blockRank(K), K == 64 ? 17 : 18};
        lanes_per_col = num_sigs * segs_per_sig / K;
        initDims(dag, private_inputs);
        for (int col = 0; col < K; col++) {
            int seg = col % segs_per_sig;
            bool last = seg + 1 == segs_per_sig;
            if (!last) (col & 1 ? active_odd_links : active_even_links).push_back(col);
            for (int l = 0; l < lanes_per_col; l++) {
                auto &rec = st.records[(col / segs_per_sig) * lanes_per_col + l];
                u8 *pb = inst_pub_bits[col * lanes_per_col + l].data();
                pb[0] = col & 1;
                pb[1] = !last;
                pb[2] = last;
                if (slh) {
                    pb[3] = seg == 0;
                    for (int k = 0; k < 4; ++k)
                        pb[4 + k] = (std::max(0, seg - 1) >> k) & 1;
                    putBytes(pb, 8, rec.seed.data(), 16);
                    putBytes(pb, 136, rec.root.data(), 16);
                    putBytes(pb, 264, rec.msg.data(), 32);
                } else {
                    pb[3] = seg;
                    putBytes(pb, 4, rec.seed.data(), 16);
                    u32 idx = rec.slot >> (seg * 16);
                    for (int b = 0; b < 32; ++b) pb[132 + b] = (idx >> b) & 1;
                    if (!seg) putBytes(pb, 164, rec.msg.data(), 32);
                    else putBytes(pb, 420, rec.root.data(), 16);
                }
            }
        }
        syncPubCols(dag);
    }

    void syncPubCols(const CompiledDag &dag) {
        std::fill(pub_cols.begin(), pub_cols.end(), 0u);
        int words_col = pub_rows_col / 32;
        for (int c = 0; c < cfg.K; c++) {
            for (int l = 0; l < lanes_per_col; l++) {
                const auto &pb = inst_pub_bits[c * lanes_per_col + l];
                for (int j = 0; j < dag.pub_bits; j++) {
                    if (pb[j]) {
                        int r = l * dag.pub_bits + j;
                        pub_cols[size_t(c) * words_col + (r >> 5)] |=
                            (1u << (r & 31));
                    }
                }
            }
        }
    }

};

// Populate WorkloadBatch for 1,408 leanXMSS signatures (BLAKE3 or SHA-256)
static inline Statement populateLeanXmssBatch(
    bool use_sha256, const CompiledDag &dag, WorkloadBatch &wb,
    vector<pq_native::LeanXmssPk> &out_pks, vector<array<u8, 32>> &out_msgs,
    vector<pq_native::LeanXmssSig> &out_sigs, int total_slots = 1408) {
    CHECK(total_slots == 32 || total_slots == 1408);
    const int NUM_VALS = total_slots == 32 ? 1 : 4;
    vector<pq_native::LeanXmssValidator> vals(NUM_VALS);
    for (int v = 0; v < NUM_VALS; v++)
        vals[v].init(use_sha256, 100u + u32(v), u32(v + 1));

    out_pks.resize(total_slots);
    out_msgs.resize(total_slots);
    out_sigs.resize(total_slots);

    par(total_slots, [&](int s) {
        int val_id = s % NUM_VALS;
        u32 local_leaf = u32(s / NUM_VALS);
        Hash hm("ef_pq/leanxmss/msg");
        hm.put(u32(use_sha256));
        hm.put(u32(s));
        hm.get(out_msgs[s].data(), 32);
        out_pks[s] = vals[val_id].pk;
        out_sigs[s] = vals[val_id].sign(local_leaf, out_msgs[s].data());
        CHECK(pq_native::leanxmss_verify_native(
            use_sha256, out_pks[s], out_msgs[s].data(), out_sigs[s]));
    });

    Statement st{use_sha256 ? CircuitKind::LEANXMSS_SHA256
                           : CircuitKind::LEANXMSS_BLAKE3, {}};
    for (int s = 0; s < total_slots; ++s)
        st.records.emplace_back(out_pks[s], out_msgs[s], out_sigs[s].idx);
    bool packed = total_slots == 1408;
    wb = WorkloadBatch(st, dag, !packed);
    if (packed) wb.privateWords.assign(total_slots*2/64, vector<u64>(dag.priv_bits));
    // Each group owns an integral number of packed private words.
    par(wb.cfg.K / 64, [&](int group) {
        int slots = 32 * wb.lanes_per_col;
        for (int s = group * slots; s < (group + 1) * slots; ++s) {
            int p = s / wb.lanes_per_col, l = s % wb.lanes_per_col;
            const auto &pk = out_pks[s];
            const auto &msg = out_msgs[s];
            const auto &sig = out_sigs[s];

            u32 sha_iv_p[8];
            if (use_sha256)
                pq_native::lx_precompute_sha_iv(pk.P, sha_iv_p);
            const u32 *iv_ptr = use_sha256 ? sha_iv_p : nullptr;
            u8 leaf0[16], X_bot[16];
            CHECK(pq_native::lx_ots_leaf(use_sha256, pk.P, iv_ptr, 0, sig.idx,
                                         msg.data(), 32, sig.layer[0], leaf0));
            pq_native::lx_tree_fold(use_sha256, pk.P, iv_ptr, 0, sig.idx, leaf0,
                                    sig.layer[0].path, X_bot);

            for (int seg = 0; seg < 2; seg++) {
                int col = 2 * p + seg;
                int inst = col * wb.lanes_per_col + l;
                array<u8, LeanXmssCircuitLayout::PRIV_BITS> bits{};
                u8 *pr = packed ? bits.data() : wb.inst_priv_bits[inst].data();
                u32 e_val = (seg == 0) ? sig.idx : (sig.idx >> 16);
                for (int b = 0; b < 128; b++) {
                    u8 xbit = (X_bot[b / 8] >> (b % 8)) & 1u;
                    pr[LeanXmssCircuitLayout::OFF_R_EVEN + b] = xbit;
                    pr[LeanXmssCircuitLayout::OFF_R_EVEN + 128 + b] = 1u - xbit;
                    pr[LeanXmssCircuitLayout::OFF_R_ODD + b] = 0u;
                    pr[LeanXmssCircuitLayout::OFF_R_ODD + 128 + b] = 1u;
                }

                const auto &ls = sig.layer[seg];
                putBytes(pr, LeanXmssCircuitLayout::OFF_RHO, ls.rho, 16);

                u8 m_rho[48], D[16], digits[64];
                if (seg == 0) {
                    memcpy(m_rho, msg.data(), 32);
                    memcpy(m_rho + 32, ls.rho, 16);
                    pq_native::lx_th(use_sha256, pk.P, iv_ptr,
                                     pq_native::LeanXmssAddr::msg(0, e_val),
                                     m_rho, 48, D);
                } else {
                    memcpy(m_rho, X_bot, 16);
                    memcpy(m_rho + 16, ls.rho, 16);
                    pq_native::lx_th(use_sha256, pk.P, iv_ptr,
                                     pq_native::LeanXmssAddr::msg(1, e_val),
                                     m_rho, 32, D);
                }
                CHECK(pq_native::lx_is_codeword(D, digits));
                for (int i = 0; i < 58; i++) {
                    pr[LeanXmssCircuitLayout::OFF_DSEL + 2 * i] =
                        digits[i] & 1u;
                    pr[LeanXmssCircuitLayout::OFF_DSEL + 2 * i + 1] =
                        (digits[i] >> 1) & 1u;
                    putBytes(pr, LeanXmssCircuitLayout::OFF_Y + i * 128,
                             ls.y[i], 16);
                }
                for (int lam = 0; lam < 16; lam++)
                    putBytes(pr, LeanXmssCircuitLayout::OFF_PATH + lam * 128,
                             ls.path[lam], 16);
                if (packed) {
                    auto &dst = wb.privateWords[inst/64];
                    for (int i=0; i<dag.priv_bits; ++i) dst[i] |= u64(bits[i]) << (inst%64);
                }
            }
        }
    });
    return st;
}

static inline Statement populateSlhDsaBatch(
    int num_sigs, const CompiledDag &dag, WorkloadBatch &wb,
    vector<pq_native::SlhPk> &out_pks, vector<array<u8, 32>> &out_msgs,
    vector<pq_native::SlhSig> &out_sigs, vector<int> &out_compr_counts) {
    CHECK(num_sigs == 8 || num_sigs == 64);
    out_pks.resize(num_sigs);
    out_msgs.resize(num_sigs);
    out_sigs.resize(num_sigs);
    out_compr_counts.resize(num_sigs, 0);

    par(num_sigs, [&](int s) {
        auto sk = pq_native::slh_keygen(5000u + u32(s));
        Hash hm("ef_pq/slh_dsa/msg");
        hm.put(u32(s));
        hm.get(out_msgs[s].data(), 32);
        out_pks[s] = sk.pk;
        out_sigs[s] = pq_native::slh_sign(sk, out_msgs[s].data(), wb.context);
        int comps = 0;
        CHECK(pq_native::slh_verify_native(out_pks[s], out_msgs[s].data(),
                                           out_sigs[s], &comps, wb.context));
        out_compr_counts[s] = comps;
    });

    Statement st{CircuitKind::SLH_DSA_SHA2_128S, {}, wb.context};
    for (int s = 0; s < num_sigs; ++s)
        st.records.emplace_back(out_pks[s], out_msgs[s]);
    wb = WorkloadBatch(st, dag, true);
    par(wb.cfg.K / 8, [&](int p) {
        for (int l = 0; l < wb.lanes_per_col; l++) {
            int s = p * wb.lanes_per_col + l;
            const auto &pk = out_pks[s];
            const auto &msg = out_msgs[s];
            const auto &sig = out_sigs[s];

            u32 iv_seed[8];
            pq_native::slh_seed_iv(pk.seed, iv_seed);
            u8 iv_seed_bytes[32];
            for (int w = 0; w < 8; w++)
                pq_native::store_be32(iv_seed_bytes + 4 * w, iv_seed[w]);

            u16 fors_idx[14];
            u64 idx_tree = 0;
            u32 idx_leaf = 0;
            pq_native::slh_h_msg(sig.R, pk, msg.data(), fors_idx, idx_tree,
                                 idx_leaf, wb.context);

            u8 fors_roots[14 * 16];
            for (int t = 0; t < 14; t++) {
                u32 nidx = (u32(t) << 12) | u32(fors_idx[t]);
                u8 node[16];
                pq_native::slh_th(
                    iv_seed,
                    pq_native::SlhAdrsC::make(0, idx_tree,
                                              pq_native::SLH_FORS_TREE,
                                              idx_leaf, 0, nidx),
                    sig.fors[t].sk, 16, node);
                for (int h = 0; h < 12; h++) {
                    u8 lr[32];
                    bool bit = ((u32(fors_idx[t]) >> h) & 1u) != 0;
                    memcpy(lr, bit ? sig.fors[t].auth[h] : node, 16);
                    memcpy(lr + 16, bit ? node : sig.fors[t].auth[h], 16);
                    nidx >>= 1;
                    pq_native::slh_th(
                        iv_seed,
                        pq_native::SlhAdrsC::make(0, idx_tree,
                                                  pq_native::SLH_FORS_TREE,
                                                  idx_leaf, u32(h + 1), nidx),
                        lr, 32, node);
                }
                memcpy(fors_roots + t * 16, node, 16);
            }
            u8 cur_root[16];
            pq_native::slh_th(
                iv_seed,
                pq_native::SlhAdrsC::make(
                    0, idx_tree, pq_native::SLH_FORS_ROOTS, idx_leaf, 0, 0),
                fors_roots, sizeof(fors_roots), cur_root);

            array<array<u8, SlhCircuitLayout::LINK_BITS>, 8> bnd{};
            auto packLink = [&](int seg_idx, const u8 root16[16], u64 tr54,
                                u32 lf9) {
                auto &v = bnd[seg_idx];
                v.fill(0);
                for (int b = 0; b < 128; b++)
                    v[b] = (root16[b / 8] >> (b % 8)) & 1u;
                for (int b = 0; b < 256; b++)
                    v[128 + b] = (iv_seed_bytes[b / 8] >> (b % 8)) & 1u;
                for (int b = 0; b < 54; b++)
                    v[384 + b] = (tr54 >> b) & 1u;
                for (int b = 0; b < 9; b++)
                    v[438 + b] = (lf9 >> b) & 1u;
            };
            packLink(0, cur_root, idx_tree, idx_leaf);

            u64 cur_tree = idx_tree;
            u32 cur_leaf = idx_leaf;
            array<array<u8, 35>, 7> layer_digits{};
            for (int lyr = 0; lyr < 7; lyr++) {
                pq_native::slh_wots_digits(cur_root, layer_digits[lyr].data());
                u8 ends[35 * 16];
                for (int i = 0; i < 35; i++) {
                    u8 cur[16];
                    memcpy(cur, sig.ht[lyr].wots[i], 16);
                    for (int st = int(layer_digits[lyr][i]); st < 15; st++) {
                        pq_native::slh_th(
                            iv_seed,
                            pq_native::SlhAdrsC::make(
                                u8(lyr), cur_tree, pq_native::SLH_WOTS_HASH,
                                cur_leaf, u32(i), u32(st)),
                            cur, 16, cur);
                    }
                    memcpy(ends + i * 16, cur, 16);
                }
                u8 node[16];
                pq_native::slh_th(
                    iv_seed,
                    pq_native::SlhAdrsC::make(u8(lyr), cur_tree,
                                              pq_native::SLH_WOTS_PK, cur_leaf,
                                              0, 0),
                    ends, sizeof(ends), node);
                u32 xidx = cur_leaf;
                for (int h = 0; h < 9; h++) {
                    u8 lr[32];
                    bool bit = ((cur_leaf >> h) & 1u) != 0;
                    memcpy(lr, bit ? sig.ht[lyr].auth[h] : node, 16);
                    memcpy(lr + 16, bit ? node : sig.ht[lyr].auth[h], 16);
                    xidx >>= 1;
                    pq_native::slh_th(
                        iv_seed,
                        pq_native::SlhAdrsC::make(u8(lyr), cur_tree,
                                                  pq_native::SLH_TREE, 0,
                                                  u32(h + 1), xidx),
                        lr, 32, node);
                }
                memcpy(cur_root, node, 16);
                cur_leaf = u32(cur_tree & 0x1ffull);
                cur_tree >>= 9;
                packLink(lyr + 1, cur_root, cur_tree, cur_leaf);
            }
            CHECK(memcmp(cur_root, pk.root, 16) == 0);

            array<u8, SlhCircuitLayout::LINK_BITS> zero_link{};
            for (int seg = 0; seg < 8; seg++) {
                int col = 8 * p + seg;
                int inst = col * wb.lanes_per_col + l;
                u8 *pr = wb.inst_priv_bits[inst].data();
                const auto &even_vec =
                    (seg % 2 == 0) ? bnd[seg] : bnd[seg - 1];
                const auto &odd_vec =
                    (seg % 2 == 0) ? (seg > 0 ? bnd[seg - 1] : zero_link)
                                   : (seg < 7 ? bnd[seg] : zero_link);
                constexpr int LB = SlhCircuitLayout::LINK_BITS;
                for (int i = 0; i < LB; i++) {
                    pr[SlhCircuitLayout::OFF_R_EVEN + i] = even_vec[i];
                    pr[SlhCircuitLayout::OFF_R_EVEN + LB + i] =
                        1u - even_vec[i];
                    pr[SlhCircuitLayout::OFF_R_ODD + i] = odd_vec[i];
                    pr[SlhCircuitLayout::OFF_R_ODD + LB + i] = 1u - odd_vec[i];
                }

                if (seg == 0) {
                    putBytes(pr, SlhCircuitLayout::OFF_R_RAND, sig.R, 16);
                    for (int t = 0; t < 14; t++) {
                        putBytes(pr, SlhCircuitLayout::OFF_FORS_SK + t * 128,
                                 sig.fors[t].sk, 16);
                        for (int h = 0; h < 12; h++)
                            putBytes(pr,
                                     SlhCircuitLayout::OFF_FORS_AUTH +
                                         (t * 12 + h) * 128,
                                     sig.fors[t].auth[h], 16);
                    }
                } else {
                    int lyr = seg - 1;
                    for (int i = 0; i < 35; i++) {
                        u8 dg = layer_digits[lyr][i];
                        for (int b = 0; b < 4; b++)
                            pr[SlhCircuitLayout::OFF_WOTS_DSEL + i * 4 + b] =
                                (dg >> b) & 1u;
                        putBytes(pr, SlhCircuitLayout::OFF_WOTS_SIG + i * 128,
                                 sig.ht[lyr].wots[i], 16);
                    }
                    for (int h = 0; h < 9; h++)
                        putBytes(pr, SlhCircuitLayout::OFF_XMSS_AUTH + h * 128,
                                 sig.ht[lyr].auth[h], 16);
                }
            }
        }
    });
    return st;
}

} // namespace pq_circuits
