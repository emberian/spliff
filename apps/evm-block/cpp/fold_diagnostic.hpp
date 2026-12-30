#pragma once
#include "protocol_engine.hpp"

#ifdef PROVER
namespace zkevm {

// Public control coefficients for the one-coordinate linearity test.
struct DiagnosticBlockWeights {
    TableArray<vector<i32>> wBlkC;
    void init(const Digest &seedJ, const PlanarOsakaHop0Layout &h0) {
        Hash hc("osaka/block_open/v4");
        hc.put(seedJ);
        Sample points(hc);
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            auto &weights = wBlkC[t];
            weights.resize(h0.nBlks[t]);
            if (weights.size() == 1) {
                weights[0] = 1;
                continue;
            }
            require(weights.size() <= 65534, "block opening count");
            vector<bool> used(65536);
            for (auto &w : weights) {
                unsigned v;
                do {
                    v = unsigned(points.limbFp() & 65535);
                } while (!v || v == 32768 || used[v]);
                used[v] = true;
                w = int(v) - 32768;
            }
        }
    }
};

// Check nine independent bilinear forms and their linear diagonals against
// direct INT8 products. Even the largest row sum fits in a signed 64-bit dot.
inline void checkGramFold(const u32 *upper, const i8 *alpha, const i32 *z, int rows) {
    static_assert(T_FOLD == 18);
    using Dots = array<i64,T_FOLD/2>;
    Dots expected{};
    int idx = 0;
    for (int c = 0; c < K_COLS; ++c)
        for (int d = c; d < K_COLS; ++d, ++idx)
            for (int k = 0; k < T_FOLD/2; ++k) {
                auto a = [&](int col, int j) { return i64(alpha[col*T_FOLD+2*k+j]); };
                i64 x = a(c,0)*a(d,1) + (c == d ? -a(c,0) : a(d,0)*a(c,1));
                expected[k] += x*upper[idx];
            }
    array<Dots,16> sums{};
    par(16, [&](int task) {
        for (int i = rows*task/16; i < rows*(task+1)/16; ++i) {
            const i32 *p = z + i*T_FOLD;
            for (int k = 0; k < T_FOLD/2; ++k)
                sums[task][k] += i64(p[2*k])*(p[2*k+1]-1);
        }
    });
    for (const auto &s : sums)
        for (int k = 0; k < T_FOLD/2; ++k) expected[k] -= s[k];
    require(expected == Dots{}, "Gram vs folded diagonal identity");
}

// Exercise the shared-key linear operation on real inputs before the
// cascade. This diagnostic uses public test coins. It supplies no opening
// for a transpose weight that varies across blocks.
inline void checkSharedFold(const OsakaVk &vk, const PublicStatement96 &pub,
                            array<TableRowBuffer,OsakaVk::NUM_TABLES> &tables) {
#ifdef SPLIFF_ENABLE_METAL
    initOsakaMetal(vk);
#endif
    Hash seed("osaka/check-fold/v4");
    seed.bytes(&pub,sizeof(pub));
    Sample rnd(seed);
    array<u8,OsakaVk::NUM_TABLES> bits{};
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t)
        bits[t] = std::bit_width(std::max<size_t>(K_COLS,tables[t].numRows)-1)-LOG2_K_COLS;
    PlanarOsakaHop0Layout layout;
    layout.init(vk,bits);
    DiagnosticBlockWeights weights;
    weights.init(seed.digest(),layout);
    SharedBlockFold folded;
    spliff::SharedBlockBin1 jKey(false);
    spliff::Hash jSeed("osaka/check-fold/bin1");
    jSeed.bytes(&pub,sizeof(pub));
    jKey.expand(jSeed);
    spliff::SharedBlockB4Key key(B4_RANK,false);
    constexpr u32 p = spliff::P_B4[0];
    u32 row[256];
    ntt256_unit_row_transpose(key.ntt[0],17,row);
    vector<u32> a(H_BLK);
    for (int i = 0; i < H_BLK; ++i)
        a[i] = u64(key.freq[(i/256)*key.row_elems+17])*row[i%256]%p;
    array<i128,T_FOLD> expectedA{}, expectedJ{};
    const u32 *j = jKey.raw.p;
    constexpr int words = H_BLK/32;
    vector<i32> z(size_t(GramEpoch::ROWS)*T_FOLD);
    for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
        int lanes = 1 << bits[t];
        int height = int(vk.tables[t].n)*lanes;
        array<i8,K_COLS*T_FOLD> alpha;
        rnd.sampleSmallMatrix(alpha.data(),alpha.size(),127);
        // Each tile starts on both a lane and an epoch boundary.
        constexpr int tileRows = 2*GramEpoch::ROWS;
        for (int off = 0; off < height; off += tileRows) {
            int live = std::min(tileRows,height-off);
            int rows = (live+H_BLK-1)/H_BLK*H_BLK;
            int pitch = rows/32;
            spliff::SharedBuf<u32> w(size_t(K_COLS)*pitch,false), v(w.n,true);
            std::fill_n(w.p,w.n,0u);
            std::fill_n(v.p,v.n,0u);
            visitConePacks(vk,pub,t,tables[t],size_t(K_COLS)*lanes/64,off == 0,
                [&](size_t pack, const auto &, const auto &wires, const auto &values) {
                    scatterPack64({wires.data()+off/lanes,size_t(live/lanes)},
                                  {values.data()+off/lanes,size_t(live/lanes)},
                                  lanes,64*pack,pitch,w.p,v.p);
                });
            auto upper = computeGramEpochs(v,rows,true);
            for (int start = 0; start < rows; start += GramEpoch::ROWS) {
                int count = std::min(GramEpoch::ROWS,rows-start);
                foldBlas(v.p+start/32,alpha.data(),count,z.data(),pitch);
                checkGramFold(upper.data()+(start/GramEpoch::ROWS)*GramEpoch::UPPER,
                              alpha.data(),z.data(),count);
                foldBlas(w.p+start/32,alpha.data(),count,z.data(),pitch);
                folded.absorb(z.data(),{weights.wBlkC[t].data()+(off+start)/H_BLK,
                                        size_t(count/H_BLK)});
            }
            // Independently apply one A coordinate and one J row to the
            // packed bits before folding, with no materialized Z.
            array<i128,K_COLS> da{}, dj{};
            par(K_COLS,[&](int c) {
                for (int b = 0; b < rows/H_BLK; ++b) {
                    const u32 *src = w.p + c*pitch + b*words;
                    i64 x = 0, y = 0;
                    for (int i = 0; i < words; ++i) {
                        y += std::popcount(src[i]&j[i])-std::popcount(src[i]&j[i+words]);
                        for (u32 m = src[i]; m; m &= m-1)
                            x += a[i*32+std::countr_zero(m)];
                    }
                    i32 weight = weights.wBlkC[t][off/H_BLK+b];
                    da[c] += i128(x)*weight;
                    dj[c] += i128(y)*weight;
                }
            });
            for (int c = 0; c < K_COLS; ++c)
                for (int k = 0; k < T_FOLD; ++k) {
                    expectedA[k] += da[c]*alpha[c*T_FOLD+k];
                    expectedJ[k] += dj[c]*alpha[c*T_FOLD+k];
                }
        }
        tables[t] = {};
        fprintf(stderr,"GRAM_OK %s height=%d epochs=%d\n",vk.tables[t].name.c_str(),
                height,layout.nEpochs[t]);
    }
    for (int i = 0; i < H_BLK; ++i) {
        u32 mask = 1u << (i%32);
        int sign = int(bool(j[i/32]&mask))-int(bool(j[i/32+words]&mask));
        for (int k = 0; k < T_FOLD; ++k) {
            i64 x = folded.entries[i*T_FOLD+k];
            expectedA[k] -= i128(x)*a[i];
            expectedJ[k] -= i128(x)*sign;
        }
    }
    for (int k = 0; k < T_FOLD; ++k)
        require(!expectedA[k] && !expectedJ[k], "shared block fold linearity");
    printf("FOLD_CHECK_OK blocks=%d epochs=%d rows=%d columns=%d\n",
           layout.totalBlocks,layout.totalEpochs,H_BLK,T_FOLD);
}
} // namespace zkevm
#endif
