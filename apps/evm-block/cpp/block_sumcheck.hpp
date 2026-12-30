#pragma once
#include "zk_spliff_pcs.hpp"

namespace zkevm {

using FoldPoint = array<Fp3,T_FOLD>;
using FoldMatrix = array<i8,K_COLS*T_FOLD>;
template<class T> using TableArray = array<T,OsakaVk::NUM_TABLES>;

// Each block uses the low 16 bits for (lane, local wire), in that order.
// Only the block index is global. A table need not start at an aligned
// power of two and its final block can have fewer than 65536 live rows.
struct BlockTranspose {
    struct Terms {
        FoldPoint leaf{}, bus{}, busMix{}, bin{};
        vector<Fp3> leafLane, busLane;
        std::span<const Fp3> leafWire, busWire;
        std::span<const i16> binScale;
        Fp3 mixA{}, mixD{};
    };
    TableArray<Terms> tables;
    array<Fp3,BIN1_ROWS> binRow{};
    vector<Fp3> bin;
    Fp3 lambda{};

    void init(Hash &tr, const spliff::SharedBlockBin1 &key,
              const TableArray<vector<i16>> &binScale, const TableArray<Fp3> &leafTop,
              const TableArray<Fp3> &busTop, const TableArray<FoldPoint> &a,
              const TableArray<FoldPoint> &d, const TableArray<vector<Fp3>> &leafLane,
              const TableArray<vector<Fp3>> &busLane, const TableArray<vector<Fp3>> &leafWire,
              const TableArray<vector<Fp3>> &busWire) {
        for (auto &x : binRow) x = squeezeFp3(tr,"block_bin_row");
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            auto &v = tables[t];
            v.mixA = squeezeFp3(tr,"block_leaf_a");
            v.mixD = squeezeFp3(tr,"block_leaf_d");
            v.leafLane = leafLane[t];
            v.busLane = busLane[t];
            v.leafWire = leafWire[t];
            v.busWire = busWire[t];
            v.binScale = binScale[t];
            for (int j = 0; j < T_FOLD; ++j) {
                v.leaf[j] = leafTop[t]*(v.mixA*a[t][j]+v.mixD*d[t][j]);
                v.busMix[j] = squeezeFp3(tr,"block_bus");
                v.bus[j] = busTop[t]*v.busMix[j];
                v.bin[j] = squeezeFp3(tr,"block_bin_col");
            }
        }
        lambda = squeezeFp3(tr,"block_lambda");
        // Compute J^T once. The same 65536-vector serves every block.
        bin.assign(H_BLK,{});
        // Transpose eight key rows a byte at a time. Each byte then
        // indexes a subset sum of eight field weights.
        vector<array<Fp3,256>> sums(BIN1_ROWS/8);
        for (int i = 0; i < BIN1_ROWS/8; ++i)
            for (unsigned x = 1; x < 256; ++x)
                sums[i][x] = sums[i][x&(x-1)]+binRow[i*8+std::countr_zero(x)];
        par(32,[&](int task) {
            constexpr int stride = H_BLK/8;
            const auto *raw = reinterpret_cast<const u8 *>(key.raw.p);
            for (int g = 0; g < BIN1_ROWS/8; ++g)
                for (int i = task*stride/32; i < (task+1)*stride/32; ++i) {
                    auto transpose = [&](const u8 *p) {
                        u64 x = 0;
                        for (int j = 0; j < 8; ++j) x |= u64(p[j*2*stride])<<(8*j);
                        u64 a = (x^(x>>7)) & 0x00aa00aa00aa00aaULL;
                        x ^= a^(a<<7);
                        a = (x^(x>>14)) & 0x0000cccc0000ccccULL;
                        x ^= a^(a<<14);
                        a = (x^(x>>28)) & 0x00000000f0f0f0f0ULL;
                        return x^a^(a<<28);
                    };
                    auto *src = raw+g*16*stride+i;
                    u64 pos = transpose(src), neg = transpose(src+stride);
                    for (int j = 0; j < 8; ++j) {
                        auto &dst = bin[8*i+j];
                        dst = dst+sums[g][u8(pos)]-sums[g][u8(neg)];
                        pos >>= 8;
                        neg >>= 8;
                    }
                }
        });
    }

    static Fp3 dot(std::span<const Fp3> a, std::span<const Fp3> b) {
        require(a.size()==b.size(), "block dot dimensions");
        Fp3 sum{};
        for (size_t i = 0; i < a.size(); ++i) sum = sum+a[i]*b[i];
        return sum;
    }

    vector<FoldPoint> atRows(const PlanarOsakaHop0Layout &h0, std::span<const Fp3> point) const {
        require(point.size()>=16, "intra-block point");
        auto eq = buildEqTable(point.data(),16);
        Fp3 jAt = dot(bin,eq);
        vector<FoldPoint> result(h0.totalBlocks);
        par(OsakaVk::NUM_TABLES,[&](int t) {
            const auto &v = tables[t];
            int bits = std::countr_zero(v.leafLane.size());
            auto lane = buildEqTable(point.data(),bits);
            auto wire = buildEqTable(point.data()+bits,16-bits);
            Fp3 lf = dot(lane,v.leafLane), bp = dot(lane,v.busLane);
            for (int b = 0; b < h0.nBlks[t]; ++b) {
                size_t start = size_t(b)*wire.size();
                size_t count = std::min(wire.size(),v.leafWire.size()-start);
                std::span<const Fp3> local(wire.data(),count);
                Fp3 x = lf*dot(local,v.leafWire.subspan(start,count));
                Fp3 y = bp*dot(local,v.busWire.subspan(start,count));
                Fp3 z = jAt.scaleInt(v.binScale[b]);
                for (int j = 0; j < T_FOLD; ++j)
                    result[h0.blkOff[t]+b][j] = v.leaf[j]*x + v.bus[j]*y + v.bin[j]*z;
            }
        });
        return result;
    }
};

// The Fp3 equality weights cannot be interpreted as small integers in
// either B4 prime. Commit E[b,c] = W[b,c](r_in) first, then test E and
// the ordered B4 images with the same 18 fresh integer projections.
struct BlockOpening {
    vector<Fp3> point, eqIn, eqBlock;
    Fp3 end{};
    FoldPoint vEnd{};
    FoldMatrix columns{};
    using Weights = array<i32,T_FOLD>;
    vector<Weights> beta;

    void finish(Hash &tr, const PlanarOsakaHop0Layout &h0, const BlockTranspose &v,
                const OsakaZkProof &proof) {
        require(int(point.size()) == h0.blockDepth(),"block challenge depth");
        eqIn = buildEqTable(point.data(),16);
        eqBlock = buildEqTable(point.data()+16,h0.blockDepth()-16);
        auto rows = v.atRows(h0,point);
        for (int b = 0; b < h0.totalBlocks; ++b)
            for (int j = 0; j < T_FOLD; ++j)
                vEnd[j] = vEnd[j]+eqBlock[b]*rows[b][j];
        tr.put(proof.u_eval);
        Hash seed("osaka/eval_projection/v6");
        seed.put(tr.digest());
        Sample rnd(seed);
        rnd.sampleSmallMatrix(columns.data(),columns.size(),127);
        beta.resize(h0.totalBlocks);
        for (auto &row : beta)
            for (auto &x : row) {
                do { x = int(rnd.limbFp() & 1023)-512; } while (x < -h0.BETA_BOUND);
            }
    }
    void replay(Hash &tr, const PlanarOsakaHop0Layout &h0, const BlockTranspose &v,
                const OsakaZkProof &proof) {
        tr.put(proof.blockMaskedClaim);
        end = proof.blockMaskedClaim;
        for (auto r : proof.blockRounds) {
            r.at1 = end-r.at0;
            tr.put(r.at0);
            tr.put(r.quad);
            point.push_back(squeezeFp3(tr,"block_r"));
            end = r.eval(point.back());
        }
        finish(tr,h0,v,proof);
    }
};

#ifdef PROVER
// A table's first rounds can sum the wire factor into the witness.
// Once the lane point is fixed, evaluate the original bits on those
// lanes and use the actual wire weights for the remaining rounds.
struct ProductVectors {
    vector<Fp3> w, v;
    QuadRound polynomial() const {
        require(w.size()==v.size() && !(w.size()%2),"block product dimensions");
        QuadRound r;
        for (size_t i = 0; i < w.size(); i += 2) {
            r.at0 = r.at0+w[i]*v[i];
            r.at1 = r.at1+w[i+1]*v[i+1];
            r.quad = r.quad+(w[i+1]-w[i])*(v[i+1]-v[i]);
        }
        return r;
    }
    void fold(Fp3 x) {
        for (auto p : {&w,&v}) {
            auto &a = *p;
            for (size_t i = 0; i < a.size()/2; ++i)
                a[i] = a[2*i]+x*(a[2*i+1]-a[2*i]);
            a.resize(a.size()/2);
        }
    }
};

// Subset sums over bytes reuse the same equality vector for all columns.
struct BinaryEvaluation {
    vector<array<Fp3,256>> sums;
    explicit BinaryEvaluation(std::span<const Fp3> weights) : sums(weights.size()/8) {
        par(int(sums.size()),[&](int i) {
            for (unsigned x = 1; x < 256; ++x)
                sums[i][x] = sums[i][x&(x-1)]+weights[i*8+std::countr_zero(x)];
        });
    }
    Fp3 operator()(const u8 *bytes) const {
        Fp3 x{};
        for (size_t i = 0; i < sums.size(); ++i)
            if (bytes[i]) x = x+sums[i][bytes[i]];
        return x;
    }
};

inline void addProduct(QuadRound &sum, const QuadRound &p) {
    sum.at0 = sum.at0+p.at0;
    sum.at1 = sum.at1+p.at1;
    sum.quad = sum.quad+p.quad;
}

struct BlockProver {
    const PlanarOsakaHop0Layout &h0;
    const BlockTranspose &weights;
    const TableArray<FoldMatrix> &alpha;
    TableArray<array<ProductVectors,2>> local;
    ProductVectors bin;
    vector<Fp3> evaluations;
    BlockOpening opening;

    BlockProver(const PlanarOsakaHop0Layout &layout, const BlockTranspose &v,
                const TableArray<FoldMatrix> &a) : h0(layout), weights(v), alpha(a) {
        bin.w.resize(H_BLK);
        bin.v = weights.bin;
    }

    template<class Tiles> void collect(int t, const Tiles &bits) {
        const auto &v = weights.tables[t];
        size_t lanes = v.leafLane.size();
        auto &pair = local[t];
        pair[0].v = v.leafLane;
        pair[1].v = v.busLane;
        for (auto &p : pair) p.w.resize(lanes);
        constexpr int tile = GramEpoch::ROWS;
        vector<i32> z(size_t(std::min(tile,H_BLK*h0.nBlks[t]))*T_FOLD);
        bits.visit([&](int first,int blocks,auto &tileBits) {
            int n = H_BLK*blocks;
            foldBlas(tileBits.p,alpha[t].data(),n,z.data());
            // Each worker owns distinct intra-block positions. Lane
            // reductions are private, so even one-lane tables are safe.
            constexpr int tasks = 16;
            array<vector<Fp3>,tasks> sums;
            for (auto &a : sums) a.resize(2*lanes);
            par(tasks,[&](int task) {
                for (int b = 0; b < n/H_BLK; ++b) {
                    int block = first+b;
                    for (int i = task*H_BLK/tasks; i < (task+1)*H_BLK/tasks; ++i) {
                        size_t row = size_t(block)*H_BLK+i;
                        size_t wire = row/lanes;
                        if (wire >= v.leafWire.size()) break;
                        const i32 *src = z.data()+(b*H_BLK+i)*T_FOLD;
                        DotFp3 x,y,jp;
                        for (int j = 0; j < T_FOLD; ++j) {
                            x.add(v.leaf[j],src[j]);
                            y.add(v.bus[j],src[j]);
                            jp.add(v.bin[j],src[j]);
                        }
                        int l = 2*(row%lanes);
                        auto &a = sums[task];
                        a[l] = a[l]+x.finish()*v.leafWire[wire];
                        a[l+1] = a[l+1]+y.finish()*v.busWire[wire];
                        bin.w[i] = bin.w[i]+jp.finish().scaleInt(v.binScale[block]);
                    }
                }
            });
            for (auto &a : sums)
                for (size_t l = 0; l < lanes; ++l)
                    for (int k = 0; k < 2; ++k) pair[k].w[l] = pair[k].w[l]+a[2*l+k];
        });
    }

    template<class Tiles> void startWires(int t, const Tiles &bits) {
        const auto &v = weights.tables[t];
        auto &pair = local[t];
        auto lane = buildEqTable(opening.point.data(),int(opening.point.size()));
        const size_t lanes = lane.size();
        const int width = H_BLK/lanes;
        BinaryEvaluation lookup(lane);
        array<array<Fp3,K_COLS>,2> coeff{};
        for (int k = 0; k < 2; ++k) {
            auto &p = pair[k];
            Fp3 factor = p.v[0];
            p.w.assign(width,{});
            p.v.assign(size_t(width)*h0.nBlks[t],{});
            auto w = k ? v.busWire : v.leafWire;
            for (size_t i = 0; i < w.size(); ++i) p.v[i] = factor*w[i];
            for (int c = 0; c < K_COLS; ++c) {
                DotFp3 d;
                for (int j = 0; j < T_FOLD; ++j)
                    d.add(k ? v.bus[j] : v.leaf[j],alpha[t][c*T_FOLD+j]);
                coeff[k][c] = d.finish();
            }
            p.w.resize(p.v.size());
        }
        bits.visit([&](int first,int n,auto &tile) {
            size_t pitch = size_t(n)*H_BLK/32;
            int count = std::min(n*width,int(v.leafWire.size())-first*width);
            par(count,[&](int localWire) {
                int i = first*width+localWire;
                size_t row = size_t(localWire)*lanes;
                for (int c = 0; c < K_COLS; ++c) {
                    const u32 *src = tile.p+pitch*c;
                    Fp3 x{};
                    if (lanes >= 8)
                        x = lookup(reinterpret_cast<const u8 *>(src)+row/8);
                    else
                        for (size_t l = 0; l < lanes; ++l)
                            if ((src[row/32]>>((row+l)%32))&1) x = x+lane[l];
                    if (!x.isZero())
                        for (int k = 0; k < 2; ++k)
                            pair[k].w[i] = pair[k].w[i]+x*coeff[k][c];
                }
            });
        });
    }

    template<class Tables>
    void prove(Hash &tr, const Tables &data, const LibraMaskFp3 &mask, OsakaZkProof &proof) {
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) collect(t,data[t].wBits);
        auto &point = opening.point;
        auto round = [&](QuadRound r) {
            auto m = mask.roundPoly(int(point.size()),point);
            addProduct(r,{weights.lambda*m.at0,weights.lambda*m.at1,weights.lambda*m.quad});
            if (point.empty()) {
                proof.blockMaskedClaim = r.at0+r.at1;
                tr.put(proof.blockMaskedClaim);
            } else require(r.at0+r.at1==opening.end,"block sumcheck continuity");
            proof.blockRounds.push_back(r);
            tr.put(r.at0);
            tr.put(r.quad);
            point.push_back(squeezeFp3(tr,"block_r"));
            opening.end = r.eval(point.back());
            return point.back();
        };
        for (int k = 0; k < 16; ++k) {
            QuadRound msg = bin.polynomial();
            for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
                if (proof.log2Lanes[t]==k) startWires(t,data[t].wBits);
                for (auto &p : local[t]) addProduct(msg,p.polynomial());
            }
            auto r = round(msg);
            bin.fold(r);
            for (auto &pair : local)
                for (auto &p : pair) p.fold(r);
        }

        auto eq = buildEqTable(point.data(),16);
        BinaryEvaluation lookup(eq);
        evaluations.resize(size_t(h0.totalBlocks)*K_COLS);
        auto v = weights.atRows(h0,point);
        array<ProductVectors,T_FOLD> pairs;
        for (auto &p : pairs) {
            p.w.resize(std::bit_ceil(unsigned(h0.totalBlocks)));
            p.v.resize(p.w.size());
        }
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            data[t].wBits.visit([&](int first,int n,auto &tile) {
                par(n*K_COLS,[&](int idx) {
                    int c = idx%K_COLS, b = idx/K_COLS;
                    auto src = reinterpret_cast<const u8 *>(tile.p);
                    evaluations[(h0.blkOff[t]+first)*K_COLS+idx] =
                        lookup(src+size_t(c*n+b)*(H_BLK/8));
                });
            });
            par(h0.nBlks[t],[&](int b) {
                int g = h0.blkOff[t]+b;
                for (int j = 0; j < T_FOLD; ++j) {
                    DotFp3 d;
                    for (int c = 0; c < K_COLS; ++c)
                        d.add(evaluations[g*K_COLS+c],alpha[t][c*T_FOLD+j]);
                    pairs[j].w[g] = d.finish();
                    pairs[j].v[g] = v[g][j];
                }
            });
        }
        while (int(point.size()) < h0.blockDepth()) {
            QuadRound msg{};
            for (auto &p : pairs) addProduct(msg,p.polynomial());
            Fp3 r = round(msg);
            for (auto &p : pairs) p.fold(r);
        }
        Fp3 ref = weights.lambda*mask.evalPoint(point);
        for (auto &p : pairs) ref = ref+p.v[0]*p.w[0];
        require(ref==opening.end,"block sumcheck endpoint");
    }
};
#endif
} // namespace zkevm
