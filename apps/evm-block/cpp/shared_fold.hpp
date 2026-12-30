#pragma once
#include "block_sumcheck.hpp"
#include "block_images.hpp"

#ifdef PROVER
namespace zkevm {

// Fold a stream of row-major INT8 products into a single block. Each
// worker owns the same range of rows in every input block and in the sum.
struct SharedBlockFold {
    static constexpr size_t width = size_t(H_BLK)*T_FOLD;
    vector<i64> entries = vector<i64>(width);
    i64 weightSum = 0;

    void absorbColumns(const i32 *z, std::span<const BlockOpening::Weights> weights) {
        static_assert(i64(PlanarOsakaHop0Layout::BETA_BOUND)*K_COLS*127*INT32_MAX < INT64_MAX);
        par(16,[&](int task) {
            for (size_t b = 0; b < weights.size(); ++b)
                for (int i = task*H_BLK/16; i < (task+1)*H_BLK/16; ++i)
                    for (int j = 0; j < T_FOLD; ++j)
                        entries[i*T_FOLD+j] += i64(weights[b][j])*z[b*width+i*T_FOLD+j];
        });
    }

    void absorb(const i32 *z, std::span<const i32> weights) {
        constexpr i64 maxWeight = INT64_MAX/(K_COLS*127);
        for (i32 w : weights) {
            require(std::abs(i64(w)) <= maxWeight-weightSum, "shared block fold range");
            weightSum += std::abs(i64(w));
        }
        par(16, [&](int task) {
            for (size_t b = 0; b < weights.size(); ++b) {
                const i32 *src = z+b*width;
                for (size_t i = task*width/16; i < (task+1)*width/16; ++i)
                    entries[i] += i64(weights[b])*src[i];
            }
        });
    }
};

// Apply the same integer weights to the committed digits, MLWE blinds
// and witness. Each 64-block panel has exact integer SGEMM partial sums.
struct SharedImageFold {
    static constexpr int panel = 64;
    static constexpr int block = PlanarOsakaHop0Layout::U1_RINGS*64;
    static constexpr int blind = BlockImage::blindSize;
    static_assert(panel*PlanarOsakaHop0Layout::BETA_BOUND*128 < 1<<24);
    vector<i8> digits = vector<i8>(size_t(panel)*block);
    vector<i64> sums = vector<i64>(size_t(T_FOLD)*block);
    vector<i64> rFold = vector<i64>(T_FOLD*blind);
    array<float,T_FOLD*panel> beta{};
    int pending = 0;

    void absorb(const BlockImage &image, const BlockOpening &opening, int b) {
        std::copy_n(image.digits.data(),block,digits.data()+pending*block);
        par(T_FOLD,[&](int j) {
            i64 x = opening.beta[b][j];
            beta[j*panel+pending] = float(x);
            i64 *dst = rFold.data()+j*blind;
            for (int c = 0; c < K_COLS; ++c) {
                i64 w = x*opening.columns[c*T_FOLD+j];
                const i32 *src = image.blinds.data()+c*blind;
                for (int i = 0; i < blind; ++i) dst[i] += w*src[i];
            }
        });
        if (++pending == panel || b+1 == int(opening.beta.size())) flush();
    }
    void flush() {
        constexpr int tile = 8192;
        par(12,[&](int task) {
            vector<float> input(panel*tile), out(T_FOLD*tile);
            for (int off = task*tile; off < block; off += tile*12) {
                int n = std::min(tile,block-off);
                for (int b = 0; b < pending; ++b)
                    std::copy_n(digits.data()+b*block+off,n,input.data()+b*tile);
                cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,T_FOLD,n,pending,
                            1.f,beta.data(),panel,input.data(),tile,0.f,out.data(),tile);
                for (int j = 0; j < T_FOLD; ++j)
                    for (int i = 0; i < n; ++i)
                        sums[j*block+off+i] += i64(out[j*tile+i]);
            }
        });
        pending = 0;
    }
};

} // namespace zkevm
#endif
