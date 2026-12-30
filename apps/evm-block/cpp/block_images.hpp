#pragma once
#include "accelerated.hpp"

#ifdef PROVER
namespace zkevm {

// Reconstruct one opening at a time from the prover seed. The second pass
// starts after seed_J, so no block coefficients influence the first root.
struct BlockImage {
    using Layout = PlanarOsakaHop0Layout;
    static constexpr int blindSize = B4_BLIND_RINGS * 256;
    spliff::SharedBuf<u32> input, scratch, output;
    vector<i32> blinds;
    vector<i8> digits;

    explicit BlockImage(bool gpu)
        : input(K_COLS * (H_BLK / 32), gpu), scratch(input.n, gpu),
          output(K_COLS * B4_CW, gpu), blinds(K_COLS * blindSize),
          digits(size_t(Layout::U1_RINGS) * 64) {}

    void build(const spliff::SharedBlockB4Key &key, const u32 *bits, int blocks,
               int b, int global, const Digest &secret, bool gpu) {
        constexpr size_t words = H_BLK/32;
        par(K_COLS, [&](int col) {
            std::copy_n(bits + (size_t(col) * blocks + b) * words, words, input.p + col * words);
        });
        size_t live = 0, threshold = K_COLS * (gpu ? 1 : 8);
        for (size_t i = 0; i < input.n && live <= threshold; i += 8)
            live += !zeroRing256(input.p + i);
        if (live <= threshold)
            commitSparseB4(key, input.p, K_COLS, output.p);
        else
            key.commit_blocks(input, K_COLS, output, !gpu, scratch);

        Hash hide("osaka/u1/block_blind/v4");
        hide.put(secret);
        hide.put(global);
        Sample(hide).sampleSmallMatrix(digits.data() + Layout::U1_DATA*64,
                                      (Layout::U1_RINGS - Layout::U1_DATA)*64, 42);
        parChecked(K_COLS, [&](int col) {
            spliff::Hash hm("osaka/s1_cdt7_mlwe/v4");
            hm.bytes(secret.data(), secret.size());
            hm.put(global);
            hm.put(col);
            spliff::CdtGaussianSampler sampler(hm.digest());
            i64 tmp[blindSize];
            sampler.fill_gaussian(tmp, blindSize, 7);
            i32 *blind = blinds.data() + col*blindSize;
            std::copy_n(tmp, blindSize, blind);
            u32 *c = output.p + col * B4_CW;
            key.add_mlwe_blinding(blind, c);
            for (int i = 0; i < B4_CW; i += 64) {
                i64 vals[64];
                std::copy_n(c + i, 64, vals);
                pack_ring_planar_i64(vals, 5, digits.data() + (col * B4_CW + i) * 5);
            }
        });
    }
};

struct ImageReader {
    static constexpr size_t tagWords = BlockImage::Layout::U1_RANK*64;
    static constexpr size_t stride = tagWords*sizeof(u64) + BlockImage::Layout::U1_RINGS*64 +
                                     size_t(K_COLS)*BlockImage::blindSize*sizeof(i32);
    std::ifstream in;
    explicit ImageReader(const string &path, const PublicStatement96 &pub, int count) {
        if (path.empty()) return;
        in.open(path,std::ios::binary | std::ios::ate);
        require(in && in.tellg()==std::streampos(sizeof(pub)+count*stride),"block image file length");
        in.seekg(0);
        PublicStatement96 header;
        require(bool(in.read(reinterpret_cast<char *>(&header),sizeof(header))) &&
                !memcmp(&header,&pub,sizeof(pub)),"block image statement");
    }
    void readTag(int b, vector<u64> &tag) {
        tag.resize(tagWords);
        in.seekg(sizeof(PublicStatement96)+b*stride);
        require(bool(in.read(reinterpret_cast<char *>(tag.data()),tagWords*sizeof(u64))),"block tag read");
        for (auto x : tag) require(x<Q36,"block tag range");
    }
    void readImage(int b, BlockImage &image) {
        in.seekg(sizeof(PublicStatement96)+b*stride+tagWords*sizeof(u64));
        in.read(reinterpret_cast<char *>(image.digits.data()),image.digits.size());
        in.read(reinterpret_cast<char *>(image.blinds.data()),image.blinds.size()*sizeof(i32));
        require(bool(in),"block image read");
        // The eight base samples have weights 1, 3, ..., 3^7.
        constexpr i64 maxBlind = 3280*std::size(spliff::CDT_CUTS);
        for (i32 x : image.blinds)
            require(std::abs(i64(x))<=maxBlind,"block image blind range");
        for (i8 x : image.digits)
            require(x>=-42 && x<=42,"block image digit range");
    }
};

} // namespace zkevm
#endif
