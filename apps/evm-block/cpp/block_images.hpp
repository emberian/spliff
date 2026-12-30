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

    static Digest columnSeed(const Digest &secret, int global, int col) {
        spliff::Hash hm("osaka/s1_cdt7_mlwe/v4");
        hm.bytes(secret.data(),secret.size());
        hm.put(global);
        hm.put(col);
        return hm.digest();
    }

    void hideTail(int global, const Digest &secret) {
        Hash hide("osaka/u1/block_blind/v4");
        hide.put(secret);
        hide.put(global);
        Sample(hide).sampleSmallMatrix(digits.data()+Layout::U1_DATA*64,
                                      (Layout::U1_RINGS-Layout::U1_DATA)*64,42);
    }

    static const vector<spliff::Shoup31> &blindMatrix(const spliff::SharedBlockB4Key &key) {
        static const auto matrix = [&] {
            vector<spliff::Shoup31> data(key.blind_freq.size());
            for (size_t i = 0; i < data.size(); ++i)
                data[i] = spliff::make_shoup31(key.blind_freq[i],spliff::P_B4[2*i/data.size()]);
            return data;
        }();
        return matrix;
    }

    void buildAndTag(const spliff::SharedBlockB4Key &key, const u32 *bits, int blocks,
                     int b, int global, const Digest &secret, bool gpu,
                     const StreamKey36 &outer, vector<u64> &tag) {
#ifdef OSAKA_CUDA
        (void)gpu;
        static_assert(K_COLS == 256 && B4_RANK == 7 && Layout::U1_RANK == 8 &&
                      Layout::U1_RINGS == 71688 && blindSize == B4_CW);
        // The two matrices are public, fixed for the entire proof.
        static const auto poly = [&] {
            vector<i64> a(size_t(Layout::U1_RINGS)*8*64);
            par(Layout::U1_RINGS,[&](int r) {
                for (int k = 0; k < 8; ++k) {
                    u64 raw[64], p[64];
                    outer.expand_poly(k,r,raw);
                    array<K0_36,8> slots;
                    for (int s = 0; s < 8; ++s)
                        std::copy_n(raw+s*8,8,slots[s].c.data());
                    ring36().k0_slots_to_poly(slots,p);
                    for (int i = 0; i < 64; ++i)
                        a[(r*8+k)*64+i] = i64(p[i])-(p[i] > Q36/2 ? i64(Q36) : 0);
                }
            });
            return a;
        }();
        static constexpr auto cuts = [] {
            array<u128,std::size(spliff::CDT_CUTS)> a{};
            for (size_t i = 0; i < a.size(); ++i) a[i] = spliff::CDT_CUTS[i].cut;
            return a;
        }();
        static constexpr auto first = [] {
            array<u8,4096> a{};
            size_t j = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                while (j < cuts.size() && cuts[j] <= u128(i)<<116) ++j;
                a[i] = u8(j);
            }
            return a;
        }();
        hideTail(global,secret);
        array<array<u8,64>,K_COLS> messages{};
        constexpr size_t len = sizeof("libspliff/cdt_gaussian/v2")+32;
        static_assert(len <= 64 && cuts.size() < 256);
        parChecked(K_COLS,[&](int col) {
            constexpr int words = H_BLK/32;
            std::copy_n(bits+(size_t(col)*blocks+b)*words,words,input.p+col*words);
            spliff::CdtGaussianSampler sampler(columnSeed(secret,global,col));
            const auto &chunk = sampler.xof.h.chunk;
            require(!chunk.blocks_compressed && chunk.buf_len == len,"CDT XOF message");
            std::copy_n(chunk.buf,len,messages[col].data());
        });
        // A null host destination keeps the IMMA output in device memory.
        spliff::SharedBuf<u32> deviceOnly;
        key.commit_blocks(input,K_COLS,deviceOnly,false,scratch);
        i64 coeff[512];
        spliff::cudaCheck(osakaImage(messages.data(),len,cuts.data(),int(cuts.size()),first.data(),
            blindMatrix(key).data(),poly.data(),blinds.data(),digits.data(),coeff));
        tag.resize(512);
        for (int k = 0; k < 8; ++k) {
            u64 p[64];
            for (int i = 0; i < 64; ++i) p[i] = q36_from_i64(coeff[64*k+i]);
            auto sl = ring36().poly_to_slots_k0(p);
            for (int s = 0; s < 8; ++s)
                std::copy_n(sl[s].c.data(),8,tag.data()+k*64+s*8);
        }
#else
        build(key,bits,blocks,b,global,secret,gpu);
        outer.commit_cols_fast_slots(digits.data(),digits.size(),1,Layout::U1_RINGS,Layout::U1_RANK,tag);
#endif
    }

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

        hideTail(global,secret);
        parChecked(K_COLS, [&](int col) {
            spliff::CdtGaussianSampler sampler(columnSeed(secret,global,col));
            i64 tmp[blindSize];
            sampler.fill_gaussian(tmp, blindSize, 7);
            i32 *blind = blinds.data() + col*blindSize;
            std::copy_n(tmp, blindSize, blind);
#if !defined(__AVX512F__) || defined(OSAKA_CUDA)
            key.add_mlwe_blinding(blind,output.p+col*B4_CW);
#endif
        });
#if defined(__AVX512F__) && !defined(OSAKA_CUDA)
        spliff::blindColumns(key,blindMatrix(key).data(),blinds.data(),K_COLS,output.p);
#endif
        // The nonnegative CRT representatives fit in five balanced base-85
        // digits. Adding 42 before division centers the remainder exactly.
        static_assert((85ull*85*85*85*85-1)/2 >= INT32_MAX);
        par(K_COLS,[&](int col) {
            for (int i = col*B4_CW; i < (col+1)*B4_CW; i += 64)
                for (int j = 0; j < 64; ++j) {
                    u32 x = output.p[i+j];
                    for (int l = 0; l < 5; ++l) {
                        u32 q = (x+42)/85;
                        digits[i*5+l*64+j] = i8(i32(x)-i32(q*85));
                        x = q;
                    }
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
