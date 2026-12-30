#pragma once
#include <cstdint>

namespace image {
#include "xof.cuh"

constexpr int blindWidth = 2*Rank*256;
constexpr int coords = K*blindWidth;
constexpr int dataBytes = coords*5;
constexpr int rings = dataBytes/64+8;
constexpr int counters = blindWidth/8*65/4;
constexpr int strips = 1024;
constexpr U q36 = (1ull<<36)-303;

// Every group of eight CDT-7 samples consumes a 128-bit sign word followed
// by 64 independent 128-bit draws. Group boundaries need not be aligned
// to a 64-byte BLAKE3 output block.
ENTRY draw(const W *msg, int len, const ulonglong2 *cuts, int count,
           const unsigned char *first, unsigned char *magnitudes, U *signs) {
    int col = IDX/counters, ctr = IDX%counters;
    W m[16], v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = msg[col*16+i];
#pragma unroll
    for (int i = 0; i < 12; ++i) v[i] = IV[i%8];
    v[12] = ctr;
    v[13] = 0;
    v[14] = len;
    v[15] = 1|2|8; // CHUNK_START | CHUNK_END | ROOT
#pragma unroll
    for (int r = 0; r < 7; ++r) round_fn(v,m,r);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] ^= v[8+i];
        v[8+i] ^= IV[i];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        U lo = v[i*4] | (U(v[i*4+1])<<32);
        U hi = v[i*4+2] | (U(v[i*4+3])<<32);
        int pos = 4*IDX+i;
        if (pos%65 == 0) {
            signs[pos/65] = lo;
        } else {
            int mag = first[hi>>52];
            while (mag < count) {
                auto cut = cuts[mag];
                if (hi < cut.y || (hi == cut.y && lo < cut.x)) break;
                ++mag;
            }
            magnitudes[pos-pos/65-1] = static_cast<unsigned char>(mag);
        }
    }
}

ENTRY combine(const unsigned char *mags, const U *signs, int *blinds) {
    W sign = W(signs[IDX/8]>>(8*(IDX%8)));
    int x = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int a = mags[IDX*8+i];
        x = x*3+((sign>>i)&1 ? -a : a);
    }
    blinds[IDX] = x;
}

// One CTA transforms one blinding polynomial in one CRT prime.
ENTRY transform(const int *blinds, W *freq) {
    __shared__ W x[256];
    int h = blockIdx.y, t = threadIdx.x;
    W p = h ? 2147478017u : 2147483137u;
    int base = blockIdx.x*256;
    int a = blinds[base+t], b = blinds[base+t+128];
    x[t] = a < 0 ? p+a : a;
    x[t+128] = b < 0 ? p+b : b;
#pragma unroll
    for (int d = 128; d; d >>= 1) {
        __syncthreads();
        int i = (t/d)*2*d+t%d;
        W l = x[i], r = shoup(x[i+d],tw[h*256+(128+t)/d],p);
        x[i] = red(l+r,p);
        x[i+d] = red(l+p-r,p);
    }
    __syncthreads();
    freq[h*coords+base+t] = x[t];
    freq[h*coords+base+t+128] = x[t+128];
}

ENTRY addBlind(const W *data, const W *freq, const Shoup *key, signed char *digits) {
    int col = IDX/blindWidth, h = IDX/(Rank*256)%2, j = IDX%(Rank*256);
    W p = h ? 2147478017u : 2147483137u;
    W v = data[IDX];
#pragma unroll
    for (int r = 0; r < 2*Rank; ++r) {
        W x = freq[h*coords+col*blindWidth+256*r+j%256];
        v = red(v+shoup(x,key[(h*2*Rank+r)*Rank*256+j],p),p);
    }
#pragma unroll
    for (int l = 0; l < 5; ++l) {
        W q = (v+42)/85;
        digits[(IDX/64*5+l)*64+IDX%64] = static_cast<signed char>(int(v)-int(85*q));
        v = q;
    }
}

// Convert the public key to centered polynomial coefficients once on the
// host. Multiplication in the polynomial basis needs only signed integer
// accumulation, with a minus sign across the X^64 = -1 boundary.
// Even the final sum is bounded by 71688 * 64 * 42 * 2^35 < 2^63.
ENTRY tagPartial(const S *key, const signed char *digits, S *partial) {
    int t = threadIdx.x, rank = blockIdx.y, strip = blockIdx.x;
    S sum = 0;
    for (int r = strip; r < rings; r += strips) {
        auto a = key+(r*8+rank)*64;
        auto w = digits+r*64;
#pragma unroll
        for (int j = 0; j < 64; ++j)
            sum += a[(t-j)&63]*S(t < j ? -w[j] : w[j]);
    }
    partial[(strip*8+rank)*64+t] = sum;
}

ENTRY tagReduce(const S *partial, S *out) {
    S total = 0;
    for (int i = 0; i < strips; ++i) total += partial[512*i+IDX];
    out[IDX] = total;
}
} // namespace image

// The raw IMMA result stays on device until the blinding pass. The only
// per-block outputs are the opening data and 512 signed tag coefficients.
API osakaImage(const void *messages, int len, const void *cuts, int count,
               const void *first, const void *blindKey, const void *tagKey,
               void *blinds, void *digits, void *tag) {
    using namespace image;
    static Buffer cdf, lut, key, poly, signs, mags, noise, freq, packed, partial;
    static bool ready = false;
    if (!ready) {
        TRY(cdf.upload(cuts,count*sizeof(ulonglong2)));
        TRY(lut.upload(first,4096));
        TRY(key.upload(blindKey,2*2*Rank*Rank*256*sizeof(Shoup)));
        TRY(poly.upload(tagKey,rings*512*sizeof(S)));
        ready = true;
    }
    TRY(input.upload(messages,K*64));
    TRY(signs.reserve(coords/8*sizeof(U)));
    TRY(mags.reserve(coords*8));
    TRY(noise.reserve(coords*sizeof(int)));
    TRY(freq.reserve(2*coords*sizeof(W)));
    TRY(packed.reserve(rings*64));
    TRY(partial.reserve(strips*512*sizeof(S)));
    draw<<<counters,256>>>(input.as<W>(),len,cdf.as<ulonglong2>(),count,lut.as<unsigned char>(),
                           mags.as<unsigned char>(),signs.as<U>());
    combine<<<coords/256,256>>>(mags.as<unsigned char>(),signs.as<U>(),noise.as<int>());
    transform<<<dim3(coords/256,2),128>>>(noise.as<int>(),freq.as<W>());
    addBlind<<<coords/256,256>>>(result.as<W>(),freq.as<W>(),key.as<Shoup>(),packed.as<signed char>());
    TRY(cudaMemcpy(packed.as<signed char>()+dataBytes,static_cast<signed char *>(digits)+dataBytes,
                   512,cudaMemcpyHostToDevice));
    tagPartial<<<dim3(strips,8),64>>>(poly.as<S>(),packed.as<signed char>(),partial.as<S>());
    tagReduce<<<2,256>>>(partial.as<S>(),aux.as<S>());
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(tag,aux.p,512*sizeof(S),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(blinds,noise.p,coords*sizeof(int),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(digits,packed.p,dataBytes,cudaMemcpyDeviceToHost));
    return 0;
}
