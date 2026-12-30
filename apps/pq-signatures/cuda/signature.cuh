#pragma once
#include "layout.hpp"
namespace pq {
constexpr int Stride = K / 32;
// Values are [copy][wire][segment][group of 32 records]. All segment
// inputs, including the full 32-bit index, originate in the compact batch.
ENTRY unpackPQ(const unsigned char *raw, const int *wire, W *x, Layout s, int seg, int rawBits) {
    int n = K / s.segments, lane = IDX % n, bit = IDX / n;
    if (bit >= 2 + s.inputs + rawBits) return;
    auto p = raw + record(s, blockIdx.y, lane) * s.rawBytes;
    x += blockIdx.y * s.wires * Stride + (seg * n + lane) / 32;
    int i = bit - 2 - s.inputs;
    if (i >= 0 && i < s.link) {
        if (!(lane % 32)) x[wire[i] * Stride] =
            seg ? x[wire[i + s.link] * Stride - n / 32] : 0;
        return;
    }
    if (i >= 0 && i < 2 * s.link) return;
    int value = bit < 2 ? bit : i < 0 ? publicBit(s, p, seg, bit - 2)
                                       : privateBit(s, p, seg, i - 2 * s.link);
    W plane = __ballot_sync(~0u, value);
    if (!(lane % 32)) x[(i < 0 ? bit : wire[i]) * Stride] = plane;
}
FN W majority(W a, W b, W c) {
    W v;
    asm("lop3.b32 %0,%1,%2,%3,0xe8;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}
ENTRY routePQ(W *x, const Op *ops, int count, int wires, int lanes, int seg, W *bad) {
    int i = IDX / lanes;
    if (i >= count) return;
    x += blockIdx.y * wires * Stride + seg * lanes + IDX % lanes;
    Op o = ops[i];
    W a = x[o.a * Stride], b = x[o.b * Stride], c = x[o.c * Stride];
    W *dst = x + o.dst * Stride;
    switch (o.kind) {
    case Neg: *dst = ~a; break;
    case Either: *dst = a | b; break;
    case Link: *dst = a; break;
    case Add:
        *dst = majority(a,b,c);
        dst[Stride] = a ^ b ^ c;
        break;
    case Check:
        if (a != b) atomicOr(bad, 1u);
        *dst = dst[Stride] = 0;
        break;
    }
}
// Resolve dependencies in native device words. The packed compression trace
// below independently recomputes and checks every digest, including chaining.
ENTRY digestPQ(W *x, const Call *calls, const int *ids, int count, Layout s, int seg) {
    int n = K / s.segments, lane = IDX % n;
    if (IDX / n >= count) return;
    auto &call = calls[ids[IDX / n]];
    x += blockIdx.y * s.wires * Stride + (seg * n + lane) / 32;
    W w[64], cv[8], len = 0, flags = 0;
    for (int i = 0; i < 26; i++) {
        W a = 0;
        for (int j = 0; j < 32; ++j)
            a |= ((x[call.src[32 * i + j] * Stride] >> (lane % 32)) & 1) << j;
        if (i < 8) cv[i] = a;
        else if (i < 24) w[i - 8] = a;
        else if (i == 24) len = a;
        else flags = a;
    }
    if (s.blake) {
        W z[] = {cv[0],cv[1],cv[2],cv[3],cv[4],cv[5],cv[6],cv[7],
                 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0,0,len,flags};
        constexpr int perm[] = {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8};
        for (int r = 0; r < 7; ++r) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int j = i % 4, d = i / 4;
                bin_xof::mix(z[j],z[4+(j+d)%4],z[8+(j+2*d)%4],z[12+(j+3*d)%4],w[2*i],w[2*i+1]);
            }
            W tmp[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) tmp[i] = w[perm[i]];
#pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = tmp[i];
        }
        for (int i = 0; i < 8; ++i) cv[i] = z[i] ^ z[i+8];
    } else {
        using bin_xof::ror;
        for (int i = 16; i < 64; ++i) {
            W a = w[i-15], b = w[i-2];
            w[i] = w[i-16] + (ror(a,7)^ror(a,18)^(a>>3)) + w[i-7] + (ror(b,17)^ror(b,19)^(b>>10));
        }
        W a=cv[0], b=cv[1], c=cv[2], d=cv[3], e=cv[4], f=cv[5], g=cv[6], h=cv[7];
        for (int i = 0; i < 64; ++i) {
            W u = h+(ror(e,6)^ror(e,11)^ror(e,25))+((e&f)^(~e&g))+trace_cuda::RC[i]+w[i];
            W v = (ror(a,2)^ror(a,13)^ror(a,22))+majority(a,b,c);
            h=g; g=f; f=e; e=d+u; d=c; c=b; b=a; a=u+v;
        }
        W end[] = {a,b,c,d,e,f,g,h};
        for (int i = 0; i < 8; ++i) cv[i] += end[i];
    }
    for (int i = 0; i < 256; ++i) {
        W y = __ballot_sync(~0u, (cv[i/32] >> (i%32)) & 1);
        if (!(lane%32)) x[(call.dst+i)*Stride] = y;
    }
}
ENTRY portsPQ(const W *x, const Call *calls, W *io, W *expected, Layout s, int first) {
    int i = first + blockIdx.y;
    const auto &c = calls[i % s.calls];
    x += i / s.calls * s.wires * Stride;
    int k = IDX / Stride, lane = IDX % Stride;
    if (k < 832) io[blockIdx.y * 832 * Stride + IDX] = x[c.src[k] * Stride + lane];
    if (k < 256) expected[blockIdx.y * 256 * Stride + IDX] = x[(c.dst + k) * Stride + lane];
}
// Exchange the five low gate and column bits. Each warp writes 32
// consecutive columns at a fixed word index.
FN W transpose32(W v) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        W u = __shfl_xor_sync(~0u, v, d);
        W mask = ~0u / ((1u << d) + 1);
        v = lane & d ? ((v & ~mask) | ((u >> d) & mask)) : ((v & mask) | ((u & mask) << d));
    }
    return v;
}
ENTRY writeHashPQ(const W *src, W *dst, Layout s, int first, int cone) {
    int local = blockIdx.y, i = first + local;
    int k = IDX / 32, lane = IDX % 32;
    if (k >= s.gates / 32) return;
    int c = blockIdx.z * 32;
    W a = transpose32(src[(local * s.gates + 32*k + lane)*Stride + c/32]);
    int pitch = cone ? s.cone : s.pitch;
    int start = cone ? i*32768 : 2*H + i*s.gates;
    dst[(c+lane)*(pitch/32) + start/32 + k] = a;
}
ENTRY writeRoutePQ(const W *x, const int *ids, W *dst, Layout s, int cone) {
    int col = blockIdx.z * 32, i = blockIdx.y;
    int n = cone ? s.rv : s.rw, wp = cone ? s.vp : s.wp;
    int pitch = cone ? s.cone : s.pitch;
    int base = (cone ? 32768 : s.gates)*s.copies*s.calls + (cone ? 0 : 2*H) + i*wp;
    if (IDX >= wp) return;
    W v = IDX < n ? x[(i*s.wires + ids[IDX])*Stride + col/32] : 0;
    if (!cone && IDX < 2*s.link) base = IDX / s.link * H + i*s.link - (IDX / s.link)*s.link;
    dst[(col+IDX%32)*(pitch/32) + (base + IDX)/32] = transpose32(v);
}
} // namespace pq
