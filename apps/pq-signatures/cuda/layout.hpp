#pragma once
// Shared by nvcc and the host. IDs refer to one segment, before replication.
namespace pq {
enum { Add, Neg, Either, Link, Check };
struct Op {
    int kind, dst, a, b, c;
};
struct Call {
    int src[832], dst;
};
struct Layout {
    int slh, blake, count, segments, copies, link, rawBytes;
    int inputs, wires, calls, gates, rw, rv, wp, vp, pitch, cone;
};
#ifdef __CUDACC__
#define PQ_HD __host__ __device__
#else
#define PQ_HD
#endif
// Within each group of columns, signatures occupy the same positions in
// consecutive segments. The last lean group repeats a prefix of the batch.
PQ_HD inline int record(Layout s, int group, int index) {
    return (group * (ARITY / s.segments) + index) % s.count;
}
PQ_HD inline int publicBit(Layout s, const unsigned char *p, int seg, int bit) {
    if (bit == 0) return seg & 1;
    if (bit == 1) return seg + 1 < s.segments;
    if (bit == 2) return seg + 1 == s.segments;
    if (bit == 3) return s.slh ? seg == 0 : seg;
    if (s.slh) {
        if (bit < 8) return ((seg ? seg - 1 : 0) >> (bit - 4)) & 1;
        bit -= 8;
    } else {
        bit -= 4;
        if (bit >= 128 && bit < 160) {
            bit += 16 * seg;
            if (bit >= 160) return 0;
            bit += 384;
        } else if (bit >= 160 && bit < 416) {
            if (seg) return 0;
            bit += 96;
        } else if (bit >= 416) {
            if (!seg) return 0;
            bit -= 288;
        }
    }
    return (p[bit / 8] >> (bit % 8)) & 1;
}
// Signature bits after the input and output link vectors. The only
// noncontiguous field is the interleaved FORS secret and authentication path.
PQ_HD inline int privateBit(Layout s, const unsigned char *p, int seg, int bit) {
    if (!s.slh) {
        bit += (68 + seg * 1200) * 8;
    } else {
        if (bit < 183 * 128) {
            if (seg) return 0;
            if (bit >= 128 && bit < 15 * 128)
                bit = (1 + (bit / 128 - 1) * 13) * 128 + bit % 128;
            else if (bit >= 15 * 128) {
                bit -= 15 * 128;
                bit = (2 + bit / 1536 * 13) * 128 + bit % 1536;
            }
        } else {
            if (!seg) return 0;
            bit += (seg - 1) * 44 * 128;
        }
        bit += 64 * 8;
    }
    return (p[bit / 8] >> (bit % 8)) & 1;
}
#undef PQ_HD
} // namespace pq
