#pragma once
#include "common.hpp"
#include "kf.hpp"
// 16 independent executions per bit slice. All leaf kinds reuse the same B4 key.
enum Kind { RECORDS, KECCAK, SUM256, LOGIC, REDUCE512, MUL256, SECP_MODULUS };
constexpr const char *names[] = {"records",    "keccak", "add_cmp",     "logic",
                                 "mul_reduce", "mul256", "secp_modulus"};
// Base-2^16 Polynomial Carry-Cone:
// - MUL256 (A * B = C): 30 * 21 = 630 carry bits per product -> per = 208 (851,968/shard).
// - SECP_MODULUS (d + q*(2^32 + 977) = q << 256): max carry <= 980 < 2^10 -> 31 * 10 = 310 carry bits per reduction!
//   per = 422 (422 * 310 = 130,820 <= 131,072 -> 1,728,512/shard, 2.03x sparser W'!).
static inline bool isPolyMulKind(Kind k) {
    return k == MUL256 || k == SECP_MODULUS;
}
static inline int carryLimbs(Kind k) {
    return k == SECP_MODULUS ? 31 : 30;
}
static inline int carryBitsPerLimb(Kind k) {
    return k == SECP_MODULUS ? 10 : 21;
}
static inline int carryBitsTotal(Kind k) {
    return carryLimbs(k) * carryBitsPerLimb(k); // 630 for MUL256, 310 for SECP_MODULUS!
}
struct Shape {
    Kind kind;
    bool sim;
    int n = 131072, lanes = 16, per = 1, inputs = 0, outputs = 0, m = n * lanes, bits = 21;
    explicit Shape(Kind k) : kind(k), sim(k != RECORDS) {
        if (k == LOGIC || k == SUM256) {
            n = 8192;
            m = n * lanes;
            bits = 17;
            per = n / 256;
            inputs = 2 * n;
            outputs = k == LOGIC ? 2 * n : n;
            return;
        }
        if (k == MUL256) {
            per = 208; // 208 * 630 = 131,040 <= 131,072 (851,968/shard)
            inputs = per * 1024;
            outputs = 0;
            return;
        }
        if (k == SECP_MODULUS) {
            per = 422; // 422 * 310 = 130,820 <= 131,072 (1,728,512/shard!)
            inputs = per * 768; // d (512 bits) + q (256 bits) = 768 bits!
            outputs = 0;
            return;
        }
        if (k == KECCAK) {
            per = 1;
            inputs = 1600;
            outputs = 1600;
            return;
        }
        if (k == REDUCE512) {
            per = n / 512;
            inputs = 2 * n;
            outputs = n;
            return;
        }
        // RECORDS
        per = 1;
        inputs = n;
        outputs = 0;
    }
    const char *name() const { return names[kind]; }
};
struct Statement : Shape {
    vector<u64> pub;
    explicit Statement(Kind k) : Shape(k), pub(size_t(inputs + outputs) * lanes * K / 64) {}
    u16 *column(int c) { return (u16 *)pub.data() + size_t(c) * (inputs + outputs); }
    const u16 *column(int c) const { return (const u16 *)pub.data() + size_t(c) * (inputs + outputs); }
};
struct Packed {
    using X = u16;
    const u16 *pub;
    u16 *w, *v;
    int stride, idx = 0;
    X zero() { return 0; }
    X bit(bool b) { return b ? 65535 : 0; }
    X neg(X x) { return ~x; }
    X either(X a, X b) { return a | b; }
    X input(int j, bool commit) {
        X x = pub[j * stride];
        if (commit) {
            w[idx * stride] = v[idx * stride] = x;
            idx++;
        }
        return x;
    }
    X witnessBit(X x = 0) {
        w[idx * stride] = v[idx * stride] = x;
        idx++;
        return x;
    }
    std::pair<X, X> gate(X a, X b, X c = 0) {
        X carry = (a & b) | ((a ^ b) & c), lo = a ^ b ^ c;
        w[idx * stride] = carry;
        v[idx * stride] = lo;
        idx++;
        return {carry, lo};
    }
    // Count 7 bits with a tree of full adders.
    array<X, 3> skip(X a, X b, X c, X d, X e, X f, X g) {
        X u = a ^ b ^ c, v0 = d ^ e ^ f;
        X a1 = (a & b) | ((a ^ b) & c), b1 = (d & e) | ((d ^ e) & f), c1 = (u & v0) | ((u ^ v0) & g);
        X lo = a1 ^ b1 ^ c1, hi = (a1 & b1) | ((a1 ^ b1) & c1), sum = u ^ v0 ^ g;
        w[idx * stride] = lo;
        v[idx * stride] = lo;
        idx++;
        w[idx * stride] = hi;
        v[idx * stride] = sum;
        idx++;
        return {lo, hi, sum};
    }
    void output(X x, int i) { CHECK(x == pub[i * stride]); }
};
struct Op {
    int count, src[9], scale[9];
};
struct Dag : Shape {
    using X = int;
    // index 0=zero, 1=sigma, 2..=public, wbase..=w, base..=intermediates
    int wbase, base, idx = 0;
    vector<Op> ops;
    vector<int> v, out;
    explicit Dag(Kind k) : Shape(k), wbase(2 + inputs), base(wbase + n) { ops.reserve(2 * n); }
    X zero() { return 0; }
    X bit(bool b) { return int(b); }
    int emit(std::initializer_list<std::pair<int, int>> terms) {
        Op o = {};
        for (auto [x, k] : terms)
            if (x) {
                o.src[o.count] = x;
                o.scale[o.count++] = k;
            }
        ops.push_back(o);
        return base + int(ops.size()) - 1;
    }
    X neg(X x) { return emit({{1, 1}, {x, -1}}); }
    X either(X a, X b) { return emit({{a, 1}, {b, 1}}); }
    X input(int j, bool commit) {
        if (!commit)
            return 2 + j;
        int x = wbase + idx++;
        v.push_back(x);
        return x;
    }
    X witnessBit(X = 0) {
        int x = wbase + idx++;
        v.push_back(x);
        return x;
    }
    std::pair<X, X> gate(X a, X b, X c = 0) {
        int x = wbase + idx++;
        int y = emit({{a, 1}, {b, 1}, {c, 1}, {x, -2}});
        v.push_back(y);
        return {x, y};
    }
    array<X, 3> skip(X a, X b, X c, X d, X e, X f, X g) {
        int l = wbase + idx++, h = wbase + idx++;
        int y = emit({{a, 1}, {b, 1}, {c, 1}, {d, 1}, {e, 1}, {f, 1}, {g, 1}, {l, -2}, {h, -4}});
        v.push_back(l);
        v.push_back(y);
        return {l, h, y};
    }
    void output(X x, int i) {
        if (out.empty())
            out.resize(outputs);
        out.at(i - inputs) = x;
    }
    int size() const { return base + ops.size(); }
};
template <class B> static void program(B &q, const Shape &s) {
    using X = typename B::X;
    if (s.kind == RECORDS) {
        for (int j = 0; j < s.n; j++)
            q.input(j, true);
    } else if (isPolyMulKind(s.kind)) {
        int cb = carryBitsTotal(s.kind);
        for (int j = 0; j < s.per * cb; j++)
            q.witnessBit();
        while (q.idx < s.n)
            q.gate(q.zero(), q.zero());
    } else if (s.kind == KECCAK) {
        using Word = array<X, 64>;
        array<Word, 25> a, b;
        array<Word, 5> c;
        constexpr int rot[] = {0,  1,  62, 28, 27, 36, 44, 6,  55, 20, 3,  10, 43,
                               25, 39, 41, 45, 15, 21, 8,  18, 2,  61, 56, 14};
        for (int i = 0; i < 1600; i++)
            a[i / 64][i % 64] = q.input(i, false);
        for (auto rc : keccakRC) {
            for (int x = 0; x < 5; x++)
                for (int j = 0; j < 64; j++) {
                    X p = q.gate(a[x][j], a[x + 5][j], a[x + 10][j]).second;
                    c[x][j] = q.gate(p, a[x + 15][j], a[x + 20][j]).second;
                }
            for (int i = 0; i < 25; i++)
                for (int j = 0; j < 64; j++) {
                    int x = i % 5, y = i / 5;
                    b[y + 5 * ((2 * x + 3 * y) % 5)][(j + rot[i]) % 64] =
                        q.gate(a[i][j], c[(x + 4) % 5][j], c[(x + 1) % 5][(j + 63) % 64]).second;
                }
            for (int i = 0; i < 25; i++)
                for (int j = 0; j < 64; j++) {
                    int y = i - i % 5;
                    X z = q.gate(q.neg(b[y + (i + 1) % 5][j]), b[y + (i + 2) % 5][j]).first;
                    a[i][j] = q.gate(b[i][j], z).second;
                }
            for (int j = 0; j < 64; j++)
                if (rc >> j & 1)
                    a[0][j] = q.neg(a[0][j]);
        }
        CHECK(q.idx == 130560);
        for (int i = 0; i < 1600; i++)
            q.output(a[i / 64][i % 64], 1600 + i);
        while (q.idx < s.n)
            q.gate(q.zero(), q.zero());
    } else {
        int span = s.kind == REDUCE512 ? 512 : 256;
        X carry = 0;
        for (int i = 0; i < s.n; i++) {
            if (i % span == 0)
                carry = 0;
            auto x = q.input(i, false), y = q.input(s.n + i, false);
            auto [c, z] = q.gate(x, y, carry);
            q.output(z, s.inputs + i);
            if (s.kind == LOGIC)
                q.output(c, s.inputs + s.n + i);
            else
                carry = c;
        }
    }
    CHECK(q.idx == s.n);
}

// Trace generation for MUL256 & SECP_MODULUS computes the 30 exact 21-bit base-2^16 integer carries
// kappa_0..kappa_29 across all 16 lanes of each column and bit-slices them into w and v!
static void traceMul256Col(const u16 *pub, u16 *wCol, u16 *vCol, int per, int n) {
    for (int r = 0; r < per; r++) {
        u16 a[16][16];
        u16 b[16][16];
        u16 c[16][32];
        bool anyNonZero = false;
        for (int f = 0; f < 4; f++) {
            for (int j = 0; j < 4; j++) {
                const u16 *in = pub + 64 * ((f * per + r) * 4 + j);
                for (int limb4 = 0; limb4 < 4; limb4++) {
                    u16 val[16] = {};
                    for (int bit = 0; bit < 16; bit++) {
                        u16 mask = in[limb4 * 16 + bit];
                        if (!mask)
                            continue;
                        anyNonZero = true;
                        for (int l = 0; l < 16; l++)
                            val[l] |= u16(((mask >> l) & 1u) << bit);
                    }
                    int limbIdx = j * 4 + limb4;
                    if (f == 0) {
                        for (int l = 0; l < 16; l++)
                            a[l][limbIdx] = val[l];
                    } else if (f == 1) {
                        for (int l = 0; l < 16; l++)
                            b[l][limbIdx] = val[l];
                    } else if (f == 2) {
                        for (int l = 0; l < 16; l++)
                            c[l][limbIdx] = val[l];
                    } else {
                        for (int l = 0; l < 16; l++)
                            c[l][16 + limbIdx] = val[l];
                    }
                }
            }
        }
        u16 *outW = wCol + r * 630;
        u16 *outV = vCol + r * 630;
        if (!anyNonZero) {
            memset(outW, 0, 630 * sizeof(u16));
            memset(outV, 0, 630 * sizeof(u16));
            continue;
        }
        u32 kappa[16] = {};
        for (int k = 0; k < 31; k++) {
            int iMin = std::max(0, k - 15), iMax = std::min(15, k);
            for (int l = 0; l < 16; l++) {
                u64 dk = kappa[l];
                for (int i = iMin; i <= iMax; i++)
                    dk += u64(a[l][i]) * u64(b[l][k - i]);
                CHECK((dk & 0xffffu) == c[l][k]);
                u32 nextK = u32(dk >> 16);
                if (k < 30) {
                    CHECK(nextK < (1u << 21));
                    kappa[l] = nextK;
                } else {
                    CHECK(nextK == c[l][31]);
                }
            }
            if (k < 30) {
                for (int bit = 0; bit < 21; bit++) {
                    u16 mask = 0;
                    for (int l = 0; l < 16; l++)
                        mask |= u16(((kappa[l] >> bit) & 1u) << l);
                    outW[k * 21 + bit] = mask;
                    outV[k * 21 + bit] = mask;
                }
            }
        }
    }
    for (int j = per * 630; j < n; j++) {
        wCol[j] = 0;
        vCol[j] = 0;
    }
}

// Trace generation for SECP_MODULUS: d + q * (2^32 + 977) = q << 256!
// Packed layout in pub (words=4, fields=3: q[0..3], d_lo[0..3], d_hi[0..3]):
// Computes the 31 exact 10-bit carries kappa_0..kappa_30 in [0, 980) <= [0, 2^10) (310 bits/instance)!
static void traceSecpCol(const u16 *pub, u16 *wCol, u16 *vCol, int per, int n) {
    for (int r = 0; r < per; r++) {
        u16 q[16][16];
        u16 d[16][32];
        bool anyNonZero = false;
        for (int f = 0; f < 3; f++) {
            for (int j = 0; j < 4; j++) {
                const u16 *in = pub + 64 * ((f * per + r) * 4 + j);
                for (int limb4 = 0; limb4 < 4; limb4++) {
                    u16 val[16] = {};
                    for (int bit = 0; bit < 16; bit++) {
                        u16 mask = in[limb4 * 16 + bit];
                        if (!mask)
                            continue;
                        anyNonZero = true;
                        for (int l = 0; l < 16; l++)
                            val[l] |= u16(((mask >> l) & 1u) << bit);
                    }
                    int limbIdx = j * 4 + limb4;
                    if (f == 0) {
                        for (int l = 0; l < 16; l++)
                            q[l][limbIdx] = val[l];
                    } else if (f == 1) {
                        for (int l = 0; l < 16; l++)
                            d[l][limbIdx] = val[l];
                    } else {
                        for (int l = 0; l < 16; l++)
                            d[l][16 + limbIdx] = val[l];
                    }
                }
            }
        }
        u16 *outW = wCol + r * 310;
        u16 *outV = vCol + r * 310;
        if (!anyNonZero) {
            memset(outW, 0, 310 * sizeof(u16));
            memset(outV, 0, 310 * sizeof(u16));
            continue;
        }
        u32 kappa[16] = {};
        for (int k = 0; k < 32; k++) {
            for (int l = 0; l < 16; l++) {
                u32 qk = k < 16 ? q[l][k] : 0;
                u32 qk2 = (k >= 2 && k - 2 < 16) ? q[l][k - 2] : 0;
                u32 cLimb = k >= 16 ? q[l][k - 16] : 0;
                u32 sum = u32(d[l][k]) + 977u * qk + qk2 + kappa[l];
                CHECK((sum & 0xffffu) == cLimb);
                u32 nextK = sum >> 16;
                if (k < 31) {
                    CHECK(nextK < (1u << 10));
                    kappa[l] = nextK;
                } else {
                    CHECK(nextK == 0);
                }
            }
            if (k < 31) {
                for (int bit = 0; bit < 10; bit++) {
                    u16 mask = 0;
                    for (int l = 0; l < 16; l++)
                        mask |= u16(((kappa[l] >> bit) & 1u) << l);
                    outW[k * 10 + bit] = mask;
                    outV[k * 10 + bit] = mask;
                }
            }
        }
    }
    for (int j = per * 310; j < n; j++) {
        wCol[j] = 0;
        vCol[j] = 0;
    }
}

static void trace(Statement &s, Shared<u32> &w, Shared<u32> &v) {
    if (s.kind == RECORDS) {
        memcpy(w.p, s.pub.data(), w.size());
        memcpy(v.p, w.p, w.size());
        return;
    }
    if (s.kind == MUL256) {
        par(K, [&](int i) {
            traceMul256Col(s.column(i), (u16 *)w.p + size_t(i) * s.n, (u16 *)v.p + size_t(i) * s.n,
                           s.per, s.n);
        });
        return;
    }
    if (s.kind == SECP_MODULUS) {
        par(K, [&](int i) {
            traceSecpCol(s.column(i), (u16 *)w.p + size_t(i) * s.n, (u16 *)v.p + size_t(i) * s.n,
                         s.per, s.n);
        });
        return;
    }
    par(K, [&](int i) {
        Packed q{s.column(i), (u16 *)w.p + size_t(i) * s.n, (u16 *)v.p + size_t(i) * s.n, 1};
        program(q, s);
    });
}
