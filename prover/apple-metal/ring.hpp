#pragma once
#include "engines_paired.hpp"
#include <concepts>

namespace paired {
// R = F_p[X]/(X^64+1). Pair coefficients j,j+32 using i=X^32.
// The DFT at psi^(1+4k), k=0..31, is an isomorphism to 32 copies
// of F_p[i]. The adjoint of multiplication conjugates each frequency.
constexpr int D = 64, limbs = 4;
// One blinding ring per key row and 28 more as the hidden dimension.
constexpr int blind = (rankOuter + 28) * D;
constexpr int heights[] = {131072, 32768, 16384, 16384};
constexpr u64 P = PRIME61;
struct Cx {
    u64 a, b;
    Cx operator+(Cx x) const { return {fp61_canonical(a + x.a), fp61_canonical(b + x.b)}; }
    Cx operator-(Cx x) const { return {fp61_canonical(a + P - x.a), fp61_canonical(b + P - x.b)}; }
    Cx bar() const { return {a, b ? P - b : 0}; }
    Cx operator*(Cx x) const {
        return {fp61_reduce(u128(a) * x.a + u128(P - b) * x.b),
                fp61_reduce(u128(b) * x.a + u128(a) * x.b)};
    }
    bool operator==(const Cx &) const = default;
};
using Ring = array<Cx, 32>;
using Poly = array<u64, D>;
inline const Ring &twiddles() {
    static const Ring t = [] {
        Ring table{};
        Cx psi{2169420965038972484ULL, 2154430021485717895ULL};
        Cx x = psi;
        for (int m = 16; m; m /= 2) {
            Cx y = x;
            for (int i = 0; i < m; ++i) {
                int k = __builtin_bitreverse8(u8(i)) >> (8 - std::countr_zero(unsigned(m)));
                table[m + k] = y;
                y = y * (x * x * x * x);
            }
            x = x * x;
        }
        require(x == Cx{0, 1}, "ring root order");
        return table;
    }();
    return t;
}
inline Ring fft(const Poly &v) {
    Ring r;
    for (int j = 0; j < 32; ++j)
        r[j] = {v[j], v[j + 32]};
    for (int m = 1; m < 32; m *= 2) {
        int h = 16 / m;
        for (int i = 0; i < 16; ++i) {
            int k = i / h, j = i + k * h;
            auto a = r[j], b = r[j + h] * twiddles()[m + k];
            r[j] = a + b;
            r[j + h] = a - b;
        }
    }
    return r;
}
inline Poly ifft(Ring r) {
    for (int m = 16; m; m /= 2) {
        int h = 16 / m;
        for (int i = 0; i < 16; ++i) {
            int k = i / h, j = i + k * h;
            auto a = r[j], b = r[j + h];
            r[j] = a + b;
            r[j + h] = (a - b) * twiddles()[m + k].bar();
        }
    }
    Poly p;
    auto div32 = [](u64 x) { return (x >> 5) | ((x & 31) << 56); };
    for (int i = 0; i < 32; ++i) {
        p[i] = div32(r[i].a);
        p[i + 32] = div32(r[i].b);
    }
    return p;
}
using FR = array<Ring, 3>;
inline FR spectra(const F *v) {
    Poly a, b, c;
    for (int j = 0; j < D; ++j) {
        a[j] = v[j].a;
        b[j] = v[j].b;
        c[j] = v[j].c;
    }
    return {fft(a), fft(b), fft(c)};
}
inline void decode(const FR &r, F *v) {
    auto a = ifft(r[0]), b = ifft(r[1]), c = ifft(r[2]);
    for (int j = 0; j < D; ++j)
        v[j] = {a[j], b[j], c[j]};
}
inline void mac(Ring &z, const Ring &x, const Ring &y, bool adj = false) {
    for (int j = 0; j < 32; ++j)
        z[j] = z[j] + (adj ? x[j].bar() : x[j]) * y[j];
}
inline void mac(FR &z, const Ring &x, const FR &y, bool adj = false) {
    for (int k = 0; k < 3; ++k)
        mac(z[k], x, y[k], adj);
}
inline F basis(F x, int j) {
    if (!j)
        return x;
    if (j == 1)
        return {fp61_reduce(u128(5) * x.c), x.a, x.b};
    return {fp61_reduce(u128(5) * x.b), fp61_reduce(u128(5) * x.c), x.a};
}
inline int ceildiv(int n, int d) { return (n + d - 1) / d; }
inline int rings(int n) { return ceildiv(n, D); }
inline int lg(int n) { return int(std::bit_width(unsigned(n - 1))); }
inline constexpr int projections = 4;

// Matrix coefficients live in transform order. CRS setup is deterministic
// and independent of both statement and transcript. Keep only public keys.
struct Matrix {
    int h, n;
    SharedBuf<Ring> a;
    Matrix(int h, int n, bool store = true) : h(h), n(n), a(store ? h * n : 0, gpu) {}
    const Ring &at(int k, int j) const { return a[k * n + j]; }
    void expand(int id) {
        Hash seed("spliff/paired/R64/crs/v2");
        seed.put(id);
        seed.put(h);
        seed.put(n);
        // Hardware AES-256 on distinct counters, with a separate stream
        // for the rare all-ones residue. No key material is private.
        auto bytes = seed.digest();
        par_for(ceildiv(a.n, 1024), [&](int u) {
            CCCryptorRef aes = nullptr;
            SPLIFF_CHECK(CCCryptorCreate(kCCEncrypt, kCCAlgorithmAES, kCCOptionECBMode, bytes.data(), 32,
                                         nullptr, &aes) == 0);
            u64 ctr[2048];
            int stop = std::min(int(a.n), 1024 * (u + 1));
            for (int first = 1024 * u; first < stop; first += 32) {
                int count = std::min(stop - first, 32) * 64;
                for (int i = 0; i < count; i += 2) {
                    ctr[i] = u64(first) * 32 + i / 2;
                    ctr[i + 1] = 0;
                }
                size_t n = 0;
                u64 *dst = (u64 *)(a.p + first);
                SPLIFF_CHECK(CCCryptorUpdate(aes, ctr, count * 8, dst, count * 8, &n) == 0 &&
                             n == size_t(count * 8));
                uint64x2_t peak = {};
                for (int i = 0; i < count; i += 2) {
                    auto v = vandq_u64(vld1q_u64(dst + i), vdupq_n_u64(P));
                    vst1q_u64(dst + i, v);
                    peak = vorrq_u64(peak, vceqq_u64(v, vdupq_n_u64(P)));
                }
                if (peak[0] | peak[1]) {
                    Hash r = seed;
                    r.put(first);
                    SampleFp3 retry(r);
                    for (int i = 0; i < count; ++i)
                        if (dst[i] == P)
                            dst[i] = retry.limb();
                }
            }
            CCCryptorRelease(aes);
        });
    }
};
struct Projection : Matrix {
    SharedBuf<array<u64, 2>> raw;
    explicit Projection(int n) : Matrix(projections, n, gpu), raw(projections * n, gpu) {}
    void expand(const Hash &seed) {
        par_for(ceildiv(raw.n, 1024), [&](int i) {
            int off = i * 1024, count = std::min(1024, int(raw.n) - off);
            seed.get(raw.p + off, count * 16, off * 16);
        });
    }
#ifdef SPLIFF_ENABLE_METAL
    void transform() {
        par_for(raw.n, [&](int i) {
            auto [x, y] = raw[i];
            Poly p;
            for (int k = 0; k < D; ++k)
                p[k] = fp61_from_signed(int((x >> k) & 1) - int((y >> k) & 1));
            a[i] = fft(p);
        });
    }
#endif
};
struct Keys {
    vector<std::unique_ptr<Matrix>> cache;
    int cursor = 0;
    Matrix &get(int h, int n) {
        if (cursor == int(cache.size())) {
            cache.emplace_back(new Matrix(h, n));
            cache.back()->expand(cursor);
        }
        auto &a = *cache[cursor++];
        require(a.h == h && a.n == n, "matrix dimensions");
        return a;
    }
};

struct XofBytes {
    Hash h;
    u8 buf[1024];
    size_t pos = sizeof(buf);
    u64 off = 0;
    explicit XofBytes(const Hash &x) : h(x) {}
    u8 operator()() {
        if (pos == sizeof(buf)) {
            h.get(buf, sizeof(buf), off);
            off += sizeof(buf);
            pos = 0;
        }
        return buf[pos++];
    }
};
// Small quinary challenges act on whole rings, including all rotations
// of each opening. Reject 255 so the digit map is unbiased. A ring is
// redrawn until none of its 32 residues is zero, so every challenge is a
// unit of R. A difference of two challenges need not be one.
struct Fold {
    SharedBuf<i32> c;
    vector<Ring> f;
    static bool unit(const Ring &r) {
        for (auto &z : r)
            if (!(z.a | z.b))
                return false;
        return true;
    }
    Fold(int m, const Hash &h) : Fold(m, XofBytes(h)) {}
    template <class Source>
        requires std::invocable<Source &>
    Fold(int m, Source &&next) : c(m * D, gpu), f(m) {
        for (int j = 0; j < m; ++j)
            do {
                Poly p;
                for (int i = 0; i < D; ++i) {
                    u8 b;
                    do
                        b = next();
                    while (b == 255);
                    int x = int(b % 5) - 2;
                    c[j * D + i] = x;
                    p[i] = fp61_from_signed(x);
                }
                f[j] = fft(p);
            } while (!unit(f[j]));
    }
};
using Data = SharedBuf<i32>;
using Values = vector<u64>;
using Weights = vector<F>;
#ifdef SPLIFF_ENABLE_METAL
inline auto &twBuffer() {
    static SharedBuf<Ring> tw(1, true);
    tw[0] = twiddles();
    return tw;
}
inline auto &bitTables() {
    static SharedBuf<Ring> lut(8 * 256, true);
    static bool ready = false;
    if (!ready) {
        for (int b = 0; b < 8; ++b) {
            Ring single[8];
            for (int k = 0; k < 8; ++k) {
                Poly x{};
                x[b * 8 + k] = 1;
                single[k] = fft(x);
            }
            for (int i = 1; i < 256; ++i) {
                auto &r = lut[b * 256 + (i & (i - 1))], &v = single[std::countr_zero(unsigned(i))];
                for (int k = 0; k < 32; ++k)
                    lut[b * 256 + i][k] = r[k] + v[k];
            }
        }
        ready = true;
    }
    return lut;
}
// A dispatch computes NTT(x) and the product with up to ten key rows,
// reducing chunks of the inner dimension on device before the inverse
// transform. Ten rows of partial sums fill the kernels' threadgroup
// scratch, so taller keys go out as equal slices of their rows.
constexpr int sliceRows = 10;
inline Values commit(const Matrix &key, const auto &data, int off = 0, int m = 1, bool bits = false) {
    int n = key.n, h = key.h;
    int parts = std::min(256, ceildiv(n, 32));
    int slices = ceildiv(h, sliceRows), rows = h / slices;
    require(rows * slices == h, "key rows per dispatch");
    require(!bits || (n % 1024 == 0 && (rows == 3 || rows == 10)), "packed key");
    // The slices share one scratch buffer and run in turn.
    SharedBuf<Ring> tmp(size_t(parts) * rows * m, true);
    SharedBuf<Poly> out(m * rows, true);
    Values y(m * h * D);
    for (int s = 0; s < slices; ++s) {
        array<u32, 4> cfg = {u32(n), u32(rows), u32(off), u32(m)};
        size_t first = size_t(s) * rows * n * sizeof(Ring);
        if (bits)
            complete(submit(rows == 3 ? "bits3" : "bits10", parts, m,
                            {data.mtl, key.a.mtl, bitTables().mtl, tmp.mtl}, cfg, first));
        else
            complete(submit(sizeof(*data.p) == 8 ? "matrix_long" : "matrix_digits", parts, m,
                            {data.mtl, key.a.mtl, twBuffer().mtl, tmp.mtl}, cfg, first));
        run("matrix_reduce", ceildiv(rows * m, 4), 1, {tmp.mtl, twBuffer().mtl, out.mtl},
            {u32(parts), u32(rows * m), 0, 0});
        for (int j = 0; j < m; ++j)
            memcpy(&y[(j * h + s * rows) * D], out.p + j * rows, rows * sizeof(Poly));
    }
    return y;
}
inline void digits(Data &dst, int off, span<const u64> src, int planes = limbs) {
    require(off + src.size() * planes <= dst.n && src.size() % D == 0, "digit shape");
    SharedBuf<u64> a(src.size(), true);
    memcpy(a.p, src.data(), src.size_bytes());
    run("digits", ceildiv(src.size(), 128), 1, {a.mtl, dst.mtl},
        {u32(src.size()), u32(planes), u32(off), 0});
}
inline void randomDigits(i32 *x, int n) {
    vector<i16> v(n);
    arc4random_buf(v.data(), n * 2);
    std::copy(v.begin(), v.end(), x);
}
#endif
} // namespace paired
