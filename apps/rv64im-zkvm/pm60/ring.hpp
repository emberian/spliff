#pragma once
namespace paired {
constexpr int D = 64, limbs = 4, projections = 4;
constexpr u64 P = P60;
using Dot = ExtensionDot;
using Poly = array<u64, D>;
using Ring = array<F, 8>;
using FR = array<Ring, 8>;
using Values = vector<u64>;
using Weights = vector<F>;
using Data = SharedBuf<i32>;
constexpr int ceildiv(int n, int d) { return (n + d - 1) / d; }
constexpr int rings(int n) { return ceildiv(n, D); }
constexpr int lg(int n) { return std::bit_width(unsigned(n - 1)); }
inline Ring fft(const Poly &v) {
    auto p = std::bit_cast<pm::Ring>(v);
    pm::transform(&p, 0);
    return std::bit_cast<Ring>(p);
}
inline Poly ifft(const Ring &v) {
    auto p = std::bit_cast<pm::Ring>(v);
    pm::transform(&p, 1);
    return std::bit_cast<Poly>(p);
}
inline const auto roots = [] {
    array<u64, 8> a{};
    constexpr int odd[] = {1, 9, 5, 13, 3, 11, 7, 15};
    for (int i = 0; i < 8; ++i)
        a[i] = pm::powp(ZETA16, odd[i]);
    return a;
}();
inline F basis(const F &f, int j) {
    F r;
    for (int k = 0; k < 8; ++k)
        r.v[(j+k)%8] = j+k < 8 ? f.v[k] : pm::mulp(ZETA16, f.v[k]);
    return r;
}
inline FR spectra(const F *v) {
    FR r;
    for (int i = 0; i < 8; ++i) {
        Poly p;
        for (int j = 0; j < D; ++j)
            p[j] = v[j].v[i];
        r[i] = fft(p);
    }
    return r;
}
inline void decode(const FR &r, F *v) {
    for (int i = 0; i < 8; ++i) {
        auto p = ifft(r[i]);
        for (int j = 0; j < D; ++j)
            v[j].v[i] = p[j];
    }
}
// The involution X -> X^-1 pairs slots i and 7-i. In slot i,
// X^(-j) = roots[7-i] X^(8-j) for j in 1..7.
inline Ring adjointRing(const Ring &x) {
    Ring y;
    for (int i = 0; i < 8; ++i) {
        y[i].v[0] = x[7-i].v[0];
        for (int j = 1; j < 8; ++j)
            y[i].v[j] = pm::mulp(roots[7-i], x[7-i].v[8-j]);
    }
    return y;
}
inline void mac(Ring &out, const Ring &a, const Ring &b, bool adj = false) {
    if (adj) {
        mac(out, adjointRing(a), b);
        return;
    }
    for (int i = 0; i < 8; ++i) {
        u128 sums[15]{};
        for (int j = 0; j < 8; ++j)
            for (int k = 0; k < 8; ++k)
                sums[j+k] += u128(a[i].v[j]) * b[i].v[k];
        for (int j = 0; j < 7; ++j)
            sums[j] += u128(roots[i]) * pm::reduce60(sums[8+j]);
        for (int j = 0; j < 8; ++j)
            out[i].v[j] = pm::reduce60(sums[j] + out[i].v[j]);
    }
}
inline void mac(FR &out, const Ring &x, const FR &y, bool adj = false) {
    auto a = adj ? adjointRing(x) : x;
    for (int i = 0; i < 8; ++i)
        mac(out[i], a, y[i]);
}
struct Matrix {
    int h, n;
    SharedBuf<Ring> a;
    Matrix(int rows, int cols) : h(rows), n(cols), a(size_t(h)*n) {}
    const Ring &at(int i, int j) const { return a[size_t(i)*n+j]; }
    void expand(int id) {
        Hash seed("rv64/pm60/matrix/v1");
        seed.put(id);
        seed.put(h);
        seed.put(n);
        par_for(h, [&](int row) {
            auto stream = seed;
            stream.put(row);
            SampleFp3 rng(stream);
            for (int j = 0; j < n; ++j)
                for (auto &s : a[size_t(row)*n+j])
                    s = rng.field();
        });
    }
};
struct Fold {
    SharedBuf<i32> c;
    vector<Ring> f;
    static bool unit(const Ring &r) {
        return std::none_of(r.begin(), r.end(), [](const F &s) { return s == F{}; });
    }
    Fold(int count, Hash seed) : c(count*D), f(count) {
        u8 bytes[1024];
        size_t pos = sizeof(bytes), off = 0;
        for (int i = 0; i < count; ++i)
            do {
                Poly p;
                for (int j = 0; j < D; ++j) {
                    u8 b;
                    do {
                        if (pos == sizeof(bytes)) {
                            seed.get(bytes, sizeof(bytes), off);
                            off += sizeof(bytes);
                            pos = 0;
                        }
                        b = bytes[pos++];
                    } while (b == 255);
                    c[i*D+j] = int(b%5)-2;
                    p[j] = pm::signed60(c[i*D+j]);
                }
                f[i] = fft(p);
            } while (!unit(f[i]));
    }
};
} // namespace paired
