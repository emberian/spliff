#pragma once
#include "mul384.hpp"
#include <gmpxx.h>
#include <blst.h>

// Arithmetic trace over canonical residues. blst is the separate subgroup,
// hash-to-curve and interoperability oracle. The GMP path emits every base
// field multiplication used by the affine sum and the pairing.
namespace bls {
using Z = mpz_class;
static const Z
    p("1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaab", 16);
static thread_local Tables *trace = nullptr;
struct Capture {
    Tables *saved = trace;
    explicit Capture(Tables *dst) { trace = dst; }
    ~Capture() { trace = saved; }
};
inline void export6(u64 *out, const Z &x) {
    size_t n = mpz_size(x.get_mpz_t());
    require(n <= 6 && x >= 0, "residue width");
    if (n)
        memcpy(out, mpz_limbs_read(x.get_mpz_t()), 8 * n);
    std::fill(out + n, out + 6, 0);
}
struct F {
    Z v;
    F(unsigned x = 0) : v(x) {}
    explicit F(const blst_fp &x) {
        u64 w[6];
        blst_uint64_from_fp(w, &x);
        mpz_import(v.get_mpz_t(), 6, -1, 8, 0, 0, w);
    }
    blst_fp raw() const {
        u64 w[6];
        export6(w, v);
        blst_fp r;
        blst_fp_from_uint64(&r, w);
        return r;
    }
    bool operator==(const F &) const = default;
    F operator+(const F &y) const {
        F z;
        z.v = v + y.v;
        if (z.v >= p)
            z.v -= p;
        return z;
    }
    F operator-(const F &y) const {
        F z;
        z.v = v - y.v;
        if (z.v < 0)
            z.v += p;
        return z;
    }
    F operator-() const { return F{} - *this; }
    F operator*(const F &y) const {
        F z;
        Z product = v * y.v, q;
        mpz_fdiv_qr(q.get_mpz_t(), z.v.get_mpz_t(), product.get_mpz_t(), p.get_mpz_t());
        if (trace) {
            auto &w = trace->wide.emplace_back();
            export6(w.data(), v);
            export6(w.data() + 6, y.v);
            export6(w.data() + 12, q);
            export6(w.data() + 18, z.v);
        }
        return z;
    }
    F inverse() const {
        F z;
        require(mpz_invert(z.v.get_mpz_t(), v.get_mpz_t(), p.get_mpz_t()) && *this * z == F(1), "Fp inverse");
        return z;
    }
};
struct G1 {
    F x, y;
    bool inf = true;
    G1() = default;
    explicit G1(const blst_p1_affine &a) : x(a.x), y(a.y), inf(false) {
        require(y * y == x * x * x + F(4), "G1 equation");
    }
    G1 add(const G1 &b) const {
        if (inf)
            return b;
        if (b.inf)
            return *this;
        F s;
        if (x == b.x) {
            if (y + b.y == F(0))
                return {};
            F xx = x * x;
            s = (xx + xx + xx) * (y + y).inverse();
        } else
            s = (b.y - y) * (b.x - x).inverse();
        G1 r;
        r.inf = false;
        r.x = s * s - x - b.x;
        r.y = s * (x - r.x) - y;
        return r;
    }
    array<u64, 13> limbs() const {
        array<u64, 13> w;
        export6(w.data(), x.v);
        export6(w.data() + 6, y.v);
        w[12] = inf;
        return w;
    }
    void conditional(const G1 &b, bool include) {
        auto candidate = add(b);
        auto before = limbs(), plus = candidate.limbs();
        if (include)
            *this = std::move(candidate);
        auto after = limbs();
        for (int j = 0; j < 13; j++)
            trace->selects.push_back({before[j], plus[j], after[j], include});
    }
};
struct F2 {
    F a, b;
    F2(F x = 0, F y = 0) : a(x), b(y) {}
    explicit F2(const blst_fp2 &x) : a(x.fp[0]), b(x.fp[1]) {}
    blst_fp2 raw() const { return {{a.raw(), b.raw()}}; }
    F2 operator+(const F2 &y) const { return {a + y.a, b + y.b}; }
    F2 operator-(const F2 &y) const { return {a - y.a, b - y.b}; }
    F2 operator-() const { return {-a, -b}; }
    F2 conj() const { return {a, -b}; }
    F2 xi() const { return {a - b, a + b}; } // multiply by 1+i
    F2 operator*(const F &x) const { return {a * x, b * x}; }
    F2 operator*(const F2 &y) const {
        F ac = a * y.a, bd = b * y.b;
        return {ac - bd, (a + b) * (y.a + y.b) - ac - bd};
    }
    F2 square() const { return {(a + b) * (a - b), (a + a) * b}; }
    bool operator==(const F2 &) const = default;
};
// v^3=1+i, w^2=v.
struct F6 {
    F2 a, b, c;
    F6 operator+(const F6 &y) const { return {a + y.a, b + y.b, c + y.c}; }
    F6 operator-(const F6 &y) const { return {a - y.a, b - y.b, c - y.c}; }
    F6 operator-() const { return {-a, -b, -c}; }
    F6 timesV() const { return {c.xi(), a, b}; }
    F6 operator*(const F6 &y) const {
        F2 d = a * y.a, e = b * y.b, f = c * y.c;
        return {d + ((b + c) * (y.b + y.c) - e - f).xi(), (a + b) * (y.a + y.b) - d - e + f.xi(),
                (a + c) * (y.a + y.c) - d - f + e};
    }
    bool operator==(const F6 &) const = default;
};
struct F12 {
    F6 a, b;
    static F12 unit() { return {{F2(F(1)), {}, {}}, {}}; }
    F12 operator*(const F12 &y) const {
        F6 ac = a * y.a, bd = b * y.b;
        return {ac + bd.timesV(), (a + b) * (y.a + y.b) - ac - bd};
    }
    F12 square() const {
        F6 u = a * b;
        return {(a + b) * (a + b.timesV()) - u - u.timesV(), u + u};
    }
    F12 conj() const { return {a, -b}; }
    bool operator==(const F12 &) const = default;
    blst_fp12 raw() const {
        blst_fp12 r;
        r.fp6[0] = {{a.a.raw(), a.b.raw(), a.c.raw()}};
        r.fp6[1] = {{b.a.raw(), b.b.raw(), b.c.raw()}};
        return r;
    }
    static F12 from(const blst_fp12 &v) {
        auto six = [](const blst_fp6 &x) { return F6{F2(x.fp2[0]), F2(x.fp2[1]), F2(x.fp2[2])}; };
        return {six(v.fp6[0]), six(v.fp6[1])};
    }
    F12 inverse() const {
        // The inverse is a witness. Verify it with an entire Fp12 product.
        blst_fp12 r, v = raw();
        blst_fp12_inverse(&r, &v);
        auto inv = from(r);
        require(*this * inv == unit(), "Fp12 inverse witness");
        return inv;
    }
    F12 frobenius(int times) const {
        // w^p = w * (1+i)^((p-1)/6). Constants depend only on the field.
        static const auto factor = [] {
            Capture off(nullptr);
            F2 z{F(1)}, base{F(1), F(1)};
            for (Z k = (p - 1) / 6; k > 0; k >>= 1) {
                if (mpz_odd_p(k.get_mpz_t()))
                    z = z * base;
                base = base.square();
            }
            array<F2, 6> v;
            v[0] = F2(F(1));
            for (int i = 1; i <= 5; i++)
                v[i] = v[i - 1] * z;
            return v;
        }();
        F12 v = *this;
        while (times--)
            v = {{v.a.a.conj(), v.a.b.conj() * factor[2], v.a.c.conj() * factor[4]},
                 {v.b.a.conj() * factor[1], v.b.b.conj() * factor[3], v.b.c.conj() * factor[5]}};
        return v;
    }
    F12 raiseZ(bool half = false) const {
        u64 k = 0xd201000000010000ULL >> half;
        F12 z = *this;
        for (int i = 62 - half; i >= 0; i--) {
            z = z.square();
            if ((k >> i) & 1)
                z = z * (*this);
        }
        return z.conj();
    }
    // Same signed-x chain as blst/src/pairing.c. Ordinary tower squares
    // give the cyclotomic squares here without specialized shortcuts.
    F12 finalExponent() const {
        F12 t = conj() * inverse();
        t = t * t.frobenius(2);
        auto y0 = t.square(), y1 = y0.raiseZ(), y2 = y1.raiseZ(true);
        y1 = (y1 * t.conj()).conj() * y2;
        y2 = y1.raiseZ();
        auto y3 = y2.raiseZ() * y1.conj();
        y1 = y1.frobenius(3) * y2.frobenius(2);
        y2 = y3.raiseZ() * y0 * t;
        return (y1 * y2) * y3.frobenius(1);
    }
};
// Jacobian line formulas with the same normalization as blst so that
// even the unexponentiated two-term Miller product can be compared.
struct LineState {
    F2 x, y, z, ox, oy;
    F px, py;
    LineState(const blst_p2_affine &q, const blst_p1_affine &g, bool inverse)
        : x(q.x), y(q.y), z(F(1)), ox(x), oy(y), px(g.x), py(g.y) {
        px = -(px + px);
        py = py + py;
        if (inverse)
            py = -py;
    }
    F12 line(const F2 &a, const F2 &b, const F2 &c) const { return {{a, b * px, {}}, {{}, c * py, {}}}; }
    F12 dbl() {
        auto a = x.square(), b = y.square(), zz = z.square(), c = b.square();
        auto d = (x + b).square() - a - c;
        d = d + d;
        auto e = a + a + a, f = e.square();
        auto l = (e + x).square() - a - f - (b + b + b + b);
        x = f - d - d;
        z = (y + z).square() - b - zz;
        auto c4 = c + c + c + c;
        y = (d - x) * e - c4 - c4;
        return line(l, e * zz, z * zz);
    }
    F12 add() {
        auto zz = z.square(), h = ox * zz - x, hh = h.square(), i = hh + hh + hh + hh, j = h * i;
        auto r = oy * z * zz - y;
        r = r + r;
        auto v = x * i;
        x = r.square() - j - v - v;
        auto jy = j * y;
        y = r * (v - x) - jy - jy;
        z = (z + h).square() - zz - hh;
        auto l = r * ox - oy * z;
        return line(l + l, r, z);
    }
};
static void pairing(const blst_p1_affine &key, const blst_p2_affine &sig, const blst_p2_affine &msg) {
    auto generator = *blst_p1_affine_generator();
    LineState a(sig, generator, false), b(msg, key, true);
    F12 product = F12::unit();
    for (int i = 62; i >= 0; i--) {
        product = product.square() * a.dbl() * b.dbl();
        if ((0xd201000000010000ULL >> i) & 1)
            product = product * a.add() * b.add();
    }
    product = product.conj();
    blst_p1_affine negative = key;
    blst_fp_cneg(&negative.y, &negative.y, true);
    blst_fp12 left, right, ref, final;
    blst_miller_loop(&left, &sig, &generator);
    blst_miller_loop(&right, &msg, &negative);
    blst_fp12_mul(&ref, &left, &right);
    require(product == F12::from(ref), "blst Miller mismatch");
    auto result = product.finalExponent();
    blst_final_exp(&final, &ref);
    require(result == F12::from(final), "blst final exponent mismatch");
    require(result == F12::unit(), "optimal Ate pairing");
}
} // namespace bls
