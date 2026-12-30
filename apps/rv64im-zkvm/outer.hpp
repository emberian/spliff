#pragma once
// Shared split opening and adjoint checks. The CPU PM60 specialization
// uses degree-eight slots, the original backend uses quadratic slots.
#include "../../prover/apple-metal/ring.hpp"
#include "profile.hpp"
#include <functional>
#include <map>
#include <fcntl.h>
#include <climits>
#ifdef __AVX512IFMA__
#include <immintrin.h>
#endif

namespace paired {
constexpr int extensionDegree = sizeof(F) / sizeof(u64);
constexpr int slotCount = std::tuple_size_v<Ring>;
inline u64 component(const F &x, int j) {
    return std::bit_cast<array<u64, extensionDegree>>(x)[j];
}
inline F linearComponents(const F *table, const F &a) {
    F sum{};
    for (int i = 0; i < extensionDegree; ++i)
        sum = sum + table[i].times(component(a, i));
    return sum;
}
#ifdef RV_PM60
inline u64 signedField(i128 x) { return pm::signed60(x); }
#else
inline u64 signedField(i128 x) { return fp61_from_signed(x); }
inline Ring adjointRing(Ring x) {
    for (auto &z : x)
        z = z.bar();
    return x;
}
#endif
// Experimental parameters. See the binding and integer-lift caveats in README.md.
// The height schedule is part of the wire format. Shared callers keep
// the six-hop schedule unless the compact RV run format is selected.
constexpr int maxVariables = 32;
#ifdef RV_RUNS
// Intermediate images stay private. Short and long layouts have
// distinct transcript domains and a common rank-20 block key.
constexpr int splitHeights[] = {2 * H, H};
constexpr int longHeights[] = {2 * H, H, H};
constexpr int splitRank = 20, splitBlind = 36 * D;
constexpr int blockRank = 20;
constexpr int shiftRatio = 144;
constexpr size_t maxWire = 4 * 1024 * 1024;
#elif defined(SPLIFF_WIDE_KEYS)
constexpr int splitHeights[] = {H, H, H / 2, H / 2, H / 2, H / 4};
constexpr int shiftRatio = 144;
constexpr int splitRank = 18, splitBlind = 46 * D, blockRank = 20;
constexpr size_t maxWire = 512000;
#else
constexpr int splitHeights[] = {H, H, H / 2, H / 4, H / 8, H / 16};
constexpr int shiftRatio = 400;
constexpr int splitRank = 4, splitBlind = 18 * D, blockRank = 7;
constexpr size_t maxWire = 120000;
#endif
constexpr int depth = std::size(splitHeights);
static_assert(shiftRatio >= 144);
#ifdef RV_RUNS
// Each hop has a different, fixed public key. Verification workers own
// disjoint slots. Nothing derived from guest data or coins is cached.
#if defined(CAP_EMBEDDED) && !defined(__APPLE__)
extern "C" const Ring p61_rows[];
static_assert(blockRank == 20 && splitRank == 20 && depth == 2 && H / D == 1024);
#endif
inline const Matrix &publicMatrix(int id,int h,int n) {
    static std::array<std::unique_ptr<Matrix>,depth+2> cache;
    auto &a=cache.at(id==128?depth+1:id-256);
    if(!a){
#if defined(CAP_EMBEDDED) && !defined(__APPLE__)
        require(h == 20 && n == (id == 256 ? 2048 : 1024) &&
                (id == 128 || id == 256 || id == 257 || id == 258), "embedded key layout");
        a = std::make_unique<Matrix>(h, n, false);
        a->embedded = p61_rows + (id == 128 ? 0 : id == 256 ? 1 : id == 257 ? 3 : 4) * 20 * 1024;
#else
        a=std::make_unique<Matrix>(h,n);
        a->expand(id);
#endif
    }
    require(a->h==h&&a->n==n,"public matrix shape");
    return *a;
}
#endif
constexpr int level = 17;
constexpr u64 linfLimit = 8500000000ULL;
inline u64 variance() {
    return CdtGaussianSampler::variance_for_level(level);
}
inline bool bounded(span<const i64> x, u64 linf, u128 sq) {
    u128 norm = 0;
    for (i64 v : x) {
        u64 a = v < 0 ? 0 - u64(v) : u64(v);
        if (a > linf || (norm += u128(a) * a) > sq)
            return false;
    }
    return true;
}
inline bool terminalBounds(span<const i64> z) {
    return bounded(z, linfLimit, u128(variance()) * z.size() * 5 / 4);
}
struct Wire {
    bool prove;
    bool consistent = true;
    vector<u8> buf;
    size_t pos = 0;
    explicit Wire(bool p) : prove(p) {}
    void data(void *ptr, size_t n) {
        require(n < maxWire - pos, "proof size");
        if (prove) {
            buf.resize(pos + n);
            memcpy(buf.data() + pos, ptr, n);
        } else {
            require(pos + n <= buf.size(), "truncated proof");
            memcpy(ptr, buf.data() + pos, n);
        }
        pos += n;
    }
#ifdef RV_RUNS
    // Canonical bitstream. Finish a partial byte before the raw challenge.
    u64 pending = 0;
    int bits = 0;
    void binary(u64 &v, int width) {
        if (prove) {
            require(!(v >> width), "wire integer width");
            u128 a = (u128(v) << bits) | pending;
            bits += width;
            size_t bytes = bits / 8;
            data(&a, bytes);
            pending = a >> (8 * bytes);
            bits %= 8;
        } else {
            int bytes = std::max(0, (width - bits + 7) / 8);
            u128 a = 0;
            data(&a, bytes);
            a = (a << bits) | pending;
            v = u64(a) & ((1ull << width) - 1);
            bits += bytes * 8 - width;
            pending = a >> width;
        }
    }
    void flush() {
        if (prove && bits)
            data(&pending, 1);
        if (!prove)
            require(!pending, "wire padding");
        bits = 0;
        pending = 0;
    }
    void field(F &x) {
#ifdef RV_PM60
        for (auto &v : x.v)
            binary(v, 60);
#else
        binary(x.a, 61);
        binary(x.b, 61);
        binary(x.c, 61);
#endif
        require(x.valid(), "field encoding");
    }
    void values(Values &x) {
        for (auto &v : x) {
            binary(v, std::bit_width(P));
            require(v < P, "root encoding");
        }
    }
#else
    void field(F &x) {
        data(&x, sizeof x);
        require(x.valid(), "field encoding");
    }
    void values(Values &x) {
        data(x.data(), x.size() * 8);
        for (u64 v : x)
            require(v < P, "root encoding");
    }
#endif
};
inline void absorb(Transcript &tr, const Values &v) {
    tr.h.bytes(v.data(), v.size() * 8);
}
inline void randomDigits(i32 *x, int n) {
    Hash h("spliff/outer/blinding/v1");
    h.put(os_urandom_32());
    vector<i16> v(n);
    h.get(v.data(), n * 2);
    std::copy(v.begin(), v.end(), x);
}
inline void digits(i32 *dst, span<const u64> values, int planes = limbs) {
    for (size_t i = 0; i < values.size(); ++i) {
        i64 v = i64(values[i]);
        for (int l = 0; l < planes; ++l) {
            auto x = i16(v);
            dst[(i / D * planes + l) * D + i % D] = x;
            v = (v - x) / 65536;
        }
        require(!v, "digit overflow");
    }
}
inline void digits(Data &dst, int off, span<const u64> values) {
    digits(dst.p + off, values);
}
inline Values image(const Matrix &a, const auto *x) {
    vector<Ring> partial(a.h * 16);
    par_for(16, [&](int t) {
        for (int i = a.n * t / 16; i < a.n * (t + 1) / 16; ++i) {
            Poly v;
            for (int k = 0; k < D; ++k)
                v[k] = signedField(x[i * D + k]);
            auto r = fft(v);
            for (int j = 0; j < a.h; ++j)
                mac(partial[t * a.h + j], a.at(j, i), r);
        }
    });
    Values out(a.h * D);
    for (int j = 0; j < a.h; ++j) {
        auto &p = partial[j];
        for (int t = 1; t < 16; ++t)
            for (int k = 0; k < slotCount; ++k)
                p[k] = p[k] + partial[t * a.h + j][k];
        auto y = ifft(p);
        std::copy(y.begin(), y.end(), out.begin() + j * D);
    }
    return out;
}
inline Values commit(const Matrix &a, const auto &x, int off = 0, int count = 1) {
    Values out;
    for (int i = 0; i < count; ++i) {
        auto y = image(a, x.p + off + i * a.n * D);
        out.insert(out.end(), y.begin(), y.end());
    }
    return out;
}
struct Section {
    size_t off;
    int n, d;
    size_t len() const { return size_t(n) * d; }
    Section sub(int first, int count) const {
        require(first % D == 0 && first >= 0 && first + count <= n, "section range");
        return {off + size_t(first) * d, count, d};
    }
};
// Split above the row index as well as below it. Neither factor has
// more than 2^16 elements for any supported dimension.
struct Point {
    Weights lo, mid, high;
    FR freq;
    F value{}, slope{};
    array<Weights, 2> planes;
    explicit Point(span<const F> r)
        : lo(build_eq_fp3(r.first(6))), mid(build_eq_fp3(r.subspan(6, std::min<size_t>(r.size() - 6, 10)))),
          high(build_eq_fp3(r.subspan(std::min<size_t>(16, r.size())))), freq(spectra(lo.data())) {
        for (int j = 0; j < 2; ++j) {
            auto &v = planes[j];
            v.resize(mid.size());
            int d = 2 << j;
            for (int i = 0; i + d <= int(mid.size()); i += d) {
                F x{};
                for (int k = d - 1; k >= 0; --k)
                    x = x.times(65536) + mid[i + k];
                v[i] = x;
            }
        }
    }
    F scale(Section s, int ring) const {
        size_t i = s.off / D + size_t(ring) * s.d;
        if (s.d == 1)
            return mid[i % 1024] * high[i / 1024];
        if ((s.d == 2 || s.d == 4) && !(i & (s.d - 1)))
            return planes[s.d / 2 - 1][i % 1024] * high[i / 1024];
        F x{};
        for (int k = s.d - 1; k >= 0; --k)
            x = x.times(65536) + mid[(i + k) % 1024] * high[(i + k) / 1024];
        return x;
    }
#ifdef __AVX512IFMA__
    // For x=x0+2^52*x1 and y=y0+2^52*y1 the three accumulators
    // collect the low, middle and high digits of x*y. Even across
    // 64 products, their sums fit in 58, 60 and 25 bits. The full
    // unreduced sum is strictly less than 64*2^122 = 2^128.
    static u128 packedDot(const Ring &x, const Ring &y) {
        static_assert(sizeof(Ring) == D * sizeof(u64));
        auto lo = _mm512_setzero_si512(), mid = lo, high = lo;
        for (int i = 0; i < 8; ++i) {
#ifdef RV_PM60
            int j = 7 - i;
#else
            int j = i;
#endif
            auto a = _mm512_loadu_si512(reinterpret_cast<const u8 *>(x.data()) + 64*i);
            auto b = _mm512_loadu_si512(reinterpret_cast<const u8 *>(y.data()) + 64*j);
            auto ah = _mm512_srli_epi64(a, 52), bh = _mm512_srli_epi64(b, 52);
            lo = _mm512_madd52lo_epu64(lo, a, b);
            mid = _mm512_madd52hi_epu64(mid, a, b);
            mid = _mm512_madd52lo_epu64(mid, ah, b);
            mid = _mm512_madd52lo_epu64(mid, a, bh);
            high = _mm512_madd52hi_epu64(high, ah, b);
            high = _mm512_madd52hi_epu64(high, a, bh);
            high = _mm512_madd52lo_epu64(high, ah, bh);
        }
        return u64(_mm512_reduce_add_epi64(lo)) + (u128(_mm512_reduce_add_epi64(mid)) << 52) +
               (u128(_mm512_reduce_add_epi64(high)) << 104);
    }
#endif
#ifdef RV_PM60
    FR dual(const FR &y) const {
        FR v{};
        for (int u = 0; u < extensionDegree; ++u)
            for (int l = 0; l < extensionDegree; ++l) {
                Ring t{};
                mac(t, freq[u], y[l], true);
                auto &out = v[(u + l) % extensionDegree];
                for (int i = 0; i < slotCount; ++i)
                    out[i] = out[i] + (u + l >= extensionDegree ? t[i].times(ZETA16) : t[i]);
            }
        return v;
    }
    // Sum the constant terms over reciprocal slots. The high seven
    // within-slot products cancel the inverse-root scale of the adjoint.
    static F dot(const Ring &x, const FR &y) {
        F result;
        for (int u = 0; u < extensionDegree; ++u) {
#ifdef __AVX512IFMA__
            auto total = packedDot(x, y[u]);
#else
            u128 total = 0;
            for (int i = 0; i < slotCount; ++i)
                for (int j = 0; j < 8; ++j)
                    total += u128(x[i].v[j]) * y[u][7-i].v[j];
#endif
            result.v[u] = pm::mulp(pm::reduce60(total), P - (P - 1) / 8);
        }
        return result;
    }
#else
    // <b,A* y> = <A,b* y>. Parseval contributes 1/32. The stars
    // denote transpose (X -> X^-1) and A is in transform order.
    FR dual(const FR &y) const {
        FR v{};
        for (int u = 0; u < extensionDegree; ++u)
            for (int l = 0; l < 3; ++l) {
                int a = u + l;
                for (int k = 0; k < 32; ++k) {
                    Cx z = freq[u][k].bar() * y[l][k];
                    z = z * Cx{(a >= 3 ? 5ULL : 1ULL) << 56, 0};
                    v[a % 3][k] = v[a % 3][k] + z;
                }
            }
        return v;
    }
    static F dot(const Ring &x, const FR &y) {
#ifdef __AVX512IFMA__
        return {fp61_reduce(packedDot(x, y[0])), fp61_reduce(packedDot(x, y[1])),
                fp61_reduce(packedDot(x, y[2]))};
#else
        // 64 products < 2^122 each fit a single unsigned 128-bit sum.
        u128 a = 0, b = 0, c = 0;
        for (int i = 0; i < 32; ++i) {
            u128 u = x[i].a, v = x[i].b;
            a += u * y[0][i].a + v * y[0][i].b;
            b += u * y[1][i].a + v * y[1][i].b;
            c += u * y[2][i].a + v * y[2][i].b;
        }
        return {fp61_reduce(a), fp61_reduce(b), fp61_reduce(c)};
#endif
    }
#endif
    void key(const Matrix &a, Section s, span<const FR> y) {
        vector<FR> trans(a.h);
        for (int k = 0; k < a.h; ++k)
            trans[k] = dual(y[k]);
        int chunks = std::min(128, ceildiv(a.n, 64));
        Weights parts(chunks);
        par_for(chunks, [&](int t) {
            F acc{};
            for (int i = t * a.n / chunks; i < (t + 1) * a.n / chunks; ++i) {
                F v{};
                for (int k = 0; k < a.h; ++k)
                    v = v + dot(a.at(k, i), trans[k]);
                acc = acc + scale(s, i) * v;
            }
            parts[t] = acc;
        });
        for (auto v : parts)
            value = value + v;
    }
    // <lo, omega_u * eta_u> = <omega_u, eta_u^* lo>.
    array<Weights, extensionDegree> dualRow(const array<FR, extensionDegree> &eta) const {
        array<Weights, extensionDegree> v;
        for (int u = 0; u < extensionDegree; ++u) {
            auto p = dual(eta[u]);
            for (auto &r : p)
#ifdef RV_PM60
                r = adjointRing(r);
#else
                for (auto &z : r)
                    z = z.bar() * Cx{32, 0};
#endif
            v[u].resize(D);
            decode(p, v[u].data());
        }
        return v;
    }
    static F rowDot(const F *omega, const array<Weights, extensionDegree> &v, int first = 0, int end = D) {
        F x{};
        for (int u = 0; u < extensionDegree; ++u) {
#ifdef RV_PM60
            for (int k = first; k < end; ++k)
                x = x + v[u][k].times(omega[k].v[u]);
#else
            for (int h = first; h < end; h += 32) {
                u128 a = 0, b = 0, c = 0;
                for (int k = h; k < std::min(h + 32, end); ++k) {
                    auto f = omega[k];
                    u128 t = u == 0 ? f.a : u == 1 ? f.b : f.c;
                    a += v[u][k].a * t;
                    b += v[u][k].b * t;
                    c += v[u][k].c * t;
                }
                x = x + F{fp61_reduce(a), fp61_reduce(b), fp61_reduce(c)};
            }
#endif
        }
        return x;
    }
    void gram(Section s, span<const Pair> col, span<const F> sym, span<const F> other, F initial, F gamma) {
        int n = col.size();
        Weights d(n / D), u(n / D), v(n / D);
        for (int j = 0; j < n; ++j) {
            d[j / D] = d[j / D] + lo[j % D] * col[j].y;
            u[j / D] = u[j / D] + lo[j % D] * sym[j];
            v[j / D] = v[j / D] + lo[j % D] * other[j];
        }
        for (int j = 0; j < n; ++j) {
            F a = initial * col[j].x;
            for (int k = 0; k < n / D; ++k) {
                F t = a * d[k] + sym[j] * v[k] - other[j] * u[k];
                if (j / D == k)
                    t = t - a * gamma * lo[j % D];
                value = value + t * scale(s, j * (n / D) + k);
            }
        }
    }
};
// A form has two interpretations. The prover fills a window of q, the
// verifier contracts each term directly against the equality tensor.
struct System {
    Point *point = nullptr;
    SampleFp3 rng;
    Weights q;
    F rhs{};
    // Every expanded term is a base plane over one section. Digit k of
    // a ring repeats that plane scaled by 65536^k.
    using RingFill = std::function<void(int, F *)>;
    struct Layer {
        Section s;
        vector<RingFill> rings;
        std::map<int, F> points;
    };
    vector<Layer> layers;
    Layer &layer(Section s) {
        for (auto &l : layers)
            if (l.s.off == s.off && l.s.n == s.n && l.s.d == s.d)
                return l;
        return layers.emplace_back(Layer{s, {}, {}});
    }
    static void base(const Layer &l, int ring, F *v) {
        std::fill_n(v, D, F{});
        for (auto &f : l.rings) {
            F t[D]{};
            f(ring, t);
            for (int i = 0; i < D; ++i)
                v[i] = v[i] + t[i];
        }
        for (auto p = l.points.lower_bound(ring * D); p != l.points.end() && p->first < (ring + 1) * D; ++p)
            v[p->first % D] = v[p->first % D] + p->second;
    }
#if defined(RV_METAL_PROVER) || defined(RV_CPU_ONLY)
    // Repeated image weights separate into a within-block row and a
    // block scalar. Only the row is materialized for the first six rounds.
    Weights blockWeights;
    u32 firstStride = 0, secondStride = 0;
    size_t omitted() const {
        return blockWeights.empty() ? 0 : (blockWeights.size() - 1) * (firstStride + secondStride);
    }
#endif
#ifdef RV_METAL_PROVER
    // These sections have a single writer. Other sections (in particular
    // Z, which combines multiple adjoints) use the additive CPU fill.
    struct DeviceTerm {
        Section s;
        std::function<void(Buf)> fill;
    };
    bool deviceLinear = false;
    Section local(Section s) const {
        require(s.off >= omitted(), "device section overlaps repeated images");
        s.off -= omitted();
        return s;
    }
    // Key adjoints that share the witness fold. Each adds a base plane.
    std::shared_ptr<vector<std::function<void(::Batch &, Buf, u32)>>> foldedKeys;
    vector<DeviceTerm> deviceTerms;
    vector<std::function<void(Buf)>> deviceAdds;
#endif
    explicit System(const Transcript &tr, Point *p = nullptr)
        : point(p), rng(tr.draw("spliff/outer/equations/v1")) {}
    Weights random(int n) {
        Weights v(n);
        for (auto &x : v)
            x = rng.field();
        return v;
    }
    void fill(size_t start, span<F> out) const {
        std::fill(out.begin(), out.end(), F{});
        size_t l = start, r = start + out.size();
        for (auto &layer : layers) {
            auto s = layer.s;
            auto lo = std::max(l, s.off), hi = std::min(r, s.off + s.len());
            if (lo >= hi)
                continue;
            for (size_t j = (lo - s.off) / (s.d * D); j < (hi - s.off + D * s.d - 1) / (s.d * D); ++j) {
                F v[D];
                base(layer, int(j), v);
                for (int k = 0; k < s.d; ++k) {
                    size_t b = s.off + (j * s.d + k) * D;
                    if (b >= lo && b < hi)
                        for (int i = 0; i < D; ++i)
                            out[b - l + i] = out[b - l + i] + v[i];
                    if (k + 1 < s.d)
                        for (auto &x : v)
                            x = x.times(65536);
                }
            }
        }
    }
    void add(Section s, int j, F x) {
        if (point) {
            point->value = point->value + x * point->lo[j % D] * point->scale(s, j / D);
        } else {
            auto &v = layer(s).points[j];
            v = v + x;
        }
    }
    void ext(Section s, int j, F x) {
        for (int u = 0; u < extensionDegree; ++u)
            add(s, extensionDegree * j + u, basis(x, u));
    }
    // fillRing supplies the coefficients before base-65536 expansion.
    void ringsOf(Section s, auto fillRing) {
        require(!point, "expanded verifier");
        layer(s).rings.emplace_back(fillRing);
    }
    void table(Section s, Weights w) {
        require(w.size() == size_t(s.n), "weights length");
        if (point) {
            F sum{};
            for (int i = 0; i < s.n; i += D) {
                F v{};
                for (int j = 0; j < D; ++j)
                    v = v + point->lo[j] * w[i + j];
                sum = sum + v * point->scale(s, i / D);
            }
            point->value = point->value + sum;
        } else
            ringsOf(s, [w = std::move(w)](int i, F *v) { std::copy_n(w.data() + i * D, D, v); });
    }
    void key(Section s, const Matrix &a, span<const FR> y) {
        if (point)
            return point->key(a, s, y);
        Weights w(s.n);
        par_for(a.n, [&](int i) {
            FR v{};
            for (int k = 0; k < a.h; ++k)
                mac(v, a.at(k, i), y[k], true);
            decode(v, w.data() + i * D);
        });
        table(s, std::move(w));
    }
};
using Equations = std::function<void(System &)>;
} // namespace paired
