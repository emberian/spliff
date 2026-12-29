#pragma once
#include "adjoint.hpp"

namespace paired {
#include "tmp/cdt.inc"
constexpr int level = 17;
constexpr u64 linfLimit = 8500000000ULL;
constexpr array<u64, 16> params = {D,         rankOuter,  rankFirst,  limbs,      level,       16,
                                   128,       192,        projections, prefix,    linfLimit,   blind,
                                   heights[0], heights[1], heights[2], heights[3]};
static_assert(std::size(heights) == 4);
inline u64 variance() { return CdtGaussianSampler::variance_for_level(level); }

struct Gaussian : CdtGaussianSampler {
    using CdtGaussianSampler::CdtGaussianSampler;
    i64 draw() {
        u128 x = next_u128();
        if (!rem_signs) {
            signs = u64(next_u128());
            rem_signs = 64;
        }
        bool negative = signs & 1;
        signs >>= 1;
        --rem_signs;
        i64 magnitude = 0;
        for (u128 cut : cuts)
            magnitude += x >= cut;
        return negative ? -magnitude : magnitude;
    }
    void fill(span<i64> z) {
        for (auto &v : z) {
            v = draw();
            for (int j = 0; j < level; ++j)
                v = 3 * v + draw();
        }
    }
};
inline bool bounded(span<const i64> x, u64 linf, u128 sq) {
    u128 norm = 0;
    for (i64 v : x) {
        u64 a = v < 0 ? 0 - u64(v) : u64(v);
        if (a > linf)
            return false;
        norm += u128(a) * a;
        if (norm > sq)
            return false;
    }
    return true;
}
inline bool terminalBounds(span<const i64> z) {
    return bounded(z, linfLimit, u128(variance()) * z.size() * 5 / 4);
}

struct Wire {
    vector<u8> buf;
    size_t pos = 0;
    void data(void *ptr, size_t n) {
        require(pos + n < wireLimit, "proof size");
        if (gpu) {
            buf.resize(pos + n);
            memcpy(buf.data() + pos, ptr, n);
        } else {
            require(pos + n <= buf.size(), "truncated proof");
            memcpy(ptr, buf.data() + pos, n);
        }
        pos += n;
    }
    void fixed(auto x) {
        auto y = x;
        data(&y, sizeof(y));
        require(x == y, "proof header");
    }
    void field(F &x) {
        data(&x, sizeof x);
        require(x.valid(), "field encoding");
    }
    void values(Values &x) {
        data(x.data(), x.size() * 8);
        for (u64 v : x)
            require(v < P, "root encoding");
    }
    void header(const Shape &s, Method a) {
        fixed(u64(0x3252504445524150ULL));
        fixed(s.dag.cone_sha256);
        fixed(u32(a));
        fixed(u32(s.K));
        fixed(u32(s.N));
        fixed(u32(s.rounds(a) + 1));
    }
    void read(const string &path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        auto n = f.tellg();
        require(n > 0 && size_t(n) < wireLimit, "invalid file size");
        buf.resize(n);
        f.seekg(0);
        require(bool(f.read((char *)buf.data(), n)) && f.peek() == EOF, "read proof");
    }
};

// All digit vectors consist of whole coefficient rings. A section represents
// cnt scalar values reassembled with coefficients 1,2^16,2^32,2^48.
struct Section {
    int off = 0, n = 0, d = limbs;
    int len() const { return n * d; }
    int ix(int j) const { return off + (j / D * d) * D + j % D; }
};
struct Layout {
    int size = 0;
    Section take(int n, int d = limbs) {
        Section f{size, rings(n) * D, d};
        size += f.len();
        return f;
    }
};
struct Root {
    int off;
    Section randomness;
    const Matrix &key;
    Values value = Values(rankOuter * D);
    Root(Keys &keys, Layout &layout, int start)
        : off(start), randomness(layout.take(blind, 1)),
          key(keys.get(rankOuter, (layout.size - start) / D)) {}
    void publish(Data &x, Wire &w) {
#ifdef SPLIFF_ENABLE_METAL
        randomDigits(x.p + randomness.off, blind);
        value = commit(key, x, off);
#else
        (void)x;
#endif
        w.values(value);
    }
};

// A random Fp3 linear combination of all equations. Coefficients are
// native p61 throughout, including Libra and the full transpose ties.
#include "contract.hpp"
struct System {
    Point *point;
    Weights q;
    F rhs{};
    SampleFp3 rng;
    System(int n, const Transcript &tr, Point *p = nullptr)
        : point(p), q(p ? 0 : n), rng(tr.draw("spliff/paired/equations/v2")) {}
    Weights random(int n) {
        Weights y(n);
        for (auto &v : y)
            v = rng.field();
        return y;
    }
    void add(Section s, int j, F a) {
        if (point) {
            point->value = point->value + a * point->lo[j % D] * point->scale(s, j / D);
            return;
        }
        int k = s.ix(j);
        for (int l = 0; l < s.d; ++l) {
            q[k] = q[k] + a;
            k += D;
            a = a.times(65536);
        }
    }
    void ext(Section s, int j, F a) {
        for (int u = 0; u < 3; ++u)
            add(s, 3 * j + u, basis(a, u));
    }
    void root(const Root &r) {
        auto &key = r.key;
        auto y = random(key.h * D);
        vector<FR> yt(key.h);
        DotFp3 t;
        for (int k = 0; k < key.h; ++k)
            yt[k] = spectra(y.data() + k * D);
        for (int i = 0; i < key.h * D; ++i)
            t.add(y[i], r.value[i]);
        rhs = rhs + t.sum();
        if (point)
            return point->key(key, {r.off, key.n * D, 1}, yt);
        par_for(key.n, [&](int i) {
            FR z{};
            for (int k = 0; k < key.h; ++k)
                mac(z, key.at(k, i), yt[k], true);
            decode(z, &q[r.off + i * D]);
        });
    }
};
inline Weights zeroMaskWeights(span<const F> r) {
    F half = F::from((P + 1) / 2);
    Weights w;
    for (F a : r) {
        w.push_back(a - half);
        w.push_back(a * a - half);
    }
    return w;
}
inline void storeExt(Data &dst, Section s, span<const F> v) {
#ifdef SPLIFF_ENABLE_METAL
    Values a(s.n);
    require(v.size_bytes() <= a.size() * 8, "extension capacity");
    memcpy(a.data(), v.data(), v.size_bytes());
    digits(dst, s.off, a);
#else
    (void)dst;
    (void)s;
    (void)v;
#endif
}
inline void storeMask(Data &dst, Section s, LibraMaskFp3 &mask, int dim, bool zero, Pair pads = {}) {
    if (!gpu)
        return;
    mask = LibraMaskFp3(dim, os_urandom_32());
    normalize(mask);
    Weights v;
    if (!zero)
        v = {pads.x, pads.y, mask.coeffs[0][0]};
    for (auto &c : mask.coeffs) {
        if (zero)
            c[0] = (F{} - c[1] - c[2]).times((P + 1) / 2);
        v.push_back(c[1]);
        v.push_back(c[2]);
    }
    storeExt(dst, s, v);
}
inline void absorb(Transcript &tr, const Values &v) { tr.h.bytes(v.data(), v.size() * 8); }
inline void readRounds(Messages &sc, Wire &w, int d) {
    for (int i = 0; i < d; ++i) {
        Round r{};
        w.field(r.at0);
        w.field(r.leading);
        r.at1 = sc.claim - r.at0;
        sc.rounds.push_back(r);
        sc.submit({});
    }
}
inline void writeRounds(Messages &sc, Wire &w) {
    for (auto &r : sc.rounds) {
        w.field(r.at0);
        w.field(r.leading);
    }
}
} // namespace paired
