#pragma once
// CPU reference opening. Keep each prefix binding separate and use one
// joint response over the concatenation. No cross-modulus conversions.
namespace paired::tucked {
inline thread_local int attempts = 0;
struct Opening {
    static constexpr int rank = 20, blind = 2 * rank, masks = extensionDegree * limbs;
    static constexpr u64 limit = 31000000000ULL;
    static u64 noiseVariance() { return 4 * variance() + 64; }
    struct Prefix {
        size_t offset, start;
        int length;
        Matrix key;
        Values root;
    };
    vector<Prefix> list;
    vector<i32> secret;
    size_t bound = 0, total = 0;

    void parameters(Transcript &tr) {
        tr.h.put("rv64/pm60/direct/v1");
        tr.h.put(P);
        tr.h.put(rank);
        tr.h.put(blind);
        tr.h.put(masks);
        tr.h.put(noiseVariance());
    }
    void seal(Wire &w, Transcript &tr, auto &g, size_t start, bool last) {
        require(start == bound && g.n > start && !(g.n % D) && g.n <= 768 * 1024, "PM60 prefix");
        bound = g.n;
        tr.h.put(start);
        tr.h.put(bound);
        tr.h.put(last);
        int n = int(bound - start);
        int cols = n / D + (last ? masks : 0) + blind;
        Prefix p{total, start, n, Matrix(rank, cols), Values(rank * D)};
        p.key.expand(1000 + int(list.size()));
        // The blinding component is A*s + e, with an identity error block.
        const Ring identity = fft(Poly{1});
        for (int j = 0; j < rank; ++j)
            for (int i = 0; i < rank; ++i)
                p.key.a[j*cols + cols-rank+i] = i == j ? identity : Ring{};
        total += cols * D;
        if (w.prove) {
            secret.resize(total);
            vector<i16> v(n);
            g.data.io(false, start, v.data(), n);
            std::copy(v.begin(), v.end(), secret.begin() + p.offset);
            if (last) {
                Hash seed("rv64/pm60/pads/v1");
                seed.put(os_urandom_32());
                SampleFp3 rng(seed);
                Values pads(extensionDegree * D);
                for (size_t i = 0; i < pads.size(); ++i)
                    if (i % D)
                        pads[i] = rng.limb();
                digits(secret.data() + p.offset + n, pads);
            }
            CdtGaussianSampler sampler(os_urandom_32());
            for (size_t j = total - blind * D; j < total; ++j)
                secret[j] = sampler.sample_base_sigma8();
            p.root = image(p.key, secret.data() + p.offset);
        }
        w.values(p.root);
        absorb(tr, p.root);
        list.push_back(std::move(p));
    }

    static void response(Wire &w, span<i64> z) {
        for (auto &v : z) {
            u64 zz = w.prove ? (u64(v) << 1) ^ u64(v >> 63) : 0;
            u64 hi = zz >> 31, lo = zz & ((1ULL << 31) - 1);
            if (w.prove) {
                u64 prefix = (1ULL << hi) - 1;
                w.binary(prefix, int(hi + 1));
            } else {
                u64 bit = 0;
                for (;;) {
                    w.binary(bit, 1);
                    if (!bit)
                        break;
                    require(++hi <= 28, "PM60 unary prefix");
                }
            }
            w.binary(lo, 31);
            zz = (hi << 31) | lo;
            v = i64(zz >> 1) ^ -i64(zz & 1);
        }
        w.flush();
        require(bounded(z, limit, u128(noiseVariance()) * z.size() * 5 / 4), "PM60 response norm");
    }
    static Fold challenge(const Digest &digest) {
        Hash h("rv64/pm60/unit/v1");
        h.put(digest);
        return Fold(1, h);
    }
    static void noise(span<i64> y) {
        auto seed = os_urandom_32();
        par_for(24, [&](int k) {
            Hash h("rv64/pm60/noise/v1");
            h.put(seed);
            h.put(k);
            CdtGaussianSampler sampler(h.digest());
            auto lo = y.size() * k / 24, hi = y.size() * (k + 1) / 24;
            sampler.fill_gaussian(y.data() + lo, hi - lo, level);
            for (size_t i = lo; i < hi; ++i)
                y[i] = 2 * y[i] + sampler.sample_base_sigma8();
        });
    }
    void finish(Wire &w, Transcript &tr, const Equations &equations) {
        System eq(tr);
        equations(eq);
        Matrix key(extensionDegree, total / D);
        std::fill_n(key.a.p, key.a.n, Ring{});
        for (auto &p : list) {
            par_for(ceildiv(p.length, 4096), [&](int chunk) {
                int offset = chunk * 4096;
                Weights q(std::min(4096, p.length - offset));
                eq.fill(p.start + offset, q);
                for (size_t i = 0; i < q.size(); i += D) {
                    auto a = spectra(q.data() + i);
                    for (int u = 0; u < extensionDegree; ++u)
                        key.a[u*key.n + (p.offset + offset + i)/D] = adjointRing(a[u]);
                }
            });
        }
        // Constant coefficients of the pad digits are required to vanish.
        // Randomize these linear constraints only after the final binding.
        for (int i = 0; i < masks; ++i) {
            F f = eq.rng.field() + basis(F::one(), i/limbs).times(1LL << (16*(i%limbs)));
            for (int u = 0; u < extensionDegree; ++u)
                key.a[(u+1)*key.n - blind - masks + i] = fft(Poly{component(f, u)});
        }
        Values target(extensionDegree * D);
        if (w.prove)
            target = image(key, secret.data());
        w.values(target);
        w.flush();
        for (int u = 0; u < extensionDegree; ++u)
            require(target[u*D] == component(eq.rhs, u), "PM60 terminal equation");
        tr.h.put(eq.rhs);
        absorb(tr, target);

        auto hashImages = [&](span<const i64> x, const Ring *c) {
            auto h = tr.draw("rv64/pm60/response/v1");
            auto append = [&](const Matrix &a, size_t offset, const Values &root) {
                auto value = image(a, x.data() + offset);
                if (c)
                    for (int j = 0; j < a.h; ++j) {
                        Poly t;
                        std::copy_n(root.data() + j*D, D, t.begin());
                        Ring product{};
                        mac(product, *c, fft(t));
                        auto r = ifft(product);
                        for (int k = 0; k < D; ++k)
                            value[j*D+k] = pm::subp(value[j*D+k], r[k]);
                    }
                h.bytes(value.data(), value.size() * sizeof(u64));
            };
            for (auto &p : list)
                append(p.key, p.offset, p.root);
            append(key, 0, target);
            return h.digest();
        };
        vector<i64> z(total);
        if (!w.prove) {
            Digest hash;
            w.data(hash.data(), hash.size());
            response(w, z);
            auto c = challenge(hash);
            require(hash == hashImages(z, &c.f[0]), "PM60 response digest");
            return;
        }
        vector<i64> y(total), shift(total);
        for (attempts = 1; attempts <= 128; ++attempts) {
            noise(y);
            auto hash = hashImages(y, nullptr);
            auto c = challenge(hash);
            par_for(total / D, [&](int i) {
                i64 *s = shift.data() + i*D;
                std::fill_n(s, D, 0);
                for (int j = 0; j < D; ++j)
                    for (int k = 0; k < D; ++k) {
                        i64 t = i64(c.c[j]) * secret[i*D+k];
                        s[(j+k)%D] += j+k < D ? t : -t;
                    }
            });
            if (!bounded(shift, limit, noiseVariance() / shiftRatio))
                continue;
            for (size_t i = 0; i < total; ++i)
                z[i] = y[i] + shift[i];
            CdtGaussianSampler reject(os_urandom_32());
            if (bounded(z, limit, u128(noiseVariance()) * total * 5 / 4) &&
                reject.accept_shifted(z.data(), shift.data(), total, noiseVariance())) {
                w.data(hash.data(), hash.size());
                response(w, z);
                return;
            }
        }
        throw std::runtime_error("PM60 Gaussian retry cap");
    }
};
} // namespace paired::tucked
