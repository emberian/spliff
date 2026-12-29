#pragma once
// Included after Section inside namespace paired. At the outer sumcheck
// point eq splits into a per-ring weight and the SAME 64 low weights for
// every ring. Push those low weights through the adjoint once per key row.
struct Point {
    Weights lo, hi;
    FR freq;
    F value{};
    explicit Point(span<const F> r)
        : lo(build_eq_fp3(r.first(6))), hi(build_eq_fp3(r.subspan(6))), freq(spectra(lo.data())) {}
    F scale(Section s, int ring) const {
        auto p = &hi[s.off / D + ring * s.d];
        F x = p[s.d - 1];
        for (int k = s.d - 2; k >= 0; --k)
            x = x.times(65536) + p[k];
        return x;
    }
    // <b,A* y> = <A,b* y>. Parseval contributes 1/32. The stars
    // denote transpose (X -> X^-1) and A is in transform order.
    FR dual(const FR &y) const {
        FR v{};
        for (int u = 0; u < 3; ++u)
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
        // 64 products < 2^122 each fit a single unsigned 128-bit sum.
        u128 a = 0, b = 0, c = 0;
        for (int i = 0; i < 32; ++i) {
            u128 u = x[i].a, v = x[i].b;
            a += u * y[0][i].a + v * y[0][i].b;
            b += u * y[1][i].a + v * y[1][i].b;
            c += u * y[2][i].a + v * y[2][i].b;
        }
        return {fp61_reduce(a), fp61_reduce(b), fp61_reduce(c)};
    }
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
    void project(const Projection &j, Section s, span<const FR> y) {
        Weights table(j.h * 8 * 256);
        for (int k = 0; k < j.h; ++k) {
            auto m = dual(y[k]);
            F w[D];
            decode(m, w);
            for (int b = 0; b < 8; ++b) {
                auto p = &table[(k * 8 + b) * 256];
                for (int i = 1; i < 256; ++i)
                    p[i] = p[i & (i - 1)] + w[8 * b + std::countr_zero(unsigned(i))].times(32);
            }
        }
        Weights part(64);
        par_for(64, [&](int t) {
            F acc{};
            for (int i = t * j.n / 64; i < (t + 1) * j.n / 64; ++i) {
                F v{};
                for (int k = 0; k < j.h; ++k) {
                    auto [x, d] = j.raw[k * j.n + i];
                    for (int b = 0; b < 8; ++b) {
                        auto p = &table[(k * 8 + b) * 256];
                        v = v + p[u8(x >> (8 * b))] - p[u8(d >> (8 * b))];
                    }
                }
                acc = acc + scale(s, i) * v;
            }
            part[t] = acc;
        });
        for (auto v : part)
            value = value + v;
    }
    // <lo, omega_u * eta_u> = <omega_u, eta_u^* lo>.
    array<Weights, 3> dualRow(const array<FR, 3> &eta) const {
        array<Weights, 3> v;
        for (int u = 0; u < 3; ++u) {
            auto p = dual(eta[u]);
            for (auto &r : p)
                for (auto &z : r)
                    z = z.bar() * Cx{32, 0};
            v[u].resize(D);
            decode(p, v[u].data());
        }
        return v;
    }
    static F rowDot(const F *omega, const array<Weights, 3> &v) {
        F x{};
        for (int u = 0; u < 3; ++u) {
            for (int h = 0; h < 64; h += 32) {
                u128 a = 0, b = 0, c = 0;
                for (int k = h; k < h + 32; ++k) {
                    auto f = omega[k];
                    u128 t = u == 0 ? f.a : u == 1 ? f.b : f.c;
                    a += v[u][k].a * t;
                    b += v[u][k].b * t;
                    c += v[u][k].c * t;
                }
                x = x + F{fp61_reduce(a), fp61_reduce(b), fp61_reduce(c)};
            }
        }
        return x;
    }
    void row(Section z, const array<FR, 3> &eta, span<const F> weights, const Tie *tie) {
        auto v = dualRow(eta);
        if (!tie) {
            F x{};
            for (int i = 0; i < z.n / D; ++i)
                x = x + scale(z, i) * rowDot(&weights[i * D], v);
            value = value + x;
            return;
        }
        // Accumulate over gate and lane factors without expanding omega.
        int lanes = tie->lane.size();
        int nr = tie->gate.size() * lanes / D;
        int width = std::min(lanes, D), per = D / width, stride = lanes / width;
        array<array<F, 3>, 4> table{};
        // The map is Fp-linear. Evaluate it on the three basis vectors
        // once per lane slice (or per gate when four gates share a ring).
        for (int i = 0; i < per * stride; ++i)
            for (int u = 0; u < 3; ++u) {
                F block[D] = {};
                for (int k = 0; k < width; ++k)
                    block[(i % per) * width + k] = basis(tie->lane[(i % stride) * width + k], u);
                table[i][u] = rowDot(block, v);
            }
        Weights part(64);
        par_for(64, [&](int h) {
            F x{};
            for (int i = nr * h / 64; i < nr * (h + 1) / 64; ++i) {
                F sum{};
                for (int k = 0; k < per; ++k) {
                    auto &t = table[i % stride + k];
                    auto g = tie->gate[i / stride * per + k];
                    sum = sum + t[0].times(g.a) + t[1].times(g.b) + t[2].times(g.c);
                }
                x = x + scale(z, i) * sum;
            }
            part[h] = x;
        });
        for (F x : part)
            value = value + x;
    }
    void gram(Section s, span<const Pair> col, span<const F> sym, span<const F> other, F initial,
              F gamma) {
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
