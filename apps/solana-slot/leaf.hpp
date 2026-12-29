#pragma once
#include "kernels.hpp"
struct Claim {
    array<i64, T> lin{};
    array<i64, T * T> gram{};
    Claim(const u32 *g, const Alpha &a, int n) {
        i64 ga[K][T] = {};
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < K; j++) {
                require(g[i * K + j] == g[j * K + i] && g[i * K + j] <= u32(n), "V2 Gram symmetry/range");
                for (int k = 0; k < T; k++)
                    ga[i][k] += i64(g[i * K + j]) * a[j * T + k];
            }
            for (int j = 0; j < T; j++) {
                lin[j] += i64(g[i * K + i]) * a[i * T + j];
                for (int k = 0; k < T; k++)
                    gram[j * T + k] += ga[i][k] * a[i * T + j];
            }
        }
    }
};
struct Vec {
    int v[T];
};
static Vec sigma(const Alpha &a) {
    Vec z{};
    for (int i = 0; i < K * T; i++)
        z.v[i % T] += a[i];
    return z;
}
// Per-opening affine evaluation with constants lifted to sigma.
static void evaluate(const Shape &s, int i, const i16 *z, Vec sig, Vec *buf) {
    buf[0] = {};
    buf[1] = sig;
    const auto &c = s.c;
    for (size_t j = 2; j < c.nodes.size(); j++) {
        auto p = c.nodes[j];
        auto t = buf[j].v;
        if (p.w >= 0) {
            auto src = z + ((i / 64 * c.w + p.w) * 64 + i % 64) * T;
            for (int k = 0; k < T; k++)
                t[k] = src[k];
        } else if (p.op == Circuit::Plus) {
            for (int k = 0; k < T; k++)
                t[k] = buf[p.x].v[k] + buf[p.y].v[k];
        } else
            for (int k = 0; k < T; k++)
                t[k] = buf[p.x].v[k] - buf[p.y].v[k];
    }
}
static void exact(const Slab &all, const Alpha &a, const i16 *opening, const Claim &target) {
    array<i64, T> l{};
    array<i64, T * T> g{};
    for (auto &s : all.shapes) {
        const i16 *z = opening + size_t(s.woff) * T;
        struct Part {
            i64 lin[T] = {};
            i64 gram[T * T] = {};
            bool bad = false;
        };
        Vec sig = sigma(a);
        int v = s.c.cone.size();
        int tile = std::max(1, 65536 / v);
        vector<Part> parts((s.h + tile - 1) / tile);
        par(parts.size(), [&](int p) {
            int len = std::min(tile, s.h - tile * p);
            auto &res = parts[p];
            vector<Vec> buf(s.c.nodes.size());
            vector<double> x(len * v * T);
            double g[T * T];
            size_t j = 0;
            for (int i = 0; i < len; i++) {
                evaluate(s, p * tile + i, z, sig, buf.data());
                for (int id : s.c.cone)
                    for (int k = 0; k < T; k++) {
                        int value = buf[id].v[k];
                        res.bad |= value < -32512 || value > 32512;
                        res.lin[k] += value;
                        x[j++] = value;
                    }
            }
            if (res.bad)
                return;
            // At most 65536 terms, |term|<=32512^2. All partial sums fit 46 bits.
            cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, T, T, len * v, 1, x.data(), T, x.data(), T,
                        0, g, T);
            for (int j = 0; j < T * T; j++)
                res.gram[j] = i64(g[j]);
        });

        for (auto &p : parts) {
            require(!p.bad, "affine range");
            for (int j = 0; j < T; j++)
                l[j] += p.lin[j];
            for (int j = 0; j < T * T; j++)
                g[j] += p.gram[j];
        }
    }
    require(l == target.lin, "V6 affine linear term");
    require(g == target.gram, "V7 exact Gram");
}
struct Wide {
    i128 a = 0, b = 0, c = 0;
    void add(E e, i64 n) {
        a += i128(e.a) * n;
        b += i128(e.b) * n;
        c += i128(e.c) * n;
    }
    static u64 reduce(i128 x) { return x < 0 ? subq(0, red(-x)) : red(x); }
    E finish() const { return {reduce(a), reduce(b), reduce(c)}; }
};
struct Pair {
    E l, r;
    Pair operator+(Pair b) const { return {l + b.l, r + b.r}; }
    Pair operator-(Pair b) const { return {l - b.l, r - b.r}; }
    Pair scale(E e) const { return {l * e, r * e}; }
    E product() const { return l * r; }
    bool operator==(const Pair &) const = default;
};
struct Round {
    E p0, p1, quad;
    bool valid() const { return p0.valid() && p1.valid() && quad.valid(); }
    E at(E x) const { return p0 + x * (p1 - p0 + (x - one) * quad); }
};
struct Mix {
    E a[T], b[T];
    explicit Mix(Hash h) {
        Coins c(h, "two-sided");
        for (int i = 0; i < T; i++)
            a[i] = c.next(), b[i] = c.next();
    }
    E start(const Claim &g) const {
        E y{};
        for (int j = 0; j < T; j++)
            for (int k = 0; k < T; k++)
                y = y + (a[j] * b[k]).signedTimes(g.gram[j * T + k]);
        return y;
    }
    template <class I> Pair dot(const I *z) const {
        Wide x, y;
        for (int j = 0; j < T; j++) {
            x.add(a[j], z[j]);
            y.add(b[j], z[j]);
        }
        return {x.finish(), y.finish()};
    }
};
static int padded(int x) {
    return std::bit_ceil(unsigned(x));
}
static E challenge(Hash &h, Round p) {
    h.bytes("quadratic", 10);
    h.put(p);
    return Coins(h, "r").next();
}
static vector<E> equality(const vector<E> &r, int start, int n) {
    vector<E> v(1, one);
    while (int(v.size()) < n) {
        E x = r.at(start++);
        int m = v.size();
        v.resize(2 * m);
        for (int i = 0; i < m; i++) {
            v[m + i] = v[i] * x;
            v[i] = v[i] - v[m + i];
        }
    }
    return v;
}
// Layout [concatenated (block,wire)][64 lanes]. The first six
// challenges are common to all adjoints. There is no per-table cube.
struct Block {
    const Shape *s;
    int index;
};
static Pair transposeTie(const Slab &all, const Alpha &a, const i16 *z, const Mix &mix, const vector<E> &r) {
    auto lane = equality(r, 0, 64), top = equality(r, 6, all.n / 64);
    // Combine equality weights and mixers just once. 1152 signed terms
    // per wire, 21-bit digits, < 2^47 even for arbitrary int16 openings.
    constexpr int width = 64 * T;
    vector<double> factor(width * 18);
    for (int i = 0; i < width; i++) {
        E x = lane[i / T] * mix.a[i % T], y = lane[i / T] * mix.b[i % T];
        u64 v[] = {x.a, x.b, x.c, y.a, y.b, y.c};
        for (int j = 0; j < 6; j++)
            for (int d = 0; d < 3; d++)
                factor[i * 18 + j * 3 + d] = (v[j] >> (21 * d)) & 0x1fffff;
    }
    auto from = [](double *p) {
        i128 acc = i128(q61) << 26;
        for (int j = 0; j < 3; j++)
            acc += i128(i64(p[j])) * (i128(1) << (21 * j));
        return red(u128(acc));
    };
    vector<Block> blocks;
    for (auto &s : all.shapes)
        for (int b = 0; b < s.h / 64; b++)
            blocks.push_back({&s, b});
    vector<Pair> part(blocks.size());
    Pair constant = mix.dot(sigma(a).v);
    par(blocks.size(), [&](int k) {
        auto [sp, b] = blocks[k];
        auto &s = *sp;
        auto &c = s.c;
        auto v = top.data() + s.voff / 64 + b * c.cone.size();
        vector<E> grad(c.nodes.size());
        for (size_t i = 0; i < c.cone.size(); i++)
            grad[c.cone[i]] = grad[c.cone[i]] + v[i];
        vector<E> wt(c.w);
        for (int i = int(c.nodes.size()) - 1; i >= 2; i--) {
            auto n = c.nodes[i];
            E e = grad[i];
            if (n.w >= 0) {
                wt[n.w] = e;
            } else {
                grad[n.x] = grad[n.x] + e;
                grad[n.y] = n.op == Circuit::Plus ? grad[n.y] + e : grad[n.y] - e;
            }
        }
        Pair acc{};
        constexpr int batch = 32;
        thread_local vector<double> data(batch * width);
        double dst[batch * 18];
        E idx[batch];
        int len = 0;
        auto flush = [&] {
            if (!len)
                return;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, len, 18, width, 1, data.data(), width,
                        factor.data(), 18, 0, dst, 18);
            for (int i = 0; i < len; i++) {
                auto d = dst + i * 18;
                Pair y{{from(d), from(d + 3), from(d + 6)}, {from(d + 9), from(d + 12), from(d + 15)}};
                acc = acc + y.scale(idx[i]);
            }
            len = 0;
        };
        for (int j = 0; j < c.w; j++) {
            auto x = z + (s.woff + (b * c.w + j) * 64) * T;
            uint16x8_t nz = {};
            for (int i = 0; i < width; i += 8)
                nz |= vld1q_u16((const u16 *)x + i);
            if (!vmaxvq_u16(nz))
                continue;
            auto row = data.data() + len * width;
            for (int i = 0; i < width; i++)
                row[i] = x[i];
            idx[len++] = wt[j];
            if (len == batch)
                flush();
        }
        flush();
        part[k] = acc + constant.scale(grad[1]);
    });
    Pair total{};
    for (auto v : part)
        total = total + v;
    return total;
}
// Compress the eight radix equations at zeta, then fold by exactly the
// same alpha as W. The coefficient d_k is public, so only the carry terms
// need a linear opening. Also check each coefficient separately over Z.
static E limbTie(const Slab &all, const Tables &t, const Alpha &a, const i16 *z, Hash h, bool check) {
    Coins coins(h, "muldiv/radix16/v1");
    E zeta = coins.next(), rho = coins.next(), factor = one, total{};
    for (auto &s : all.shapes)
        if (s.tag == MulDiv64) {
            auto &rows = t.rows[MulDiv64];
            vector<E> result(s.h);
            vector<int> bad(s.h);
            par(s.h, [&](int i) {
                i64 coeff[8][T] = {};
                for (int col = 0; col < K; col++) {
                    size_t row = col * s.h + i;
                    auto u = openRow(MulDiv64, rows[row < rows.size() ? row : 0], false, false);
                    bool ok;
                    auto m = relation(u, ok);
                    bad[i] |= !ok;
                    for (int k = 0; k < 8; k++) {
                        i64 d = m.coeff(k);
                        for (int j = 0; j < T; j++)
                            coeff[k][j] += d * a[col * T + j];
                    }
                }
                auto x = z + (s.woff + ((i / 64) * s.c.w + s.c.pub) * 64 + i % 64) * T;
                for (int k = 0; k < 7; k++) {
                    i64 carry[T] = {};
                    for (int b = 18; b >= 0; b--)
                        for (int j = 0; j < T; j++)
                            carry[j] = 2 * carry[j] + x[(19 * k + b) * 64 * T + j];
                    for (int j = 0; j < T; j++) {
                        coeff[k][j] -= 65536 * carry[j];
                        coeff[k + 1][j] += carry[j];
                    }
                }
                E y{};
                for (int j = 0; j < T; j++) {
                    E p{};
                    for (int k = 7; k >= 0; k--) {
                        p = p * zeta + one.signedTimes(coeff[k][j]);
                        bad[i] |= coeff[k][j] != 0;
                    }
                    y = y * rho + p;
                }
                result[i] = y;
            });
            for (int i = 0; i < s.h; i++) {
                total = total + result[i] * factor;
                factor = factor * rho;
            }
            if (check)
                require(total == E{} && std::count(bad.begin(), bad.end(), 0) == s.h,
                        "MulDiv64 limb carry or result");
        }
    return total;
}
// Split each mixer component into a 31-bit low part and a 30-bit high
// part. Either dot product has magnitude <= 18*32768*2^31 < 2^51.
// Accelerate's binary64 multiply-add is exact on this integer domain.
struct TileMixer {
    double coeff[T][12];
    explicit TileMixer(const Mix &m) {
        for (int j = 0; j < T; j++) {
            auto a = m.a[j], b = m.b[j];
            u64 v[] = {a.a, a.b, a.c, b.a, b.b, b.c};
            for (int i = 0; i < 6; i++) {
                coeff[j][2 * i] = v[i] & 0x7fffffff;
                coeff[j][2 * i + 1] = v[i] >> 31;
            }
        }
    }
    static u64 merge(const double *x) {
        // Positive offset is a multiple of q. The largest raw sum is
        // < 18*32768*q, so a 2^20 offset always suffices.
        return red(u128((i128(q61) << 20) + i64(x[0]) + i128(i64(x[1])) * (1ll << 31)));
    }
    static E field(const double *x) { return {merge(x), merge(x + 2), merge(x + 4)}; }
    void apply(Pair *out, const i16 *vf, int n) const {
        constexpr int tile = 512;
        alignas(64) double in[tile][T], dst[tile][12];
        int idx[tile];
        for (int base = 0; base < n; base += tile) {
            int len = std::min(tile, n - base);
            int count = 0;
            for (int j = 0; j < len; j++) {
                auto v = vf + (base + j) * T;
                auto nz = vorrq_s16(vld1q_s16(v), vld1q_s16(v + 8));
                if (!vmaxvq_u16(vreinterpretq_u16_s16(nz)) && !get<u32>(v + 16)) {
                    out[base + j] = {};
                    continue;
                }
                for (int k = 0; k < T; k++)
                    in[count][k] = v[k];
                idx[count++] = base + j;
            }
            if (!count)
                continue;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, count, 12, T, 1, in[0], T, coeff[0], 12, 0,
                        dst[0], 12);
            for (int j = 0; j < count; j++)
                out[idx[j]] = {field(dst[j]), field(dst[j] + 6)};
        }
    }
};
struct LeafWork {
    vector<Pair> first, second;
    vector<Round> partial;
    explicit LeafWork(int n) : first(n), second(n / 2), partial((n + 4095) / 4096) {}
    vector<Round> prove(const Slab &s, const i16 *vf, Hash h, const Claim &goal, Timers &tm, bool fault) {
        Mix mix(h);
        auto *cur = first.data(), *next = second.data();
        int n = s.n;
        TileMixer fast(mix);
        par((n + 2047) / 2048,
            [&](int k) { fast.apply(cur + k * 2048, vf + k * 2048 * T, std::min(n - k * 2048, 2048)); });
        tm.split("contract");
        E claim = mix.start(goal);
        vector<Round> proof;
        while (n > 1) {
            int m = (n + 1) / 2, tasks = (m + 2047) / 2048;
            auto chunks = [&](auto fn) {
                if (tasks > 1)
                    par(tasks, fn);
                else
                    fn(0);
            };
            chunks([&](int k) {
                Round p{};
                for (int i = 2048 * k; i < std::min(m, 2048 * k + 2048); i++) {
                    Pair x = cur[2 * i], y = (2 * i + 1 < n) ? cur[2 * i + 1] : Pair{};
                    if (x == Pair{} && y == Pair{})
                        continue;
                    p.p0 = p.p0 + x.product();
                    p.p1 = p.p1 + y.product();
                    p.quad = p.quad + (y - x).product();
                }
                partial[k] = p;
            });
            Round p{};
            for (int k = 0; k < tasks; k++) {
                auto q = partial[k];
                p = {p.p0 + q.p0, p.p1 + q.p1, p.quad + q.quad};
            }
            require(fault || p.p0 + p.p1 == claim, "prover round");
            proof.push_back(p);
            E r = challenge(h, p);
            claim = p.at(r);
            chunks([&](int k) {
                for (int i = 2048 * k; i < std::min(m, 2048 * k + 2048); i++) {
                    Pair x = cur[2 * i], y = (2 * i + 1 < n) ? cur[2 * i + 1] : Pair{};
                    next[i] = x == y ? x : x + (y - x).scale(r);
                }
            });
            std::swap(cur, next);
            n = m;
        }
        require(fault || claim == cur[0].product(), "prover end");
        tm.split("rounds");
        return proof;
    }
};
static void verifyLeaf(const Slab &s, const Tables &t, const Alpha &a, const i16 *z, const Claim &g, Hash h,
                       const vector<Round> &proof, bool fault = false) {
    Mix mix(h);
    E y = mix.start(g);
    vector<E> r;
    for (auto p : proof) {
        require(p.valid() && p.p0 + p.p1 == y, "sumcheck recurrence");
        r.push_back(challenge(h, p));
        y = p.at(r.back());
    }
    E residual = limbTie(s, t, a, z, h, !fault);
    auto tie = transposeTie(s, a, z, mix, r);
    require(fault || y == tie.product() + residual, "sumcheck L^t terminal");
}
