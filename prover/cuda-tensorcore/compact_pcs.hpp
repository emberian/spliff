#pragma once
#include "compact_noise.hpp"

// All module images are stored in NTT order. Messages and balanced digits
// use coefficient order. Each challenge multiplies a whole negacyclic ring.
namespace compact {
constexpr int D = 64, A = 6, H = 4, Blind = 28, RootBlind = 36, MaskRows = 26;
using Vec = vector<E>;
using Digits = vector<i8>;
using Words = vector<u64>;
struct Coins {
    Hash h{PC_WIRE_PREFIX "/cuda/coins/v4"};
    int index = 0;
    explicit Coins(bool active) {
        if (active)
            h.put(randomSeed());
    }
    void fill(i8 *p, size_t n) {
        Hash t = h;
        t.put(index++);
        t.get(p, n);
    }
};
inline void split(i64 x, i8 *p, int count) {
    for (int j = 0; j < count; j++) {
        int d = int((x + 128) & 255) - 128;
        *p++ = i8(d);
        x = (x - d) / 256;
    }
    require(!x, "balanced digit overflow");
}
inline void encode(const Words &w, Digits &d) {
    size_t base = d.size();
    d.resize(base + 8 * w.size());
    for (size_t i = 0; i < w.size(); i++)
        split(i64(w[i]), &d[base + i * 8], 8);
}
inline void spread(Vec &q, size_t pos, E x, int count = 8) {
    for (int j = 0; j < count; j++) {
        q[pos + j] += x;
        x = x.scale(256);
    }
}
extern "C" int compact_matrix_blocks(const u8 *, u64, u8 *, int);
struct Matrix {
    int rank, rows;
    Words key; // ring, output, frequency
    Hash seed{PC_WIRE_PREFIX "/cuda/outer-key/v4"};
    Digest aes;
    static constexpr int Batch = 32;
    Matrix(int layer, int id, int r, int n, bool materialize = true) : rank(r), rows(n) {
        seed.put(layer);
        seed.put(id);
        seed.put(r);
        seed.put(n);
        aes = seed.digest();
        if (materialize) {
            key.resize(size_t(r) * n * D);
            par((n + Batch - 1) / Batch,
                [&](int k) { expand(k * Batch, &key[size_t(k) * Batch * rank * D]); });
        }
    }
    void expand(int first, u64 *out) const {
        int count = std::min(rows - first, Batch) * rank * D;
        CHECK(compact_matrix_blocks(aes.data(), size_t(first) * rank * D / 2, (u8 *)out, count * 8));
        for (int i = 0; i < count; i++) {
            u64 v = out[i] >> 3;
            if (v >= Q) {
                Hash t = seed;
                t.put(first + i / (rank * D));
                t.put(i % (rank * D));
                v = Stream(t, "retry").scalar();
            }
            out[i] = v;
        }
    }
    template <class S> void apply(const S *x, u64 *out) const {
        u128 acc[A * D]{};
        for (int i = 0; i < rows; i++) {
            u64 p[D];
            for (int j = 0; j < D; j++)
                p[j] = residue(x[i * D + j]);
            ring.forward(p);
            auto k = &key[i * rank * D];
            for (int j = 0; j < rank * D; j++)
                acc[j] += u128(k[j]) * p[j % D];
            if (i % 32 == 31)
                for (int j = 0; j < rank * D; j++)
                    acc[j] = red(acc[j]);
        }
        for (int j = 0; j < rank * D; j++)
            out[j] = red(acc[j]);
    }
    // q += M^T weights, with an optional radix expansion of each input.
    void adj(Vec &q, int offset, int dz, const Vec &weights) const {
        par(rows, [&](int i) {
            E p[D]{};
            auto k = &key[i * rank * D];
            for (int j = 0; j < rank * D; j++)
                p[j % D] += weights[j].scale(k[j]);
            ring.adjoint(p);
            for (int j = 0; j < D; j++)
                spread(q, offset + (D * i + j) * dz, p[j], dz);
        });
    }
};

struct Geometry {
    int cols, rows;
    int groups = 1; // data rows followed by blinding rows
    int width() const { return rows * D; }
    int used() const { return (rows - Blind) * D; }
    int variables() const { return lg(cols) + lg(rows) + 6; }
    int dz() const { return cols > 32 ? 3 : 2; }
    int nextRings() const {
        return cols * (A + 3) * 8 + (groups + 1) * RootBlind + MaskRows + rows * dz();
    }
    Geometry next(int m) const { return {m, (nextRings() + m - 1) / m + Blind}; }
    void randomize(Digits &x, Coins &coins, int first, int end) const {
        for (int j = first; j < end; j++)
            coins.fill(&x[size_t(j) * width() + used()], Blind * D);
    }
    Digits pack(const Digits &flat, Coins &coins) const {
        Digits x(size_t(cols) * width());
        require(flat.size() <= size_t(cols) * used(), "layer length");
        for (size_t i = 0; i < flat.size(); i += used())
            std::copy_n(&flat[i], std::min(size_t(used()), flat.size() - i),
                        &x[(i / used()) * width()]);
        randomize(x, coins, 0, cols);
        return x;
    }
    Words commit(const Matrix &key, const Digits &x, int begin, int end) const {
        Words t((end - begin) * A * D);
        par(end - begin, [&](int i) { key.apply(&x[size_t(i + begin) * width()], &t[i * A * D]); });
        return t;
    }
};
// Zero Boolean sum mask for the outer product checks. These coefficients
// are tucked with T before drawing the functional for this layer.
struct Pad {
    Vec a, b;
    void sample(Coins &coins, Digits &flat) {
        Hash h = coins.h;
        h.put(coins.index++);
        Stream rng(h, "outer Libra");
        size_t pos = flat.size();
        flat.resize(pos + MaskRows * D);
        for (int i = 0; i < MaskRows * D / 48; i++) {
            a.push_back(rng.field());
            b.push_back(rng.field());
            for (E v : {a.back(), b.back()})
                for (u64 t : {v.a, v.b, v.c}) {
                    split(i64(t), &flat[pos], 8);
                    pos += 8;
                }
        }
    }
};
struct Root {
    int start, n, id;
    Words u;
    // The opening includes the same blind rows in the following layer.
    static Root bind(Tape &tape, int level, int id, int count, const Words &v, Digits &flat,
                     Coins &coins, int offset, Pad *pad = nullptr) {
        Root root{offset, count * 8 + RootBlind + (pad ? MaskRows : 0), id, Words(H * D)};
        if (tape.sending) {
            require(flat.size() == size_t(offset) && v.size() == size_t(count) * D, "root span");
            encode(v, flat);
            if (pad)
                pad->sample(coins, flat);
            flat.resize(flat.size() + RootBlind * D);
            coins.fill(flat.data() + flat.size() - RootBlind * D, RootBlind * D);
            Matrix(level, id, H, root.n).apply(&flat[offset], root.u.data());
        }
        tape.residues(root.u);
        return root;
    }
};
struct Point {
    Vec row, col, coeff;
    E claim{}, weight{};
    Vec coordinates;
    Words project(Geometry s, const Digits &x) const {
        Words m(s.cols * 3 * D);
        par(s.cols, [&](int j) {
            auto a = &x[size_t(j) * s.width()];
            E p[D]{};
            for (int i = 0; i < s.rows; i++)
                for (int k = 0; k < D; k++)
                    p[k] += row[i].times(a[i * D + k]);
            auto dst = &m[j * 3 * D];
            for (int k = 0; k < D; k++) {
                dst[k] = p[k].a;
                dst[k + D] = p[k].b;
                dst[k + D * 2] = p[k].c;
            }
        });
        return m;
    }
    E evaluation(const Words &m, int cols) const {
        E v{};
        for (int i = 0; i < cols; i++)
            for (int j = 0; j < D; j++) {
                auto p = &m[i * 3 * D + j];
                v += col[i] * coeff[j] * E{p[0], p[D], p[2 * D]};
            }
        return v;
    }
};

// A round is encoded by the value at zero and the quadratic coefficient.
// at1 follows from the running claim. Coordinates are sampled after both.
struct ProductCheck {
    Tape &wire;
    E claim;
    Vec r;
    const Pad &pad;
    int variables;
    E prefix{};
    E round(E zero, E leading) {
        int i = int(r.size());
        if (!pad.a.empty()) {
            u64 scale = 1ull << (variables - i - 1);
            zero += (prefix + pad.a[i]).scale(scale);
            leading += pad.b[i].scale(scale);
        }
        E a = wire.field(zero), b = wire.field(leading), t = wire.point();
        claim = a + t * (claim - a - a + (t - One) * b);
        if (!pad.a.empty())
            prefix += pad.a[i] * (One - t - t) + pad.b[i] * t * (t - One);
        r.push_back(t);
        return t;
    }
    void dense(Vec &x, Vec &q) {
        for (int n = int(x.size()); n > 1; n /= 2) {
            E a{}, b{};
            for (int j = 0; j < n; j += 2) {
                a += x[j] * q[j];
                b += (x[j + 1] - x[j]) * (q[j + 1] - q[j]);
            }
            E t = round(a, b);
            for (int j = 0; j < n; j += 2) {
                x[j / 2] = x[j] + t * (x[j + 1] - x[j]);
                q[j / 2] = q[j] + t * (q[j + 1] - q[j]);
            }
        }
        require(claim == x[0] * q[0] + prefix, "linear form");
    }
};
struct Form {
    Vec q;
    E target{}, value{};
    bool full = false;
};
// At the last step T is explicit. Include all blinding rows in the
// polynomial via independently weighted column equations A X_i = T_i.
inline void addTerminalImages(Form &f, Geometry s, const Matrix &a, const Words &t, const Hash &tr) {
    Vec full(s.cols * s.width());
    for (int j = 0; j < int(f.q.size()); j++)
        full[(j / s.used()) * s.width() + j % s.used()] = f.q[j];
    Stream rnd(tr, "leaf images");
    for (int c = 0; c < s.cols; c++) {
        Vec w = rnd.fields(A * D);
        a.adj(full, c * s.width(), 1, w);
        for (int j = 0; j < A * D; j++)
            f.target += w[j].scale(t[c * A * D + j]);
    }
    f.q = std::move(full);
    f.full = true;
}
inline Point linearCheck(Tape &wire, Geometry s, const Digits &x, const Form &f, const Pad &pad) {
    int nr = lg(s.rows), nc = lg(s.cols), step = f.full ? s.width() : s.used();
    ProductCheck sc{wire, f.target, {}, pad, s.variables()};
    if (wire.sending) {
        Vec data(1 << (6 + nr + nc)), weights(data.size());
        for (int c = 0; c < s.cols; c++) {
            int base = c << (6 + nr);
            for (int j = 0; j < s.width(); j++)
                data[base + j] = {residue(x[c * s.width() + j])};
            for (int j = 0; j < step && c * step + j < int(f.q.size()); j++)
                weights[base + j] = f.q[c * step + j];
        }
        sc.dense(data, weights);
    } else
        for (int i = 0; i < s.variables(); i++)
            sc.round({}, {});
    span<const E> r = sc.r;
    Point p{eqv(r.subspan(6, nr)), eqv(r.last(nc)), eqv(r.first(6)), sc.claim, {}, sc.r};
    p.weight = f.value;
    for (int j = 0; j < int(f.q.size()); ++j) {
        int a = j % step;
        p.weight += f.q[j] * p.col[j / step] * p.row[a / D] * p.coeff[a % D];
    }
    return p;
}

struct Challenge {
    Digits poly;
    Words freq;
    Challenge(const Hash &h, int m) : poly(m * D), freq(m * D) {
        Stream s(h, "ring challenges");
        for (int i = 0; i < m * D; i++) {
            u64 y;
            do {
                y = s.word() & 255;
            } while (y == 255);
            poly[i] = i8(int(y % 5) - 2);
            freq[i] = residue(poly[i]);
        }
        for (int i = 0; i < m; i++)
            ring.forward(&freq[i * D]);
    }
    vector<i32> fold(Geometry s, const Digits &x) const {
        vector<i32> z(s.width());
        par(s.rows, [&](int r) {
            i32 buf[2 * D]{};
            for (int c = 0; c < s.cols; c++) {
                auto p = &x[size_t(c) * s.width() + r * D];
                for (int j = 0; j < D; j++)
                    for (int k = 0; k < D; k++)
                        buf[j + k] += poly[c * D + j] * p[k];
            }
            for (int j = 0; j < D; j++)
                z[r * D + j] = buf[j] - buf[j + D];
        });
        return z;
    }
    // Dual of multiplication by challenge c in coefficient order.
    E adjoint(int c, int j, const E *v) const {
        E a{};
        for (int k = 0; k < D; k++)
            a += v[(j + k) % D].times((j + k < D ? 1 : -1) * poly[c * D + k]);
        return a;
    }
};
// Evaluate the public linear form at a single sumcheck point. A reset
// with dz digits spreads each input ring over dz consecutive rings. The
// coefficient factors repeat, so only dz NTTs are needed per matrix.
struct Evaluation {
    Vec factor;
    array<E, D / 8> bytes{};
    const Point &point;
    Evaluation(Geometry s, const Point &at, int rings) : factor(rings), point(at) {
        int n = s.used() / D;
        for (int i = 0; i < rings; i++)
            factor[i] = at.row[i % n] * at.col[i / n];
        for (int i = 0; i < D; i++)
            bytes[i / 8] += at.coeff[i].scale(1ull << (8 * (i % 8)));
    }
    E digit(int base) const { return factor[base / D] * bytes[base % D / 8]; }
    E matrix(const Matrix &a, int base, int dz, const Vec &w, const Vec *edge = nullptr,
             const Vec *prior = nullptr) const {
        Vec kernel(dz * a.rank * D);
        E extra[3]{};
        for (int l = 0; l < dz; l++) {
            E v[D]{};
            for (int i = 0; i < D; i++) {
                int pos = l * D + i;
                v[pos / dz] += point.coeff[i].scale(1ull << (8 * (pos % dz)));
            }
            if (edge)
                extra[l] = dot(*edge, v);
            u64 u[3][D];
            for (int j = 0; j < D; j++) {
                u[0][j] = v[j].a;
                u[1][j] = v[j].b;
                u[2][j] = v[j].c;
            }
            for (auto &poly : u)
                ring.forward(poly);
            for (int j = 0; j < a.rank * D; j++) {
                int i = j % D;
                kernel[l * a.rank * D + j] = w[j] * E{u[0][i], u[1][i], u[2][i]};
            }
        }
        constexpr int take = Matrix::Batch;
        Vec parts((a.rows + take - 1) / take);
        par(parts.size(), [&](int chunk) {
            E sum{};
            u64 buffer[take * A * D];
            a.expand(chunk * take, buffer);
            for (int i = chunk * take; i < std::min(a.rows, chunk * take + take); i++) {
                auto key = buffer + (i % take) * a.rank * D;
                for (int l = 0; l < dz; l++) {
                    E v = prior ? extra[l] * (*prior)[i] : E{};
                    auto k = kernel.data() + l * a.rank * D;
                    for (int j = 0; j < a.rank * D; j += 32) {
                        u128 x = 0, y = 0, z = 0;
                        for (int b = j; b < j + 32; b++) {
                            x += u128(k[b].a) * key[b];
                            y += u128(k[b].b) * key[b];
                            z += u128(k[b].c) * key[b];
                        }
                        v += E{red(x), red(y), red(z)};
                    }
                    sum += v * factor[base / D + i * dz + l];
                }
            }
            parts[chunk] = sum;
        });
        return std::accumulate(parts.begin(), parts.end(), E{});
    }
};
struct Tie {
    int layer;
    Geometry s;
    vector<Root> roots;
    Point p;
    Challenge c;
    // After the next commitments are fixed, batch four linear identities:
    // open the tucked roots, A z = sum c_i T_i, row(z) = sum c_i M_i,
    // and q(r) * sum eq_col eq_coeff M = the preceding sumcheck endpoint.
    Form form(const Hash &transcript, const Matrix &key, const Evaluation *eval = nullptr) const {
        Form f{Vec(eval ? 0 : s.nextRings() * D)};
        Stream rnd(transcript, "link");
        for (auto &root : roots) {
            Vec w = rnd.fields(H * D);
            Matrix h(layer, root.id, H, root.n, !eval);
            if (eval)
                f.value += eval->matrix(h, root.start, 1, w);
            else
                h.adj(f.q, root.start, 1, w);
            for (int j = 0; j < H * D; j++)
                f.target += w[j].scale(root.u[j]);
        }
        int m0 = (s.cols * A * 8 + s.groups * RootBlind + MaskRows) * D,
            z0 = (s.cols * (A + 3) * 8 + (s.groups + 1) * RootBlind + MaskRows) * D;
        Vec at = rnd.fields(A * D), ev = rnd.fields(D);
        E rho = rnd.field();
        f.target += rho * p.claim;
        int maskStart = roots[0].start + (roots[0].n - RootBlind - MaskRows) * D;
        for (E v : p.coordinates) {
            for (E coeff : {One - v - v, v * (v - One)})
                for (E basis : Basis) {
                    if (eval)
                        f.value += eval->digit(maskStart) * rho * coeff * basis;
                    else
                        spread(f.q, maskStart, rho * coeff * basis);
                    maskStart += 8;
                }
        }
        if (eval)
            f.value += eval->matrix(key, z0, s.dz(), at, &ev, &p.row);
        else {
            key.adj(f.q, z0, s.dz(), at);
            par(s.rows, [&](int r) {
                for (int j = 0; j < D; j++)
                    spread(f.q, z0 + (r * D + j) * s.dz(), ev[j] * p.row[r], s.dz());
            });
        }
        Vec contribution(s.cols);
        par(s.cols, [&](int i) {
            auto put = [&](int off, E coeff) {
                if (eval)
                    contribution[i] += eval->digit(off) * coeff;
                else
                    spread(f.q, off, coeff);
            };
            int base = i * A * D * 8;
            if (roots.size() == 3 && i >= s.cols / 2)
                base += (RootBlind + MaskRows) * D;
            for (int j = 0; j < A * D; j++)
                put(base + j * 8, E{} - at[j].scale(c.freq[i * D + j % D]));
            E w = rho * p.weight * p.col[i];
            for (int j = 0; j < D; j++) {
                E coeff = w * p.coeff[j] - c.adjoint(i, j, ev.data());
                for (int k = 0; k < 3; k++)
                    put(m0 + ((i * 3 + k) * D + j) * 8, coeff * Basis[k]);
            }
        });
        for (E v : contribution)
            f.value += v;
        return f;
    }
};
} // namespace compact

namespace compact {
inline void responseBounds(span<const i32> z) {
    u128 sq = 0;
    for (i64 x : z) {
        require(std::abs(x) <= 4800000, "terminal infinity norm");
        sq += u64(x * x);
    }
    require(sq <= u128(Variance) * z.size() * 135 / 100, "terminal squared norm");
}

// Hash the Gaussian first message instead of serializing it. The recipient
// reconstructs both images from z, T, M and the hash-derived challenge.
inline void response(Tape &tape, Geometry s, const Matrix &a, const Digits &x, const Words &t,
                     const Vec &row, const Words &m) {
    auto digest = [&](span<const i32> v, const Challenge *challenge) {
        Words image(A * D);
        a.apply(v.data(), image.data());
        E value[D]{};
        for (int i = 0; i < s.rows; i++)
            for (int j = 0; j < D; j++)
                value[j] += row[i].times(v[i * D + j]);
        if (challenge) {
            for (int i = 0; i < s.cols; i++) {
                for (int j = 0; j < A * D; j++)
                    image[j] =
                        norm(image[j] + Q - mul(challenge->freq[i * D + j % D], t[i * A * D + j]));
                for (int j = 0; j < D; j++) {
                    auto q = &m[i * 3 * D + j];
                    E w{q[0], q[D], q[2 * D]};
                    for (int k = 0; k < D; k++)
                        value[(j + k) % D] -=
                            w.times((j + k < D ? 1 : -1) * challenge->poly[i * D + k]);
                }
            }
        }
        Hash h = tape.tr;
        h.bytes(image.data(), image.size() * 8);
        h.put(value);
        return h.digest();
    };
    auto draw = [&](Digest seed) {
        Hash h = tape.tr;
        h.put(seed);
        return Challenge(h, s.cols);
    };
    Digest seed{};
    vector<i32> z(s.width());
    vector<u8> bytes(z.size() * 3);
    if (tape.sending) {
        Gaussian noise;
        for (;;) {
            for (auto &v : z)
                v = noise.proposal();
            seed = digest(z, nullptr);
            auto shift = draw(seed).fold(s, x);
            i64 delta = 0;
            for (size_t i = 0; i < z.size(); i++) {
                i64 y = z[i];
                z[i] += shift[i];
                delta += i64(z[i]) * z[i] - y * y;
            }
            if (!noise.accept(delta))
                continue;
            responseBounds(z);
            for (size_t i = 0; i < z.size(); i++)
                for (int k = 0; k < 3; k++)
                    bytes[3 * i + k] = u8(u32(z[i] + (1 << 23)) >> (8 * k));
            break;
        }
        tape.io(seed.data(), seed.size());
        tape.io(bytes.data(), bytes.size());
    } else {
        Hash before = tape.tr;
        tape.io(seed.data(), seed.size());
        tape.io(bytes.data(), bytes.size());
        for (size_t i = 0; i < z.size(); i++) {
            auto b = &bytes[3 * i];
            z[i] = (b[0] + 256 * b[1] + 65536 * b[2]) - (1 << 23);
        }
        responseBounds(z);
        tape.tr = before;
        auto c = draw(seed);
        require(digest(z, &c) == seed, "Gaussian opening");
    }
    tape.finish();
}

inline void terminal(Tape &tape, Geometry s, const Matrix &a, const Digits &x, const Words &t,
                     const Point &p) {
    Words m;
    if (tape.sending)
        m = p.project(s, x);
    else
        m.resize(s.cols * 3 * D);
    tape.residues(m);
    require(p.evaluation(m, s.cols) * p.weight == p.claim, "terminal evaluation");
    response(tape, s, a, x, t, p.row, m);
}

constexpr int arities[] = {80, 20, 9, 6, 6};
inline void descend(Tape &tape, Geometry s, Matrix key, Digits x, Digits flat, vector<Root> roots,
                    Point p, Coins &coins) {
    for (int i = 0; i < int(std::size(arities)); i++) {
        Words m;
        if (tape.sending)
            m = p.project(s, x);
        roots.push_back(Root::bind(tape, i, 2, s.cols * 3, m, flat, coins,
                                   (s.cols * A * 8 + s.groups * RootBlind + MaskRows) * D));
        Tie tie{i, s, std::move(roots), std::move(p), Challenge(tape.tr, s.cols)};
        Geometry next = s.next(arities[i]);
        if (tape.sending) {
            auto z = tie.c.fold(s, x);
            size_t base = flat.size();
            flat.resize(base + z.size() * s.dz());
            for (size_t j = 0; j < z.size(); j++)
                split(z[j], &flat[base + j * s.dz()], s.dz());
            require(flat.size() == size_t(s.nextRings()) * D, "reset");
            x = next.pack(flat, coins);
            flat.clear();
        }
        Matrix a(i + 1, 0, A, next.rows, tape.sending || i + 2 >= int(std::size(arities)));
        Words t(next.cols * A * D);
        if (tape.sending)
            t = next.commit(a, x, 0, next.cols);
        roots.clear();
        bool last = i + 1 == int(std::size(arities));
        Pad pad;
        if (last)
            tape.residues(t);
        else
            roots.push_back(Root::bind(tape, i + 1, 1, next.cols * A, t, flat, coins, 0, &pad));
        Form f;
        if (tape.sending || last)
            f = tie.form(tape.tr, key);
        else {
            // Coordinates depend on transmitted values alone (at1 is
            // elided). Peek at the point before contracting the public keys.
            Tape preview = tape;
            Point at = linearCheck(preview, next, {}, {}, pad);
            Evaluation eval(next, at, s.nextRings());
            f = tie.form(tape.tr, key, &eval);
        }
        s = next;
        key = std::move(a);
        if (last)
            addTerminalImages(f, s, key, t, tape.tr);
        p = linearCheck(tape, s, x, f, pad);
        if (last)
            terminal(tape, s, key, x, t, p);
    }
}
} // namespace compact
