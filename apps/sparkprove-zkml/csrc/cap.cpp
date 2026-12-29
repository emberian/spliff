// Private R36 opening. Only the prover receives preimages. The verifier
// derives every size, matrix and linear functional from the public shape.
#include <cstdlib>
#include <spliff/outer_pcs.hpp>

extern "C" void spark_seed(uint8_t *);
extern "C" void spark_noise(int64_t *, size_t, uint64_t, const uint8_t *);
extern "C" bool spark_accept(const int64_t *, const int64_t *, size_t, uint64_t);
namespace {
using namespace spliff;
using K = K0_36;
using Slots = array<K, 8>;
using Seed = array<u8, 32>;
using Digits = vector<i64>;
using Vec = vector<K>;
using Image = vector<u64>;
constexpr int C = 7 * 256, Blind = 36, Root = 6;
constexpr int Base = 149, Planes = 5;
constexpr u64 P = (1ULL << 61) - 49663;
static_assert(149ULL * 149 * 149 * 149 * 149 > Q36);
// Magnitude limits of honest coefficients: a balanced base-85 digit or uniform
// blind, a balanced base-149 digit, and the l1 norm of one fold challenge
// (31 coefficients of magnitude 1, eight of 2 and one of 3).
constexpr i64 Small = 42, Digit = Base / 2, ChallengeL1 = 31 + 2 * 8 + 3;
// The last of five base-149 planes of a centered residue is no larger than a digit.
static_assert(((((i64(Q36 / 2) + Digit) / Base + Digit) / Base + Digit) / Base + Digit) / Base <= Digit);
void require(bool ok) {
    if (!ok)
        throw std::invalid_argument("invalid opening");
}
// Prover-side facts that hold for every honest input. A violation ends the
// proof. It is never a reason to draw again.
void invariant(bool ok) {
    if (!ok)
        throw std::logic_error("opening invariant");
}
int lg(int n) { return std::bit_width(unsigned(n - 1)); }
constexpr int ceildiv(int n, int d) { return (n + d - 1) / d; }
K scalar(u64 x) {
    K v{};
    v.c[0] = x;
    return v;
}
K residue(const u64 *p) {
    K a;
    std::copy_n(p, 8, a.c.begin());
    return a;
}
Slots to_slots(const i64 *p) {
    u64 a[64];
    for (int i = 0; i < 64; i++)
        a[i] = q36_from_signed(p[i]);
    return ring36().poly_to_slots_k0(a);
}
StreamMatrix36 key(int i) { return StreamMatrix36("sparkprove/r36/matrix/v3", i); }
Seed secret() {
    Seed s;
    spark_seed(s.data());
    return s;
}
void randomize(i64 *v, int n) {
    CdtGaussianSampler r(secret());
    for (int i = 0; i < n; i++) {
        u64 x;
        do {
            x = u64(r.next_u128());
        } while (x >= UINT64_MAX / 85 * 85);
        v[i] = i64(x % 85) - Small;
    }
}
// Each plane is a complete coefficient ring. The top limb is kept as
// an integer, never narrowed or silently reduced on a large fold.
void split(i64 x, i64 *out, int planes, int base) {
    for (int i = 0; i < planes - 1; i++) {
        i64 d = x % base;
        if (d > base / 2)
            d -= base;
        if (d < -base / 2)
            d += base;
        out[64 * i] = d;
        x = (x - d) / base;
    }
    out[64 * (planes - 1)] = x;
}
void pack(const K *v, i64 *out) {
    Slots a;
    std::copy_n(v, 8, a.begin());
    u64 p[64];
    ring36().k0_slots_to_poly(a, p);
    for (int j = 0; j < 64; j++)
        split(p[j] > Q36 / 2 ? i64(p[j]) - i64(Q36) : i64(p[j]), out + j, Planes, Base);
}
void pack_image(const Image &img, i64 *out) {
    for (size_t j = 0; j < img.size() / 64; j++) {
        Slots s;
        for (int i = 0; i < 8; i++)
            s[i] = residue(&img[64 * j + 8 * i]);
        pack(s.data(), out + 64 * j * Planes);
    }
}
// Postpone reduction until the complete inner product is accumulated.
// Even 2^20 products have fewer than 2^95 in any convolution limb.
struct Dot {
    u128 limbs[15] = {};
    inline void add(const K &a, const u64 *b) {
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 8; j++)
                limbs[i + j] += u128(a.c[i]) * b[j];
    }
    K value() const {
        K x{};
        for (int j = 0; j < 7; j++)
            x.c[j] = q36_reduce(limbs[j] + u128(OMEGA36) * q36_reduce(limbs[j + 8]));
        x.c[7] = q36_reduce(limbs[7]);
        return x;
    }
};
// Stream matrix rows directly into slot accumulators. The singleton
// response has a much larger range than a digit and stays all-integer.
template <typename T>
Image commit(int id, const T *x, int m, int h, int rank, bool sparse) {
    const auto matrix = key(id);
    const int workers = std::min(12, h), width = m * rank * 8;
    vector<Vec> parts(workers, Vec(width));
    par_for(workers, [&](int tid) {
        vector<Dot> sums(width);
        vector<Slots> columns(m);
        vector<int> active(m);
        for (int r = tid * h / workers; r < (tid + 1) * h / workers; r++) {
            int count = 0;
            for (int j = 0; j < m; j++) {
                const T *p = x + 64 * (j * h + r);
                if (sparse && std::all_of(p, p + 64, [](T v) { return !v; }))
                    continue;
                active[count++] = j;
                u64 poly[64];
                for (int i = 0; i < 64; i++)
                    poly[i] = q36_from_signed(p[i]);
                columns[j] = ring36().poly_to_slots_k0(poly);
            }
            if (!count)
                continue;
            for (int k = 0; k < rank; k++) {
                u64 raw[64];
                matrix.expand_poly(k, r, raw);
                for (int i = 0; i < count; i++) {
                    const int j = active[i];
                    for (int s = 0; s < 8; s++)
                        sums[(j * rank + k) * 8 + s].add(columns[j][s], raw + 8 * s);
                }
            }
        }
        for (int i = 0; i < width; i++)
            parts[tid][i] = sums[i].value();
    });
    Image image(width * 8);
    for (int i = 0; i < width; i++) {
        K sum{};
        for (auto &part : parts)
            sum = sum + part[i];
        std::copy_n(sum.c.data(), 8, &image[i * 8]);
    }
    return image;
}

// Only the deferred rank-six roots have strictly base-85 inputs. The
// matrix is sampled in slots, so invert it before splitting coefficients.
// Each SGEMM contracts exactly ONE ring. Combine rings in signed integers.
Image bind_amx(int id, const i8 *x, int h, bool sparse) {
    static_assert(64 * 4095 * Small < (1 << 24));
    const auto matrix = key(id);
    const int workers = std::min(12, h);
    vector<array<i128, Root * 64>> parts(workers);
    par_for(workers, [&](int tid) {
        alignas(64) float rotations[64 * 64], limbs[3 * Root * 64], product[3 * Root * 64];
        for (int r = tid * h / workers; r < (tid + 1) * h / workers; r++) {
            const i8 *p = x + 64 * r;
            if (sparse && std::all_of(p, p + 64, [](i8 v) { return !v; }))
                continue;
            for (int i = 0; i < 64; i++)
                for (int j = 0; j < 64; j++)
                    rotations[i * 64 + j] = float(j <= i ? p[i - j] : -p[64 + i - j]);
            for (int k = 0; k < Root; k++) {
                u64 raw[64], poly[64];
                matrix.expand_poly(k, r, raw);
                Slots slots;
                for (int s = 0; s < 8; s++)
                    slots[s] = residue(raw + s * 8);
                ring36().k0_slots_to_poly(slots, poly);
                for (int b = 0; b < 3; b++)
                    for (int i = 0; i < 64; i++)
                        limbs[(3 * k + b) * 64 + i] = float((poly[i] >> (12 * b)) & 4095);
            }
            amx_sgemm_row_major(false, true, 3 * Root, 64, 64, 1, limbs, 64, rotations, 64, 0, product, 64);
            for (int k = 0; k < Root; k++) {
                const float *v = product + k * 192;
                for (int i = 0; i < 64; i++)
                    parts[tid][64 * k + i] += i64(v[i]) + 4096 * (i64(v[i + 64]) + 4096 * i64(v[i + 128]));
            }
        }
    });
    Image image(Root * 64);
    for (int k = 0; k < Root; k++) {
        u64 poly[64];
        for (int i = 0; i < 64; i++) {
            i128 sum = 0;
            for (auto &part : parts)
                sum += part[k * 64 + i];
            poly[i] = q36_from_signed(sum);
        }
        auto slots = ring36().poly_to_slots_k0(poly);
        for (int s = 0; s < 8; s++)
            std::copy_n(slots[s].c.data(), 8, &image[k * 64 + 8 * s]);
    }
    return image;
}
struct Wire {
    bool prove, sparse;
    BitReader in;
    BitWriter out;
    Hash tr{"sparkprove/r36/cascade/v3"};
    double start = now_ms();
    Wire(bool p, bool ct, const u8 *seed, u8 *bytes, size_t n)
        : prove(p), sparse(p && !ct), in(bytes, n) {
        tr.bytes(seed, 32);
    }
    void profile(const char *tag) const {
        if (std::getenv("CONE_PROFILE"))
            fprintf(stderr, "cap=%s bytes=%zu ms=%.3f\n", tag, prove ? out.buf.size() : in.byte_pos,
                    now_ms() - start);
    }
    void field(u64 *a, int n) {
        if (prove)
            out.put_u36_vec(a, n);
        else
            require(in.get_u36_vec(a, n));
        tr.bytes(a, n * sizeof(u64));
    }
    void send(K &x) { field(x.c.data(), 8); }
    Image image(int id, const i64 *x, int m, int h, int rank) {
        Image v(m * rank * 64);
        if (prove)
            v = commit(id, x, m, h, rank, sparse);
        field(v.data(), int(v.size()));
        return v;
    }
    K coin(const char *tag, int j = 0) const { return sample_k0_36(tr, tag, j); }
};
using Alpha = vector<Slots>;
Alpha coins(const Wire &t, int id, int rank) {
    Alpha a(rank);
    for (int i = 0; i < rank * 8; i++)
        a[i / 8][i % 8] = t.coin("matrix", id * 4096 + i);
    return a;
}
void project(int id, int n, const Alpha &alpha, K *dst) {
    auto matrix = key(id);
    // expand_poly uses r modulo the shared block size. Reuse this
    // projection only within the current matrix and challenge.
    const int period = std::min(n, StreamMatrix36::SHARED_BLK_RINGS);
    par_for(period, [&](int r) {
        Dot dot[8];
        u64 raw[64];
        for (int k = 0; k < int(alpha.size()); k++) {
            matrix.expand_poly(k, r, raw);
            for (int s = 0; s < 8; s++)
                dot[s].add(alpha[k][s], raw + 8 * s);
        }
        for (int s = 0; s < 8; s++)
            dst[r * 8 + s] = dot[s].value();
        for (int j = r + period; j < n; j += period)
            std::copy_n(dst + r * 8, 8, dst + j * 8);
    });
}
struct Form {
    Vec q;
    K target{};
    explicit Form(int rings = 0) : q(8 * rings) {}
    void plane(int r, int s, K x, int planes = Planes, int radix = Base) {
        for (int d = 0; d < planes; d++) {
            int j = (r + d) * 8 + s;
            q[j] = q[j] + x;
            x = x.scale(radix);
        }
    }
    void bind(const Wire &t, int id, int r, int len, const u64 *image) {
        auto a = coins(t, id, Root);
        project(id, len, a, &q[r * 8]);
        for (int j = 0; j < Root * 8; j++)
            target = target + a[j / 8][j % 8] * residue(image + 8 * j);
    }
};

// Cross-field equality. For each of the three F_p components, split
// canonical weights, the target and p into eleven radix-64 limbs.
//    sum x_j w_{ji} - target_i - p_i quotient + carry_i = 64 carry_{i+1}
// Both outside carries are zero. Quotient and internal carries are hidden
// in the first column commitment before the random equation batch.
constexpr int Limbs = 11, Reps = 5, Checks = 3 * Limbs;
constexpr int Aux = ceildiv(Checks * 5, 64), Pad = Planes;
constexpr i64 Top = 4000000;
constexpr i64 MaxAux = Top * 42 + (85LL * 85 * 85 * 85 - 1) / 2;
static_assert(2000000LL * 42 * 63 + MaxAux * (63 + 65) + 63 < i64(Q36 / 2));
constexpr u64 limb(u64 x, int i) { return (x >> (6 * i)) & 63; }
struct Bridge {
    int count, digits, rings;
    const u64 *images, *target;
    vector<array<u64, 3>> weights;
    Digits witness;
    Bridge(const Wire &io, const i8 *x, const u64 *img, const u64 *w, const u64 *v, int cnt, int n)
        : count(cnt), digits(cnt * (10 * C + 64 * Blind) + 3 * n + 64 * Blind),
          rings(digits / 64 + Aux + Pad), images(img), target(v) {
        require(digits % 64 == 0 && digits <= 2000000);
        weights.resize(digits);
        par_for(count + 1, [&](int i) {
            int l = i < count ? 10 : 3;
            auto *dst = &weights[i * (10 * C + 64 * Blind)];
            for (int j = 0; j < (i < count ? C : n); j++) {
                auto y = w + 3 * (i * C + j);
                for (int c = 0; c < 3; c++) {
                    u64 a = y[c];
                    for (int k = 0; k < l; k++) {
                        dst[j * l + k][c] = a;
                        u128 t = u128(a) * 85;
                        u64 s = (u64(t) & ((1ULL << 61) - 1)) + u64(t >> 61) * 49663;
                        a = s >= P ? s - P : s;
                    }
                }
            }
        });
        if (!io.prove)
            return;
        witness.resize(rings * 64);
        std::copy_n(x, digits, witness.begin());
        for (int c = 0; c < 3; c++) {
            i128 total = -i128(target[c]);
            array<i64, Limbs> sums{};
            for (int j = 0; j < digits; j++) {
                if (io.sparse && !x[j])
                    continue;
                auto a = weights[j][c];
                total += i128(a) * x[j];
                for (int i = 0; i < Limbs; i++)
                    sums[i] += i64(limb(a, i)) * x[j];
            }
            // An inconsistent witness still yields a transcript. The
            // verifier derives the expected zero residual independently.
            i64 quotient = i64(total / P), carry = 0;
            for (int i = 0; i < Limbs; i++) {
                i64 z = i ? carry : quotient;
                auto dst = &witness[digits + 5 * (c * Limbs + i)];
                dst[4] = z / Top;
                z %= Top;
                for (int k = 0; k < 4; k++) {
                    dst[k] = ((z % 85 + 127) % 85) - 42;
                    z = (z - dst[k]) / 85;
                }
                require(!z && std::abs(dst[4]) <= 42);
                carry = (sums[i] - i64(limb(target[c], i)) - i64(limb(P, i)) * quotient + carry) / 64;
            }
        }
        // Independent post-commitment multipliers check the zero constant
        // coordinate of each lift pad. Its seven other coordinates are fresh.
        Hash h("sparkprove/r36/lift/v3");
        h.put(secret());
        Slots pad;
        for (int i = 0; i < 8; i++) {
            pad[i] = sample_k0_36(h, "pad", i);
            pad[i].c[0] = 0;
        }
        pack(pad.data(), &witness[digits + Aux * 64]);
    }
    Form equations(Wire &t) const {
        Form f(rings);
        for (int i = 0; i <= count; i++) {
            int r = i * (C * 10 / 64 + Blind);
            int len = i < count ? C * 10 / 64 + Blind : digits / 64 - r;
            f.bind(t, i, r, len, images + i * 64 * Root);
        }
        Vec row(8 * (digits / 64 + Aux));
        if (t.prove)
            par_for(int(row.size() / 8), [&](int r) {
                auto v = to_slots(&witness[64 * r]);
                std::copy(v.begin(), v.end(), row.begin() + 8 * r);
            });
        // Lift each independent scalar equation into K via the dual
        // transform. Only the masked nonconstant coordinates travel.
        array<Vec, Reps> dual;
        array<K, Reps> lift{};
        array<u64, Reps> pad_weight{};
        for (int rep = 0; rep < Reps; rep++) {
            array<u64, Checks> beta;
            for (int i = 0; i < Checks; i++)
                beta[i] = t.coin("limb equation", rep * Checks + i).c[0];
            array<u64, Aux * 64> extra{};
            for (int c = 0; c < 3; c++)
                for (int i = 0; i < Limbs; i++) {
                    int j = c * Limbs + i;
                    lift[rep].c[0] = q36_add(lift[rep].c[0], q36_mul(beta[j], limb(target[c], i)));
                    auto add = [&](int index, i64 scale) {
                        const u64 a = q36_mul(beta[j], q36_from_signed(scale));
                        constexpr u64 power[] = {1, 85, 85 * 85, 85 * 85 * 85, Top};
                        for (int k = 0; k < 5; k++)
                            extra[5 * index + k] = q36_add(extra[5 * index + k], q36_mul(a, power[k]));
                    };
                    add(c * Limbs, -i64(limb(P, i)));
                    if (i)
                        add(j, 1);
                    if (i + 1 < Limbs)
                        add(j + 1, -64);
                }
            auto &a = dual[rep];
            a.resize(row.size());
            par_for(int(row.size() / 8), [&](int r) {
                u64 v[64];
                if (64 * r >= digits)
                    std::copy_n(&extra[64 * r - digits], 64, v);
                else
                    for (int j = 0; j < 64; j++) {
                        auto w = weights[r * 64 + j];
                        u64 z = 0;
                        for (int c = 0; c < 3; c++)
                            for (int i = 0; i < Limbs; i++)
                                z += limb(w[c], i) * beta[Limbs * c + i];
                        v[j] = q36_reduce(z);
                    }
                auto s = ring36().vec64_to_k0_dual(v);
                std::copy(s.begin(), s.end(), a.begin() + 8 * r);
            });
            u64 pad = pad_weight[rep] = t.coin("zero trace", rep).c[0];
            if (t.prove) {
                Dot sum;
                for (size_t j = 0; j < a.size(); j++)
                    sum.add(a[j], row[j].c.data());
                K full = sum.value();
                for (int i = 0; i < Planes; i++) {
                    full = full + to_slots(&witness[digits + (Aux + i) * 64])[rep].scale(pad);
                    pad = q36_mul(pad, Base);
                }
                for (int i = 1; i < 8; i++)
                    lift[rep].c[i] = full.c[i];
            }
        }
        for (auto &v : lift)
            t.field(v.c.data() + 1, 7);
        array<K, Reps> mu;
        for (int rep = 0; rep < Reps; rep++) {
            mu[rep] = t.coin("combine lifts", rep);
            f.plane(digits / 64 + Aux, rep, mu[rep].scale(pad_weight[rep]));
            f.target = f.target + mu[rep] * lift[rep];
        }
        par_for(int(row.size() / 8), [&](int r) {
            for (int j = 8 * r; j < 8 * r + 8; j++) {
                Dot dot;
                for (int rep = 0; rep < Reps; rep++)
                    dot.add(mu[rep], dual[rep][j].c.data());
                f.q[j] = f.q[j] + dot.value();
            }
        });
        return f;
    }
};

struct Layout {
    int id, m, h, rank, dz, rows, slots, vars, nmask, maskrings, n, off, cm, ev, next;
    bool leaf;
    Layout(int step, int rings, int columns, int kb, int nd)
        : id(100 + 4 * step), m(columns), h(ceildiv(rings, m)), rank(kb), dz(nd), rows(lg(h)),
          slots(rows + 3), vars(slots + lg(m)), nmask(nd ? 2 * vars : slots + vars),
          maskrings(ceildiv(nmask, 8) * Planes), n(h + (nd ? 1 : maskrings + 24)), off(n * dz),
          cm(m * rank * Planes + maskrings + Blind), ev(m * Planes + Blind), next(off + cm + ev),
          leaf(!nd) {}
};
struct End {
    Vec er, es, ec, mask;
    K coeff{}, claim{};
};
using Challenges = vector<array<i8, 64>>;
Challenges draw(const Hash &tr, int m) {
    Challenges a(m);
    for (int i = 0; i < m; i++) {
        a[i] = sample_challenge_c64(tr, "fold", i);
        i64 l1 = 0;
        for (i8 c : a[i])
            l1 += std::abs(c);
        require(l1 == ChallengeL1);
    }
    return a;
}
Digits fold(const Digits &w, int n, const Challenges &a, bool sparse) {
    Digits z(n * 64);
    par_for(n, [&](int r) {
        for (size_t j = 0; j < a.size(); j++) {
            auto x = &w[64 * (j * n + r)];
            if (sparse && std::all_of(x, x + 64, [](i64 v) { return !v; }))
                continue;
            negacyclic_mul64_i64(a[j].data(), x, &z[64 * r]);
        }
    });
    return z;
}
struct Hop : Layout {
    Digits w, raw;
    Vec masks;
    Image t, cm_root, ev_root;
    End end;
    Challenges a;
    // Public magnitude limits: `in` per ring of the input vector, `sum[r]` for
    // ring r summed over the columns. The terminal response variance follows.
    vector<i64> in, sum;
    u64 var = 0;
    explicit Hop(Layout l) : Layout(l) {}
    // Limit on every coefficient of ring r of column j: input rings first,
    // then the packed terminal mask planes, then uniform blinds.
    i64 limit(int j, int r) const {
        if (r < h) {
            size_t i = size_t(j) * h + r;
            return i < in.size() ? in[i] : 0;
        }
        return leaf && r < h + maskrings ? Digit : Small;
    }
    // Every coefficient of ring r of fold(w, n, a) is at most ChallengeL1 * sum[r]
    // in magnitude, for every challenge. Returns the limits of the rings of `raw`.
    // At the leaf it fixes the response variance instead: rejection sampling with
    // M = exp(1 + 1/288) needs var >= 144 |shift|^2, and the smallest level of the
    // sampler's recurrence that covers the worst case is the one used.
    vector<i64> bound(vector<i64> limits) {
        in = std::move(limits);
        sum.assign(n, 0);
        for (int j = 0; j < m; j++)
            for (int r = 0; r < n; r++)
                sum[r] += limit(j, r);
        vector<i64> out;
        if (!leaf) {
            out.assign(next, Digit);
            for (int r = 0; r < n; r++) {
                i64 top = ChallengeL1 * sum[r];
                for (int i = 0; i + 1 < dz; i++)
                    top = (top + Digit) / Base;
                out[r * dz + dz - 1] = top;
            }
            return out;
        }
        u128 shift = 0;
        for (i64 v : sum)
            shift += 64 * u128(ChallengeL1 * v) * u128(ChallengeL1 * v);
        int level = 0;
        while (level < 17 && CdtGaussianSampler::variance_for_level(level) < 144 * shift)
            level++;
        var = CdtGaussianSampler::variance_for_level(level);
        // Covered, and fourteen standard deviations stay below q/2.
        require(var >= 144 * shift && 196 * u128(var) < u128(Q36 / 2) * (Q36 / 2));
        return out;
    }
    // The commitment root includes the zero-sum mask before any
    // coefficient of this step's linear combination is drawn.
    void bind(Wire &io, const Digits &x) {
        if (io.prove) {
            w.resize(m * n * 64);
            masks.resize((leaf ? m : 1) * maskrings / Planes * 8);
            Hash random("sparkprove/r36/libra/v3");
            random.put(secret());
            for (size_t j = 0; j < masks.size(); j++)
                masks[j] = sample_k0_36(random, "coefficient", j);
            for (int j = 0; j < m; j++) {
                int start = j * h * 64;
                i64 *dst = &w[j * n * 64];
                if (start < int(x.size()))
                    std::copy_n(&x[start], std::min(h * 64, int(x.size()) - start), dst);
                if (leaf)
                    for (int b = 0; b < maskrings / Planes; b++)
                        pack(&masks[(j * (maskrings / Planes) + b) * 8], dst + (h + b * Planes) * 64);
                randomize(dst + (n - (leaf ? 24 : 1)) * 64, leaf ? 24 * 64 : 64);
                for (int r = 0; r < n; r++)
                    for (int k = 0; k < 64; k++)
                        invariant(std::abs(dst[r * 64 + k]) <= limit(j, r));
            }
        }
        if (leaf) {
            t = io.image(id, w.data(), m, n, rank);
        } else {
            if (io.prove) {
                raw.resize(next * 64);
                auto c = commit(id, w.data(), m, n, rank, io.sparse);
                auto dst = raw.data() + off * 64;
                pack_image(c, dst);
                for (int b = 0; b < maskrings / Planes; b++)
                    pack(&masks[b * 8], dst + (m * rank + b) * Planes * 64);
                randomize(dst + (cm - Blind) * 64, Blind * 64);
            }
            cm_root = io.image(id + 1, io.prove ? &raw[off * 64] : nullptr, 1, cm, Root);
        }
    }
    // Row first, then the eight slots, then the column. This leaves
    // each column's ring evaluation in place at the row boundary.
    void reduce(Wire &io, Form f) {
        const int count = 1 << lg(m), height = 1 << rows, width = 1 << vars;
        Vec q, p, eval;
        if (io.prove) {
            q.resize(width);
            for (int j = 0; j < m; j++)
                for (int r = 0; r < h && 8 * (j * h + r) < int(f.q.size()); r++)
                    for (int s = 0; s < 8; s++)
                        q[(j * 8 + s) * height + r] = f.q[(j * h + r) * 8 + s];
        }
        Vec avg(2 * vars), local(count);
        int ms = maskrings / Planes * 8;
        if (io.prove) {
            p.resize(width);
            par_for(m, [&](int j) {
                for (int r = 0; r < h; r++) {
                    auto y = to_slots(&w[(j * n + r) * 64]);
                    for (int s = 0; s < 8; s++)
                        p[(j * 8 + s) * height + r] = y[s];
                }
            });
            if (leaf) {
                masks.resize(count * ms);
                for (int j = 0; j < m; j++)
                    for (int i = 0; i < 2 * slots; i++)
                        avg[i] = avg[i] + masks[j * ms + i];
                for (K &v : avg)
                    v = v.scale(Q36 - (Q36 - 1) / count);
            } else
                avg = masks;
        }
        end.claim = f.target;
        Vec r;
        K prev{};
        for (int i = 0, len = width; i < vars; i++, len /= 2) {
            bool cubic = leaf && i >= slots;
            K at{}, leading{}, third{};
            if (io.prove) {
                int blocks = std::max(1, len / 4096);
                vector<array<K, 2>> parts(blocks);
                par_for(blocks, [&](int b) {
                    K x{}, y{};
                    for (int j = len * b / blocks; j < len * (b + 1) / blocks; j += 2) {
                        x = x + p[j] * q[j];
                        y = y + (p[j + 1] - p[j]) * (q[j + 1] - q[j]);
                    }
                    parts[b] = {x, y};
                });
                for (auto &part : parts) {
                    at = at + part[0];
                    leading = leading + part[1];
                }
                if (!cubic) {
                    at = at + (prev - avg[2 * i].scale((Q36 + 1) / 2)).scale(len / 2);
                    leading = leading + avg[2 * i + 1].scale(len / 2);
                } else
                    for (int j = 0; j < len; j += 2) {
                        at = at + local[j];
                        leading = leading + masks[j * ms + slots + i];
                        third = third + (masks[(j + 1) * ms + slots + i] - masks[j * ms + slots + i]);
                    }
            }
            io.send(at);
            io.send(leading);
            if (cubic)
                io.send(third);
            K x = io.coin("round", i), b = x * (x - K::one()), u = x - scalar((Q36 + 1) / 2);
            end.claim = at + x * (end.claim - at - at) + b * (leading + x * third);
            r.push_back(x);
            if (!cubic)
                end.mask.push_back(u);
            end.mask.push_back(b);
            if (!io.prove)
                continue;
            if (!cubic) {
                prev = prev + u * avg[2 * i] + b * avg[2 * i + 1];
                if (leaf)
                    for (int j = 0; j < m; j++)
                        local[j] = local[j] + u * masks[j * ms + 2 * i] + b * masks[j * ms + 2 * i + 1];
            } else
                for (int j = 0; j < len / 2; j++) {
                    for (int k = slots + i; k < nmask; k++) {
                        K y = masks[2 * j * ms + k];
                        masks[j * ms + k] = y + x * (masks[(2 * j + 1) * ms + k] - y);
                    }
                    local[j] = local[2 * j] + x * (local[2 * j + 1] - local[2 * j]) +
                               b * masks[j * ms + slots + i];
                }
            // Power-of-two waves avoid overlapping reads and writes.
            auto compact = [&](int j) {
                p[j] = p[2 * j] + x * (p[2 * j + 1] - p[2 * j]);
                q[j] = q[2 * j] + x * (q[2 * j + 1] - q[2 * j]);
            };
            int prefix = std::min(2048, len / 2);
            for (int j = 0; j < prefix; j++)
                compact(j);
            for (int j = prefix; j < len / 2; j *= 2)
                par_for(j, [&](int k) { compact(j + k); });
            if (i + 1 == rows)
                eval.assign(p.begin(), p.begin() + m * 8);
        }
        end.er = build_eq_k0_36({r.data(), size_t(rows)});
        end.es = build_eq_k0_36({r.data() + rows, 3});
        end.ec = build_eq_k0_36({r.data() + slots, size_t(vars - slots)});
        if (io.prove)
            end.coeff = q[0];
        else {
            Vec partial(m);
            par_for(m, [&](int j) {
                K v{};
                for (int s = 0; s < 8; s++) {
                    Dot dot;
                    int used = std::min(h, int(f.q.size() / 8) - j * h);
                    for (int a = 0; a < used; a++)
                        dot.add(end.er[a], f.q[8 * (j * h + a) + s].c.data());
                    v = v + dot.value() * end.es[s];
                }
                partial[j] = v * end.ec[j];
            });
            for (K v : partial)
                end.coeff = end.coeff + v;
        }
        if (leaf)
            return;
        if (io.prove) {
            for (int j = 0; j < m; j++)
                pack(&eval[8 * j], &raw[(off + cm + j * Planes) * 64]);
            randomize(&raw[(next - Blind) * 64], Blind * 64);
        }
        ev_root = io.image(id + 2, io.prove ? &raw[(off + cm) * 64] : nullptr, 1, ev, Root);
        a = draw(io.tr, m);
        if (io.prove) {
            auto z = fold(w, n, a, io.sparse);
            for (int j = 0; j < n * 64; j++)
                split(z[j], &raw[(j / 64 * dz) * 64 + j % 64], dz, Base);
            Digits().swap(w);
        }
    }
    Form equations(const Wire &io) const {
        Form f(next);
        f.bind(io, id + 1, off, cm, cm_root.data());
        f.bind(io, id + 2, off + cm, ev, ev_root.data());
        K b = io.coin("sumcheck endpoint");
        f.target = f.target + b * end.claim;
        for (int j = 0; j < nmask; j++)
            f.plane(off + (m * rank + j / 8) * Planes, j % 8, b * end.mask[j]);
        auto alpha = coins(io, id, rank);
        Vec adj(8 * n);
        project(id, n, alpha, adj.data());
        auto y = coins(io, id + 3, 1)[0];
        for (int r = 0; r < n; r++)
            for (int s = 0; s < 8; s++)
                f.plane(r * dz, s, adj[8 * r + s] + (r < h ? y[s] * end.er[r] : K{}), dz);
        for (int j = 0; j < m; j++) {
            i64 c[64];
            std::copy_n(a[j].data(), 64, c);
            auto freq = to_slots(c);
            for (int s = 0; s < 8; s++) {
                for (int k = 0; k < rank; k++)
                    f.plane(off + (j * rank + k) * Planes, s, K{} - alpha[k][s] * freq[s]);
                f.plane(off + cm + j * Planes, s, b * end.coeff * end.ec[j] * end.es[s] - y[s] * freq[s]);
            }
        }
        return f;
    }
    // The same slot functional acts on a data column, the Gaussian
    // nonce and the response. The last 24 rings only blind the image.
    Slots evaluate(const i64 *x) const {
        Slots out{};
        for (int r = 0; r < h; r++) {
            auto v = to_slots(x + 64 * r);
            for (int s = 0; s < 8; s++)
                out[s] = out[s] + v[s] * end.er[r];
        }
        for (int s = 0; s < 8; s++)
            out[s] = out[s] * end.es[s] * end.coeff;
        for (int r = 0; r < maskrings; r += Planes) {
            Slots m{};
            for (int j = Planes - 1; j >= 0; j--) {
                auto v = to_slots(x + (h + r + j) * 64);
                for (int s = 0; s < 8; s++)
                    m[s] = m[s].scale(Base) + v[s];
            }
            for (int s = 0; s < 8 && r / Planes * 8 + s < nmask; s++)
                out[s] = out[s] + m[s] * end.mask[r / Planes * 8 + s];
        }
        return out;
    }
    Seed digest(const Wire &io, const Image &a, const Slots &b) const {
        Hash h = io.tr;
        h.bytes(a.data(), a.size() * sizeof(u64));
        h.put(b);
        return h.digest();
    }
    bool bounded(const Digits &z) const {
        u128 total = 0;
        for (i64 v : z) {
            u128 sq = u128(i128(v) * v);
            if (sq > 196 * u128(var))
                return false;
            total += sq;
        }
        return 3 * total <= 4 * u128(z.size()) * var;
    }
    void finish(Wire &io) const {
        vector<Slots> e(m);
        K result{};
        for (int j = 0; j < m; j++) {
            if (io.prove)
                e[j] = evaluate(&w[j * n * 64]);
            for (auto &a : e[j]) {
                io.send(a);
                result = result + a * end.ec[j];
            }
        }
        if (!io.prove)
            require(result == end.claim);
        io.profile("leaf");
        Seed d{};
        Digits z(64 * n);
        if (io.prove) {
            // An attempt ends in acceptance with probability 1/M up to the
            // negligible tails cut by `bounded`, whatever the witness and the
            // challenge, so 256 attempts all fail with probability below 2^-160.
            for (int tries = 0;; tries++) {
                invariant(tries < 256);
                // Assign independent seeds to stripes before dispatch. Worker
                // scheduling must not affect which stream a stripe uses.
                array<Seed, 12> seeds;
                for (auto &s : seeds)
                    s = secret();
                par_for(12, [&](int i) {
                    auto l = i * z.size() / 12, r = (i + 1) * z.size() / 12;
                    spark_noise(z.data() + l, r - l, var, seeds[i].data());
                });
                auto c = commit(id, z.data(), 1, n, rank, false);
                d = digest(io, c, evaluate(z.data()));
                Hash h = io.tr;
                h.put(d);
                auto shift = fold(w, n, draw(h, m), io.sparse);
                u128 norm = 0;
                for (size_t j = 0; j < z.size(); j++) {
                    invariant(std::abs(shift[j]) <= ChallengeL1 * sum[j / 64]);
                    norm += i128(shift[j]) * shift[j];
                    z[j] += shift[j];
                }
                // Implied by the line above and the choice of var. Which
                // challenge was drawn never decides whether to draw again.
                invariant(144 * norm <= var);
                if (bounded(z) && spark_accept(z.data(), shift.data(), z.size(), var))
                    break;
            }
            io.out.put_bytes(d.data(), 32);
            io.out.put_golomb_rice(z.data(), z.size());
        } else {
            require(io.in.get_bytes(d.data(), 32));
            size_t pos = io.in.byte_pos;
            require(io.in.get_golomb_rice(z.data(), z.size()) && io.in.at_exact_end() && bounded(z));
            // Enforce the shortest Rice parameter as well as zero tail padding.
            BitWriter canonical;
            canonical.put_golomb_rice(z.data(), z.size());
            require(canonical.buf.size() == io.in.len - pos &&
                    std::equal(canonical.buf.begin(), canonical.buf.end(), io.in.data + pos));
            auto c = commit(id, z.data(), 1, n, rank, false);
            auto b = evaluate(z.data());
            Hash h = io.tr;
            h.put(d);
            auto chal = draw(h, m);
            for (int j = 0; j < m; j++) {
                i64 v[64];
                std::copy_n(chal[j].data(), 64, v);
                auto freq = to_slots(v);
                for (int s = 0; s < 8; s++) {
                    b[s] = b[s] - freq[s] * e[j][s];
                    for (int k = 0; k < rank; k++) {
                        auto x = c.data() + 64 * k + 8 * s;
                        auto y = residue(x) - freq[s] * residue(&t[64 * (j * rank + k) + 8 * s]);
                        std::copy(y.c.begin(), y.c.end(), x);
                    }
                }
            }
            require(d == digest(io, c, b));
        }
        io.profile("response");
    }
};
void cascade(Wire &io, const Bridge &bridge) {
    constexpr int cols[] = {16, 8, 6, 5, 6}, ranks[] = {22, 20, 19, 18, 20}, planes[] = {3, 2, 2, 2, 0};
    std::unique_ptr<Hop> prev;
    // Base-85 data, quotient and carry digits, then the base-149 lift pad.
    vector<i64> limits(bridge.rings, Small);
    std::fill(limits.end() - Pad, limits.end(), Digit);
    for (int step = 0; step < 5; step++) {
        auto hop = std::make_unique<Hop>(
            Layout(step, prev ? prev->next : bridge.rings, cols[step], ranks[step], planes[step]));
        limits = hop->bound(std::move(limits));
        hop->bind(io, prev ? prev->raw : bridge.witness);
        Form f = prev ? prev->equations(io) : bridge.equations(io);
        hop->reduce(io, std::move(f));
        io.profile("fold");
        if (hop->leaf)
            hop->finish(io);
        prev = std::move(hop);
    }
}
} // namespace
extern "C" bool spark_bind(size_t index, const int8_t *digits, size_t len, uint64_t *out,
                           bool constant_time_zk, bool amx) noexcept {
    try {
        require(len && len % 64 == 0 && len <= 2000000);
        if (amx)
            require(std::all_of(digits, digits + len, [](i8 v) { return -Small <= v && v <= Small; }));
        auto image = amx ? bind_amx(int(index), digits, int(len / 64), !constant_time_zk)
                         : commit(int(index), digits, 1, int(len / 64), Root, !constant_time_zk);
        std::copy(image.begin(), image.end(), out);
        return true;
    } catch (...) {
        return false;
    }
}
extern "C" size_t spark_open(bool prove, bool constant_time_zk, const uint8_t *seed, const int8_t *data,
                             const uint64_t *images, const uint64_t *weights, const uint64_t *target,
                             size_t count, size_t len, uint8_t *bytes, size_t size) noexcept {
    try {
        Wire io(prove, constant_time_zk, seed, bytes, size);
        Bridge bridge(io, data, images, weights, target, int(count), int(len));
        io.profile("prepare");
        cascade(io, bridge);
        if (!prove)
            return io.in.byte_pos;
        require(io.out.buf.size() <= size);
        std::copy(io.out.buf.begin(), io.out.buf.end(), bytes);
        return io.out.buf.size();
    } catch (...) {
        return 0;
    }
}
