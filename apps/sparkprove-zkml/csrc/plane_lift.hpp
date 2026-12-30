// Included by the native app's R36 cascade. Keep the other consumer of
// cap.cpp on its own wire domain and original cross-field check.
extern "C" void spark_lift_order(size_t, size_t, size_t, uint32_t *, size_t);

// Work with integer convolution in the same radix as the commitments.
// For each component, W_j and P have 10 digits. Q has 14 signed digits.
//   sum_j W_j(X) D_j(X) - P(X) Q(X) - T(X) = (85-X) C(X)
// Checking all 23 coefficients and setting both exterior carries to
// zero gives the required equation at X=85, including negative inputs.
constexpr int Limbs = 10, Quot = 14, Width = Limbs + Quot - 1, Reps = 5;
constexpr int Checks = 3 * Width, PerComponent = Quot + 5 * (Width - 1);
constexpr int Aux = ceildiv(3 * PerComponent, 64), Pad = Planes;
constexpr i64 Top = 4000000;
constexpr i64 MaxAux = Top * Small + (85LL * 85 * 85 * 85 - 1) / 2;
constexpr i64 MaxSum = 2000000LL * Small * 84 + Limbs * 84 * Small + 84;
static_assert(MaxSum + MaxAux * 86 < i64(Q36 / 2));
static_assert(MaxSum / 84 < Top * Small);
static_assert(2LL * (2000000LL * Small + 1) < 85LL * 85 * 85 * 85 * 85);
static_assert(Aux == 6);
using Expansion = array<uint8_t, Limbs>;
Expansion expand85(u64 x) {
    Expansion a;
    for (auto &v : a) {
        v = x % 85;
        x /= 85;
    }
    return a;
}

struct Bridge {
    int count, prefix, digits, rings;
    const u64 *images, *target;
    vector<uint32_t> order;
    struct Row {
        int first = -1;
        int plane = 0;
    };
    vector<Row> rows;
    vector<array<Expansion, 3>> weights;
    Digits witness;

    Bridge(const Wire &io, const i8 *x, const u64 *img, const u64 *w, const u64 *v, int cnt, int n, int folded)
        : count(cnt), prefix(n - 2 * folded),
          digits(cnt * (10 * C + 64 * Blind) + 3 * prefix + 5 * folded + 64 * Blind),
          rings(digits / 64 + Aux + Pad), images(img), target(v) {
        require(prefix >= 0 && folded > 0 && (prefix | folded) % 64 == 0 && digits <= 2000000);
        order.resize(digits / 64);
        spark_lift_order(cnt, n, folded, order.data(), order.size());
        rows.resize(order.size());
        weights.resize(count * C + prefix + folded);
        if (io.prove)
            witness.resize(rings * 64);
        const int stride = C * 10 / 64 + Blind;
        par_for(count + 1, [&](int i) {
            int r = i * stride;
            for (int j = 0; j < (i < count ? C : prefix + folded); j += 64) {
                int planes = i < count ? 10 : (j < prefix ? 3 : 5);
                for (int k = 0; k < planes; k++)
                    rows[r + k] = {i * C + j, k};
                for (int l = 0; l < 64; l++) {
                    int index = i * C + j + l;
                    for (int c = 0; c < 3; c++)
                        weights[index][c] = expand85(w[3 * index + c]);
                    if (io.prove)
                        for (int k = 0; k < planes; k++)
                            witness[64 * order[r + k] + l] = x[64 * (r + k) + l];
                }
                r += planes;
            }
            if (io.prove)
                for (int k = 0; k < Blind; k++)
                    std::copy_n(x + 64 * (r + k), 64, &witness[64 * order[r + k]]);
        });
        if (!io.prove)
            return;
        for (int c = 0; c < 3; c++) {
            array<i64, Width> sums{};
            const auto t = expand85(target[c]), mod = expand85(P);
            for (int j = 0; j < Limbs; j++)
                sums[j] = -t[j];
            for (int r = 0; r < digits / 64; r++) {
                if (rows[r].first < 0)
                    continue;
                for (int l = 0; l < 64; l++) {
                    const auto &a = weights[rows[r].first + l][c];
                    i64 d = witness[64 * order[r] + l];
                    for (int j = 0; j < Limbs; j++)
                        sums[rows[r].plane + j] += d * a[j];
                }
            }
            // Divide in radix 85. The running remainder stays below p
            // without constructing the full (up to 150-bit) dividend.
            i128 quotient = 0, rem = 0;
            for (int j = Width - 1; j >= 0; j--) {
                rem = rem * 85 + sums[j];
                quotient = quotient * 85 + rem / i128(P);
                rem %= i128(P);
            }
            auto *dst = &witness[digits + c * PerComponent];
            for (int k = 0; k < Quot; k++) {
                dst[k] = ((quotient % 85 + 127) % 85) - 42;
                quotient = (quotient - dst[k]) / 85;
                for (int j = 0; j < Limbs; j++)
                    sums[k + j] -= dst[k] * mod[j];
            }
            invariant(!quotient);
            i64 carry = 0;
            for (int j = 0; j < Width - 1; j++) {
                carry = (sums[j] + carry) / 85;
                i64 z = carry;
                auto *p = dst + Quot + 5 * j;
                p[4] = z / Top;
                z %= Top;
                for (int k = 0; k < 4; k++) {
                    p[k] = ((z % 85 + 127) % 85) - 42;
                    z = (z - p[k]) / 85;
                }
                invariant(!z && std::abs(p[4]) <= Small);
            }
        }
        Hash h("sparkprove/r36/lift/v5");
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
        const int stride = C * 10 / 64 + Blind;
        for (int i = 0; i <= count; i++) {
            int at = i * stride;
            int n = i < count ? stride : digits / 64 - at;
            int rank = i < count ? Root : FinalRoot;
            auto alpha = coins(t, i, rank);
            Vec tmp(8 * n);
            project(i, n, alpha, tmp.data());
            for (int j = 0; j < rank * 8; j++)
                f.target = f.target + alpha[j / 8][j % 8] * residue(images + i * Root * 64 + 8 * j);
            // The same permutation applies to the public functional
            // and the witness, including all blinding rings.
            for (int r = 0; r < n; r++)
                std::copy_n(&tmp[8 * r], 8, &f.q[8 * order[at + r]]);
        }

        array<array<u64, Checks>, Reps> beta;
        array<array<u64, Aux * 64>, Reps> extra{};
        array<K, Reps> lift{};
        array<u64, Reps> pad{};
        auto mod = expand85(P);
        for (int rep = 0; rep < Reps; rep++) {
            for (int j = 0; j < Checks; j++)
                beta[rep][j] = t.coin("limb equation", rep * Checks + j).c[0];
            for (int c = 0; c < 3; c++) {
                const auto a = expand85(target[c]);
                auto *b = beta[rep].data() + c * Width;
                auto *v = extra[rep].data() + c * PerComponent;
                for (int i = 0; i < Limbs; i++) {
                    lift[rep].c[0] = q36_add(lift[rep].c[0], q36_mul(b[i], a[i]));
                    for (int k = 0; k < Quot; k++)
                        v[k] = q36_sub(v[k], q36_mul(b[i+k], mod[i]));
                }
                constexpr u64 power[] = {1, 85, 7225, 614125, Top};
                for (int j = 0; j < Width - 1; j++) {
                    auto z = q36_sub(b[j+1], q36_mul(85, b[j]));
                    for (int k = 0; k < 5; k++)
                        v[Quot + 5*j + k] = q36_mul(z, power[k]);
                }
            }
            pad[rep] = t.coin("zero trace", rep).c[0];
        }
        const int data = digits / 64;
        const int total = data + Aux;
        array<Vec, Reps> dual;
        for (auto &v : dual)
            v.resize(8 * total);
        par_for(total, [&](int r) {
            if (r < data && rows[r].first < 0)
                return;
            int dst = r < data ? int(order[r]) : r;
            for (int rep = 0; rep < Reps; rep++) {
                u64 v[64];
                if (r < data) {
                    const auto [first, plane] = rows[r];
                    for (int l = 0; l < 64; l++) {
                        u64 x = 0;
                        for (int c = 0; c < 3; c++)
                            for (int j = 0; j < Limbs; j++)
                                x += weights[first+l][c][j] * beta[rep][c*Width + plane+j];
                        v[l] = q36_reduce(x);
                    }
                } else {
                    std::copy_n(&extra[rep][(r - data) * 64], 64, v);
                }
                auto slots = ring36().vec64_to_k0_dual(v);
                std::copy(slots.begin(), slots.end(), dual[rep].begin() + 8 * dst);
            }
        });
        if (t.prove) {
            constexpr int workers = 12;
            vector<array<Dot, Reps>> sums(workers);
            par_for(workers, [&](int tid) {
                for (int r = total * tid / workers; r < total * (tid+1) / workers; r++) {
                    auto x = to_slots(&witness[r*64]);
                    for (int rep = 0; rep < Reps; rep++)
                        for (int s = 0; s < 8; s++)
                            sums[tid][rep].add(dual[rep][r*8+s], x[s].c.data());
                }
            });
            for (int rep = 0; rep < Reps; rep++) {
                K full{};
                for (auto &part : sums)
                    full = full + part[rep].value();
                u64 z = pad[rep];
                for (int j = 0; j < Planes; j++) {
                    full = full + to_slots(&witness[(total+j)*64])[rep].scale(z);
                    z = q36_mul(z, Base);
                }
                for (int j = 1; j < 8; j++)
                    lift[rep].c[j] = full.c[j];
            }
        }
        for (auto &v : lift)
            t.field(v.c.data() + 1, 7);
        array<K, Reps> mu;
        for (int rep = 0; rep < Reps; rep++) {
            mu[rep] = t.coin("combine lifts", rep);
            f.plane(total, rep, mu[rep].scale(pad[rep]));
            f.target = f.target + mu[rep] * lift[rep];
        }
        par_for(total, [&](int r) {
            for (int j = 8*r; j < 8*r+8; j++) {
                Dot dot;
                for (int rep = 0; rep < Reps; rep++)
                    dot.add(mu[rep], dual[rep][j].c.data());
                f.q[j] = f.q[j] + dot.value();
            }
        });
        return f;
    }
};
