#pragma once
// Both account and byte LogUp trees use the same fractional gate. The
// transcript and terminal evaluations stay inside the witness process.
namespace logup {
using Cubic = std::array<Fp3, 4>;
inline Fp3 gate(Pair a, Pair b, Fp3 rho) {
    return a[0] * b[1] + a[1] * b[0] + rho * a[1] * b[1];
}
struct Evaluation {
    std::vector<Fp3> point;
    Pair claim;
};

// Keep the tree on the device and use disjoint fold destinations: each
// sumcheck round reads four child fractions and emits two.
struct Workspace {
    SharedBuf<Pair> tree{4 * H, true}, f{2 * H, true}, next{2 * H, true};
    SharedBuf<Fp3> eq{H, true}, weights{H, true};
    SharedBuf<Cubic> parts{H / 512, true};
    Pair *leaves(size_t n) {
        require(n >= 2 && std::has_single_bit(n) && n <= 2 * H, "LogUp dimensions");
        return tree.p + n;
    }
    Evaluation reduce(Hash &tr, size_t size, string_view fault, bool bytes) {
        Commands cmd;
        for (size_t n = size / 2; n; n /= 2)
            cmd.add("slot_fraction", (n + 127) / 128, 128, n, [&](auto enc) {
                [enc setBuffer:tree.mtl offset:2 * n * sizeof(Pair) atIndex:0];
                [enc setBuffer:tree.mtl offset:n * sizeof(Pair) atIndex:1];
            });
        cmd.flush();
        Pair claim = tree[1];
        require(claim[0] == Fp3{} && claim[1] != Fp3{}, bytes ? "byte LogUp" : "account LogUp");
        tr.put(claim);
        std::vector<Fp3> point;
        for (size_t layer = 1; layer < size; layer *= 2) {
            Fp3 rho = SampleFp3(tr).field();
            Fp3 target = claim[0] + rho * claim[1];
            auto basis = build_eq_fp3(point);
            require(basis.size() == layer, "GKR layer dimensions");
            std::copy_n(basis.data(), layer, eq.p);
            std::copy_n(tree.p + 2 * layer, 2 * layer, f.p);
            Fp3 equality = Fp3::one();
            std::vector<Fp3> rnext;
            for (size_t n = layer / 2; n; n /= 2) {
                const size_t blocks = (n + 511) / 512;
                Cubic g{};
                // Below a threadgroup the command round trip dominates.
                // Consume the previous Metal fold once and finish in place.
                if (n < 512) {
                    cmd.flush();
                    for (size_t i = 0; i < n; ++i) {
                        Pair a = f[4 * i], b = f[4 * i + 1], da{}, db{};
                        for (int k = 0; k < 2; ++k) {
                            da[k] = f[4 * i + 2][k] - a[k];
                            db[k] = f[4 * i + 3][k] - b[k];
                        }
                        Fp3 u = gate(a, b, rho), v = gate(da, b, rho) + gate(a, db, rho),
                            w = gate(da, db, rho);
                        Fp3 x = eq[2 * i], dx = eq[2 * i + 1] - x;
                        g[0] = g[0] + u * x;
                        g[1] = g[1] + v * x + u * dx;
                        g[2] = g[2] + w * x + v * dx;
                        g[3] = g[3] + w * dx;
                    }
                } else {
                    cmd.add("slot_cubic", blocks, 128, n, [&](auto enc) {
                        [enc setBuffer:f.mtl offset:0 atIndex:0];
                        [enc setBuffer:eq.mtl offset:0 atIndex:1];
                        [enc setBuffer:parts.mtl offset:0 atIndex:2];
                        [enc setBytes:&rho length:sizeof(rho) atIndex:3];
                    });
                    cmd.flush();
                    for (size_t i = 0; i < blocks; i++)
                        for (int k = 0; k < 4; k++)
                            g[k] = g[k] + parts[i][k];
                }
                if (fault == (bytes ? "byte_gkr" : "gkr") && layer == size / 2 && rnext.empty())
                    g[1] = g[1] + Fp3::one();
                require(g[0] + g[0] + g[1] + g[2] + g[3] == target,
                        bytes ? "byte GKR round" : "account GKR round");
                tr.put(g);
                auto r = SampleFp3(tr).field(), z = point[rnext.size()];
                equality = equality * (Fp3::one() - z - r + (z * r).times(2));
                rnext.push_back(r);
                target = g[0] + r * (g[1] + r * (g[2] + r * g[3]));
                if (n < 512) {
                    for (size_t i = 0; i < n; ++i) {
                        weights[i] = eq[2 * i] + r * (eq[2 * i + 1] - eq[2 * i]);
                        for (int j = 0; j < 2; ++j)
                            for (int k = 0; k < 2; ++k) {
                                Fp3 a = f[4 * i + j][k];
                                next[2 * i + j][k] = a + r * (f[4 * i + j + 2][k] - a);
                            }
                    }
                } else
                    cmd.add("slot_gkr_fold", (n + 127) / 128, 128, n, [&](auto enc) {
                        [enc setBuffer:f.mtl offset:0 atIndex:0];
                        [enc setBuffer:eq.mtl offset:0 atIndex:1];
                        [enc setBuffer:next.mtl offset:0 atIndex:2];
                        [enc setBuffer:weights.mtl offset:0 atIndex:3];
                        [enc setBytes:&r length:sizeof(r) atIndex:4];
                    });
                std::swap(f, next);
                std::swap(eq, weights);
            }
            cmd.flush();
            require(target == equality * gate(f[0], f[1], rho), "GKR terminal");
            tr.put(f[0]);
            tr.put(f[1]);
            auto r = SampleFp3(tr).field();
            for (int k = 0; k < 2; k++)
                claim[k] = f[0][k] + r * (f[1][k] - f[0][k]);
            rnext.insert(rnext.begin(), r);
            point = std::move(rnext);
        }
        return {std::move(point), claim};
    }
};
} // namespace logup
