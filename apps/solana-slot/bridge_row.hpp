#pragma once
#include "bridge.hpp"

namespace slot {
using namespace paired;
struct BridgeRow {
    Weights block, tail;
    vector<int> weight;
    BridgeRow(const Digest &leaf, int height, SampleFp3 &coins)
        : block(H), tail(bridge::extra), weight(bridge::signs(leaf, height / H)) {
        using namespace bridge;
        static const PublicKey key(SharedBlockB4Key(rank, false));
        // Split X^256+1 into four residue classes modulo 4. For input
        // coefficient 4i+s, the transpose uses the negacyclic shift by s
        // of the output weights, followed by four R64 correlations.
        vector<FR> shifted(2 * rank * 4 * 4);
        auto word = [&](int base, int bits, F v, bool sign) {
            for (int k = 0; k < bits; ++k) {
                F x = v.times(1LL << k);
                tail[base + k] = tail[base + k] + (sign && k == bits - 1 ? F{} - x : x);
            }
        };
        for (int h = 0; h < 2 * rank; ++h) {
            F u[256];
            for (int i = 0; i < 256; ++i) {
                u[i] = coins.field();
                int j = 256 * h + i;
                word(residue + 32 * j, 31, F{} - u[i], false);
                word(quotient + 32 * j, 30, u[i].times(-i64(P_B4[h / rank])), true);
                word(16 * (secrets * 256 + j % width), 16, u[i], true);
            }
            for (int s = 0; s < 4; ++s)
                for (int t = 0; t < 4; ++t) {
                    F a[D];
                    for (int i = 0; i < D; ++i) {
                        int j = 4 * i + t + s;
                        a[i] = j < 256 ? u[j] : F{} - u[j - 256];
                    }
                    shifted[16 * h + 4 * s + t] = spectra(a);
                }
        }
        par_for(inputs, [&](int k) {
            FR acc[4]{};
            for (int h = 0; h < 2 * rank; ++h) {
                const u32 *a = key.coeff.data() + ((h / rank * inputs + k) * rank + h % rank) * 256;
                for (int t = 0; t < 4; ++t) {
                    Poly v;
                    for (int i = 0; i < D; ++i)
                        v[i] = a[4 * i + t];
                    auto f = fft(v);
                    for (int s = 0; s < 4; ++s)
                        mac(acc[s], f, shifted[16 * h + 4 * s + t], true);
                }
            }
            for (int s = 0; s < 4; ++s) {
                F a[D];
                decode(acc[s], a);
                for (int i = 0; i < D; ++i) {
                    int j = k * 256 + 4 * i + s;
                    if (j < H)
                        block[j] = a[i];
                    else
                        word(16 * (j - H), 16, a[i], true);
                }
            }
        });
    }
    void expand(Weights &row) const {
        par_for(weight.size(), [&](int b) {
            F *p = row.data() + b * H;
            for (int j = 0; j < H; ++j)
                p[j] = weight[b] > 0 ? p[j] + block[j] : p[j] - block[j];
        });
        for (size_t j = 0; j < tail.size(); ++j)
            row[weight.size() * H + j] = row[weight.size() * H + j] + tail[j];
    }
    Weights contract(const array<Weights, 3> &v) const {
        Weights out((H + tail.size()) / D);
        par_for(out.size(), [&](int i) {
            auto p = i * D < H ? block.data() + i * D : tail.data() + (i * D - H);
            out[i] = paired::Point::rowDot(p, v);
        });
        return out;
    }
};
} // namespace slot
