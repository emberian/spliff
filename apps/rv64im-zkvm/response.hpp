#pragma once
#include "outer.hpp"

namespace paired {
constexpr int tailCols = 3;
inline Fold terminalChallenge(const Digest &digest) {
    Hash h("spliff/paired/cdt-challenge/v2");
    h.put(digest);
    return Fold(tailCols, h);
}
inline void response(Wire &w, span<i64> z) {
#ifdef RV_RUNS
    // Fixed Rice parameter for the level-17 sampler. The checked infinity
    // bound limits the unary quotient to 15. Reject extra zero padding.
    for (i64 &v : z) {
        u64 zz = w.prove ? (u64(v) << 1) ^ u64(v >> 63) : 0;
        u64 high = 0;
        for (;;) {
            u64 more = high < (zz >> 30);
            w.binary(more, 1);
            if (!more)
                break;
            require(++high <= 15, "terminal quotient");
        }
        u64 low = zz & ((1ull << 30) - 1);
        w.binary(low, 30);
        zz = (high << 30) | low;
        v = i64(zz >> 1) ^ -i64(zz & 1);
    }
    w.flush();
#else
    // 4 signed 34-bit coordinates per 17 bytes. There are no slack bits.
    for (size_t i = 0; i < z.size(); i += 4) {
        u8 hi = 0;
        for (int k = 0; k < 4; ++k) {
            u32 lo = u32(z[i + k]);
            w.data(&lo, 4);
            hi |= u8((u64(z[i + k]) >> 32) & 3) << (2 * k);
            z[i + k] = lo;
        }
        w.data(&hi, 1);
        for (int k = 0; k < 4; ++k) {
            int h = (hi >> (2 * k)) & 3;
            z[i + k] += (h < 2 ? h : h - 4) * i64(1ULL << 32);
        }
    }
#endif
    require(terminalBounds(z), "terminal bounds");
}
inline void gaussian(span<i64> dst) {
    auto seed = os_urandom_32();
    par_for(24, [&](int k) {
        Hash h("spliff/paired/noise/v2");
        h.put(seed);
        h.put(k);
        CdtGaussianSampler g(h.digest());
        auto lo = dst.size() * k / 24, hi = dst.size() * (k + 1) / 24;
        g.fill_gaussian(dst.data() + lo, hi - lo, level);
    });
}
inline void proveResponse(Wire &w, Transcript &tr, const Data &x, span<const Matrix *> keys, int len) {
    SharedBuf<i64> mask(len, true);
    vector<i64> z(len), shift(len);
    for (int retry = 0; retry < 128; ++retry) {
        gaussian({mask.p, mask.n});
        Hash h = tr.draw("spliff/paired/response/v2");
        for (auto k : keys) {
            auto u = commit(*k, mask);
            h.bytes(u.data(), u.size() * 8);
        }
        auto hash = h.digest();
        auto c = terminalChallenge(hash);
        std::fill(shift.begin(), shift.end(), 0);
        for (int j = 0; j < tailCols; ++j)
            for (int i = 0; i < len; i += D) {
                auto p = x.p + j * len + i;
                for (int k = 0; k < D; ++k) {
                    int v = c.c[j * D + k];
                    for (int a = 0; a < D - k; ++a)
                        shift[i + k + a] += p[a] * v;
                    for (int a = D - k; a < D; ++a)
                        shift[i + k + a - D] -= p[a] * v;
                }
            }
        // The sampler requires sigma^2 >= 144 ||shift||^2.
        if (!bounded(shift, linfLimit, variance() / shiftRatio))
            continue;
        for (int i = 0; i < len; ++i)
            z[i] = mask[i] + shift[i];
        CdtGaussianSampler reject(os_urandom_32());
        if (terminalBounds(z) && reject.accept_shifted(z.data(), shift.data(), len, variance())) {
            w.data(hash.data(), 32);
            response(w, z);
            return;
        }
    }
    throw std::runtime_error("Gaussian retry cap");
}
inline void verifyResponse(Wire &w, Transcript &tr, span<const Matrix *> keys, span<Values> commitments,
                           int len) {
    Digest hash;
    w.data(hash.data(), 32);
    auto c = terminalChallenge(hash);
    vector<i64> z(len);
    response(w, z);
    Hash h = tr.draw("spliff/paired/response/v2");
    vector<Ring> freq(len / D);
    par_for(len / D, [&](int i) {
        Poly p;
        for (int k = 0; k < D; ++k)
            p[k] = fp61_from_signed(z[i * D + k]);
        freq[i] = fft(p);
    });
    vector<Poly> images;
    vector<std::pair<int, int>> indices;
    for (int i = 0; i < int(keys.size()); ++i)
        for (int k = 0; k < keys[i]->h; ++k)
            indices.emplace_back(i, k);
    images.resize(indices.size());
    par_for(indices.size(), [&](int t) {
        auto [i, k] = indices[t];
        auto &a = *keys[i];
        Ring r{};
        for (int j = 0; j < a.n; ++j)
            mac(r, a.at(k, j), freq[j]);
        for (int j = 0; j < tailCols; ++j) {
            Poly p;
            std::copy_n(&commitments[i][(j * a.h + k) * D], D, p.begin());
            Ring y = fft(p);
            for (int l = 0; l < 32; ++l)
                r[l] = r[l] - c.f[j][l] * y[l];
        }
        images[t] = ifft(r);
    });
    for (auto &image : images)
        h.put(image);
    require(h.digest() == hash, "terminal challenge");
}

// The trace of the matrix U_ij = q_i^* x_j (constant coefficient)
// is exactly the prior scalar claim. Open every column of [A; q^*]
// jointly. Before sampling q, append three masking rings per row
// and column with only sum_i pad[i,i,k][0] = 0 for each k. Independent
// transcript weights enforce these sums and mask the other coefficients.
inline void terminal(Keys &keys, Wire &w, Transcript &tr, Data &data, int n, const Equations &equations) {
    int l = ceildiv(n, D * tailCols) * D, len = l + tailCols * 3 * limbs * D + splitBlind;
    auto &a = keys.get(splitRank, len / D);
    array<const Matrix *, 1 + tailCols> maps{&a};
    array<Values, 1 + tailCols> com;
    for (int j = 0; j <= tailCols; ++j)
        com[j].resize(tailCols * (j ? 3 : splitRank) * D);
    Data x(w.prove ? tailCols * len : 0);
    if (w.prove) {
        Values pads(tailCols * tailCols * 3 * D);
        Hash h("spliff/paired/pads/v2");
        h.put(os_urandom_32());
        SampleFp3 gen(h);
        for (auto &v : pads)
            v = gen.limb();
        for (int k = 0; k < 3; ++k) {
            u64 v = 0;
            for (int j = 0; j < tailCols - 1; ++j)
                v = fp61_canonical(v + pads[(j * (tailCols + 1) * 3 + k) * D]);
            pads[((tailCols * tailCols - 1) * 3 + k) * D] = v ? P - v : 0;
        }
        for (int j = 0; j < tailCols; ++j) {
            auto p = x.p + j * len;
            std::fill_n(p, l, 0);
            std::copy_n(data.p + j * l, std::min(l, n - j * l), p);
            digits(x, j * len + l, span(pads).subspan(j * tailCols * 3 * D, tailCols * 3 * D));
            randomDigits(p + len - splitBlind, splitBlind);
        }
        com[0] = commit(a, x, 0, tailCols);
    }
    w.values(com[0]);
    absorb(tr, com[0]);
    System s(tr);
    equations(s);
    s.q.resize(tailCols * l);
    constexpr int tile = 4096;
    par_for(ceildiv(s.q.size(), tile), [&](int j) {
        size_t off = j * tile;
        s.fill(off, span(s.q).subspan(off, std::min<size_t>(tile, s.q.size() - off)));
    });
    auto pad = s.random(3);
    array<Matrix, tailCols> qi = {Matrix(3, len / D), Matrix(3, len / D), Matrix(3, len / D)};
    F check{};
    for (int i = 0; i < tailCols; ++i) {
        auto &key = qi[i];
        maps[1 + i] = &key;
        Weights row(len);
        std::copy_n(s.q.begin() + i * l, l, row.begin());
        for (int k = 0; k < 3; ++k)
            for (int b = 0; b < limbs; ++b)
                row[l + ((i * 3 + k) * limbs + b) * D] = pad[k].times(1LL << (16 * b));
        par_for(len / D, [&](int j) {
            auto t = spectra(&row[D * j]);
            for (int u = 0; u < 3; ++u)
                for (int z = 0; z < 32; ++z)
                    key.a[u * key.n + j][z] = t[u][z].bar();
        });
        auto &v = com[i + 1];
        if (w.prove)
            v = commit(key, x, 0, tailCols);
        w.values(v);
        absorb(tr, v);
        auto p = &v[i * 3 * D];
        check = check + F{p[0], p[D], p[2 * D]};
    }
    require(check == s.rhs, "terminal linear claim");
#ifdef RV_RUNS
    w.flush();
#endif
    if (w.prove)
        proveResponse(w, tr, x, maps, len);
    else
        verifyResponse(w, tr, maps, com, len);
}
} // namespace paired
