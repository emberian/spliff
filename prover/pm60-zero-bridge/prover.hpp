#pragma once
#include "stream.hpp"
#include "verify.h"
#include <cmath>
#include <sys/random.h>
struct Tape {
    vector<u8> data;
    template <class T> void put(const T &x) {
        size_t n = data.size();
        data.resize(n + sizeof x);
        memcpy(data.data() + n, &x, sizeof x);
    }
    void rice(const i64 *z) {
        u64 word = 0;
        int bits = 0;
        auto emit = [&](u64 x, int n) {
            word |= x << bits;
            bits += n;
            while (bits >= 8) {
                data.push_back(u8(word));
                word >>= 8;
                bits -= 8;
            }
        };
        for (int i = 0; i < RESP; i++) {
            u64 v = z[i] < 0 ? 2 * u64(-z[i]) - 1 : 2 * u64(z[i]);
            int q = v >> RICE;
            check(q <= 24, "rice bound");
            emit(v & ((1ULL << RICE) - 1), RICE);
            emit((1u << q) - 1, q + 1);
        }
        if (bits)
            data.push_back(u8(word));
    }
};

struct Polynomial {
    Slot q0{}, q1{}, q2{};
    void accumulate(Pair *v, int count) {
        if (count % 2)
            v[count] = {};
        int tasks = std::min(64, (count + 1) / 2);
        array<array<Slot, 3>, 64> partial{};
        par(tasks, [&](int job) {
            auto &part = partial[job];
            for (int j = job * ((count + 1) / 2) / tasks; j < (job + 1) * ((count + 1) / 2) / tasks; j++) {
                const auto &a = v[2 * j];
                const auto &b = v[2 * j + 1];
                part[0] = part[0] + a[0] * a[1];
                part[1] = part[1] + b[0] * b[1];
                part[2] = part[2] + (b[0] - a[0]) * (b[1] - a[1]);
            }
        });
        for (int j = 0; j < tasks; j++) {
            q0 = q0 + partial[j][0];
            q1 = q1 + partial[j][1];
            q2 = q2 + partial[j][2];
        }
    }
};
inline void contract(Pair *dst, const Pair *src, int n, Slot r) {
    par(n, [&](int i) {
        for (int k = 0; k < 2; k++)
            dst[i][k] = lerp(src[2 * i][k], src[2 * i + 1][k], r);
    });
}
inline void sumcheck(Spool *table, const Stage &stage, const LeafInput &leaf, Coins &random, Tape &wire,
                     blake3_hasher &transcript, Final &last) {
    int blocks = stage.shape.blocks;
    int rounds = 16 + std::bit_width(unsigned(blocks - 1));
    Header header{{'P', 'M', '6', '0', 'V', '0', '1', u8(rounds)}, {}, {}, leaf.claim};
    memcpy(header.stage, leaf.seed.data(), 32);
    vector<Round> masks(rounds);
    for (auto &q : masks)
        q = {random.slot(), random.slot()};
    Hash bank("mask-bank");
    bank.bind(masks);
    bank.fill(header.mask, 32);
    wire.put(header);
    hash_init(&transcript, "leaf");
    blake3_hasher_update(&transcript, &header, sizeof header);

    Slot pad{}, claim = leaf.claim, point{};
    auto emit = [&](int step, const Polynomial &p) {
        const auto &[q0, q1, q2] = p;
        check(claim == q0 + q1 + pad, "V6/V7 endpoints");
        Round mask = masks[step];
        for (int i = 0; i < 8; i++)
            mask.zero.a[i] = addp(mask.zero.a[i], mulp(pad.a[i], (P60 + 1) / 2));
        Round q{q0 + mask.zero, q2 + mask.quadratic};
        wire.put(q);
        point = round_point(&transcript, &q);
        pad = next_claim(pad, mask, point);
        claim = next_claim(claim, q, point);
    };
    auto finish = [&](const Pair &pair) {
        last = {pair[0], pair[1], pad};
        check(claim == last.f * last.g + pad, "leaf product");
    };
    vector<Pair> buf(H), next(H / 2);
    if (!table) {
        // Recompute until the contracted table fits in one tile. Only
        // the first ceil(log2 B) rounds require multiple tile visits.
        int prefix = rounds - 16;
        vector<Slot> points;
        vector<Pair> small(blocks * (H >> prefix));
        {
            vector<u64> w(PANEL * L), v(PANEL * L);
            vector<FoldRow> vf(H);
            for (int step = 0; step <= prefix; step++) {
                Polynomial p;
                for (int b = 0; b < blocks; b++) {
                    stage.mix_tile(leaf, b, buf.data(), w, v, vf);
                    Pair *in = buf.data(), *out = next.data();
                    int size = H;
                    for (auto r : points) {
                        size /= 2;
                        contract(out, in, size, r);
                        std::swap(in, out);
                    }
                    if (step == prefix)
                        std::copy_n(in, size, small.data() + b * size);
                    else
                        p.accumulate(in, size);
                }
                if (step < prefix) {
                    emit(step, p);
                    points.push_back(point);
                }
            }
        }
        int n = int(small.size());
        Pair *in = small.data(), *out = buf.data();
        for (int step = prefix; step < rounds; step++) {
            Polynomial p;
            p.accumulate(in, n);
            emit(step, p);
            n = (n + 1) / 2;
            contract(out, in, n, point);
            std::swap(in, out);
        }
        finish(*in);
        return;
    }

    // Trailing zero pairs do not contribute. Fuse polynomial
    // accumulation with the previous round's table contraction.
    Spool scratch;
    Spool *src = table, *dst = &scratch;
    int n = blocks * H;
    for (int step = 0; step <= rounds; step++) {
        int stride = step ? 2 : 1;
        src->reset();
        dst->reset();
        Polynomial p;
        for (int base = 0; base < n; base += H) {
            int len = std::min<int>(H, n - base);
            src->get(buf.data(), len);
            int count = (len + stride - 1) / stride;
            if (step) {
                if (len % 2)
                    buf[len] = {};
                contract(next.data(), buf.data(), count, point);
                dst->put(next.data(), count);
            }
            Pair *v = step ? next.data() : buf.data();
            if (step == rounds) {
                finish(*v);
                return;
            }
            p.accumulate(v, count);
        }
        if (step) {
            std::swap(src, dst);
            n = (n + 1) / 2;
        }
        emit(step, p);
    }
}

using Column = array<i64, RESP>;
inline void add_multiple(Column &y, const Column &x, const i8 *c) {
    for (int d = 0; d < COLS; d++) {
        for (int j = 0; j < D; j++) {
            i64 v = c[j];
            for (int i = 0; i < D - j; i++)
                y[D * d + i + j] += v * x[D * d + i];
            for (int i = D - j; i < D; i++)
                y[D * d + i + j - D] -= v * x[D * d + i];
        }
    }
}
inline Column cascade(const Params &p, const Stage &stage, blake3_hasher &tr, Tail &tail, Coins &rng) {
    constexpr int chunks = (int(L) + DATA - 1) / DATA, planes = 4;
    int cols = chunks * planes * stage.shape.t;
    Digest seed;
    blake3_hasher_finalize(&tr, seed.data(), 32);
    Hash first("columns");
    first.put(seed);
    first.put(tail.last);
    vector<Digest> blinds(cols);
    for (auto &d : blinds)
        rng.h.fill(d.data(), 32, 1024 * 1024 + size_t(&d - blinds.data()) * 32);
    auto load = [&](int j, Column &x) {
        int chunk = j % chunks, pl = (j / chunks) % planes, t = j / (chunks * planes);
        for (int i = 0; i < int(DATA) * D; i++) {
            int r = chunk * int(DATA) * D + i;
            int v = r < H ? stage.z[r][t] : 0;
            for (int k = 0; k <= pl; k++) {
                int a = v % 257;
                if (a > 128)
                    a -= 257;
                if (a < -128)
                    a += 257;
                x[i] = a;
                v = (v - a) / 257;
            }
            if (pl == planes - 1)
                check(!v, "digit overflow");
        }
        Hash h("short");
        h.put(blinds[j]);
        u8 noise[(SECRET + ERR) * D];
        h.fill(noise, sizeof noise);
        for (int k = 0; k < (SECRET + ERR) * D; k++)
            x[int(DATA) * D + k] = int(noise[k] & 1) - int((noise[k] >> 1) & 1);
    };
    vector<Digest> hashes(cols);
    par(cols, [&](int j) {
        Column x;
        load(j, x);
        Target y;
        terminal_map(&p, x.data(), &y);
        Hash h("digit-image");
        h.put(y);
        hashes[j] = h.digest();
    });
    first.bind(hashes);
    first.fill(tail.roots[0], 32);
    array<Column, 6> mid{};
    par(6, [&](int a) {
        for (int j = a; j < cols; j += 6) {
            Column x;
            load(j, x);
            i8 c[D];
            unit(tail.roots[0], j, c);
            add_multiple(mid[a], x, c);
        }
    });
    Hash second("six");
    second.put(tail.roots[0]);
    for (auto &x : mid) {
        Target y;
        terminal_map(&p, x.data(), &y);
        second.put(y);
    }
    second.fill(tail.roots[1], 32);
    Column x{};
    for (int j = 0; j < 6; j++) {
        i8 c[D];
        unit(tail.roots[1], j, c);
        add_multiple(x, mid[j], c);
    }
    terminal_map(&p, x.data(), &tail.image);
    return x;
}
// Truncated, variable-time reference sampler. The CDT samples buckets
// using the density at the left edge, then corrects within each bucket.
struct Gaussian {
    static constexpr double sigma = double(1ULL << RICE);
    static constexpr int bins = 192;
    array<double, bins> cdf{};
    Gaussian() {
        double sum = 0;
        for (int i = 0; i < bins; i++)
            cdf[i] = sum += std::exp(-0.5 * i * i / 256.);
        for (double &v : cdf)
            v /= sum;
    }
    static double uniform(Coins &c) { return (c.next() >> 11) * 0x1p-53; }
    i64 draw(Coins &c) const {
        for (;;) {
            int j = std::upper_bound(cdf.begin(), cdf.end(), uniform(c)) - cdf.begin();
            i64 x = (i64(j) << (RICE - 4)) + (c.next() & ((1ULL << (RICE - 4)) - 1));
            double frac = x / sigma;
            if (uniform(c) < std::exp(0.5 * (j * j / 256. - frac * frac)) * (x ? 1. : 0.5))
                return (c.next() & 1) ? x : -x;
        }
    }
};
inline int respond(const Params &p, const Column &x, const Digest &anchor, Tape &wire, Coins &rng) {
    Gaussian gaussian;
    for (int trial = 1; trial <= 256; trial++) {
        Column y, z{};
        for (auto &a : y)
            a = gaussian.draw(rng);
        Target image;
        terminal_map(&p, y.data(), &image);
        Digest d;
        schnorr_digest(anchor.data(), &image, d.data());
        i8 c[D];
        unit(d.data(), 0, c);
        add_multiple(z, x, c);
        i128 norm = 0, delta = 0;
        for (int i = 0; i < RESP; i++) {
            norm += i128(z[i]) * z[i];
            z[i] += y[i];
            delta += i128(y[i]) * y[i] - i128(z[i]) * z[i];
        }
        double var = Gaussian::sigma * Gaussian::sigma;
        if (double(norm) * 12.25 > var)
            continue;
        if (Gaussian::uniform(rng) > std::exp(double(delta) / (2 * var) - 2.))
            continue;
        wire.put(d);
        wire.rice(z.data());
        return trial;
    }
    throw std::runtime_error("rejection limit");
}
