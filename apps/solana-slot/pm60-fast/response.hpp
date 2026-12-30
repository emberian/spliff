#pragma once
#include "statement.hpp"
#include "rice.hpp"

namespace receipt {
inline vector<u8> respond(const Input &in, Trial &trial, const Key60 &key) {
    Frame f{};
    memcpy(&f.panels, trial.root.data(), 32);
    auto &secret = trial.z;
    secret.resize(WIDE);
    auto p = secret.data() + H;
    for (int j = 0; j < int(trial.fees.size()); j++) {
        auto a = trial.counters[j];
        check(a < 1u << 29, "counter");
        p[j] = a & 0x1fffff;
        p[576 + j] = 1 + (a >> 21);
        f.sums[0][j % 64] += p[j];
        f.sums[1][j % 64] += p[576 + j];
        auto &fee = trial.fees[j];
        check((fee[3] & 6) == 6 && fee[1] <= fee[0] && fee[0] - fee[1] == fee[2], "payer debit");
        for (int i = 0; i < 3; i++)
            for (int k = 0; k < 4; k++)
                p[(50 + 4 * i + k) * 64 + j % 64] += uint16_t(fee[i] >> (16 * k));
    }
    for (int k = 0; k < 64; k++) {
        i64 carry = 0;
        for (int i = 0; i < 4; i++) {
            i64 t = p[(50 + i) * 64 + k] - p[(54 + i) * 64 + k] - p[(58 + i) * 64 + k] + carry;
            check(t % 65536 == 0, "fee limb");
            carry = t / 65536;
            if (i < 3)
                p[(62 + i) * 64 + k] = carry;
        }
        check(carry == 0, "fee overflow");
    }
    auto post = in.prefix.data() + in.prefix.size() - 2048;
    for (int j = 0; j < 1024; j++) {
        int diff = load16(post + 2 * j) - load16(post - 2048 + 2 * j);
        int excess = trial.delta[j] - diff;
        check(excess % 65536 == 0, "LtHash update");
        p[18 * 64 + j] = trial.delta[j];
        p[34 * 64 + j] = excess / 65536;
    }
    Gaussian g(entropy());
    for (int j = PAD * 64; j < WIDE - H; j++)
        p[j] = g.sample(small_cdf);
    Actions act = receipt::apply(key, secret.data());
    memcpy(f.root, act.data(), sizeof f.root);
    Actions target = targets(f, post);
    check(!memcmp(&target, &act, sizeof target), "aggregate equations");
    auto st = statement(in.header.data(), in.prefix.data(), in.prefix.size(), f);
    vector<i64> y(WIDE);
    for (int attempt = 1; attempt <= 256; attempt++) {
        par(32, [&](int k) {
            Gaussian noise(entropy());
            for (int j = k * WIDE / 32; j < (k + 1) * WIDE / 32; j++)
                y[j] = noise.wide();
        });
        Seed d = challenge(st, receipt::apply(key, y.data()));
        i8 c[64];
        unit_poly(d, 0, c);
        u128 shift = 0, norm = 0;
        i128 delta = 0;
        for (int i = 0; i < WIDE; i += 64) {
            i64 v[64]{};
            for (int j = 0; j < 64; j++)
                for (int k = 0; k < 64; k++) {
                    i64 term = c[j] * secret[i + k];
                    v[(j + k) & 63] += j + k < 64 ? term : -term;
                }
            for (int j = 0; j < 64; j++) {
                auto &x = y[i + j];
                shift += i128(v[j]) * v[j];
                delta -= i128(x) * x;
                x += v[j];
                norm += i128(x) * x;
                delta += i128(x) * x;
            }
        }
        if (shift * 400 > Gaussian::variance || norm > (u128(WIDE) * 2 << (2 * RICE)) || !g.accept(delta))
            continue;
        trial.tries = attempt;
        RiceWriter out{in.prefix};
        auto append = [&](const auto &s) {
            auto b = (const u8 *)&s;
            out.bytes.insert(out.bytes.end(), b, b + sizeof s);
        };
        append(f);
        append(d);
        out.rice(y.data());
        return std::move(out.bytes);
    }
    throw std::runtime_error("Gaussian retry limit");
}
} // namespace receipt
