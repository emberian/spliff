#pragma once
#include "shred.hpp"

namespace slot::shred {
using namespace paired;

// Pull each SHA and swap gate back to its private input and carry bits.
// Linear ties are sampled only after the outer commitment. A tie between
// two gates adds a weight on one output and its negative on the next input.
inline void bind(const Claim &c, const Cones &cones, SampleFp3 &coins, F *row, Weights &rhs,
                 F &constant) {
    struct Gate {
        int offset;
        const ConeDesc *d;
        Weights out;
        F bias{};
    };
    vector<Gate> gates;
    struct Pin {
        int offset;
        F weight;
    };
    vector<Pin> pins;
    pins.reserve(32768 * stripes(c.count));
    for (int g = 0; g < stripes(c.count); ++g) {
        int base = g * stride;
        auto pin = [&](int pos, F weight) { pins.push_back({base + pos, weight}); };
        auto fixed = [&](int pos, bool one) {
            auto a = coins.field();
            pin(pos, a);
            if (one)
                constant = constant - a;
        };
        auto packet = [&](int byte, int b) { return message(0, tag + byte, b); };
        auto public_word = [&](int byte, int width, auto value) {
            F a = coins.field();
            for (int k = 0; k < width; ++k)
                pin(packet(byte + k / 8, k % 8), a.times(1LL << k));
            for (int j = 0; j < 256; ++j)
                rhs[j] = rhs[j] + a.times(value(index(c.count, g, j)));
        };
        public_word(0, 8, [](int) { return 0x96; });
        public_word(1, 32, [&](int) { return u32(c.slot); });
        public_word(5, 32, [&](int) { return u32(c.slot >> 32); });
        public_word(9, 32, [](int i) { return i; });
        public_word(13, 16, [](int) { return 50093; });
        public_word(15, 32, [](int i) { return i & ~31; });
        public_word(19, 16, [&](int) { return c.slot - c.parent; });
        // LAST_IN_SLOT is set only on the very last data packet.
        F last = coins.field();
        pin(packet(21, 7), last);
        for (int j = 0; j < 256; ++j)
            if (index(c.count, g, j) == packets(c.count) - 1)
                rhs[j] = rhs[j] + last;
        for (int k = 0; k < 32; ++k)
            public_word(987 + k, 8, [&](int i) {
                int set = i / 32;
                return set ? c.roots[96 * (set - 1) + k] : c.first_chain[k];
            });

        // Private unary length. Each adjacent difference and each
        // active[j] - payload[j].bit is itself a virtual Boolean row.
        F len = coins.field();
        for (int k = 0; k < 16; ++k)
            pin(packet(22 + k / 8, k % 8), len.times(1LL << k));
        constant = constant - len.times(88);
        for (int j = 0; j < payload; ++j) {
            F &d = row[base + mask + prefix + j];
            pin(mask + j, d - len);
            if (j + 1 < payload)
                pin(mask + j + 1, F{} - d);
            d = {};
            for (int k = 0; k < 8; ++k) {
                F &p = row[base + mask + prefix + differences + 8 * j + k];
                pin(mask + j, p);
                pin(packet(24 + j, k), F{} - p);
                p = {};
            }
        }
        for (int level = -1; level < stages; ++level) {
            bool leaf = level < 0;
            int head = leaf ? 0 : step(level) + route;
            if (!leaf) {
                int swap = step(level);
                Gate mux{base + swap, &cones.swap, Weights(320)};
                for (int j = 0; j < 320; ++j) {
                    mux.out[j] = coins.field();
                    pin(message(head, tag + j / 8, j % 8), F{} - mux.out[j]);
                }
                F dir = coins.field();
                pin(swap + 320, dir);
                for (int j = 0; j < 256; ++j)
                    if (((index(c.count, g, j) % 32) >> level) & 1)
                        rhs[j] = rhs[j] + dir;
                gates.push_back(std::move(mux));
            }
            int blocks = leaf ? leaf_blocks : 2;
            for (int j = 0; j < 256; ++j)
                fixed(head + j, (iv[j / 32] >> (j % 32)) & 1);
            for (int j = 0; j < blocks * 64; ++j) {
                if (j >= tag && j < (leaf ? leaf_len : node_len))
                    continue;
                for (int k = 0; k < 8; ++k)
                    fixed(message(head, j, k), (fixed_byte(leaf, j) >> k) & 1);
            }
            for (int i = 0; i < blocks; ++i) {
                int pos = head + i * compression;
                Gate sha{base + pos, &cones.sha, Weights(256)};
                if (i + 1 < blocks) {
                    for (int k = 0; k < 256; ++k) {
                        sha.out[k] = coins.field();
                        pin(pos + compression + k, F{} - sha.out[k]);
                    }
                } else if (level + 1 < stages) {
                    for (int k = 0; k < 160; ++k) {
                        F a = coins.field();
                        sha.out[bit(k / 8, k % 8)] = a;
                        pin(step(level + 1) + k, F{} - a);
                    }
                } else {
                    for (int k = 0; k < 32; ++k) {
                        F a = coins.field();
                        for (int b = 0; b < 8; ++b)
                            sha.out[bit(k, b)] = a.times(1 << b);
                        for (int j = 0; j < 256; ++j)
                            rhs[j] = rhs[j] + a.times(c.roots[96 * (index(c.count, g, j) / 32) + k]);
                    }
                }
                gates.push_back(std::move(sha));
            }
        }
    }
    par_for(gates.size(), [&](int i) {
        auto &gate = gates[i];
        auto dst = row + gate.offset;
        Weights pub, w;
        gate.d->adjoint_fp3_split({dst, gate.d->n}, gate.out, {}, gate.bias, pub, w);
        std::copy(w.begin(), w.end(), dst);
    });
    for (auto &gate : gates)
        constant = constant + gate.bias;
    for (auto &pin : pins)
        row[pin.offset] = row[pin.offset] + pin.weight;
}
} // namespace slot::shred
