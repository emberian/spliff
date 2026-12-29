#pragma once
#include "core.hpp"

static Hash inputSeed(int col) {
    Hash h(PC_WIRE_PREFIX "/public");
    h.put(17u);
    h.put(col);
    return h;
}

// Match Statement::generate one column at a time. The native implementation
// computes the public outputs independently of the packed circuit.
static void publicColumn(const Dimensions &s, int col, u64 *p, int stripe = -1) {
    inputSeed(col).get(p, s.inputs * s.words * 8);
    std::fill_n(p + s.inputs * s.words, s.outputs * s.words, 0);
    int begin = stripe < 0 ? 0 : stripe * Slice;
    int end = stripe < 0 ? s.lanes : begin + Slice;
    for (int l = begin; l < end; ++l) {
        alignas(8) u32 a[24] = {}, b[8] = {};
        for (int i = 0; i < s.inputs; ++i)
            a[i / 32] |= u32((p[i * s.words + l / 64] >> (l % 64)) & 1) << (i % 32);
        if (s.sim)
            simon((u64 *)a, (u64 *)b);
        else
            sha(a, b);
        for (int i = 0; i < s.outputs; ++i)
            p[(s.inputs + i) * s.words + l / 64] |= u64((b[i / 32] >> (i % 32)) & 1) << (l % 64);
    }
}

using Word = array<u64, 32>;
// 32 gates form the smallest step. Keep only the previous 16 schedule
// words, eight working words and four temporaries per 64-lane group.
// The second schedule traversal needs only values, never witness rows.
struct Working {
    Word a[8], x, y, z, u;
};
struct Cursor : Working {
    Word schedule[16];
    void init(const u64 *p, int stride, bool sim) {
        for (int j = 0; j < (sim ? 128 : 768); j++)
            (j < 256 ? a[j / 32] : schedule[j / 32 - 8])[j % 32] = p[j * stride];
    }
    static Word sigma(const Word &a, int x, int y, int r, bool shift, Packed *q) {
        Word d;
        for (int i = 0; i < 32; i++) {
            u64 l = a[(i + x) % 32], m = a[(i + y) % 32],
                h = (shift && i + r >= 32) ? 0 : a[(i + r) % 32];
            d[i] = q ? q->gate(l, m, h).second : l ^ m ^ h;
        }
        return d;
    }
    static void plusHalf(Word &out, const Word &a, const Word &b, const Word &c, const Word &d, u32 k,
                         int first, Word &carry, Packed &q) {
        for (int i = first; i < first + 16; i++) {
            auto [lo, hi, sum] = q.skip(a[i], b[i], c[i], d[i], q.bit((k >> i) & 1), carry[0], carry[1]);
            carry[0] = lo;
            carry[1] = carry[2];
            carry[2] = hi;
            out[i] = sum;
        }
    }
    static Word add(const Word &a, const Word &b, Packed &q) {
        Word d;
        u64 c = 0;
        for (int i = 0; i < 32; ++i) {
            auto g = q.gate(a[i], b[i], c);
            c = g.first;
            d[i] = g.second;
        }
        return d;
    }
    void extend(int r) {
        Word b = sigma(schedule[(r + 1) % 16], 7, 18, 3, true, nullptr);
        Word d = sigma(schedule[(r + 14) % 16], 17, 19, 10, true, nullptr);
        auto &w = schedule[r % 16];
        auto &c = schedule[(r + 9) % 16];
        u64 lo = 0, hi = 0, prev = 0;
        for (int i = 0; i < 32; i++) {
            auto m = w[i] ^ b[i] ^ c[i], n = d[i] ^ lo ^ hi;
            auto f = (w[i] & b[i]) | ((w[i] ^ b[i]) & c[i]), g = (d[i] & lo) | ((d[i] ^ lo) & hi),
                 h = m & n;
            lo = f ^ g ^ h;
            hi = prev;
            prev = (f & g) | ((f ^ g) & h);
            w[i] = m ^ n;
        }
    }
    void step(int j, Packed &q, bool sim, bool rolling = true) {
        if (sim) {
            int r = j / 128;
            auto at = [&](int b) { return a[b / 32][b % 32]; };
            for (int k = j % 128 / 2; k < j % 128 / 2 + 16; ++k) {
                auto p = q.gate(at((k + 63) % 64), at((k + 56) % 64)).first;
                auto m = q.gate(at(64 + k), p, at((k + 62) % 64)).second;
                (k < 32 ? x : y)[k % 32] = m ^ q.bit((RK[r] >> k) & 1);
            }
            if (j % 128 == 96) {
                a[2] = a[0];
                a[3] = a[1];
                a[0] = x;
                a[1] = y;
            }
            return;
        }
        if (j < 768) {
            auto &w = j < 256 ? a[j / 32] : schedule[j / 32 - 8];
            for (auto bit : w) {
                q.w[q.idx * q.stride] = q.v[q.idx * q.stride] = bit;
                ++q.idx;
            }
        } else if (j < 6912) {
            int r = (j - 768) / 128;
            switch (j % 128) {
            case 0:
                x = sigma(schedule[(r + 1) % 16], 7, 18, 3, true, &q);
                break;
            case 32:
                y = sigma(schedule[(r + 14) % 16], 17, 19, 10, true, &q);
                break;
            default:
                if (j % 128 == 64)
                    u = {};
                plusHalf(schedule[r % 16], schedule[r % 16], x, schedule[(r + 9) % 16], y, 0,
                         j % 128 == 64 ? 0 : 16, u, q);
            }
        } else if (j < 27392) {
            int r = (j - 6912) / 320;
            switch (((j - 6912) % 320) / 32) {
            case 0:
                if (rolling && r >= 16)
                    extend(r);
                x = sigma(a[4], 6, 11, 25, false, &q);
                break;
            case 1:
            case 2: {
                int start = ((j - 6912) % 320 == 32) ? 0 : 16;
                for (int i = start; i < start + 16; ++i) {
                    auto p = q.gate(a[4][i], a[5][i]).first;
                    auto b = q.gate(~a[4][i], a[6][i]).first;
                    y[i] = p | b;
                }
                break;
            }
            case 3:
                u = {};
                plusHalf(z, a[7], x, y, schedule[r % 16], RC[r], 0, u, q);
                break;
            case 4:
                plusHalf(z, a[7], x, y, schedule[r % 16], RC[r], 16, u, q);
                break;
            case 5:
                x = sigma(a[0], 2, 13, 22, false, &q);
                break;
            case 6:
                for (int i = 0; i < 32; i++)
                    y[i] = q.gate(a[0][i], a[1][i], a[2][i]).first;
                break;
            case 7:
                u = add(x, y, q);
                break;
            case 8:
                x = add(a[3], z, q);
                break;
            case 9: {
                Word next = add(z, u, q);
                for (int k = 7; k > 0; k--)
                    a[k] = a[k - 1];
                a[4] = x;
                a[0] = next;
            }
            }
        } else {
            int k = (j - 27392) / 32;
            add(a[k], schedule[k], q);
        }
    }
};

struct Trace {
    const Dimensions &s;
    // A stripe traversal generates just one of the original 64-lane words.
    int stripe, words;
    struct SimonState {
        Word a[4], x, y;
    };
    std::unique_ptr<SimonState[]> sim;
    std::unique_ptr<Working[]> wide;
    std::unique_ptr<Cursor[]> live;
    Trace(const Dimensions &s, int stripe = -1) : s(s), stripe(stripe), words(stripe < 0 ? s.words : 1) {
        if (s.sim)
            sim.reset(new SimonState[K * words]{});
        else if (words == 16)
            wide.reset(new Working[K * words]{});
        else
            live.reset(new Cursor[K * words]);
    }
    void simonTile(int first, int last, int rows, u32 *w, u32 *v) {
        par(K, [&](int c) {
            u64 input[128 * 4];
            if (!first)
                inputSeed(c).get(input, sizeof input);
            for (int k = 0; k < words; k++) {
                auto &m = sim[c * words + k];
                Cursor cur;
                if (!first)
                    cur.init(input + (stripe < 0 ? k : stripe), s.words, true);
                else {
                    std::copy_n(m.a, 4, cur.a);
                    cur.x = m.x;
                    cur.y = m.y;
                }
                int ix = c * (rows / Slice) + k;
                Packed q{nullptr, (u64 *)w + ix, (u64 *)v + ix, words};
                for (int j = first; j < last; j += 32)
                    cur.step(j, q, true);
                std::copy_n(cur.a, 4, m.a);
                m.x = cur.x;
                m.y = cur.y;
            }
        });
    }
    // At 1024 lanes, a tile is exactly one 32-gate step. Keep just
    // the working registers between steps. Rebuild the schedule from
    // the public XOF at each 128-gate schedule word or 320-gate round.
    // During expansion a[] is idle, so it can hold the four operands.
    void wideTile(int j, u32 *w, u32 *v) {
        CHECK(words == 16);
        int phase = j < 6912 ? j % 128 : (j - 6912) % 320;
        bool need = j < 768 || (j < 6912 && !phase) || j == 6912 ||
                    (j >= 6912 && j < 27392 && phase == 96) || j >= 27392;
        par(K, [&](int c) {
            u64 p[768 * 16];
            if (need)
                inputSeed(c).get(p, sizeof p);
            for (int k = 0; k < words; k++) {
                auto &m = wide[c * words + k];
                Cursor q;
                static_cast<Working &>(q) = m;
                int ix = c * (Tile / Slice) + k;
                Packed out{nullptr, (u64 *)w + ix, (u64 *)v + ix, words};
                if (j < 768 || j >= 27392) {
                    Word data;
                    for (int b = 0; b < 32; b++)
                        data[b] = p[((j < 768 ? j : j - 27392) + b) * words + k];
                    if (j < 256)
                        q.a[j / 32] = data;
                    else if (j < 768)
                        q.schedule[j / 32 - 8] = data;
                    else
                        q.schedule[(j - 27392) / 32] = data;
                } else if (j < 6912) {
                    int r = (j - 768) / 128;
                    constexpr int off[] = {0, 1, 9, 14};
                    if (!phase) {
                        q.init(p + k, words, false);
                        for (int t = 0; t < r; t++)
                            q.extend(t);
                        for (int h = 0; h < 4; h++)
                            q.a[h] = q.schedule[(r + off[h]) % 16];
                    } else
                        for (int h = 0; h < 4; h++)
                            q.schedule[(r + off[h]) % 16] = q.a[h];
                } else {
                    int r = (j - 6912) / 320;
                    if (j == 6912)
                        q.init(p + k, words, false);
                    if (phase == 96) {
                        for (int b = 0; b < 512; b++)
                            q.schedule[b / 32][b % 32] = p[(b + 256) * words + k];
                        for (int t = 16; t <= r; t++)
                            q.extend(t);
                        // The upper half survives the first 16 output bits.
                        q.z = q.schedule[r % 16];
                    }
                    if (phase == 128)
                        q.schedule[r % 16] = q.z;
                }
                q.step(j, out, false, false);
                m = q;
            }
        });
    }
    void tile(int row, int rows, u32 *w, u32 *v) {
        int first = row / (Slice * words), last = (row + rows) / (Slice * words);
        CHECK(first % 32 == 0 && last % 32 == 0 && last <= s.n);
        if (sim)
            return simonTile(first, last, rows, w, v);
        if (wide) {
            CHECK(last - first == 32);
            return wideTile(first, w, v);
        }
        par(K, [&](int c) {
            auto state = live.get() + c * words;
            // Refill the original message for compression and the IV for
            // feed-forward, reusing the same 16 slots.
            auto refill = [&](int j) {
                u64 p[768 * 16];
                inputSeed(c).get(p, s.inputs * s.words * 8);
                for (int k = 0; k < words; k++) {
                    const u64 *src = p + (stripe < 0 ? k : stripe);
                    if (j == 0)
                        state[k].init(src, s.words, s.sim);
                    else {
                        int offset = j == 6912 ? 256 : 0;
                        for (int i = 0; i < (offset ? 512 : 256); i++)
                            state[k].schedule[i / 32][i % 32] = src[(i + offset) * s.words];
                    }
                }
            };
            for (int j = first; j < last;) {
                if (!j || (!s.sim && (j == 6912 || j == 27392)))
                    refill(j);
                int stop = s.sim ? last : std::min(last, j < 6912 ? 6912 : (j < 27392 ? 27392 : s.n));
                for (int k = 0; k < words; k++) {
                    int ix = c * (rows / Slice) + k;
                    Packed q{nullptr, (u64 *)w + ix, (u64 *)v + ix, words, j - first};
                    for (int i = j; i < stop; i += 32)
                        state[k].step(i, q, s.sim);
                    CHECK(q.idx == stop - first);
                }
                j = stop;
            }
        });
    }
};
