#pragma once
#include "semvm.hpp"
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/sha.h>
#endif
enum class Mode : int { Sem, Spl, Full, Core };
static const char *names[] = {"sem", "spl", "evm", "core"};
static int slots(Mode m) {
    return m == Mode::Sem ? 33 : m == Mode::Spl ? 108 : 72;
}
inline const Addr token = {0x93a165d7e1f6dd06, 0xac79ebce46e1cbd9, 0x91375b5fed85b41c,
                           0xa900ff7e85f58c3a};
static const Bytes &tokenProgram() {
    static const Bytes program = [] {
        const char *path = getenv("SPL_TOKEN_ELF");
        require(path, "set SPL_TOKEN_ELF or use bench.py --spl-elf PATH");
        auto data = file(path);
        array<u8, 32> digest;
#ifdef __APPLE__
        CC_SHA256(data.data(), CC_LONG(data.size()), digest.data());
#else
        require(SHA256(data.data(), data.size(), digest.data()), "SHA-256");
#endif
        require(hexBytes(digest) == "8190d3f7ceb6cb7a7a8d8924bff89f9f611e15ce1f806f2b6237f3311a98f697",
                "SPL Token ELF digest");
        return data;
    }();
    return program;
}
static const Bytes wprg = file("fixtures/spl_token_transfer_checked.wprg");
static const Bytes weth = []() {
    auto a = file("fixtures/weth9.runtime.hex");
    return unhex(string(a.begin(), a.end()));
}();
// Canonical WPRG v1 CSR. A WordLin is XOR, not an integer sum.
// Solve unshifted equalities, and recognize the complete bit pattern of
// wrapAdd with its optional top-bit no-overflow row.
struct WordRegion {
    struct Term {
        int word;
        u8 tag, shift, ash = 0, k = 0, start = 0, len = 0;
        Word apply(const Word &x) const {
            return tag == 128 ? Dag::rsm(x, shift, ash, {k, start, len}) : Dag::shifted(x, tag, shift);
        }
        bool operator==(const Term &) const = default;
    };
    struct Lin {
        u64 k;
        vector<Term> terms;
    };
    int words, inputs, out, outputs, ands, muls;
    vector<Lin> l;
    vector<int> pub;
    // SLBC v1 subset with only word and multiplication rows. Do not
    // silently drop lookups or uniform blocks from other descriptors.
    void slab(const Bytes &b) {
        size_t pos = 4;
        auto u = [&]() {
            CHECK(pos + 4 <= b.size());
            auto n = readLE<u32>(b.data() + pos);
            pos += 4;
            return n;
        };
        auto byte = [&]() {
            CHECK(pos < b.size());
            return b[pos++];
        };
        CHECK(u() == 1);
        words = u();
        u32 nPub = u();
        ands = u();
        muls = u();
        CHECK(words >= 0 && words <= 1000000 && ands >= 0 && ands <= 1000000 && muls >= 0 &&
              muls <= 1000000);
        CHECK(!u() && !u());
        inputs = out = outputs = 0;
        for (u32 i = 0; i < nPub; i++) {
            u32 j = u();
            CHECK(j < u32(words));
            pub.push_back(j);
        }
        for (int i = 0; i < 3 * ands + 4 * muls; i++) {
            u64 lo = u();
            u64 hi = u();
            Lin a{lo | (hi << 32), {}};
            u32 n = u();
            for (u32 j = 0; j < n; j++) {
                int idx = u();
                CHECK(idx >= 0 && idx < words);
                Term t{idx, byte(), byte()};
                if (t.tag == 128) {
                    t.ash = byte();
                    t.k = byte();
                    t.start = byte();
                    t.len = byte();
                    CHECK(t.shift < 64 && t.ash < 64 && t.k <= 6 && t.start < 64 && t.len < 64);
                } else
                    CHECK(t.tag < 8 && (t.tag || !t.shift));
                a.terms.push_back(t);
            }
            l.push_back(std::move(a));
        }
        CHECK(pos == b.size());
    }
    void tiePorts(Dag &d, const vector<Word> &w, const vector<Word> &pins) const {
        CHECK(pins.size() == pub.size());
        for (size_t j = 0; j < pub.size(); j++)
            d.same(w.at(pub[j]), pins[j]);
    }
    explicit WordRegion(const Bytes &b) {
        if (b.size() >= 32 && !memcmp(b.data(), "SLBC", 4)) {
            slab(b);
            return;
        }
        CHECK(b.size() >= 40 && !memcmp(b.data(), "WPRG", 4));
        auto u = [&](size_t off) {
            CHECK(off + 4 <= b.size());
            return readLE<u32>(&b[off]);
        };
        CHECK(u(4) == 1);
        words = u(8);
        inputs = u(12);
        out = u(16);
        outputs = u(20);
        ands = u(24);
        muls = u(28);
        for (int x : {words, inputs, out, outputs, ands, muls})
            CHECK(x >= 0 && x <= 1000000);
        int len = 3 * ands + 4 * muls;
        size_t offs = 36 + 8 * len, base = 40 + 12 * len;
        CHECK(base + 6ull * u(32) == b.size() && u(offs) == 0 && u(offs + 4 * len) == u(32));
        for (int i = 0; i < len; i++) {
            Lin a{readLE<u64>(&b[36 + 8 * i]), {}};
            u32 first = u(offs + 4 * i), last = u(offs + 4 * i + 4);
            CHECK(first <= last && last <= u(32));
            for (u32 j = first; j < last; j++) {
                size_t p = base + 6 * j;
                CHECK(u(p) < u32(words));
                auto tag = b[p + 4];
                CHECK(tag <= 15 || (tag >= 64 && tag <= 127 && b[p + 5] < 64));
                a.terms.push_back({int(u(p)), b[p + 4], b[p + 5]});
            }
            l.push_back(std::move(a));
        }
    }
    struct Add {
        int x, y, s;
        bool bounded;
        Bit carry;
    };
    vector<Add> lower(Dag &d, vector<Word> &w, int productBase = -1, bool fuse = true) const {
        vector<Add> adds;
        auto solved = [&](int i) { return w[i][0] >= 0; };
        auto is = [&](int i, std::initializer_list<Term> terms) {
            return i < 3 * ands && l[i].k == 0 &&
                   std::equal(terms.begin(), terms.end(), l[i].terms.begin(), l[i].terms.end());
        };
        CHECK(int(w.size()) == words);
        auto lin = [&](int i) {
            auto &a = l[i];
            Word val = Dag::constant(a.k);
            for (auto t : a.terms) {
                CHECK(solved(t.word));
                val = d.xor64(val, t.apply(w[t.word]));
            }
            return val;
        };
        for (int i = 0; i < 3 * ands; i += 3) {
            auto &c = l[i + 2];
            if (fuse && c.terms.size() == 6) {
                int x = c.terms[0].word, y = c.terms[1].word, z = c.terms[2].word;
                if (is(i, {{y, 1, 1}, {z, 1, 1}}) && is(i + 1, {{x, 1, 1}, {z, 1, 1}}) &&
                    is(i + 2, {{x, 1, 1}, {y, 1, 1}, {z, 1, 1}, {x, 0, 0}, {y, 0, 0}, {z, 0, 0}})) {
                    bool bounded = is(i + 3, {{x, 2, 63}, {z, 2, 63}}) &&
                                   is(i + 4, {{y, 2, 63}, {z, 2, 63}}) &&
                                   is(i + 5, {{x, 2, 63}, {y, 2, 63}, {z, 2, 63}});
                    Bit carry;
                    if (!solved(x)) {
                        CHECK(solved(z) && solved(y));
                        w[x] = d.sub64(w[z], w[y], &carry);
                    } else {
                        CHECK(solved(y));
                        auto a = d.add64(w[x], w[y], 0, &carry);
                        if (solved(z))
                            d.same(w[z], a);
                        else
                            w[z] = a;
                    }
                    if (bounded) {
                        d.same(carry, 0);
                        i += 3;
                    }
                    adds.push_back({x, y, z, bounded, carry});
                    continue;
                }
            }
            auto a = lin(i), b = lin(i + 1);
            if (a == Word{} || b == Word{}) {
                int unknown = -1;
                for (auto t : c.terms)
                    if (!solved(t.word)) {
                        CHECK(unknown < 0 && !t.tag && !t.shift);
                        unknown = t.word;
                    }
                if (unknown >= 0) {
                    w[unknown] = {};
                    w[unknown] = lin(i + 2);
                    continue;
                }
            }
            for (auto t : c.terms)
                CHECK(solved(t.word));
            // Normalize linear-only equalities so they need no XOR witness.
            if ((a == Word{} || b == Word{}) && c.terms.size() == 2) {
                auto f = [&](Term t) { return t.apply(w[t.word]); };
                d.same(f(c.terms[0]), d.xor64(Dag::constant(c.k), f(c.terms[1])));
            } else
                d.same(d.and64(a, b), lin(i + 2));
        }
        for (int j = 0; j < muls; j++) {
            CHECK(productBase >= 0);
            int i = 3 * ands + 4 * j;
            auto z = d.mul64x64_128(lin(i), lin(i + 1), productBase + 4 * j);
            d.same(z[0], lin(i + 2));
            d.same(z[1], lin(i + 3));
        }
        return adds;
    }
};
// WPRG words 0..89 are exactly CheckedRows' three images and arguments.
// The 83 output words share unchanged wires with their inputs. For a duplicate
// destination we compute the hypothetical movement and suppress both stores.
static void checked(Dag &d) {
    WordRegion reg(wprg);
    CHECK(reg.words == 180 && reg.inputs == 90 && reg.out == 94 && reg.outputs == 83 &&
          reg.ands == 131 && !reg.muls);
    vector<Word> w(180);
    for (int j = 0; j < 90; j++)
        w[j] = d.input(j);
    for (int j = 90; j < 180; j++)
        w[j][0] = -1;
    auto adds = reg.lower(d, w);
    for (auto &a : w)
        CHECK(a[0] >= 0);
    CHECK(adds.size() == 7 && adds[5].x == 103 && adds[5].bounded && adds[6].s == 155 &&
          !adds[6].bounded);
    Bit alias = d.equal(d.wide(27), d.wide(79));
    d.same(d.land(d.inv(alias), adds[6].carry), 0);
    d.same(d.input(90), Dag::constant(4));
    d.same(d.input(91), Dag::constant(0x100ff));
    d.same(d.input(92), Dag::constant(255));
    d.same(d.input(93), d.mux64(alias, {}, Dag::constant(0x100ff)));
    d.same(d.input(94), Dag::constant(0x1ff));
    d.same(d.input(95), Dag::constant(10));
    d.same(d.input(96), Dag::constant(12));
    for (int i = 0; i < 3; i++)
        d.same(d.input(97 + i), Dag::constant(i == 1 ? 82 : 165));
    Bit low;
    d.same(d.sub64(d.input(100), Dag::constant(105), &low), d.input(101));
    d.same(low, 0);
    d.same(d.input(102), d.mux64(alias, w[9], w[103]));
    d.same(d.input(103), d.mux64(alias, w[61], w[155]));
    d.sops = 105;
}
