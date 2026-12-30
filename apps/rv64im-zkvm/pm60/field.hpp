#pragma once
// The reference header is staged verbatim. Isolate its global C names.
namespace pm {
#include "field.h"
}
namespace spliff {
struct Extension {
    array<u64, 8> v{};
    static Extension zero() { return {}; }
    static Extension one() { return {{1}}; }
    static Extension from_i128(i128 a) { return {{pm::signed60(a)}}; }
    static Extension from(i64 a) { return from_i128(a); }
    bool valid() const {
        return std::all_of(v.begin(), v.end(), [](u64 a) { return a < P60; });
    }
    bool operator==(const Extension &) const = default;
    Extension operator+(const Extension &b) const {
        Extension r;
        for (int j = 0; j < 8; ++j)
            r.v[j] = pm::addp(v[j], b.v[j]);
        return r;
    }
    Extension operator-(const Extension &b) const {
        Extension r;
        for (int j = 0; j < 8; ++j)
            r.v[j] = pm::subp(v[j], b.v[j]);
        return r;
    }
    Extension operator*(const Extension &b) const {
        return std::bit_cast<Extension>(pm::product8(std::bit_cast<pm::Slot>(*this), std::bit_cast<pm::Slot>(b)));
    }
    Extension times(i64 x) const {
        Extension r;
        for (int j = 0; j < 8; ++j)
            r.v[j] = pm::signed60(i128(v[j]) * x);
        return r;
    }
    Extension inverse() const {
        // Solve the eight-dimensional multiplication matrix over the base field.
        u64 m[8][9]{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j)
                m[i][j] = i >= j ? v[i-j] : pm::mulp(ZETA16, v[8+i-j]);
        m[0][8] = 1;
        for (int j = 0; j < 8; ++j) {
            int i = j;
            while (i < 8 && !m[i][j])
                ++i;
            if (i == 8)
                throw std::runtime_error("zero PM60 denominator");
            if (i != j)
                std::swap(m[i], m[j]);
            u64 d = pm::powp(m[j][j], P60 - 2);
            for (int k = j; k <= 8; ++k)
                m[j][k] = pm::mulp(m[j][k], d);
            for (int t = 0; t < 8; ++t)
                if (t != j) {
                    u64 a = m[t][j];
                    for (int k = j; k <= 8; ++k)
                        m[t][k] = pm::subp(m[t][k], pm::mulp(a, m[j][k]));
                }
        }
        Extension result;
        for (int j = 0; j < 8; ++j)
            result.v[j] = m[j][8];
        return result;
    }
};
struct ExtensionDot {
    array<i128, 8> t{};
    // Gram, leaf and bus weights use short signed terms. Full-width
    // public projections call DotFp3 below, reducing after each term.
    void add(const Extension &a, i128 b) {
        for (int k = 0; k < 8; ++k)
            t[k] += i128(a.v[k]) * b;
    }
    Extension value() const {
        Extension a;
        for (int j = 0; j < 8; ++j)
            a.v[j] = pm::signed60(t[j]);
        return a;
    }
};
struct DotFp3 {
    Extension v;
    void add(const Extension &a, i128 b) { v = v + a.times(i64(b)); }
    Extension sum() const { return v; }
};
struct SampleFp3 {
    Hash h;
    u64 buf[128], off = 0;
    int pos = 128;
    explicit SampleFp3(const Hash &seed) : h(seed) {}
    u64 limb() {
        for (;;) {
            if (pos == 128) {
                h.get(buf, sizeof(buf), off);
                off += sizeof(buf);
                pos = 0;
            }
            auto x = buf[pos++] & LOW60;
            if (x < P60)
                return x;
        }
    }
    Extension field() {
        Extension r;
        for (auto &x : r.v)
            x = limb();
        return r;
    }
};
} // namespace spliff
