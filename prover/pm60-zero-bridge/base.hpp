#pragma once
#include "field.h"
#include "blake3.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

using std::array, std::vector, std::string;
using Digest = array<u8, 32>;
using i32 = int32_t;
using i8 = int8_t;
using i16 = int16_t;
static_assert(std::endian::native == std::endian::little);
inline void check(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
inline double now() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
template <class F> inline void par(int n, F f) {
#pragma omp parallel for schedule(static) if (n > 1)
    for (int i = 0; i < n; i++)
        f(i);
}
struct Hash {
    blake3_hasher h;
    explicit Hash(const char *label) {
        blake3_hasher_init(&h);
        bytes("SPLIFF-PM60/v1/", 15);
        bytes(label, strlen(label) + 1);
    }
    void bytes(const void *ptr, size_t n) { blake3_hasher_update(&h, ptr, n); }
    template <typename T> void put(const T &x) {
        static_assert(std::is_trivially_copyable_v<T>);
        bytes(&x, sizeof x);
    }
    template <typename T> void bind(const vector<T> &x) {
        put(u64(x.size()));
        bytes(x.data(), x.size() * sizeof(T));
    }
    template <typename T> void fill(T *ptr, size_t n, u64 offset = 0) const {
        blake3_hasher_finalize_seek(&h, offset, (u8 *)ptr, n * sizeof(T));
    }
    Digest digest() const {
        Digest d;
        fill(d.data(), 32);
        return d;
    }
};
struct Coins {
    Hash h;
    u64 buf[128];
    size_t pos = 128, offset = 0;
    Coins(const char *domain, const Digest &d) : h(domain) { h.put(d); }
    u64 next() {
        if (pos == 128) {
            h.fill(buf, 128, offset);
            offset += 1024;
            pos = 0;
        }
        return buf[pos++];
    }
    u64 field() {
        u64 r;
        do {
            r = next() & LOW60;
        } while (r >= P60);
        return r;
    }
    int byte() {
        u8 b;
        do {
            b = next();
        } while (b == 255);
        return int(b) - 127;
    }
    Slot slot() {
        Slot r;
        for (auto &a : r.a)
            a = field();
        return r;
    }
};
inline vector<u8> readfile(const string &file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    check(in.good() && in.tellg() > 0 && in.tellg() <= 1 << 24, "file size");
    vector<u8> bytes(size_t(in.tellg()));
    in.seekg(0);
    check(bool(in.read((char *)bytes.data(), bytes.size())), "file read");
    return bytes;
}
inline void writefile(const string &file, const void *data, size_t n) {
    std::ofstream out(file, std::ios::binary);
    check(bool(out.write((const char *)data, n).flush()), "file write");
}
inline Slot operator+(Slot a, Slot b) {
    return plus8(a, b);
}
inline Slot operator-(Slot a, Slot b) {
    return minus8(a, b);
}
inline Slot operator*(Slot a, Slot b) {
    return product8(a, b);
}
inline bool operator==(const Slot &a, const Slot &b) {
    return !memcmp(&a, &b, sizeof a);
}
inline Slot scale(Slot x, i64 v) {
    for (auto &a : x.a)
        a = signed60(i128(a) * v);
    return x;
}
inline Slot lerp(Slot a, Slot b, Slot r) {
    return a + (b - a) * r;
}
