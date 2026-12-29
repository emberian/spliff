#pragma once
#include "verifier.hpp"
#include <fstream>
using Bytes = vector<u8>;

static Kind parse(const string &s) {
    for (auto k : {opt::Auction, opt::Flow, opt::Packing})
        if (s == Shape(k).name())
            return k;
    CHECK(false);
}
inline void encode(Proof &p, Bytes &wire) {
    size_t n = 0;
    CHECK(wire.size() == p.size());
    p.fields([&](const void *src, size_t len) {
        memcpy(wire.data() + n, src, len);
        n += len;
    });
    CHECK(n == wire.size());
}
static bool decode(Proof &p, const Bytes &wire) {
    if (wire.size() != p.size())
        return false;
    size_t n = 0;
    p.fields([&](void *dst, size_t len) {
        memcpy(dst, wire.data() + n, len);
        n += len;
    });
    return n == wire.size();
}
static Bytes statement(const Statement &s) {
    Bytes out(s.anchor.size() * 4 + s.pub.size() * 8);
    if (s.prefix)
        memcpy(out.data(), s.anchor.data(), s.anchor.size() * 4);
    memcpy(out.data() + s.anchor.size() * 4, s.pub.data(), s.pub.size() * 8);
    return out;
}
static void printDigest(const Bytes &wire) {
    Hash h("opt/wire/v1");
    h.bytes(wire.data(), wire.size());
    for (auto x : h.digest())
        printf("%02x", x);
}
