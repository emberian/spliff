#include "checks.hpp"
#include <fstream>
using Bytes = vector<u8>;
static void encode(Proof &p, Bytes &wire) {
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
static void save(const string &name, const void *p, size_t n) {
    std::ofstream out(name, std::ios::binary);
    out.write((const char *)p, n);
    out.close();
    CHECK(out);
}
static bool load(const string &name, void *p, size_t n) {
    std::ifstream in(name, std::ios::binary);
    return bool(in.read((char *)p, n)) && in.peek() == EOF;
}
static void printDigest(const char *domain, const void *p, size_t n) {
    Hash h(domain);
    h.bytes(p, n);
    for (auto x : h.digest())
        printf("%02x", x);
}
