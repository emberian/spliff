#pragma once
#include "leaf.hpp"
static string file(const Shape &s, bool b) {
    return string(s.name()) + (b ? "B" : "A") + ".proof";
}
static void writeFile(const string &name, const void *p, size_t bytes) {
    std::ofstream f(name, std::ios::binary);
    CHECK(f.write((const char *)p, bytes));
    f.close();
    CHECK(f);
}
static void readFile(const string &name, void *p, size_t bytes) {
    std::ifstream f(name, std::ios::binary);
    CHECK(f.read((char *)p, bytes));
    CHECK(f.peek() == EOF);
}
static void transfer(Proof &p, u8 *data, bool encode) {
    size_t off = 0;
    p.fields([&](void *ptr, size_t n) {
        if (ptr == data + off) {
            off += n;
            return;
        }
        if (encode)
            memcpy(data + off, ptr, n);
        else
            memcpy(ptr, data + off, n);
        off += n;
    });
    CHECK(off == p.size());
}
static string fingerprint(const vector<u8> &wire) {
    Hash h(PC_WIRE_PREFIX "/wire");
    h.bytes(wire.data(), wire.size());
    char out[65] = {};
    auto d = h.digest();
    for (int i = 0; i < 32; i++)
        snprintf(out + 2 * i, 3, "%02x", d[i]);
    return out;
}
