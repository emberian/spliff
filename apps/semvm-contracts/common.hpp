#pragma once
#include <spliff/zk_prover_verifier.hpp>
#include <map>
#include <stdexcept>
using spliff::now_ms;
using spliff::u64, spliff::i64, spliff::u128, spliff::i128, spliff::Hash;
using spliff::u8, spliff::i8, spliff::u16, spliff::i16, spliff::i32, spliff::u32;
using std::string, std::vector, std::array;
constexpr int K = 256, H = 65536, T = 18;
#define CHECK SPLIFF_CHECK
template <class F> static void par(int n, F fn) {
    spliff::par_for(n, fn);
}
template <class U> using Shared = spliff::SharedBuf<U>;
#include <fstream>
#include <span>
using Bytes = vector<u8>;
static void require(bool a, const char *s) {
    if (!a)
        throw std::runtime_error(s);
}
static Bytes file(const string &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    require(in && in.tellg() >= 0 && in.tellg() <= 1024 * 1024, "fixture size");
    Bytes b(in.tellg());
    in.seekg(0);
    require(bool(in.read((char *)b.data(), b.size())), "fixture read");
    return b;
}
template <class U> static U readLE(const u8 *p) {
    U v;
    memcpy(&v, p, sizeof v);
    return v;
}
static_assert(std::endian::native == std::endian::little);
static Bytes unhex(string s) {
    Bytes b;
    size_t i = s.starts_with("0x") ? 2 : 0;
    while (i + 1 < s.size() && isxdigit(s[i]) && isxdigit(s[i + 1])) {
        b.push_back(std::stoul(s.substr(i, 2), nullptr, 16));
        i += 2;
    }
    return b;
}
static string hexBytes(const auto &bytes) {
    const char *hex = "0123456789abcdef";
    string s;
    for (u8 x : bytes) {
        s += hex[x >> 4];
        s += hex[x & 15];
    }
    return s;
}
