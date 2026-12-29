#pragma once
#include "compact_relation.hpp"

namespace compact {
// The frame has no attacker-supplied lengths or geometry.
inline size_t wireBytes(const Public &s) {
    Tables t(s);
    Geometry geo = t.geo;
    size_t fields = 6 + 3 * t.bits.n + 2 * t.gram.n + 2 * geo.variables();
    for (int n : arities) {
        geo = geo.next(n);
        fields += 2 * geo.variables();
    }
    size_t roots = 2 * std::size(arities) + 1;
    return roots * H * D * sizeof(u64) + fields * sizeof(E) + geo.cols * (A + 3) * D * sizeof(u64) +
           sizeof(Digest) + 3 * geo.width();
}
// Only senders construct the private trace, digit tables and Gram.
inline void protocol(Tape &wire, const Public &s, const Witness *witness, Accelerator gpu = nullptr) {
    require(wire.sending == (witness != nullptr), "role");
    s.bind(wire);
    Tables t(s);
    Coins coins(wire.sending);
    auto geo = t.geo;
    Matrix key(0, 0, A, geo.rows, wire.sending);
    B4 a;
    Digits x, flat;
    Words first, second;
    vector<u32> g;
    if (wire.sending) {
        t.first(*witness, a, x, coins);
        first = geo.commit(key, x, 0, Arity);
    }
    Pad pad;
    Root u = Root::bind(wire, 0, 1, Arity * A, first, flat, coins, 0, &pad);
    Bin1 j(wire.tr);
    if (wire.sending) {
        g = t.second(*witness, j, x, gpu);
        second = geo.commit(key, x, Arity, geo.cols);
    }
    Root v = Root::bind(wire, 0, 3, Arity * A, second, flat, coins, u.n * D);
    Booleanity bit;
    Gram gram;
    Stream rng(wire.tr, "leaf");
    bit.run(wire, s, witness, t.bits, rng);
    gram.run(wire, s, witness, t.gram, rng, g);
    Point p;
    {
        Relation rel(wire.tr, t, a, j, bit, gram);
        p = firstCheck(wire, geo, x, rel, pad);
    }
    descend(wire, geo, std::move(key), std::move(x), std::move(flat), {u, v}, std::move(p), coins);
}
inline vector<u8> prove(Public &s, span<const u8> input, Accelerator gpu = nullptr) {
    Witness w(s, input);
    Tape tape;
    protocol(tape, s, &w, gpu);
    require(tape.data.size() == wireBytes(s), "encoded size");
    return std::move(tape.data);
}
inline vector<u8> read(const string &path, size_t limit) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto n = in.tellg();
    require(n > 0 && size_t(n) <= limit, "file length");
    vector<u8> v(static_cast<size_t>(n));
    require(in.seekg(0) && in.read((char *)v.data(), n) && in.peek() == EOF, "file read");
    return v;
}
inline void generate(Kind k, const char *input = nullptr, Accelerator gpu = nullptr) {
    Public s(k);
    vector<u8> raw(s.bytes.size() * (k == BLAKE ? 2 : 1));
    if (input)
        raw = read(input, raw.size());
    else {
        Hash h(PC_WIRE_PREFIX "/cuda/fixture/v4");
        h.put(randomSeed());
        h.get(raw.data(), raw.size());
    }
    double start = ms();
    auto proof = prove(s, raw, gpu);
    writeFile(s.stem() + ".public", s.bytes.data(), s.bytes.size());
    writeFile(s.stem() + ".proof", proof.data(), proof.size());
    printf("COMPACT %s K=%d rank=%d bytes=%zu prover_ms=%.3f\n", s.stem().c_str(), Arity, Rank,
           proof.size(), ms() - start);
}
} // namespace compact
