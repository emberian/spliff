#pragma once
#include "circuit.hpp"
#include "field.hpp"

// Serialize the exact straight-line program used in the terminal adjoint.
// CONE1 includes the public I/O ties, variable order and signed coefficients.
static vector<u8> encodeCone(const Dag &d) {
    string name = d.sim ? "simon" : d.blake ? "blake3" : "sha256";
    string header = "CONE1 " + name + "\n";
    vector<u8> b(header.begin(), header.end());
    auto word = [&](u32 x) {
        for (int j = 0; j < 4; ++j)
            b.push_back(x >> (8 * j));
    };
    for (int x : {d.n, d.inputs, d.outputs, d.sim ? 0 : d.inputs, int(d.ops.size())})
        word(x);
    for (int r : d.v)
        word(r);
    for (int r : d.out)
        word(r);
    for (auto &op : d.ops) {
        b.push_back(op.count);
        for (int j = 0; j < op.count; j++) {
            word(op.src[j]);
            b.push_back(op.scale[j]);
        }
    }
    return b;
}
static Digest coneDigest(const Dag &d) {
    auto code = encodeCone(d);
    Digest digest;
    require(SHA256(code.data(), code.size(), digest.data()) != nullptr, "SHA256");
    return digest;
}
static void bindProfile(Hash &h, const Shape &s, const Dag &dag) {
    h.put(coneDigest(dag));
    for (int x : {s.n, s.lanes, s.inputs, s.outputs, s.m, s.bits, K, T, Rank, R, Zmax})
        h.put(u32(x));
    h.put(P);
    h.put(prime);
    h.put(5u);
#ifdef ARITY
    h.put(H);
    h.put(L);
    h.put(B_proj_sq);
#else
    h.put(s.m);
    h.put(s.m / 256);
    h.put(u64(220) * 220 * s.m);
    h.put(4096u);
    h.put(2u); // two-stage projection
#endif
}
