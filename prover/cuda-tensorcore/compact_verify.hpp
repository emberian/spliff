#pragma once
#include "compact.hpp"
namespace compact {
// The response challenge depends only on public data and literal proof
// bytes. Check it first so malformed inputs do not force a large key
// expansion. The ordinary verifier still checks the entire transcript.
inline void checkResponse(const Public &s, Tape prefix) {
    auto geo = Tables(s).geo;
    for (int n : arities)
        geo = geo.next(n);
    size_t tail = geo.cols * (A + 3) * D * 8 + geo.variables() * 2 * sizeof(E) + 32 + geo.width() * 3;
    require(prefix.data.size() > tail, "truncated proof");
    s.bind(prefix);
    prefix.off = prefix.data.size() - tail;
    prefix.tr.bytes(prefix.data.data(), prefix.off);
    Words t(geo.cols * A * D), m(geo.cols * 3 * D);
    prefix.residues(t);
    Vec r(geo.variables());
    for (auto &v : r) {
        prefix.field();
        prefix.field();
        v = prefix.point();
    }
    prefix.residues(m);
    auto row = eqv(span(r).subspan(6, lg(geo.rows)));
    response(prefix, geo, Matrix(std::size(arities), 0, A, geo.rows), {}, t, row, m);
}
inline void verifyCompact(const Public &s, vector<u8> proof) {
    require(s.bytes.size() == size_t(Arity) * s.lanes * 32, "public length");
    require(proof.size() == wireBytes(s), "proof length");
    Tape input(std::move(proof));
    checkResponse(s, input);
    protocol(input, s, nullptr);
}
inline void verifyFiles(Kind k, const char *pub = nullptr, const char *proof = nullptr) {
    double start = ms();
    Public s(k);
    s.bytes = read(pub ? string(pub) : s.stem() + ".public", s.bytes.size());
    auto bytes = read(proof ? string(proof) : s.stem() + ".proof", Limit - 1);
    auto n = bytes.size();
    verifyCompact(s, std::move(bytes));
    printf("VERIFIED rank=%d K=%d bytes=%zu verify_ms=%.3f\n", Rank, Arity, n, ms() - start);
}
} // namespace compact
