// Build the verifier's read-only parameters from the exact same key
// generator and circuit definitions as the prover. No statement or proof
// is needed. The B4 rank depends on arity.
#include "zen.hpp"
#ifdef SPLIFF_Q36
#include "q36/gaussian.hpp"
#else
#include "ring.hpp"
#endif
int main() {
    for (Kind k : {SHA16, SHA64, SIMON, BLAKE}) {
        Dag d(k);
        circuit(d, k);
        auto code = coneDigest(d);
        CHECK(fwrite(code.data(), 1, code.size(), stdout) == code.size());
    }
    for (int step = 0; step <= pcs::last; step++) {
        pcs::KeyMap key(step);
#ifdef SPLIFF_Q36
        if (!step) {
            vector<u32> packed(key.a.begin(), key.a.end());
            CHECK(std::equal(packed.begin(), packed.end(), key.a.begin()));
            CHECK(fwrite(packed.data(), 8, pcs::keySize(step), stdout) == pcs::keySize(step));
            continue;
        }
        if (step == pcs::last)
            CHECK(pcs::blindOnto(key));
        auto &table = step == pcs::last ? key.freq : key.a;
        CHECK(fwrite(table.data(), 8, table.size(), stdout) == pcs::keySize(step));
#else
        CHECK(fwrite(key.a.data(), 8, key.a.size(), stdout) == key.a.size());
#endif
    }
    // Store the public transpose program once. Every edge uses a
    // signed byte coefficient and a 24-bit source index.
    vector<u32> program(4);
    for (Kind k : {SHA16, SHA64, SIMON, BLAKE}) {
        Dag d(k);
        circuit(d, k);
        program[int(k)] = program.size();
        program.push_back(d.size());
        program.insert(program.end(), d.v.begin(), d.v.end());
        program.insert(program.end(), d.out.begin(), d.out.end());
        for (auto it = d.ops.rbegin(); it != d.ops.rend(); ++it) {
            program.push_back(it->count);
            for (int j = 0; j < it->count; j++) {
                CHECK(it->src[j] < (1 << 24));
                int scale = it->scale[j];
                CHECK(scale == 1 || scale == -1 || scale == -2 || scale == -4);
                program.push_back(it->src[j] | (u32(it->scale[j]) << 24));
            }
        }
    }
    CHECK(fwrite(program.data(), 4, program.size(), stdout) == program.size());
    CHECK(!fflush(stdout));
}
