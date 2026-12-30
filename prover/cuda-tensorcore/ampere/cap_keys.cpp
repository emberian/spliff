// Build-time public parameters only. Generate with the same domain and
// rejection of out-of-range coefficients as the independent host reader.
#if defined(RV_RUNS) && defined(__APPLE__)
#include "../../apple-metal/ring.hpp"
#elif defined(RV_RUNS)
#include "portable.hpp"
#ifdef _WIN32
#include "divide.hpp"
#endif
#include "ring.hpp"
#endif
#include "common.hpp"
#include "compact36.hpp"

int main() {
    namespace c = compact36;
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    array<c::KeyRows, 128> directory{};
    vector<c::Slots> slots;
    auto add = [&](int id, int n, int rank) {
        auto &row = directory.at(id);
        CHECK(!row.rank);
        row = {slots.size(), u64(n), u64(rank)};
        slots.resize(row.start + n * rank);
        par(n, [&](int r) {
            for (int k = 0; k < rank; ++k)
                slots[row.start + r * rank + k] = c::Key::generate(id, k, r);
        });
    };
    // Per-prefix high water marks for the benchmark layouts. The reader
    // can still expand any additional public rows on demand.
#ifdef RV_RUNS
    constexpr int heights[] = {2663, 743, 263, 503, 743, 1007, 887, 6167};
#else
    constexpr int heights[] = {535, 1047, 535, 535, 535, 535, 535, 535, 535, 535, 1559, 1047, 3607};
#endif
    int rings = c::Aux + c::Pad, id = 0;
    for (int n : heights) {
        add(id++, n, c::Root);
        rings += n;
    }
    for (int i = 0; i < 5; ++i) {
        c::Layout l(i, rings, c::cols[i], c::ranks[i], c::planes[i]);
        add(l.id, l.n, l.rank);
        if (!l.leaf) {
            add(l.id + 1, l.cm, c::Root);
            add(l.id + 2, l.ev, c::Root);
        }
        rings = l.next;
    }
    CHECK(fwrite(directory.data(), sizeof(directory), 1, stdout) == 1);
    CHECK(fwrite(slots.data(), sizeof(c::Slots), slots.size(), stdout) == slots.size());
    CHECK(!fflush(stdout));
#if defined(RV_RUNS) && !defined(__APPLE__)
    auto f = fopen("p61_keys.bin", "wb");
    CHECK(f);
    for (int id : {128, 256, 257}) {
        paired::Matrix a(20, id == 256 ? 2048 : 1024);
        a.expand(id);
        CHECK(fwrite(a.a.p, sizeof(paired::Ring), a.a.n, f) == a.a.n);
    }
    CHECK(!fclose(f));
#endif
}
