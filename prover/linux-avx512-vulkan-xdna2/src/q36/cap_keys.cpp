// Expand public Q36 maps once for the standalone reader. Heights reserve
// space only. Larger statements generate the remaining rows on demand.
#include "zen.hpp"
#include "bridge.hpp"

int main() {
    namespace cap = compact36;
    vector<cap::PublicRows> directory(128);
    vector<cap::Slots> table;
    auto add = [&](int id, int height, int rank) {
        size_t offset = table.size();
        directory.at(id) = {offset, u64(height), u64(rank)};
        table.resize(offset + height * rank);
        par(height, [&](int r) {
            for (int k = 0; k < rank; k++)
                table[offset + r * rank + k] = cap::Key::generate(id, k, r);
        });
    };
    int rings = cap::Aux + cap::Pad;
    for (int id = 0; int height : {360, 104, 104, 104, 104, 104, 104, 184, 184, 584, 504, 1408}) {
        add(id++, height, cap::Root);
        rings += height;
    }
    for (int i = 0; i < cap::steps; i++) {
        cap::Layout l(i, rings, cap::cols[i], cap::ranks[i], cap::planes[i]);
        add(l.id, l.n, l.rank);
        if (!l.leaf) {
            add(l.id + 1, l.cm, cap::Root);
            add(l.id + 2, l.ev, cap::Root);
        }
        rings = l.next;
    }
    CHECK(fwrite(directory.data(), sizeof(directory[0]), directory.size(), stdout) == directory.size());
    CHECK(fwrite(table.data(), sizeof(table[0]), table.size(), stdout) == table.size());
    CHECK(!fflush(stdout));
}
