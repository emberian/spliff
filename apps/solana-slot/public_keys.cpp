// Generate only statement-independent material. The verifier can expand
// additional cap rows on demand if a prefix exceeds the cached extent.
#include "block36.hpp"
#include <cstdio>

int main() {
    namespace c = compact36;
    namespace b = slot::blocks;
    using namespace spliff;
    array<c::KeyRows, 128> index{};
    vector<c::Slots> slots;
    auto add = [&](int id, int n, int rank) {
        auto &key = index.at(id);
        SPLIFF_CHECK(!key.rank);
        key = {slots.size(), u64(n), u64(rank)};
        slots.resize(slots.size() + size_t(n) * rank);
        par_for(n, [&](int r) {
            for (int k = 0; k < rank; ++k)
                slots[key.start + r * rank + k] = c::Key::generate(id, k, r);
        });
    };
    int id = 0, rings = c::Aux + c::Pad;
    auto prefix = [&](int n) {
        add(id++, n, c::Root);
        rings += n;
    };
    for (int i = 0; i < slot::tucked::early; ++i)
        prefix(slot::tucked::Phases::image_length / 64 * 2 + c::Blind);
    for (int n : {2900, 450, 2600})
        prefix(n);
    for (int i = 0; i < int(std::size(c::cols)); ++i) {
        c::Layout l(i, rings, c::cols[i], c::ranks[i], c::planes[i]);
        add(l.id, l.n, l.rank);
        if (!l.leaf) {
            add(l.id + 1, l.cm, c::Root);
            add(l.id + 2, l.ev, c::Root);
        }
        rings = l.next;
    }
    auto write = [](const char *path, const auto &data) {
        auto f = std::fopen(path, "wb");
        SPLIFF_CHECK(f && std::fwrite(data.data(), sizeof(data[0]), data.size(), f) == data.size());
        SPLIFF_CHECK(std::fclose(f) == 0);
    };
    write("directory.bin", index);
    write("cap.bin", slots);
    b::Key key;
    vector<array<i32, 128>> block(b::width * b::rank);
    par_for(b::width, [&](int r) {
        for (int k = 0; k < b::rank; ++k) {
            auto a = key.poly(k, r);
            auto &dst = block[r * b::rank + k];
            for (int j = 0; j < 64; ++j) {
                i64 x = b::centered(a[j], Q36);
                dst[j] = b::low(x);
                dst[j + 64] = (x - dst[j]) / b::radix;
            }
        }
    });
    write("block.bin", block);
}
