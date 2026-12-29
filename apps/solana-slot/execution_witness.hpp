#pragma once
#include "execution_rows.hpp"
#include "native.hpp"

namespace slot::execution {
struct Columns {
    u64 *w, *v;
    int pitch;

    template <typename Pack> void fill(const Table &table, Pack pack) const {
        for (auto t : table.tiles) {
            par_for(256 * t.lanes / 64, [&](int j) {
                int lane = j * 64 % t.lanes, col = j * 64 / t.lanes;
                int first = t.first + col * t.lanes + lane;
                int base = col * pitch + (t.start + lane) / 64;
                auto store = [&](int bit, u64 a, u64 b) {
                    int dst = base + bit * (t.lanes / 64);
                    w[dst] = a;
                    v[dst] = b;
                };
                pack(first, store);
            });
        }
    }

    void circuit(const Table &table, const Circuit &c, auto input) const {
        fill(table, [&](int first, auto store) {
            thread_local vector<u64> a;
            a.resize(c.size());
            input(first, a.data());
            for (int j = 0; j < c.inputs; ++j)
                store(j, a[j], a[j]);
            auto literal = [&](int i) { return i < 0 ? ~a[~i] : a[i]; };
            int n = c.inputs;
            for (auto gate : c.gates) {
                u64 x = literal(gate.a), y = literal(gate.b);
                a[n] = x & y;
                store(n++, x & y, x ^ y);
            }
        });
    }

    void transitions(const Shape &s, const auto &job, std::string_view fault) const {
        struct Fetch {
            const u64 *p;
            int start;
        };
        vector<Fetch> tx;
        int count = 0;
        for (size_t i = 0; i < job.traces_n; ++i) {
            auto view = job.traces[i].fetched;
            if (view.size)
                tx.push_back({static_cast<const u64 *>(view.buffer().contents), count});
            count += view.size;
        }
        require(count == s.steps.count, "step table size");
        circuit(s.steps, s.step, [&](int first, u64 *input) {
            u64 state[64]{}, insn[64]{};
            auto it =
                std::upper_bound(tx.begin(), tx.end(), first, [](int i, Fetch f) { return i < f.start; });
            for (int i = 0; i < 64; ++i) {
                int index = first + i;
                if (index >= count) {
                    state[i] = 1ULL << 63;
                    continue;
                }
                if (it != tx.end() && it->start == index)
                    ++it;
                auto &f = it[-1];
                auto p = f.p + 2 * (index - f.start);
                state[i] = p[1];
                u8 op = p[0];
                u32 pc = state[i] & 0x1fffff, next = (state[i] >> 21) & 0x1fffff;
                bool take = !(state[i] >> 63) && op != 0x85 && op != 0x8d && op != 0x95 &&
                            ((op & 7) == 5 || (op & 7) == 6) && (op == 5 || next != pc + 1);
                insn[i] = op | (u64(u16(p[0] >> 16)) << 8) | (u64(take) << 24);
            }
            if (!first && fault == "step_opening")
                state[0] |= 0x1fffffULL << 42;
            transpose64(state);
            transpose64(insn);
            std::copy_n(state, 64, input);
            std::copy_n(insn, 25, input + 64);
        });
    }

    // Stripe the actual message bits directly into B4. The opening
    // consumes these same bits as inputs to the G descriptor.
    void messages(const Layout &l, const auto &job) const {
        int pos = Blake::message_start(l);
        Table table(pos, Blake::count(l.tx), Blake::state);
        require(job.b3_n == size_t(table.count) && pos == l.height, "message stripe");
        fill(table, [&](int first, auto store) {
            for (int k = 0; k < 8; ++k) {
                u64 block[64]{};
                for (int i = 0; i < 64 && first + i < table.count; ++i)
                    memcpy(&block[i], job.b3[first + i].data() + 16 + 2 * k, 8);
                if (!first && !k && std::string_view(job.fault) == "blake3_message")
                    block[0] ^= 1;
                transpose64(block);
                for (int j = 0; j < 64; ++j)
                    store(k * 64 + j, block[j], block[j]);
            }
        });
    }

    void compressions(const Shape &s, const Blake &b, const auto &job, std::string_view fault) const {
        const auto &table = s.blake;
        fill(table, [&](int first, auto store) {
            thread_local vector<u64> wires(Blake::input + 56 * 128), scratch;
            auto words = [&](int word, int bit) {
                u64 block[64]{};
                for (int i = 0; i < 64 && first + i < table.count; ++i)
                    memcpy(&block[i], job.b3[first + i].data() + word, 8);
                if (!first && word == 32 && fault == "blake3_opening")
                    block[0] ^= 1;
                transpose64(block);
                for (int j = 0; j < 64; ++j) {
                    store(bit + j, block[j], block[j]);
                    if (bit < Blake::state)
                        wires[bit + j] = block[j];
                }
            };
            for (int i = 0; i < 8; ++i)
                words(2 * i, i * 64);
            auto t = std::upper_bound(table.tiles.begin(), table.tiles.end(), first,
                                      [](int k, Tile t) { return k < t.first; }) -
                     1;
            int col = (first - t->first) / t->lanes, lane = (first - t->first) % t->lanes;
            int base = col * pitch + (s.message_start + t->first / 256 * Blake::state + lane) / 64;
            for (int bit = 0; bit < Blake::state; ++bit)
                wires[Blake::state + bit] = w[base + bit * (t->lanes / 64)];
            const auto &g = b.g;
            for (int k = 0; k < 56; ++k) {
                u64 in[192];
                for (int j = 0; j < 6; ++j)
                    std::copy_n(&wires[b.sources[k][j]], 32, in + 32 * j);
                g.eval_64lanes(in, 1, nullptr, nullptr, 1, &wires[Blake::input + k * 128], scratch);
                for (int j = 0; j < Blake::internal; ++j)
                    store(Blake::state + k * Blake::internal + j, scratch[g.wbase + 192 + j],
                          scratch[g.v_rows[192 + j]]);
            }
            for (int i = 0; i < 8; ++i)
                words(32 + 2 * i, Blake::output + i * 64);
        });
    }
};
} // namespace slot::execution
