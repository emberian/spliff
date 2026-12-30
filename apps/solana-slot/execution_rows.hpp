#pragma once
#include "slot_layout.hpp"

namespace slot::execution {
// A plane is one gate across a power-of-two number of lanes in one
// column. Split the tail into smaller aligned planes instead of rounding
// the entire capture up to a power of two.
struct Tile {
    int start, first, lanes, width;
};

struct Table {
    int count;
    vector<Tile> tiles;
    Table(int &pos, int records, int width) : count(records) {
        int left = ((count + 16383) / 16384) * 64;
        for (int first = 0; left;) {
            int lanes = std::bit_floor(unsigned(left));
            pos = (pos + lanes - 1) & -lanes;
            tiles.push_back({pos, first, lanes, width});
            left -= lanes;
            first += lanes * 256;
            pos += width * lanes;
        }
    }
};

// Literals are wire indices, complemented with ~ for negation. For an
// AND gate, W holds the carry and V holds the low bit of a+b. Thus the
// transpose has just three signed edges. Pins are separate affine checks.
struct Circuit {
    struct Gate {
        int a, b;
    };
    struct Term {
        int bit;
        i64 weight;
    };
    using Pin = vector<Term>;
    int inputs;
    vector<Gate> gates;
    vector<Pin> pins;
    explicit Circuit(int n) : inputs(n) {}
    int size() const { return inputs + int(gates.size()); }
    int both(int a, int b) {
        int out = size();
        gates.push_back({a, b});
        return out;
    }
    int either(int a, int b) { return ~both(~a, ~b); }
    int matches(int first, int bits, unsigned value) {
        auto at = [&](int i) { return value >> i & 1 ? first + i : ~(first + i); };
        int v = at(0);
        for (int i = 1; i < bits; ++i)
            v = both(v, at(i));
        return v;
    }
};

struct Step : Circuit {
    // State is pc:21, next:21, remaining:21, terminal:1. The opcode
    // and signed displacement follow it, then the branch decision.
    static constexpr int op = 64, off = 72, taken = 88;
    Step() : Circuit(89) {
        int reserved = matches(42, 21, 0x1fffff);
        pins.push_back({{reserved, 1}});
        // matches appends gates. Fix their v7 order across calling conventions.
        int call = matches(op, 8, 0x85);
        int special = either(call, matches(op, 8, 0x8d));
        special = either(special, matches(op, 8, 0x95));
        int active = both(~63, ~special);
        int wide = matches(op, 8, 0x18);
        int jmp = matches(op, 3, 5);
        int jump = either(jmp, matches(op, 3, 6));
        pins.push_back({{both(taken, ~both(active, jump)), 1}});
        pins.push_back({{both(both(active, matches(op, 8, 5)), ~taken), 1}});
        Pin delta{{active, -1}, {both(active, wide), -1}};
        for (int i = 0; i < 21; ++i) {
            delta.push_back({both(active, 21 + i), 1LL << i});
            delta.push_back({both(active, i), -(1LL << i)});
        }
        for (int i = 0; i < 16; ++i)
            delta.push_back({both(taken, off + i), i == 15 ? 32768 : -(1LL << i)});
        pins.push_back(std::move(delta));
    }
};

struct Blake {
    static constexpr int input = 1024, state = 512, internal = 320;
    // The second half of the input lives in the B4 message stripe.
    static constexpr int output = state + 56 * internal, width = output + state;
    static int count(int tx) { return tx == 557 ? 547011 : 402135; }
    static int message_start(const Layout &l) {
        return l.height - ((count(l.tx) + 16383) / 16384) * 64 * state;
    }
    ConeDesc g;
    // Source of each of the six 32-bit words at every G. Inputs are
    // reused directly, so none of the 56 calls needs its own input copy.
    array<array<int, 6>, 56> sources{};
    array<int, 16> last{};
    explicit Blake(Descriptor d) : g(ConeDesc::from_bytes({d.data, d.len}).with_pub_inputs(0)) {
        if (g.n != 512 || g.ties != 192 || g.inputs != 192 || g.outputs != 128)
            throw std::runtime_error("BLAKE3 descriptor");
        for (int i = 0; i < 192; ++i)
            if (g.v_rows[i] != g.wbase + i)
                throw std::runtime_error("BLAKE3 input order");
        constexpr int perm[] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
        array<int, 16> msg;
        for (int i = 0; i < 16; ++i) {
            last[i] = 32 * i;
            msg[i] = state + 32 * i;
        }
        for (int r = 0; r < 7; ++r) {
            for (int k = 0; k < 8; ++k) {
                int n = 8 * r + k;
                for (int j = 0; j < 4; ++j) {
                    int ix = 4 * j + ((k + j * (k / 4)) & 3);
                    sources[n][j] = last[ix];
                    last[ix] = input + n * 128 + 32 * j;
                }
                sources[n][4] = msg[2 * k];
                sources[n][5] = msg[2 * k + 1];
            }
            auto prev = msg;
            for (int i = 0; i < 16; ++i)
                msg[i] = prev[perm[i]];
        }
    }
};

struct Shape {
    Step step;
    int end, message_start;
    Table steps, blake;
    Shape(int tx, int base)
        : end(base), message_start(Blake::message_start(Layout(tx))),
          steps(end, tx == 557 ? 25626941 : 7650624, step.size()),
          blake(end, Blake::count(tx), Blake::width) {
        end = (end + 65535) / 65536 * 65536;
    }
};
} // namespace slot::execution
