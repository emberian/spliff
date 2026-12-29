#pragma once
#include "execution.hpp"
#include "payment_core.hpp"
struct Shape {
    Mode mode;
    int n, lanes, inputs, m, vm, bits, rows, words, stateBlocks;
    Dag d;
    explicit Shape(Mode mode, int l) : mode(mode), lanes(l), words(slots(mode)), d(words) {
        CHECK(std::has_single_bit(unsigned(l)) && l >= 8 && l <= 512);
        // Allocate each private balance once. Every use of that record
        // slot in the region now references its committed coordinates.
        // The first two ranges hold the ordered balance vectors. Make
        // their commitment subtrees disjoint even for a short batch.
        int stateWords = (mode == Mode::Sem || mode == Mode::Spl) ? 2 : 8;
        stateBlocks = (stateWords * 64 * l + H - 1) / H;
        for (int side = 0; side < 2; ++side) {
            if (mode == Mode::Spl) {
                d.hide(side ? 102 : 9);
                d.hide(side ? 103 : 61);
            } else {
                int first = mode == Mode::Sem ? 3 : 28;
                for (int j = 0; j < stateWords; ++j)
                    d.hide(first + side * stateWords + j);
            }
            d.n = (side + 1) * stateBlocks * (H / l);
        }
        if (mode == Mode::Spl) {
            for (int i = 104; i < 108; ++i)
                d.hide(i);
        } else if (mode != Mode::Sem) {
            for (int i = 52; i < 72; ++i)
                d.hide(i);
        }
        if (mode == Mode::Sem)
            payment(d);
        else if (mode == Mode::Spl)
            checked(d);
        else if (mode == Mode::Core)
            paymentCore(d);
        else {
            CHECK(mode == Mode::Full);
            frame(d);
        }
        // Private versions cannot be replayed from the public bus.
        // Check their entire read/write chain inside the cone.
        if (mode == Mode::Spl) {
            for (int i = 0; i < 2; ++i) {
                d.same(d.input(104 + i), d.input(i ? 61 : 9));
                d.same(d.input(106 + i), d.input(102 + i));
            }
            Bit alias = d.equal(d.wide(27), d.wide(79));
            d.same(d.mux64(alias, d.input(9), d.input(61)), d.input(61));
        } else if (mode != Mode::Sem) {
            for (int i = 0; i < 4; ++i)
                d.same(d.wide(28 + 4 * i), d.wide(52 + 4 * i));
            d.same(d.wide(52), d.wide(68));
        }
        inputs = d.inputs;
        n = d.n;
        rows = d.v.size();
        m = (n * l + H - 1) & -H;
        vm = (rows * l + 2047) & ~2047;
        bits = std::bit_width(unsigned(vm - 1));
        // W offsets fit signed 32 bits. Folded V and byte offsets need size_t.
        CHECK(m <= INT32_MAX / T && vm <= (1 << 27));
    }
    int count() const { return lanes * K; }
    const char *name() const { return names[int(mode)]; }
};
struct Statement : Shape {
    vector<u64> raw;
    vector<u32> pub;
    Statement(Mode which, int l, bool reader = false)
        : Shape(which, l), raw(reader ? 0 : words * count()), pub(reader ? 0 : K * lanes * inputs / 32) {}
    const u64 *row(int i) const { return raw.data() + i * words; }
    u64 *row(int i) { return raw.data() + i * words; }
    // The internal SSA record keeps its slot numbers. Skip private slots
    // entirely on disk and in Fiat-Shamir, including the final fuel balance.
    int publicWords() const { return words - int(d.privateInputs.size()) - (mode == Mode::Sem ? 5 : 0); }
    bool hidden(int i) const {
        return d.privateInputs.contains(i) || (mode == Mode::Sem && (i == 2 || (i >= 8 && i <= 11)));
    }
    vector<u64> statement() const {
        vector<u64> out;
        out.reserve(count() * publicWords());
        for (int t = 0; t < count(); ++t)
            for (int i = 0; i < words; ++i)
                if (!hidden(i))
                    out.push_back(row(t)[i]);
        return out;
    }
    void unpack(const vector<u64> &data) {
        size_t off = 0;
        for (int t = 0; t < count(); ++t)
            for (int i = 0; i < words; ++i)
                row(t)[i] = hidden(i) ? 0 : data.at(off++);
        CHECK(off == data.size());
    }
    void generate() {
        par(K, [&](int c) {
            for (int i = c * lanes; i < (c + 1) * lanes; i++)
                prepare(mode, i, row(i));
        });
    }
    void run() {
        par(K, [&](int c) {
            for (int i = c * lanes; i < (c + 1) * lanes; i++)
                execute(mode, row(i));
        });
    }
    // Transpose public words into [column][wire][lane]. Each eight-row
    // group fits in one byte even in the short Keccak batches.
    void pack() {
        par(K, [&](int c) {
            for (int k = 0; k < lanes; k += 8) {
                auto r = row(c * lanes + k);
                auto dst = (u8 *)pub.data() + c * inputs * lanes / 8 + k / 8;
                for (int i = 0; i < words; i++) {
                    u64 x[8];
                    for (int j = 0; j < 8; j++)
                        x[j] = r[i + j * words];
                    for (int j = 0; j < 8; j++) {
                        u64 a = 0;
                        for (int h = 0; h < 8; h++)
                            a |= ((x[h] >> j) & 0x0101010101010101ull) << h;
                        for (int h = 0; h < 8; h++)
                            dst[(64 * i + 8 * h + j) * (lanes / 8)] = a >> (8 * h);
                    }
                }
            }
        });
    }
};
// Each group writes whole columns. Short batches use the low lanes
// of the last word. Zero rows in the prefix isolate the two balances.
[[maybe_unused]] static void trace(const Statement &s, spliff::PackedTrace &dst) {
    const auto &d = s.d;
    const int stride = s.lanes / 8;
    vector<u64> in(s.inputs), mem(d.sz), z(s.n);
    vector<u8> w(s.n * stride), v(s.rows * stride);
    for (int c = 0; c < K; ++c) {
        auto src = reinterpret_cast<const u8 *>(s.pub.data()) + size_t(c) * s.inputs * stride;
        for (int off = 0; off < stride; off += 8) {
            int width = std::min(8, stride - off);
            std::fill(in.begin(), in.end(), 0);
            for (int i = 0; i < s.inputs; ++i)
                memcpy(&in[i], src + i * stride + off, width);
            // Replicate a live lane outside the short slice so predicates
            // on nonzero constants are also true in the unused lanes.
            if (width < 8)
                for (auto &x : in)
                    if (x & 1)
                        x |= ~u64(0) << (width * 8);
            require(d.run(in.data(), mem.data(), z.data()), "invalid contract trace");
            for (int j = 0; j < s.n; ++j)
                memcpy(&w[j * stride + off], &z[j], width);
            for (int j = 0; j < s.rows; ++j)
                memcpy(&v[j * stride + off], &mem[d.v[j]], width);
        }
        dst.write(false, c, 0, w);
        dst.write(true, c, 0, v);
    }
}
