#pragma once
#include "execution.hpp"
#include "payment_core.hpp"
#include "transpose.hpp"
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
    Statement(Mode which, int l, bool reader = false)
        : Shape(which, l), raw(reader ? 0 : words * count()) {}
    const u64 *row(int i) const { return raw.data() + i * words; }
    u64 *row(int i) { return raw.data() + i * words; }
    // The internal SSA record keeps its slot numbers. Skip private slots
    // entirely on disk and in Fiat-Shamir, including the final fuel balance.
    int publicWords() const { return words - int(d.privateInputs.size()) - (mode == Mode::Sem ? 5 : 0); }
    bool hidden(int i) const {
        return d.privateInputs.contains(i) || (mode == Mode::Sem && (i == 2 || (i >= 8 && i <= 11)));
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
};

// ReadTraceBlock supplies the only packed band. Recompute from the executed
// records on every visit, including the passes after transcript challenges.
struct Trace {
    static constexpr size_t bandBytes = size_t(K) * H / 8;
    static constexpr size_t scratchLimit = 16u << 20;
    const Statement &s;
    const int rowsPerBlock, blocks, workers;
    const vector<int> witness;
    vector<u64> scratch;
    vector<Dag::Op> selected;
    vector<u8> needed;

    explicit Trace(const Statement &s)
        : s(s), rowsPerBlock(H / s.lanes),
          blocks((std::max(s.n, s.rows) + rowsPerBlock - 1) / rowsPerBlock),
          workers(std::min({s.count() / 64, spliff::g_max_threads,
                            std::max(1, int(scratchLimit / (sizeof(u64) * s.d.sz)))})),
          witness(s.d.witnessRows()), scratch(size_t(workers) * s.d.sz) {}

    // A short slice spans multiple columns. Longer slices share a column
    // but own disjoint, whole 64-bit words in each row.
    template<class Unit>
    void scatter(u8 *base, std::span<const int> ids, const u64 *mem, int offset) const {
        constexpr int width = sizeof(Unit) * 8;
        for (size_t j = 0; j < ids.size(); ++j) {
            u64 bits = mem[ids[j]];
            for (int c = 0; c < 64 / width; ++c) {
                Unit part = Unit(bits >> (c * width));
                memcpy(base + c * (H / 8) + (j * s.lanes + offset) / 8, &part, sizeof(part));
            }
        }
    }

    // The two mapping hashes dominate wide WETH9 batches. A band
    // usually needs just part of one permutation. Walk backwards from
    // its requested wires, then evaluate the selected ops in DAG order.
    // Band zero always validates the complete execution before commitment.
    std::span<const Dag::Op> program(int b, std::span<const int> ids) {
        const auto &d = s.d;
        if (!b || s.mode != Mode::Full || s.lanes <= 16) return d.ops;
        needed.assign(d.sz, 0);
        for (int id : ids) needed[id] = 1;
        selected.clear();
        selected.reserve(d.ops.size());
        for (auto it = d.ops.rbegin(); it != d.ops.rend(); ++it) {
            auto o = *it;
            bool live = needed[o.out];
            if (o.kind == Dag::Gate)
                for (int j = 1; j <= o.width; ++j) live |= needed[o.out + j];
            if (!live) continue;
            selected.push_back(o);
            for (int j = 0; j < o.count; ++j) needed[d.args[o.src + j]] = 1;
        }
        std::reverse(selected.begin(), selected.end());
        return selected;
    }

    void operator()(bool v, int b, std::span<u32> dst) {
        CHECK(b >= 0 && b < blocks && dst.size_bytes() == bandBytes);
        const auto &rows = v ? s.d.v : witness;
        int start = b * rowsPerBlock;
        int count = std::min(rowsPerBlock, int(rows.size()) - start);
        if (count < rowsPerBlock) std::fill(dst.begin(), dst.end(), 0);
        if (count <= 0) return;
        auto ids = std::span(rows).subspan(start, count);
        auto ops = program(b, ids);
        const int slices = s.count() / 64;
        std::atomic<bool> valid{true};
        par(workers, [&](int worker) {
            auto mem = scratch.data() + size_t(worker) * s.d.sz;
            for (int slice = worker * slices / workers; slice < (worker + 1) * slices / workers; ++slice) {
                int first = slice * 64;
                auto src = s.row(first);
                for (int i = 0; i < s.words; ++i) {
                    auto a = mem + 2 + 64 * i;
                    for (int j = 0; j < 64; ++j) a[j] = src[i + j * s.words];
                    bit_planes::transpose64(a);
                }
                if (!s.d.evaluate(mem, ops)) {
                    valid = false;
                    return;
                }
                auto base = reinterpret_cast<u8 *>(dst.data()) + (first / s.lanes) * (H / 8);
                switch (s.lanes) {
                case 8:  scatter<u8>(base, ids, mem, 0); break;
                case 16: scatter<u16>(base, ids, mem, 0); break;
                case 32: scatter<u32>(base, ids, mem, 0); break;
                default: scatter<u64>(base, ids, mem, first % s.lanes);
                }
            }
        });
        require(valid, "invalid contract trace");
    }
};
