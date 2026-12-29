#pragma once
#include "execution.hpp"
#include "payment_core.hpp"
#include "../../prover/apple-metal/bit_planes.hpp"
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

// ReadTraceBlock asks for one complete band each time the prover revisits
// it. Store the two matrices directly in [block][column][word] order.
struct Trace {
    static constexpr int columnWords = H / 64;
    static constexpr int bandWords = K * columnWords;
    int blocks;
    vector<int> witness;
    vector<u64> planes;
    vector<vector<u64>> scratch;

    explicit Trace(const Statement &s)
        : blocks((std::max(s.n, s.rows) * s.lanes + H - 1) / H),
          witness(s.d.witnessRows()), planes(size_t(2) * blocks * bandWords),
          scratch(std::min(s.count() / 64, spliff::g_max_threads)) {}

    void operator()(bool v, int b, std::span<u32> dst) const {
        CHECK(b >= 0 && b < blocks && dst.size_bytes() == bandWords * sizeof(u64));
        memcpy(dst.data(), planes.data() + size_t(v * blocks + b) * bandWords, dst.size_bytes());
    }

    // A short slice contains several adjacent columns. No dummy lanes,
    // including for eight-lane Keccak. Each worker owns all bytes it writes.
    template<class Unit>
    void scatter(u64 *first, const vector<int> &ids, const u64 *mem, int lanes, int offset) {
        constexpr int width = sizeof(Unit) * 8;
        int rowsPerBlock = H / lanes;
        for (int start = 0; start < int(ids.size()); start += rowsPerBlock) {
            auto base = first + size_t(start / rowsPerBlock) * bandWords;
            int rows = std::min(rowsPerBlock, int(ids.size()) - start);
            for (int j = 0; j < rows; ++j) {
                u64 bits = mem[ids[start + j]];
                if constexpr (width == 64) {
                    base[j * (lanes / 64) + offset / 64] = bits;
                } else {
                    for (int c = 0; c < 64 / width; ++c) {
                        Unit part = Unit(bits >> (c * width));
                        memcpy(reinterpret_cast<u8 *>(base + c * columnWords) + j * sizeof(Unit),
                               &part, sizeof(Unit));
                    }
                }
            }
        }
    }

    void pack(const Statement &s) {
        int slices = s.count() / 64;
        int workers = int(scratch.size());
        vector<u8> valid(workers, 1);
        par(workers, [&](int worker) {
            auto &mem = scratch[worker];
            mem.resize(s.d.sz);
            for (int slice = worker * slices / workers; slice < (worker + 1) * slices / workers; ++slice) {
                auto src = s.row(slice * 64);
                for (int i = 0; i < s.words; ++i) {
                    auto a = mem.data() + 2 + 64 * i;
                    for (int j = 0; j < 64; ++j) a[j] = src[i + j * s.words];
                    bit_planes::transpose64(a);
                }
                if (!s.d.evaluate(mem.data())) {
                    valid[worker] = 0;
                    return;
                }
                auto store = [&](bool v, const vector<int> &ids) {
                    auto base = planes.data() + size_t(v * blocks) * bandWords
                              + (slice * 64 / s.lanes) * columnWords;
                    switch (s.lanes) {
                    case 8:  scatter<u8>(base, ids, mem.data(), 8, 0); break;
                    case 16: scatter<u16>(base, ids, mem.data(), 16, 0); break;
                    case 32: scatter<u32>(base, ids, mem.data(), 32, 0); break;
                    default: scatter<u64>(base, ids, mem.data(), s.lanes, slice * 64 % s.lanes);
                    }
                };
                store(false, witness);
                store(true, s.d.v);
            }
        });
        require(std::all_of(valid.begin(), valid.end(), [](u8 x) { return x; }), "invalid contract trace");
    }
};
