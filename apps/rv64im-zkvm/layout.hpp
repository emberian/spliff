#pragma once
#include "cone.hpp"
#include "field.hpp"

// A run is an interval in the public image ending at a control transfer,
// a tile limit or the cycle limit. Only a capacity bucket is transmitted.
// The state bus, including the clock, determines the order of instances.
constexpr unsigned maxCycleBits = 24;
constexpr u32 maxCycles = 1u << maxCycleBits;

struct Run {
    u32 first, length, capacity;
    // Round to a whole 256-column strip or one eighth of the binade.
    static u32 quantum(u32 n) { return std::max<u32>(K, std::bit_floor(n - 1) / 8); }
    static u32 bucket(u32 n) { return (n + quantum(n) - 1) & -quantum(n); }
    auto operator<=>(const Run &) const = default;
};
inline bool shiftOp(Op op) {
    return op == SLL || op == SRL || op == SRA || op == SLLW || op == SRLW || op == SRAW;
}
inline bool logicOp(Op op) {
    return op == AND || op == ANDI || op == XOR || op == XORI || op == OR || op == ORI;
}
// A left shift stores the current byte below the spill. A right shift
// stores it above the spill. Mode bit 4 extends a signed top byte.
inline u16 shiftPair(u32 a, u32 b) {
    int n = b & 7;
    if (!(b & 8))
        return u16(a << n);
    u32 value = a << 8;
    if ((b & 16) && (a & 128))
        value |= 0xff0000;
    return u16(value >> n);
}
inline int shiftMode(Op op, int byte) {
    int high = op == SRAW ? 3 : 7;
    return (op == SLL || op == SLLW ? 0 : 8) | (((op == SRA || op == SRAW) && byte == high) ? 16 : 0);
}
struct Layout {
    const Image &im;
    const State &st;
    vector<Run> runs;
    u32 extra = 0, written = 0;
    u64 m = 0, mem = 0;
    bool byteTable = false;
    size_t romCells() const { return (im.code.size() + 1) / 2; }
    size_t fixed() const { return romCells() + 4; }
    u64 addr(size_t i) const { return i < romCells() ? im.origin + 8 * i : 0x300000 + 8 * (i - romCells()); }
    bool reserved(u64 a) const { return a - im.origin < 8 * romCells() || a - 0x300000 < 32; }
    Layout(const Image &im, const State &s) : im(im), st(s) {
        require(im.code.size() <= (1 << 20) && im.origin <= UINT64_MAX - 8 * romCells(), "static ROM extent");
        require(im.origin + 8 * romCells() <= 0x300000 || im.origin >= 0x300020, "ROM overlaps I/O page");
    }
    // Start clocks and gaps are strictly below the retired count. RAM
    // versions include the final timestamp. A byte can occur eight times
    // per instruction, including eight identical pairs in a single shift.
    unsigned clockBits() const { return std::max<unsigned>(20u, std::bit_width(u32(st.count - 1))); }
    unsigned frequencyBits() const { return clockBits() + 4; }
    vector<Dec> decoded;
    void validate() {
        u64 cycles = 0, minimum = 0;
        decoded.resize(im.code.size());
        u64 extent = 0;
        for (size_t i = 0; i < runs.size(); i++) {
            auto [p, len, n] = runs[i];
            require(n && n <= maxCycles && n == Run::bucket(n) && len && len <= maxRun && u64(p) + len <= im.code.size() &&
                        (!i || std::pair{runs[i - 1].first, runs[i - 1].length} < std::pair{p, len}),
                    "run description");
            cycles += u64(n) * len;
            minimum += u64(n - Run::quantum(n) + 1) * len;
            extent += len;
            require(minimum <= st.count && extent <= im.code.size() * maxRun, "run extent");
            for (u32 j = 0; j < len; j++) {
                auto &d = decoded[p + j];
                if (d.op == INVALID)
                    d = decode(im.code[p + j]);
                require(j + 1 == len || !(d.branch() || d.halt() || d.op == JAL || d.op == JALR),
                        "run terminator");
                if (d.rd)
                    written |= 1u << d.rd;
                m += d.mul() ? n : 0;
                mem += d.mem() ? n : 0;
                byteTable |= shiftOp(d.op);
            }
        }
        require(cycles >= st.count && extra <= std::min(mem, st.count), "run capacities");
        for (int j = 0; j < 32; j++)
            require((written >> j & 1) || !st.reg[j], "untouched register");
    }
};

#ifndef CHECK_ONLY
struct Trace {
    vector<Instances> groups;
    // Position of each run, in order of first execution, in the sorted list.
    vector<u32> rank;
    vector<array<u32, 2>> freq;
    vector<Cell> fixed;
    vector<Ram::Entry> sparse;
    u64 ramcells = 0;
    // Execution already split the trace into run instances.
    void collect(Layout &layout, Log &log) {
        vector<Run> runs;
        for (auto [first, n] : log.spans)
            runs.push_back({first, n, 0});
        auto rows = std::move(log.groups);
        bool bytes = false;
        auto &decodeCache = log.decoded;
        for (auto &d : decodeCache)
            bytes |= d.op != INVALID && shiftOp(d.op);
        if (bytes) {
            freq.resize(65536);
            for (size_t group = 0; group < rows.size(); group++)
                for (u32 at : rows[group].time)
                    for (u32 j = 0; j < runs[group].length; j++) {
                        auto &s = log.rows[at + j];
                        auto d = decodeCache[runs[group].first + j];
                        if (!logicOp(d.op) && !shiftOp(d.op))
                            continue;
                        bool shift = shiftOp(d.op);
                        int width = shift && d.op >= SLLW ? 4 : 8;
                        for (int k = 0; k < width; k++) {
                            u8 a = s.x >> (8 * k);
                            u8 b = shift ? ((s.y & 7) | shiftMode(d.op, k))
                                         : ((d.op >= ADDI ? d.imm : s.y) >> (8 * k));
                            freq[(a << 8) | b][shift]++;
                        }
                    }
        }
        vector<int> order;
        for (int i = 0; i < int(rows.size()); ++i)
            order.push_back(i);
        std::sort(order.begin(), order.end(), [&](int i, int j) { return runs[i] < runs[j]; });
        rank.resize(order.size());
        for (int i : order) {
            rank[i] = u32(groups.size());
            groups.emplace_back(std::move(rows[i]));
            groups.back().live = log.count[i];
            runs[i].capacity = Run::bucket(log.count[i]);
            layout.runs.emplace_back(runs[i]);
        }
        for (size_t j = 0; j < layout.fixed(); j++)
            fixed.push_back(log.ram[layout.addr(j)]);
        for (auto &e : log.ram.slots)
            if (e.key != ~0ull && e.cell.ts) {
                ++ramcells;
                if (!layout.reserved(e.key))
                    sparse.push_back(e);
            }
        std::sort(sparse.begin(), sparse.end(), [](auto &a, auto &b) { return a.key < b.key; });
        layout.extra = sparse.size();
    }
};
#endif
