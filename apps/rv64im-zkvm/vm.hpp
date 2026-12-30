#pragma once
#include "common.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <limits>
#include <sys/resource.h>
using Digest = array<u8, 32>;
static void require(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
[[maybe_unused]] static string hexstr(Digest d) {
    string s;
    for (u8 b : d) {
        char h[3];
        snprintf(h, 3, "%02x", b);
        s += h;
    }
    return s;
}
[[maybe_unused]] static u64 peak() {
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    return r.ru_maxrss;
}
static constexpr u64 base = 0x10000;
enum Op {
#include "ops.inc"
};
static_assert(MUL < 64 && INVALID - MUL < 64);
struct Dec {
    Op op = INVALID;
    u32 rs1 = 0, rs2 = 0, rd = 0;
    u64 imm = 0;
    bool branch() const { return op >= BEQ && op <= BGEU; }
    bool mem() const { return op >= LB && op <= SD; }
    bool store() const { return op >= SB && op <= SD; }
    bool mul() const { return op >= MUL && op < INVALID; }
    bool halt() const { return op == ECALL || op == EBREAK; }
    int width() const { return 1 << ((store() ? op - SB : op - LB) & 3); }
};
static u64 sx(u64 x, int b) {
    return i64(x << (64 - b)) >> (64 - b);
}
[[maybe_unused]] static Dec decode(u32 w) {
    Dec d;
    u32 f = (w >> 12) & 7, g = w >> 25, h = w >> 20;
    d.rs1 = (w >> 15) & 31;
    d.rs2 = h & 31;
    d.rd = (w >> 7) & 31;
    switch (w & 127) {
    case 0x33:
        if (g == 0)
            d.op = Op(ADD + f);
        if (g == 32)
            d.op = f == 0 ? SUB : f == 5 ? SRA : INVALID;
        if (g == 1)
            d.op = Op(MUL + f);
        break;
    case 0x3b:
        if (g == 0)
            d.op = f == 0 ? ADDW : f == 1 ? SLLW : f == 5 ? SRLW : INVALID;
        if (g == 32)
            d.op = f == 0 ? SUBW : f == 5 ? SRAW : INVALID;
        if (g == 1)
            d.op = f == 0 ? MULW : f >= 4 ? Op(DIVW + f - 4) : INVALID;
        break;
    case 0x13:
        d.imm = sx(h, 12);
        d.op = Op(ADDI + f);
        if (f == 1 && g / 2 != 0)
            d.op = INVALID;
        if (f == 5 && g / 2 != 0)
            d.op = g / 2 == 16 ? SRAI : INVALID;
        break;
    case 0x1b:
        d.imm = sx(h, 12);
        if (f == 0)
            d.op = ADDIW;
        if (f == 1 && g == 0)
            d.op = SLLIW;
        if (f == 5)
            d.op = g == 0 ? SRLIW : g == 32 ? SRAIW : INVALID;
        break;
    case 0x37:
    case 0x17:
        d.op = (w & 127) == 0x37 ? LUI : AUIPC;
        d.imm = sx(w & ~4095u, 32);
        break;
    case 0x6f:
        d.op = JAL;
        d.imm = sx((w & 0xff000) | ((w >> 9) & 0x800) | ((w >> 20) & 0x7fe) | ((w >> 11) & 0x100000), 21);
        break;
    case 0x67:
        if (!f)
            d.op = JALR;
        d.imm = sx(h, 12);
        break;
    case 0x63:
        d.op = f < 2 ? Op(BEQ + f) : f >= 4 ? Op(BLT + f - 4) : INVALID;
        d.imm = sx(((w >> 7) & 30) | ((w >> 20) & 0x7e0) | ((w << 4) & 2048) | ((w >> 19) & 4096), 13);
        d.rd = 0;
        break;
    case 3:
        if (f < 7)
            d.op = Op(LB + f);
        d.imm = sx(h, 12);
        break;
    case 0x23:
        if (f < 4)
            d.op = Op(SB + f);
        d.imm = sx((g << 5) | d.rd, 12);
        d.rd = 0;
        break;
    case 0x0f:
        if (!f)
            d.op = FENCE;
        d.rd = 0;
        break;
    case 0x73:
        d.op = w == 0x73 ? ECALL : w == 0x100073 ? EBREAK : INVALID;
        break;
    }
    require(d.op != INVALID, "illegal instruction");
    // Unused register ports issue neutral reads at x0. Their instruction
    // bits may instead carry part of an immediate.
    if (d.op == LUI || d.op == AUIPC || d.op == JAL || d.op == FENCE || d.halt())
        d.rs1 = 0;
    if (!(d.op <= SRA || (d.op >= ADDW && d.op <= SRAW) || d.branch() || d.store() || d.mul()))
        d.rs2 = 0;
    return d;
}
struct Image {
    vector<u32> code;
    vector<u8> bytes;
    Digest id;
    u64 origin = base, entry = base;
    // Static little-endian ELF64 executables or raw little-endian words. The
    // data image is zero-filled before copying PT_LOAD ranges.
    static vector<u8> readImage(const string &path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        auto n = f.tellg();
        require(n > 0 && n <= (1 << 26), "image size");
        vector<u8> bytes(n);
        f.seekg(0);
        require(bool(f.read((char *)bytes.data(), n)), "binary read");
        return bytes;
    }
    explicit Image(const string &path) : Image(readImage(path)) {}
    explicit Image(vector<u8> buf) : bytes(std::move(buf)) {
        size_t n = bytes.size();
        require(n && n <= 1 << 26, "image length");
        Hash h("rv/image/v1");
        h.bytes(bytes.data(), bytes.size());
        id = h.digest();
        if (bytes.size() < 4 || memcmp(bytes.data(), "\177ELF", 4)) {
            require(n % 4 == 0, "incomplete word");
            code.resize(n / 4);
            memcpy(code.data(), bytes.data(), n);
            return;
        }
        auto get = [&](size_t off, int size) {
            u64 v = 0;
            require(off <= bytes.size() && size <= int(bytes.size() - off), "ELF offset");
            memcpy(&v, bytes.data() + off, size);
            return v;
        };
        require(get(4, 2) == 0x102 && get(16, 2) == 2 && get(18, 2) == 243 && get(54, 2) == 56,
                "ELF64 static RISC-V required");
        entry = get(24, 8);
        u64 ph = get(32, 8), phnum = get(56, 2);
        require(ph <= bytes.size() && phnum <= (bytes.size() - ph) / 56, "ELF program headers");
        struct Segment {
            u64 off, addr, size;
        };
        vector<Segment> seg;
        origin = ~0ull;
        u64 end = 0;
        bool found = false;
        for (u64 i = 0; i < phnum; i++, ph += 56) {
            u64 type = get(ph, 4);
            require(type != 2 && type != 3, "dynamic ELF unsupported");
            if (type != 1)
                continue;
            u64 off = get(ph + 8, 8), a = get(ph + 16, 8), sz = get(ph + 32, 8), ms = get(ph + 40, 8);
            require(off <= bytes.size() && sz <= bytes.size() - off && sz <= ms && a <= ~0ull - ms,
                    "ELF LOAD");
            if (!sz)
                continue;
            origin = std::min(origin, a & ~u64(7));
            end = std::max(end, a + sz);
            found |= (get(ph + 4, 4) & 1) && entry >= a && entry - a < sz;
            seg.push_back({off, a, sz});
        }
        require(found && end - origin <= (1 << 26), "ELF entry or span");
        code.resize((end - origin + 3) / 4);
        for (auto r : seg)
            memcpy((u8 *)code.data() + (r.addr - origin), bytes.data() + r.off, r.size);
    }
    u32 fetch(u64 pc) const {
        require(!(pc & 3) && (pc - origin) / 4 < code.size(), "bad pc");
        return code[(pc - origin) / 4];
    }
    u64 init(u64 addr) const {
        size_t i = (addr - origin) / 4;
        return i < code.size() ? code[i] | (u64(i + 1 < code.size() ? code[i + 1] : 0) << 32) : 0;
    }
};
struct State {
    u64 count = 0, pc = base, halt = 0, reg[32] = {};
    Digest io{};
    bool operator==(const State &) const = default;
};
// Longest straight-line run in one table row.
constexpr u32 maxRun = 64;
#ifndef CHECK_ONLY
struct Cell {
    u64 val = 0;
    u32 ts = 0;
};
// All data addresses here are aligned, including the highest possible RV64 word.
struct Ram {
    struct Entry {
        u64 key = ~0ull;
        Cell cell{};
    };
    vector<Entry> slots = vector<Entry>(64);
    size_t used = 0;
    Entry &find(u64 addr) {
        size_t mask = slots.size() - 1;
        size_t i = ((addr >> 3) * 0x9e3779b97f4a7c15ull) >> std::countl_zero(u64(mask));
        while (slots[i].key != ~0ull && slots[i].key != addr)
            i = (i + 1) & mask;
        return slots[i];
    }
    Cell &operator[](u64 addr) {
        if (3 * used >= 2 * slots.size()) {
            auto old = std::move(slots);
            slots = vector<Entry>(old.size() * 2);
            for (auto &e : old)
                if (e.key != ~0ull)
                    find(e.key) = e;
        }
        auto &e = find(addr);
        if (e.key == ~0ull) {
            e.key = addr;
            ++used;
        }
        return e.cell;
    }
};
struct Step {
    u64 x, y, z;
    u32 rom, access;
};
// An append-only log sized once for the cycle limit. Elements are left
// uninitialized, so untouched pages cost nothing. One block per element
// type is kept for the next proof in this process, with its pages mapped.
template <class U> struct Tape {
    static_assert(std::is_trivially_copyable_v<U> && std::is_trivially_destructible_v<U>);
    struct Block {
        std::unique_ptr<U[]> p;
        size_t capacity = 0;
    };
    static Block &spare() {
        static Block b;
        return b;
    }
    Block block;
    size_t n = 0;
    Tape() = default;
    Tape(Tape &&) = default;
    Tape &operator=(Tape &&other) {
        release();
        block = std::move(other.block);
        n = other.n;
        other.n = 0;
        return *this;
    }
    ~Tape() { release(); }
    void release() {
        if (block.capacity > spare().capacity)
            spare() = std::move(block);
        block = {};
    }
    void reserve(size_t capacity) {
        release();
        if (spare().capacity >= capacity)
            block = std::move(spare()), spare() = {};
        else
            block = {std::unique_ptr<U[]>(new U[capacity]), capacity};
        n = 0;
    }
    U &push() { return block.p[n++]; }
    void resize(size_t count) { n = count; }
    size_t size() const { return n; }
    U &operator[](size_t i) { return block.p[i]; }
    const U &operator[](size_t i) const { return block.p[i]; }
    U &back() { return block.p[n - 1]; }
    U *data() { return block.p.get(); }
    const U *data() const { return block.p.get(); }
    U *begin() { return block.p.get(); }
    U *end() { return block.p.get() + n; }
};
struct Access {
    u64 addr, before;
    u32 gap;
};
// Instances of one straight-line run in time order, each with the
// position of its entry snapshot in the shared register log.
struct Instances {
    u32 live = 0;
    vector<u32> time, snap;
};
struct Log {
    bool cutsOnly = false;
    Tape<Step> rows;
    vector<Dec> decoded;
    Tape<Access> memory;
    // The replay ABI needs just {before.low, before.high, gap}.
    Tape<u32> events;
    size_t memoryCount() const { return cutsOnly ? events.size()/3 : memory.size(); }
    Ram ram;
    // The first occurrence of a PC fixes the run length. Only the last
    // instance can be shorter, including termination inside a loop.
    vector<array<u32, 2>> spans;
    vector<Instances> groups;
    vector<int> index;
    // An entry snapshot holds the registers written so far, in index
    // order. Each epoch records where a wider register set begins.
    // Both logs are plain arrays sized for the cycle limit. Only the
    // pages execution writes are ever touched.
    Tape<u64> snaps;
    Tape<u32> starts;
    u64 snapCount = 0;
    u32 startCount = 0;
    vector<array<u32, 2>> epochs{{0, 0}};
    u32 written = 0;
    // Restart points for the device replay, at run instance boundaries
    // at least this many cycles apart: registers, position in the memory
    // log, and how many instances of each run came before.
    static constexpr u32 sliceCycles = 512;
    struct Cut {
        u32 time, rom, mem;
        array<u64, 32> reg;
        vector<u32> counts;
    };
    vector<Cut> cuts;
    vector<u32> count;
    u32 nextCut = 0;
    // A final instance cut short by the cycle limit has its own run.
    u32 tailTime = ~0u, tailGroup = 0;
    // Earlier snapshots omit a newly written register. It was zero.
    [[gnu::noinline]] u32 widen(u32 mask) {
        epochs.push_back({u32(snapCount), mask});
        return mask;
    }
    void reserve(u32 lim) {
        snaps.reserve(size_t(lim) * 31 + 1);
        starts.reserve(size_t(lim) * 3);
    }
    // Distribute the time-ordered instance records to their runs.
    void finish() {
        vector<u32> count(spans.size());
        for (u32 k = 0; k < startCount; k++)
            count[starts[3 * k]]++;
        for (size_t g = 0; g < groups.size(); g++) {
            groups[g].time.resize(count[g]);
            groups[g].snap.resize(count[g]);
            count[g] = 0;
        }
        for (u32 k = 0; k < startCount; k++) {
            u32 g = starts[3 * k], j = count[g]++;
            groups[g].time[j] = starts[3 * k + 1];
            groups[g].snap[j] = starts[3 * k + 2];
        }
    }
    // Start of a run instance at cycle i. Kept out of the interpreter loop.
    [[gnu::noinline]] u32 begin(const struct Image &im, u32 rom, u32 i, u32 lim, const u64 *reg, u32 written);
    u64 entry(u32 snap, int j) const {
        auto e = std::upper_bound(epochs.begin(), epochs.end(), snap,
                                  [](u32 v, const array<u32, 2> &a) { return v < a[0]; });
        u32 mask = (e - 1)->at(1);
        return (mask >> j & 1) ? snaps[snap + std::popcount(mask & ((1u << j) - 1))] : 0;
    }
    u64 mCount = 0, loads = 0, divs = 0, branches = 0, taken = 0, fetched = 0;
};
inline u32 Log::begin(const Image &im, u32 rom, u32 i, u32 lim, const u64 *reg, u32 written) {
    auto &l = *this;
    int g = l.index[rom];
    if (g < 0 || i + l.spans[g][1] > lim) {
        u32 n = 0;
        while (n < maxRun && i + n < lim) {
            require(rom + n < im.code.size(), "bad pc");
            auto &e = decoded[rom + n];
            if (e.op == INVALID) {
                e = decode(im.code[rom + n]);
                ++l.fetched;
            }
            ++n;
            if (e.branch() || e.halt() || e.op == JAL || e.op == JALR)
                break;
        }
        bool tail = g >= 0;
        g = int(l.spans.size());
        if (tail) {
            l.tailTime = i;
            l.tailGroup = u32(g);
        } else
            l.index[rom] = g;
        l.spans.push_back({rom, n});
        l.groups.emplace_back();
        l.count.push_back(0);
    }
    if (i >= l.nextCut) {
        auto &cut = l.cuts.emplace_back(Cut{i, rom, u32(l.memoryCount()), {}, l.count});
        std::copy_n(reg, 32, cut.reg.begin());
        l.nextCut = i + sliceCycles;
    }
    l.count[g]++;
    if (cutsOnly)
        return l.spans[g][1];
    auto record = l.starts.data() + 3 * size_t(l.startCount++);
    record[0] = u32(g);
    record[1] = i;
    record[2] = u32(l.snapCount);
    // A snapshot is never empty, so positions identify epochs.
    auto out = l.snaps.data() + l.snapCount;
    if (!written)
        *out++ = 0;
    for (u32 bits = written; bits; bits &= bits - 1)
        *out++ = reg[std::countr_zero(bits)];
    l.snapCount = out - l.snaps.data();
    return l.spans[g][1];
}
static Ram load(const Image &im) {
    Ram r;
    for (size_t j = 0; j < im.code.size(); j += 2)
        r[im.origin + j * 4] = {im.init(im.origin + j * 4), 0};
    return r;
}
static u64 mref(Op op, u64 x, u64 y) {
    if (op >= MULW) {
        bool s = op == DIVW || op == REMW;
        return sx(
            mref(op == MULW ? MUL : Op(DIV + op - DIVW), s ? sx(x, 32) : u32(x), s ? sx(y, 32) : u32(y)), 32);
    }
    switch (op) {
    case MUL:
        return x * y;
    case MULH:
        return (i128(i64(x)) * i64(y)) >> 64;
    case MULHSU:
        return (i128(i64(x)) * i128(y)) >> 64;
    case MULHU:
        return (u128(x) * y) >> 64;
    case DIV:
        return y ? u64(i128(i64(x)) / i64(y)) : ~0ull;
    case DIVU:
        return y ? x / y : ~0ull;
    case REM:
        return y ? u64(i128(i64(x)) % i64(y)) : x;
    case REMU:
        return y ? x % y : x;
    default:
        throw std::runtime_error("M op");
    }
}
template <bool cutsOnly = false> static State execute(const Image &im, u32 lim, Log &l) {
    State state;
    state.pc = im.entry;
    auto &reg = state.reg;
    auto &decoded=l.decoded;
    decoded.resize(im.code.size());
    auto &mem = l.ram;
    mem = load(im);
    l.cutsOnly = cutsOnly;
    if constexpr (!cutsOnly) {
        l.rows.reserve(lim);
        l.reserve(lim);
    }
    l.cuts.reserve((lim + Log::sliceCycles - 1) / Log::sliceCycles);
    if constexpr (cutsOnly)
        l.events.reserve(size_t(lim)*3);
    else
        l.memory.reserve(lim);
    l.index.assign(im.code.size(), -1);
    u32 left = 0, written = 0;
    for (u32 i = 0; i < lim; i++) {
        u64 pc = state.pc;
        u32 rom = u32((pc - im.origin) >> 2);
        // begin() validates and decodes the entire straight-line run.
        // A cached interior run needs only a count increment.
        if (!left) {
            im.fetch(pc);
            int g = l.index[rom];
            if (cutsOnly && g >= 0 && i < l.nextCut && i + l.spans[g][1] <= lim) {
                ++l.count[g];
                left = l.spans[g][1];
            } else
                left = l.begin(im, rom, i, lim, reg, written);
        }
        if constexpr (cutsOnly) {
            // Inside a decoded run, integer additions need no log entries.
            // Leave its final instruction to the normal retirement path so
            // that the PC, cycle limit and restart cuts stay synchronized.
            while (left > 1) {
                const auto &add = decoded[rom];
                if (add.op != ADD && add.op != ADDI)
                    break;
                if (add.rd)
                    reg[add.rd] = reg[add.rs1] + (add.op == ADD ? reg[add.rs2] : add.imm);
                --left;
                ++rom;
                ++i;
                pc += 4;
            }
        }
        --left;
        const auto &d = decoded[rom];
        u64 x = reg[d.rs1], y = reg[d.rs2], b = d.imm;
        u64 next=pc+4;
        Step s{x,y,0,u32((pc-im.origin)>>2),u32(l.memory.size())};
        u64 z = 0;
        if (d.mul()) {
            z = mref(d.op, x, y);
            ++l.mCount;
            l.divs += d.op >= DIV && d.op != MULW;
        } else if (d.mem()) {
            Access a;
            a.addr = x + b;
            int n = d.width();
            require(!(a.addr & (n - 1)), "misaligned data");
            Cell &c = mem[a.addr & ~7ull];
            a.before = c.val;
            a.gap = i - c.ts;
            if constexpr (cutsOnly) {
                l.events.push() = u32(a.before);
                l.events.push() = u32(a.before >> 32);
                l.events.push() = a.gap;
            } else
                l.memory.push() = a;
            c.ts = i + 1;
            l.loads += !d.store();
            int sh = (a.addr & 7) * 8;
            u64 mask = ~0ull >> (64 - 8 * n);
            if (d.store())
                c.val = (c.val & ~(mask << sh)) | ((y & mask) << sh);
            else {
                z = (c.val >> sh) & mask;
                if (d.op <= LD)
                    z = sx(z, n * 8);
            }
        } else if (d.branch()) {
            bool take = d.op == BEQ    ? x == y
                        : d.op == BNE  ? x != y
                        : d.op == BLT  ? i64(x) < i64(y)
                        : d.op == BGE  ? i64(x) >= i64(y)
                        : d.op == BLTU ? x < y
                                       : x >= y;
            ++l.branches;
            l.taken += take;
            if (take)
                next = pc + b;
        } else
            switch (d.op) {
            case ADD:
                z = x + y;
                break;
            case ADDI:
                z = x + b;
                break;
            case SUB:
                z = x - y;
                break;
            case ADDW:
                z = sx(x + y, 32);
                break;
            case ADDIW:
                z = sx(x + b, 32);
                break;
            case SUBW:
                z = sx(x - y, 32);
                break;
            case XOR:
                z = x ^ y;
                break;
            case XORI:
                z = x ^ b;
                break;
            case AND:
                z = x & y;
                break;
            case ANDI:
                z = x & b;
                break;
            case OR:
                z = x | y;
                break;
            case ORI:
                z = x | b;
                break;
            case SLT:
                z = i64(x) < i64(y);
                break;
            case SLTI:
                z = i64(x) < i64(b);
                break;
            case SLTU:
                z = x < y;
                break;
            case SLTIU:
                z = x < b;
                break;
            case SLL:
                z = x << (y & 63);
                break;
            case SLLI:
                z = x << (b & 63);
                break;
            case SRL:
                z = x >> (y & 63);
                break;
            case SRLI:
                z = x >> (b & 63);
                break;
            case SRA:
                z = i64(x) >> (y & 63);
                break;
            case SRAI:
                z = i64(x) >> (b & 63);
                break;
            case SLLW:
                z = sx(x << (y & 31), 32);
                break;
            case SLLIW:
                z = sx(x << (b & 31), 32);
                break;
            case SRLW:
                z = sx(u32(x) >> (y & 31), 32);
                break;
            case SRLIW:
                z = sx(u32(x) >> (b & 31), 32);
                break;
            case SRAW:
                z = i32(x) >> (y & 31);
                break;
            case SRAIW:
                z = i32(x) >> (b & 31);
                break;
            case LUI:
                z = b;
                break;
            case AUIPC:
                z = pc + b;
                break;
            case JAL:
                z = pc + 4;
                next = pc + b;
                break;
            case JALR:
                z = pc + 4;
                next = (x + b) & ~1ull;
                break;
            case FENCE:
                break;
            case ECALL:
            case EBREAK:
                state.halt = d.op == ECALL ? 1 : 2;
                break;
            default:
                throw std::runtime_error("unhandled op");
            }
        s.z = z;
        if (d.rd) {
            if (!cutsOnly && !(written >> d.rd & 1))
                written = l.widen(written | 1u << d.rd);
            reg[d.rd] = z;
        }
        require(!(next & 3), "misaligned target");
        state.pc = next;
        state.count = i + 1;
        if constexpr (!cutsOnly)
            l.rows.push() = s;
        if (state.halt)
            break;
    }
    l.written = written;
    if constexpr (!cutsOnly)
        l.finish();
    // Four little-endian output words at the guest I/O page.
    for (int i = 0; i < 4; ++i) {
        auto v = mem[0x300000 + 8 * i].val;
        memcpy(state.io.data() + 8 * i, &v, 8);
    }
    return state;
}

[[maybe_unused]] static State execute_cuts_only(const Image &im, u32 lim, Log &log) {
    return execute<true>(im, lim, log);
}
#endif
