#pragma once
#include "common.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <sys/resource.h>
using Digest = array<u8, 32>;
static void require(bool ok, const char *msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
static string hexstr(Digest d) {
    string s;
    for (u8 b : d) {
        char h[3];
        snprintf(h, 3, "%02x", b);
        s += h;
    }
    return s;
}
static u64 peak() {
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    return r.ru_maxrss;
}
static constexpr u64 base = 0x10000;
enum Op {
    ADD,
    SLL,
    SLT,
    SLTU,
    XOR,
    SRL,
    OR,
    AND,
    SUB,
    SRA,
    ADDI,
    SLLI,
    SLTI,
    SLTIU,
    XORI,
    SRLI,
    ORI,
    ANDI,
    SRAI,
    ADDW,
    SLLW,
    SRLW,
    SUBW,
    SRAW,
    ADDIW,
    SLLIW,
    SRLIW,
    SRAIW,
    LUI,
    AUIPC,
    JAL,
    JALR,
    BEQ,
    BNE,
    BLT,
    BGE,
    BLTU,
    BGEU,
    LB,
    LH,
    LW,
    LD,
    LBU,
    LHU,
    LWU,
    SB,
    SH,
    SW,
    SD,
    FENCE,
    ECALL,
    EBREAK,
    MUL,
    MULH,
    MULHSU,
    MULHU,
    DIV,
    DIVU,
    REM,
    REMU,
    MULW,
    DIVW,
    DIVUW,
    REMW,
    REMUW,
    INVALID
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
static Dec decode(u32 w) {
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
    return d;
}
struct Image {
    vector<u32> code;
    Digest id;
    u64 origin = base, entry = base;
    // Static little-endian ELF64 executables or raw little-endian words. The
    // data image is zero-filled before copying PT_LOAD ranges.
    explicit Image(const string &path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        auto n = f.tellg();
        require(n > 0 && n <= (1 << 26), "image size");
        vector<u8> bytes(n);
        f.seekg(0);
        require(bool(f.read((char *)bytes.data(), n)), "binary read");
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
struct Cell {
    u64 val = 0;
    u32 ts = 0;
};
using Ram = std::unordered_map<u64, Cell>;
struct Step {
    u64 pc, x, y, old, z, next, addr, before, after;
    u32 word, src[5]; // instruction, rs1, rs2, rd and data RAM
};
struct MRow {
    u64 x, y, z, op;
};
struct State {
    u64 count = 0, pc = base, halt = 0, reg[32] = {};
    Digest mem{};
    bool operator==(const State &) const = default;
};
struct Log {
    vector<Step> rows;
    vector<MRow> m;
};
static Digest memory(const Ram &r) {
    vector<std::pair<u64, u64>> x;
    for (auto &[a, v] : r)
        if (v.val)
            x.emplace_back(a, v.val);
    std::sort(x.begin(), x.end());
    Hash h("rv/sparse-nonzero-le64/v1");
    for (auto [a, v] : x) {
        h.put(a);
        h.put(v);
    }
    return h.digest();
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
static u32 clockAt(u32 i) {
    return 4 * i + 1;
}
static State execute(const Image &im, u32 lim, Log &l) {
    State state;
    state.pc = im.entry;
    auto &reg = state.reg;
    u32 time[32] = {};
    vector<u32> fetch(im.code.size());
    auto mem = load(im);
    l.rows.reserve(lim);
    for (u32 i = 0; i < lim; i++) {
        u64 pc = state.pc;
        u32 word = im.fetch(pc);
        Dec d = decode(word);
        u32 t = clockAt(i);
        u64 x = reg[d.rs1], y = reg[d.rs2], b = d.imm;
        Step s{pc, x, y, reg[d.rd], 0, pc + 4, 0, 0, 0, word, {}};
        auto stamp = [&](int j, u32 &last, u32 now) {
            s.src[j] = last;
            last = now;
        };
        stamp(0, fetch[(pc - im.origin) / 4], t);
        stamp(1, time[d.rs1], t);
        stamp(2, time[d.rs2], t + 1);
        stamp(3, time[d.rd], t + 2);
        u64 z = 0;
        if (d.mul()) {
            z = mref(d.op, x, y);
            l.m.push_back({x, y, z, u64(d.op)});
        } else if (d.mem()) {
            s.addr = x + b;
            int n = d.width();
            require(!(s.addr & (n - 1)), "misaligned data");
            Cell &c = mem[s.addr & ~7ull];
            s.before = c.val;
            stamp(4, c.ts, t);
            int sh = (s.addr & 7) * 8;
            u64 mask = ~0ull >> (64 - 8 * n);
            if (d.store())
                c.val = (c.val & ~(mask << sh)) | ((y & mask) << sh);
            else {
                z = (c.val >> sh) & mask;
                if (d.op <= LD)
                    z = sx(z, n * 8);
            }
            s.after = c.val;
        } else if (d.branch()) {
            bool take = d.op == BEQ    ? x == y
                        : d.op == BNE  ? x != y
                        : d.op == BLT  ? i64(x) < i64(y)
                        : d.op == BGE  ? i64(x) >= i64(y)
                        : d.op == BLTU ? x < y
                                       : x >= y;
            if (take)
                s.next = pc + b;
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
                s.next = pc + b;
                break;
            case JALR:
                z = pc + 4;
                s.next = (x + b) & ~1ull;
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
        if (d.rd)
            reg[d.rd] = z;
        require(!(s.next & 3), "misaligned target");
        state.pc = s.next;
        state.count = i + 1;
        l.rows.push_back(s);
        if (state.halt)
            break;
    }
    std::reverse(l.m.begin(), l.m.end());
    state.mem = memory(mem);
    return state;
}
