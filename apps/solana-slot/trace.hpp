#pragma once
#include <functional>
#include <thread>
#include <future>
#include "hashes.hpp"
#include "pda.hpp"
extern "C" int frame_read(TrjittNativeCtx *, unsigned, u64, u8 *, size_t);
enum Op { MUL, MULHU, MULH, DIV, DIVU, REM, REMU, MULW, DIVW, DIVUW, REMW, REMUW, INVALID };
struct Step {
    u64 z;
    u32 pc, next, cu, left, frame;
    u8 kind, op, dst, src;
    bool operator==(const Step &) const = default;
};
static_assert(sizeof(Step) == 32);
struct Outcome {
    u64 amount, lam, fee, units;
    u32 tx, index, err, ix;
    Digest data;
    bool operator==(const Outcome &) const = default;
};
struct Rule {
    u64 before, after;
    u32 depth, index, writable, mine, changed, frame;
    bool operator==(const Rule &) const = default;
};
static_assert(sizeof(Outcome) == 80 && sizeof(Rule) == 40);
struct Trace {
    vector<Step> step;
    vector<Outcome> outs;
    vector<Rule> rules;
    template <class A> void section(File &f, vector<A> &v, u64 limit) {
        u64 n = v.size();
        f.item(n);
        require(n <= limit, "trace size");
        v.resize(n);
        f.vec(v);
    }
    void io(File &f) {
        section(f, outs, 262144);
        section(f, rules, 1000000);
        section(f, step, 16000000);
    }
};
// Paged per-frame byte history. Pages are reused after the end of a frame.
// Touched addresses have a stable first-access order for the closure log.
struct ByteHistory {
    static constexpr size_t pageSize = 1024;
    struct Page {
        Cell cells[pageSize]{};
    };
    array<vector<std::unique_ptr<Page>>, 5> pages;
    vector<u64> order;
    Cell &at(u64 addr) {
        auto region = addr >> 32;
        require(region < 5, "address");
        auto i = u32(addr) / pageSize;
        auto &v = pages[region];
        if (i >= v.size())
            v.resize(i + 1);
        if (!v[i])
            v[i] = std::make_unique<Page>();
        return v[i]->cells[addr % pageSize];
    }
};
static thread_local array<ByteHistory, 10> history;
struct Local {
    u32 id = 0, pid = 0;
    TrjittSimFrameInfo *f = nullptr;
    array<u64, 11> reg{};
    array<Cell, 11> registers{};
    ByteHistory *bytes;
    vector<u64> inputs;
    u32 pc = 0, cu = 0;
    Bytes bulk;
    u64 sysid = 0;
    u64 key(u64 a) const { return (u64(id) << 40) | a; }
    Bytes read(u64 va, size_t len) {
        require(len <= 1 << 24, "read cap");
        Bytes v(len);
        require(!len || frame_read(f->ctx, f->depth, va, v.data(), len), "frame access");
        return v;
    }
};
struct Stats {
    u64 calls = 0, ret = 0, sys = 0, cpis = 0, success = 0;
    u32 version = 0;
};
struct EventBytes {
    Bytes stream;
    void bytes(const void *p, size_t n) {
        const auto *x = (const u8 *)p;
        if (n)
            stream.insert(stream.end(), x, x + n);
    }
    template <class A> void put(const A &x) { bytes(&x, sizeof(x)); }
    Digest digest() const { return tree(stream.data(), stream.size()); }
};
struct Fetch {
    u32 pid, pc, index;
};
struct Execution {
    Bank &bank;
    Trace &log;
    Tables t;
    std::map<u32, u64> syscalls;
    vector<Stats> stats;
    std::map<std::pair<int, int>, u64> links;
    std::map<u64, Cell> rom;
    std::map<Digest, int> checked;
    array<Local *, 10> frames{};
    u32 top = 0, id = 0;
    u64 i = 0, j = 0, k = 0, cpi = 0, inner = 0, byteStores = 0;
    u32 frameids[10]{};
    Hash outcomes{"slot/transaction-summary"};
    EventBytes events;
    vector<Fetch> fetch;
    vector<Digest> firstPDA;
    bool split = false;
    explicit Execution(Bank &b, Trace &l, bool split = false)
        : bank(b), log(l), stats(b.programs.size()), split(split) {
        if (split)
            return;
        size_t est = b.txs.size() * 5000;
#ifdef CHECK_ONLY
        t.ports.reserve(est * 8);
        t.sends.reserve(est * 2);
        t.rows[Core].reserve(est);
#endif

        log.step.reserve(est);
    }
    void mem(Local &f, u64 addr, u64 pre, u64 post, size_t width) {
        for (size_t q = 0; q < width; q++) {
            auto &c = f.bytes->at(addr + q);
            if (!c.ts)
                f.bytes->order.push_back(addr + q);
            if (!c.ts && addr + q >= 0x400000000ULL)
                f.inputs.push_back(addr + q);
            t.touch(c, f.key(addr + q), u8(pre), u8(post));
            pre >>= 8;
            post >>= 8;
        }
        require((addr >> 32) <= 4, "guest region");
        t.counts[addr >> 32] += width;
    }
    void refresh(Local &f) {
        for (auto a : f.inputs) {
            auto &c = f.bytes->at(a);
            u8 v = 0;
            require(frame_read(f.f->ctx, f.f->depth, a, &v, 1), "CPI refresh");
            if (c.last != v)
                t.touch(c, f.key(a), c.last, v);
        }
    }
    void startSys(Local &f, u64 sys) {
        f.sysid = sys;
        syscalls[sys]++;
        stats[f.pid].sys++;
        auto &r = f.reg;
        if (sys == SIM_SYS_MEMCPY || sys == SIM_SYS_MEMMOVE)
            f.bulk = f.read(r[2], r[3]);
        if (sys == SIM_SYS_MEMSET) {
            require(r[3] <= (1 << 24), "memset cap");
            f.bulk.assign(r[3], r[2]);
        }
        if (sys == SIM_SYS_MEMCMP) {
            f.bulk = f.read(r[1], r[3]);
            auto other = f.read(r[2], r[3]);
            f.bulk.insert(f.bulk.end(), other.begin(), other.end());
        }
        if (sys == SIM_SYS_SHA256 || sys == SIM_SYS_BLAKE3 || sys == SIM_SYS_KECCAK256) {
            f.bulk.clear();
            require(r[2] <= 64, "hash slices");
            auto v = f.read(r[1], 16 * r[2]);
            for (u32 q = 0; q < r[2]; q++) {
                auto part = f.read(get<u64>(&v[16 * q]), get<u64>(&v[16 * q + 8]));
                f.bulk.insert(f.bulk.end(), part.begin(), part.end());
            }
        }
    }
    void endSys(Local &f, u64 res, u64 cost) {
        u64 sys = f.sysid;
        auto &r = f.reg;
        t.add(SystemCall, {sys, cost, res, f.id, r[1], r[2]});
        if (sys == SIM_SYS_INVOKE_SIGNED_C || sys == SIM_SYS_INVOKE_SIGNED_RUST)
            refresh(f);
        if (sys == SIM_SYS_MEMCPY || sys == SIM_SYS_MEMMOVE || sys == SIM_SYS_MEMSET ||
            sys == SIM_SYS_MEMCMP) {
            bool cmp = sys == SIM_SYS_MEMCMP;
            size_t n = r[3];
            Bytes out = cmp ? f.read(r[4], 4) : f.read(r[1], n);
            int diff = 0;
            for (size_t q = 0; q < n; q += 8) {
                size_t width = std::min(size_t(8), n - q);
                u64 a = 0, b = 0;
                memcpy(&a, &f.bulk[q], width);
                memcpy(&b, cmp ? &f.bulk[n + q] : &out[q], width);
                if (cmp) {
                    int d = 0;
                    for (unsigned m = 0; m < width && !d; m++)
                        d = int(u8(a >> (8 * m))) - int(u8(b >> (8 * m)));
                    t.add(Compare, {a, b, u64(d == 0)});
                    if (!diff)
                        diff = d;
                } else
                    t.add(Copy, {a, b, width});
            }
            require(!cmp || diff == get<i32>(out.data()), "memcmp output");
        }
        if (sys == SIM_SYS_SHA256 || sys == SIM_SYS_BLAKE3 || sys == SIM_SYS_KECCAK256) {
            auto d = get<Digest>(f.read(r[3], 32).data());
            if (sys == SIM_SYS_SHA256)
                t.sha256(f.bulk, d);
            if (sys == SIM_SYS_BLAKE3)
                BlakeTrace{t}.check(f.bulk, &d, 32);
            if (sys == SIM_SYS_KECCAK256)
                checkKeccak(t, f.bulk, d);
            events.put(sys);
            events.put(d);
        }
        f.sysid = 0;
    }
    u64 begin(u64 pc, u64 cu, const u64 *r, u64 *hint) {
        auto &f = *frames[top];
        auto &d = f.f->program->insns[pc];
        require(pc < (1 << 24) && cu < (1 << 21) && i < 16000000, "frame bounds");
        f.pc = pc;
        f.cu = cu;
        for (int q = 0; q < 11; q++)
            f.reg[q] = r[4 * q];
        u64 key = (u64(0xf000 + f.pid) << 40) | (f.f->program->text_vaddr + pc * 8);
        u64 code = u64(d.kind) | (u64(d.subop) << 8) | (u64(d.dst) << 16) | (u64(d.src) << 20) |
                   (u64(u16(d.off)) << 24);
        if (split) {
            u32 p = t.ports.size();
            fetch.push_back({f.pid, u32(pc), p});
            t.ports.push_back({key, code, code, 0, p + 1});
            t.ports.push_back({key + 1, d.imm64, d.imm64, 0, p + 2});
        } else {
            t.touch(rom[key], key, code, code);
            t.touch(rom[key + 1], key + 1, d.imm64, d.imm64);
        }
        t.counts[5]++;
        if (d.kind == SIMD_OP_CALL_SYS)
            startSys(f, d.hash);
#ifdef CHECK_ONLY
        require(i < log.step.size(), "missing port");
        auto &s = log.step[i];
        require(s.pc == pc && s.cu == cu && s.frame == f.id && s.kind == d.kind && s.op == d.subop &&
                    s.dst == d.dst && s.src == d.src,
                "ROM/PC/CU");
        *hint = s.z;
#else
        (void)hint;
        log.step.emplace_back();
#endif
        return i++;
    }
    void finish(u64 index, u64 npc, u64 left, const u64 *r, u64 old) {
        auto &f = *frames[top];
        auto &d = f.f->program->insns[f.pc];
        u8 op = d.subop, kind = d.kind;
        u64 x = f.reg[d.dst], y = d.src <= 10 ? f.reg[d.src] : 0, z = r[4 * d.dst];
        if (kind == SIMD_OP_CALL_SYS || kind == SIMD_OP_EXIT)
            z = r[0];
        Step s{z, f.pc, u32(npc), f.cu, u32(left), f.id, kind, op, d.dst, d.src};
#ifdef CHECK_ONLY
        require(log.step[index] == s, kind == SIMD_OP_LDX ? "guest memory read" : "trace transition");
#else
        log.step[index] = s;
#endif
        require(npc < (1 << 24) && left < f.cu, "PC or CU range");
        t.add(Core, {f.pc, (npc - f.pc) & 0xffffff, npc, left, f.cu - left, f.cu});
        for (unsigned q = 0; q < 11; q++) {
            bool used =
                (q == d.dst || q == d.src || r[4 * q] != f.reg[q] || (kind == SIMD_OP_CALL_SYS && q <= 5) ||
                 ((kind == SIMD_OP_CALL_REG || kind == SIMD_OP_CALL_IMM || kind == SIMD_OP_EXIT) && q >= 6));
            if (used) {
                t.touch(f.registers[q], f.key(0x1000000000ULL + q), f.reg[q], r[4 * q]);
                t.counts[6]++;
            }
        }
        if (kind >= 2 && kind <= 5) {
            bool narrow = kind >= 4, imm = !(kind & 1), v2 = f.f->program->sbpf_ver == 2;
            if (imm)
                y = d.imm64;
            if (narrow) {
                bool ext = (!v2 && (op == SIMD_ALU_ADD || op == SIMD_ALU_SUB || op == SIMD_ALU_MUL)) ||
                           (op == SIMD_ALU_MOV && v2 && !imm);
                require(z == (ext ? u64(i64(i32(z))) : u32(z)), "32-bit extension");
                x = u32(x);
                y = u32(y);
                z = u32(z);
            }
            switch (op) {
            case SIMD_ALU_MOV:
                t.add(Move, {y, z});
                break;
            case SIMD_ALU_NEG:
                y = x;
                x = 0;
                [[fallthrough]];
            case SIMD_ALU_SUB:
            case SIMD_ALU_ADD: {
                if (op == SIMD_ALU_SUB && v2 && imm)
                    std::swap(x, y);
                bool minus = op != SIMD_ALU_ADD;
                t.add(Add, {x, minus ? ~y : y, z, u64(minus), u64(narrow)});
                break;
            }
            case SIMD_ALU_AND:
            case SIMD_ALU_OR:
            case SIMD_ALU_HOR64:
            case SIMD_ALU_XOR:
                t.add(Logic, {x, y, z, u64(op == SIMD_ALU_AND ? 1 : op == SIMD_ALU_XOR ? 2 : 4)});
                break;
            case SIMD_ALU_LSH:
            case SIMD_ALU_RSH:
            case SIMD_ALU_ARSH:
                t.add(Shift, {x, y & (narrow ? 31 : 63), z,
                              u64(op == SIMD_ALU_LSH) + 2u * (op == SIMD_ALU_ARSH) + 4u * narrow});
                break;
            default: {
                Op m = op == SIMD_ALU_MUL     ? (narrow ? MULW : MUL)
                       : op == SIMD_ALU_SHMUL ? MULH
                       : op == SIMD_ALU_UHMUL ? MULHU
                       : op == SIMD_ALU_DIV   ? (narrow ? DIVUW : DIVU)
                       : op == SIMD_ALU_MOD   ? (narrow ? REMUW : REMU)
                       : op == SIMD_ALU_SDIV  ? (narrow ? DIVW : DIV)
                       : op == SIMD_ALU_SMOD  ? (narrow ? REMW : REM)
                                              : INVALID;

                require(m != INVALID, "PQR opcode");
                if (m >= DIV && m != MULW) {
                    require(y, "division by zero");
                    if (op == SIMD_ALU_SDIV || op == SIMD_ALU_SMOD)
                        require(x != (narrow ? 1ull << 31 : 1ull << 63) ||
                                    y != (narrow ? 0xffffffffull : ~0ull),
                                "division overflow");
                }
                t.add(MulDiv64, {x, y, z, 1ull << m});
                break;
            }
            }
        } else if (kind == SIMD_OP_ENDIAN) {
            require(op < 6, "endian width");
            int width = 2 << (op % 3);
            u64 val = 0;
            for (int q = 0; q < width; q++)
                val |= u64(u8(x >> (8 * (op < 3 ? q : width - 1 - q)))) << (8 * q);
            t.add(Move, {val, z});
        } else if (kind == SIMD_OP_LDDW)
            t.add(Move, {d.imm64, z});
        else if (kind >= 8 && kind <= 10) {
            bool ld = kind == 8;
            u64 base = ld ? y : x, addr = base + i64(d.off);
            u64 value = ld ? z : kind == 10 ? d.imm64 : y;
            u64 lane = op == 8 ? value : value & ((1ull << (8 * op)) - 1);
            require(!ld || z == lane, "zero-extended load");
            mem(f, addr, ld ? z : old, lane, op);
            if (!ld)
                byteStores += op;
            t.add(Memory, {base, u16(d.off), addr, value, lane, op});
        } else if (kind >= 12 && kind <= 15) {
            if (!(kind & 1))
                y = d.imm64;
            bool narrow = kind >= 14;
            if (narrow) {
                x = u32(x);
                y = u32(y);
            }
            if (op == 5 || op == 6 || op == 9 || op == 10) {
                u64 mask = 1ull << (narrow ? 31 : 63);
                x ^= mask;
                y ^= mask;
            }
            bool flip = op == 1 || op == 5 || op == 8 || op == 10;
            if (flip)
                std::swap(x, y);
            bool taken = npc != f.pc + 1;
            if (d.off != 0)
                t.add(Branch, {x, y, u64(taken),
                               1ull << (op == 0                                    ? 0
                                        : op == 4                                  ? 1
                                        : op == 3                                  ? 2
                                        : op == 1 || op == 5 || op == 7 || op == 9 ? 3
                                                                                   : 4)});
        } else if (kind == SIMD_OP_CALL_SYS)
            endSys(f, z, f.cu - left);
    }
};
static thread_local Execution *active;
extern "C" u64 witness_begin(u64 pc, u64 cu, const u64 *r, u64 *hint) {
    return active ? active->begin(pc, cu, r, hint) : 0;
}
extern "C" void witness_end(u64 id, u64 npc, u64 cu, const u64 *r, u64 prev) {
    if (active)
        active->finish(id, npc, cu, r, prev);
}
extern "C" void sysmem(unsigned depth, u64 va, const u8 *pre, const u8 *post, size_t len) {
    if (!active || !active->frames[depth])
        return;
    for (size_t i = 0; i < len; i += 8) {
        size_t n = std::min(len - i, size_t(8));
        u64 a = 0, b = 0;
        memcpy(&a, pre + i, n);
        memcpy(&b, post + i, n);
        active->mem(*active->frames[depth], va + i, a, b, n);
    }
}
extern "C" void pda_check(const u8 *bytes, size_t n, const u8 *d, int off) {
    if (!active)
        return;
    auto &a = *active;
    auto h = get<Digest>(d);
    a.t.sha256(Bytes(bytes, bytes + n), h);
    auto [it, first] = a.checked.emplace(h, off);
    require(it->second == off, "PDA consistency");
    if (first)
        a.firstPDA.push_back(h);
    a.t.add(PDA, {get<u64>(d), get<u64>(d + 8), get<u64>(d + 16), get<u64>(d + 24), u64(off), u64(!off)});
}
extern "C" void checked_account(unsigned depth, unsigned idx, unsigned wr, unsigned mine, unsigned changed,
                                u64 pre, u64 post) {
    if (!active)
        return;
    auto &a = *active;
    Rule rule{pre, post, depth, idx, wr, mine, changed, a.frameids[depth]};
#ifdef CHECK_ONLY
    require(a.k < a.log.rules.size() && a.log.rules[a.k] == rule, "CPI account permission or write");
#else
    a.log.rules.push_back(rule);
#endif
    a.k++;
    // Only direct writes are attributed to this frame.
    a.t.add(Rights, {pre, post, wr, mine, changed, u64(pre > post)});
}
static u64 lamports(const TrjittSimFrameInfo *f) {
    u128 n = 0;
    for (unsigned q = 0; q < f->n_accts; q++)
        if (!f->accts[q].is_dup)
            n += get<u64>(f->accts[q].hdr + 72);
    require(n <= UINT64_MAX, "lamport sum");
    return n;
}
static int runFrame(void *user, TrjittSimFrameInfo *f) {
    Execution &a = *(Execution *)user;
    auto c = f->ctx;
    Local l;
    l.id = ++a.id;
    l.f = f;
    l.bytes = &history.at(f->depth);
    auto &programs = a.bank.programs;
    l.pid = std::find(programs.begin(), programs.end(), get<PK>(f->program_id)) - programs.begin();
    require(l.pid < programs.size() && a.top + 1 == f->depth, "frame nesting");
    auto &st = a.stats[l.pid];
    st.calls++;
    st.version = f->program->sbpf_ver;
    if (a.top) {
        st.cpis++;
        a.links[{a.frames[a.top]->pid, l.pid}]++;
    }
    a.frames[++a.top] = &l;
    a.frameids[a.top] = l.id;
    u64 before = lamports(f);
    a.events.put(l.id);
    a.events.put(l.pid);
    a.events.put(f->depth);
    a.events.put(f->n_accts);
    for (unsigned q = 0; q < f->n_accts; q++) {
        auto &z = f->accts[q];
        a.events.put(z.hdr_va);
        a.events.bytes(z.hdr, z.is_dup ? 8 : 88);
    }
    TrjittSimdStats counts{};
    auto rc = trjitt_simd_exec_batch(f->program, &c, 1, TRJITT_SIMD_BACKEND_PORTABLE, &counts);
    require(!rc && !c->exit_code, "guest fault outside supported receipt");
    st.ret += counts.lane_insns_retired;
    st.success += c->regs[0] == 0;
    f->stack_dirty = c->stack_len;
    f->heap_dirty = c->heap_len;
    u64 after = lamports(f);
    a.t.add(Frame, {before, c->regs[0] ? before : after, f->depth, l.id, l.pid, u64(!c->regs[0])});
    a.events.put(after);
    a.events.put(c->regs[0]);
    for (int q = 0; q < 11; q++)
        a.t.close(l.registers[q], l.key(0x1000000000ULL + q));
    for (auto addr : l.bytes->order) {
        auto &cell = l.bytes->at(addr);
        a.t.close(cell, l.key(addr));
        cell.ts = 0;
    }
    l.bytes->order.clear();
    a.frames[a.top--] = nullptr;
    return 0;
}
static void builtin(void *, const TrjittSimFrameInfo *f, int done, int ok) {
    static thread_local u64 pre[10];
    auto &a = *active;
    if (!done) {
        pre[f->depth] = lamports(f);
        a.frameids[f->depth] = ++a.id;
        if (a.top)
            a.links[{a.frames[a.top]->pid, -1}]++;
    } else {
        auto x = pre[f->depth];
        a.t.add(Frame, {x, ok ? lamports(f) : x, f->depth, a.frameids[f->depth], 255, u64(ok)});
    }
}
struct PreState {
    vector<std::pair<PK, Account>> snapshot;
    Digest result;
    u32 frame = 0;
    u64 steps = 0;
    Trace log;
    std::unique_ptr<Execution> exec;
    u32 pbase = 0, sbase = 0, ibase = 0, rbase = 0;
    array<size_t, TableCount> rowbase;
};
#ifndef CHECK_ONLY
extern "C" i64 schedule_batch(const Program *, TrjittNativeCtx *const *, size_t, u32, TrjittSimdStats *);
#endif
struct Schedule {
    vector<PreState> tx;
    std::function<void(u32)> submit;
    vector<TrjittSimWorker *> workers;
    u32 frames = 0;
    u64 retired = 0;
    ~Schedule() {
        for (auto w : workers)
            trjitt_sim_worker_free(w);
    }
    static int run(void *p, TrjittSimFrameInfo *f) {
        auto &plan = *(Schedule *)p;
        plan.frames++;
        auto c = f->ctx;
        TrjittSimdStats counts{};
#ifdef CHECK_ONLY
        auto rc = trjitt_simd_exec_batch(f->program, &c, 1, TRJITT_SIMD_BACKEND_PORTABLE, &counts);
#else
        auto rc = schedule_batch(f->program, &c, 1, TRJITT_SIMD_BACKEND_PORTABLE, &counts);
#endif
        f->stack_dirty = c->stack_len;
        f->heap_dirty = c->heap_len;
        plan.retired += counts.lane_insns_retired;
        return rc;
    }
    static void native(void *p, const TrjittSimFrameInfo *, int done, int) {
        if (!done)
            ((Schedule *)p)->frames++;
    }
};
static void execute(Execution &a, Schedule *plan = nullptr) {
    active = plan ? nullptr : &a;
    auto &b = a.bank;
    TrjittSimExecHooks hooks{&a, runFrame, builtin};
    if (plan)
        hooks = {plan, Schedule::run, Schedule::native};
    trjitt_sim_worker_set_exec_hooks(b.worker, &hooks);
    for (u32 qi = 0; qi < b.txs.size(); qi++) {
        Tx tx(b.txs[qi]);
        auto &x = tx.x;
        TrjittSimOptions o{};
        o.sig_verify = o.check_blockhash = o.collect_logs = o.collect_inner_ixs = 1;
        auto state = plan ? &plan->tx[qi] : nullptr;
        if (state) {
            o.sig_verify = 0;
            state->frame = plan->frames;
            state->steps = plan->retired;
            state->snapshot.clear();
        }
        o.requested_accounts = x.static_accounts;
        o.requested_accounts_len = x.static_accounts_len;
        vector<TrjittSimAccountUpdate> updates;
        for (int i = 0; i < x.static_accounts_len; i++) {
            auto it = b.accounts.find(get<PK>(x.static_accounts[i]));
            if (it == b.accounts.end())
                continue;
            auto &[key, acct] = *it;
            if (state && !acct.exec)
                state->snapshot.emplace_back(key, acct);
            if (!acct.exec)
                updates.push_back({key.data(), acct.owner.data(), acct.lam, acct.data.data(),
                                   acct.data.size(), UINT64_MAX, acct.exec});
        }
        TrjittSimResult res{};
        auto prev = a.i;
        require(!trjitt_sim_transaction_with_state(b.worker, &x, &o, updates.data(), updates.size(), &res),
                "transaction");
        if (state) {
            a.i = plan->retired;
            state->steps = a.i - state->steps;
            Hash h("transaction/differential");
            recordResult(h, res);
            state->result = h.digest();
        }
        bool failed = res.err.kind != 0;
        require(res.err.kind != TRJITT_SIM_ERR_OVERLAY_CAPACITY && res.err.kind != TRJITT_SIM_ERR_ENGINE &&
                    a.i > prev && res.fee_lamports == x.num_required_signatures * 5000ull &&
                    res.post_account_count == x.static_accounts_len,
                "precheck or engine failure");
        recordResult(a.outcomes, res);
        b.sigs += x.num_required_signatures;
        b.fees += res.fee_lamports;
        b.claim.cus += res.units_consumed;
        b.failed += failed;
        b.rolled += failed && res.err.ix_index > 0;
        b.lines += res.cow_lines_dirtied;
        a.cpi += res.inner_ix_count;
        for (u32 j = 0; j < res.inner_ix_count; j++) {
            if (state)
                break;
            auto &r = res.inner_ixs[j];
            a.events.put(r.stack_height);
            a.events.bytes(r.program_id, 32);
            a.events.bytes(r.accounts, r.accounts_len);
            a.events.bytes(r.data, r.data_len);
        }
        u128 pre = 0, post = 0;
        for (u32 i = 0; i < res.post_account_count; i++) {
            auto &pa = res.post_accounts[i];
            auto key = get<PK>(x.static_accounts[i]);
            auto it = b.accounts.find(key);
            if (it == b.accounts.end() && !pa.exists)
                continue;
            require(it != b.accounts.end() && pa.exists && (!pa.data_len || pa.data),
                    "account creation or removal");
            auto &old = it->second;
            Account now{get<PK>(pa.owner), pa.lamports, pa.executable, {}};
            if (pa.data_len)
                now.data.assign(pa.data, pa.data + pa.data_len);
            pre += old.lam;
            post += now.lam;
            if (!i && !plan)
                a.t.add(Fee, {old.lam, res.fee_lamports, now.lam, u64(failed)});
            bool writable = i < x.num_required_signatures
                                ? i < u32(x.num_required_signatures - x.num_readonly_signed)
                                : i < u32(x.static_accounts_len - x.num_readonly_unsigned);
            if (failed || !writable) {
                require(now.owner == old.owner && now.data == old.data && now.exec == old.exec &&
                            now.lam == old.lam - (i ? 0 : res.fee_lamports),
                        "rollback or readonly");
            }
            if (writable) {
                Outcome rec{pa.data_len == 165 ? get<u64>(pa.data + 64) : 0,
                            pa.lamports,
                            res.fee_lamports,
                            res.units_consumed,
                            qi,
                            i,
                            res.err.kind,
                            res.err.ix_index,
                            sha(pa.data, pa.data_len)};
#ifdef CHECK_ONLY
                require(a.j < a.log.outs.size() && a.log.outs[a.j] == rec,
                        failed ? "failed write escaped rollback" : "post-account balance/data");
#else
                a.log.outs.push_back(rec);
#endif
                a.j++;
            }
            if (now != old)
                b.replace(key, std::move(now));
        }
        require(pre == post + res.fee_lamports, "transaction lamports");
        trjitt_sim_result_clear(&res);
        if (state)
            plan->submit(qi);
    }
    if (plan)
        return;
    for (auto &d : a.firstPDA)
        edCheck(a.t, d, a.checked.at(d));
    require(a.i == a.log.step.size() && a.j == a.log.outs.size() && a.k == a.log.rules.size(),
            "trace lengths");
    for (auto &[key, c] : a.rom)
        a.t.close(c, key);
    u64 ret = 0, sys = 0;
    for (auto &s : a.stats) {
        ret += s.ret;
        sys += s.sys;
    }
    for (auto &[pair, n] : a.links)
        a.inner += n;
    require(ret == a.i && a.cpi == a.inner, "retirement or CPI mismatch");
    active = nullptr;
    fprintf(stderr,
            "tx=%zu retired=%llu syscalls=%llu CPI=%llu failed=%llu rollback=%llu cu=%llu ports=%zu\n",
            b.txs.size(), ret, sys, a.cpi, b.failed, b.rolled, b.claim.cus, a.t.ports.size());
}
#ifndef CHECK_ONLY
#include <atomic>
// The fee payer is shared by all 512 transactions. Replay each exact
// pre-state in parallel, checking the full result against the ordered walk.
static void replay(Bank &b, u32 qi, PreState &s, TrjittSimWorker *worker) {
    Tx tx(b.txs[qi]);
    auto &x = tx.x;
    TrjittSimOptions o{};
    o.check_blockhash = o.collect_logs = o.collect_inner_ixs = 1;
    o.requested_accounts = x.static_accounts;
    o.requested_accounts_len = x.static_accounts_len;
    vector<TrjittSimAccountUpdate> updates;
    for (auto &[key, acct] : s.snapshot)
        updates.push_back({key.data(), acct.owner.data(), acct.lam, acct.data.data(), acct.data.size(),
                           UINT64_MAX, acct.exec});
    if (!s.exec)
        s.exec = std::make_unique<Execution>(b, s.log, true);
    auto &a = *s.exec;
    a.i = a.k = 0;
    a.id = s.frame;
    a.syscalls.clear();
    a.links.clear();
    a.checked.clear();
    a.firstPDA.clear();
    a.stats.assign(b.programs.size(), {});
    s.log.step.clear();
    s.log.rules.clear();
    a.events.stream.clear();
    a.fetch.clear();
    a.t.counts = {};
    a.t.sends.clear();
    a.t.ports.clear();
    for (auto &r : a.t.rows)
        r.clear();
    auto n = s.steps;
    s.log.step.reserve(n);
    a.fetch.reserve(n);
    a.t.ports.reserve(n * 10 + 256);
    a.t.sends.reserve(n * 3 + 128);
    a.t.rows[Core].reserve(n);
    a.t.rows[Memory].reserve(n / 2);
    a.t.rows[Move].reserve(n / 2);
    TrjittSimExecHooks hooks{&a, runFrame, builtin};
    trjitt_sim_worker_set_exec_hooks(worker, &hooks);
    TrjittSimResult res{};
    active = &a;
    require(!trjitt_sim_transaction_with_state(worker, &x, &o, updates.data(), updates.size(), &res),
            "worker");
    active = nullptr;
    Hash check("transaction/differential");
    recordResult(check, res);
    require(check.digest() == s.result && a.i == n && a.top == 0, "snapshot replay");
    for (u32 j = 0; j < res.inner_ix_count; j++) {
        auto &r = res.inner_ixs[j];
        a.events.put(r.stack_height);
        a.events.bytes(r.program_id, 32);
        a.events.bytes(r.accounts, r.accounts_len);
        a.events.bytes(r.data, r.data_len);
    }
    auto &payer = s.snapshot.at(0).second;
    a.t.add(Fee, {payer.lam, res.fee_lamports, res.post_accounts[0].lamports, u64(res.err.kind != 0)});
    trjitt_sim_result_clear(&res);
}
static void connectPorts(Tables &t, const Schedule &plan, size_t programs) {
    par(plan.tx.size(), [&](int i) {
        auto &s = plan.tx[i];
        auto &p = s.exec->t;
        auto dst = t.ports.data() + s.pbase;
        for (auto v : p.ports) {
            if (v.now)
                v.now += s.pbase;
            if (v.src)
                v.src += s.pbase;
            *dst++ = v;
        }
    });
    // Only immutable ROM spans transactions. Resolve its predecessor links
    // in retirement order and close once per distinct key, sorted by VA.
    vector<vector<u32>> last(programs);
    for (auto &s : plan.tx)
        for (auto x : s.exec->fetch) {
            auto &v = last[x.pid];
            if (v.size() <= x.pc)
                v.resize(std::bit_ceil(x.pc + 1));
            auto i = s.pbase + x.index;
            auto p = t.ports.data() + i;
            auto prev = v[x.pc];
            if (prev) {
                p[0].src = prev;
                p[1].src = prev + 1;
            }
            v[x.pc] = i + 1;
        }
    for (auto &v : last)
        for (auto i : v)
            if (i)
                for (int j = 0; j < 2; j++) {
                    auto p = t.ports[i - 1 + j];
                    t.ports.push_back({p.key, p.post, p.pre, p.now, 0});
                }
}
static void parallelExecution(Execution &a, Schedule &plan, Timers &tm) {
    auto &b = a.bank;
    size_t n = b.txs.size();
    plan.frames = 0;
    plan.retired = 0;
    plan.tx.resize(n);
    while (plan.workers.size() < 12) {
        auto w = trjitt_sim_worker_new(b.snap);
        require(w, "worker allocation");
        plan.workers.push_back(w);
    }
    // Parse outside the dispatch callback so malformed legacy headers
    // propagate to the CLI as a normal input error.
    vector<Tx> parsed;
    parsed.reserve(n);
    for (auto &w : b.txs)
        parsed.emplace_back(w);
    vector<int> invalid(n);
    par(n, [&](int i) {
        auto &x = parsed[i].x;
        for (u32 j = 0; j < x.signatures_len; j++)
            invalid[i] |= crypto_sign_verify_detached(x.signatures[j], x.message_bytes, x.message_bytes_len,
                                                      x.static_accounts[j]);
    });
    require(std::count(invalid.begin(), invalid.end(), 0) == int(n), "signature");
    tm.split("signatures");
    std::atomic<u32> next{0};
    array<std::exception_ptr, 12> errors{};
    dispatch_semaphore_t ready = dispatch_semaphore_create(0);
    std::atomic<bool> failed{false};
    std::atomic<u32> published = 0;
    plan.submit = [&](u32 i) {
        published.store(i + 1);
        dispatch_semaphore_signal(ready);
    };
    std::thread pool[12];
    for (int k = 0; k < 12; k++)
        pool[k] = std::thread([&, k] {
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
            try {
                for (;;) {
                    dispatch_semaphore_wait(ready, DISPATCH_TIME_FOREVER);
                    u32 i = next++;
                    if (i >= n || failed)
                        break;
                    while (published.load() <= i && !failed)
                        std::this_thread::yield();
                    if (failed)
                        break;
                    replay(b, i, plan.tx[i], plan.workers[k]);
                }
            } catch (...) {
                errors[k] = std::current_exception();
                active = nullptr;
            }
        });
    std::exception_ptr problem;
    try {
        execute(a, &plan);
    } catch (...) {
        problem = std::current_exception();
        failed = true;
    }
    tm.split("preschedule");
    for (int i = 0; i < 12; i++)
        dispatch_semaphore_signal(ready);
    for (auto &w : pool)
        w.join();
    plan.submit = {};
    if (problem)
        std::rethrow_exception(problem);
    for (auto &e : errors)
        if (e)
            std::rethrow_exception(e);
    tm.split("replay");
    size_t np = 0, ns = 0, ni = 0, nr = 0;
    array<size_t, TableCount> counts{};
    auto &t = a.t;
    for (auto &s : plan.tx) {
        auto &p = *s.exec;
        s.pbase = np;
        s.sbase = ns;
        s.ibase = ni;
        s.rbase = nr;
        s.rowbase = counts;
        np += p.t.ports.size();
        ns += p.t.sends.size();
        ni += s.steps;
        nr += s.log.rules.size();
        for (int q = 0; q < TableCount; q++)
            counts[q] += p.t.rows[q].size();
        for (int q = 0; q < 9; q++)
            t.counts[q] += p.t.counts[q];
        for (auto &[sys, num] : p.syscalls)
            a.syscalls[sys] += num;
        for (auto &[link, num] : p.links)
            a.links[link] += num;
        for (auto &d : p.firstPDA) {
            auto [it, first] = a.checked.emplace(d, p.checked.at(d));
            require(it->second == p.checked.at(d), "PDA replay");
            if (first)
                a.firstPDA.push_back(d);
        }
        for (size_t q = 0; q < p.stats.size(); q++) {
            auto &u = a.stats[q];
            auto &v = p.stats[q];
            u.calls += v.calls;
            u.ret += v.ret;
            u.sys += v.sys;
            u.cpis += v.cpis;
            u.success += v.success;
            if (v.calls)
                u.version = v.version;
        }
        a.events.bytes(p.events.stream.data(), p.events.stream.size());
    }
    require(np < UINT32_MAX && ni == a.i && ni <= 16000000, "parallel trace size");
    a.log.step.resize(ni);
    a.log.rules.resize(nr);
    t.ports.reserve(np + 1000000);
    t.sends.reserve(ns + 200000);
    t.ports.resize(np);
    t.sends.resize(ns);
    for (int q = 0; q < TableCount; q++)
        t.rows[q].resize(counts[q]);
    tm.split("prefix");
    par(n, [&](int i) {
        auto &s = plan.tx[i];
        auto &p = s.exec->t;
        std::copy(s.log.step.begin(), s.log.step.end(), a.log.step.begin() + s.ibase);
        std::copy(s.log.rules.begin(), s.log.rules.end(), a.log.rules.begin() + s.rbase);
        for (int q = 0; q < TableCount; q++)
            std::copy(p.rows[q].begin(), p.rows[q].end(), t.rows[q].begin() + s.rowbase[q]);
        auto out = t.sends.data() + s.sbase;
        for (auto &x : p.sends) {
            *out = x;
            out->index += s.rowbase[x.type];
            out++;
        }
    });
    tm.split("merge");
    for (auto &d : a.firstPDA)
        edCheck(t, d, a.checked.at(d));
    u64 ret = 0;
    for (auto &s : a.stats)
        ret += s.ret;
    for (auto &[pair, m] : a.links)
        a.inner += m;
    require(ret == a.i && a.cpi == a.inner, "parallel retirement or CPI mismatch");
}
#endif
