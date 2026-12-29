#pragma once
#include <unordered_map>
struct Step {
    u32 frame, pc, gas, cost, mem;
    u16 sp;
    u8 op, fault;
};
struct Port {
    u64 key;
    u32 clk, mode;
    Digest v;
};
struct Change {
    u32 key, frame, clk, mode;
    Digest old, val;
};
struct Account {
    u8 address[20];
    u32 kind, epoch;
    Digest slot;
};
struct Call {
    u32 id, parent, in, out, typ, status, gas, spent;
    u8 from[20], to[20];
    Digest input, output, code;
};
static_assert(sizeof(Step) == 24 && sizeof(Port) == 48 && sizeof(Change) == 80 &&
              sizeof(Account) == 60 && sizeof(Call) == 168 && sizeof(Signature) == 168 &&
              sizeof(ALU) == 136);
template <class U> static std::span<const U> rows(int id) {
    auto &b = dataSet[id];
    CHECK(b.size() % sizeof(U) == 0);
    return {(const U *)b.data(), b.size() / sizeof(U)};
}
struct Cursor {
    std::span<const u8> s;
    std::span<const u8> take(size_t n) {
        CHECK(n <= s.size());
        auto a = s.first(n);
        s = s.subspan(n);
        return a;
    }
    template <class U> U get() {
        U v;
        memcpy(&v, take(sizeof(U)).data(), sizeof(U));
        return v;
    }
};
using State = array<u64, 25>;
struct Perm {
    State input, output;
};
static Digest sponge(std::span<const u8> b, vector<Perm> *perms = nullptr) {
    State a{};
    auto p = (u8 *)a.data();
    do {
        size_t n = std::min(b.size(), size_t(136));
        for (size_t j = 0; j < n; j++)
            p[j] ^= b[j];
        if (n < 136) {
            p[n] ^= 1;
            p[135] ^= 128;
        }
        auto before = a;
        permute(a.data());
        if (perms)
            perms->push_back({before, a});
        if (n < 136)
            break;
        b = b.subspan(136);
    } while (true);
    Digest r;
    memcpy(r.data(), p, 32);
    return r;
}
// Linear compression over disjoint radix-2^32 coordinates in Fq^3.
// Each version is made once and spent once, ending at a final read.
struct Bus {
    F left = ONE, right = ONE, offset;
    array<F, 16> mix;
    u64 pairs = 0;
    Bus(const Hash &seed) {
        Sample s(seed);
        offset = s.field();
        for (auto &f : mix)
            f = s.field();
    }
    struct BlankTag {};
    Bus(const Bus &src, BlankTag) : offset(src.offset), mix(src.mix) {}
    F factor(u32 tag, u64 key, u32 version, const Digest &v, u32 clock = 0) const {
        u128 a = offset.a, b = offset.b, c = offset.c;
        auto add = [&](const F &m, u32 w) {
            if (w) {
                a += u128(m.a) * w;
                b += u128(m.b) * w;
                c += u128(m.c) * w;
            }
        };
        add(mix[0], tag);
        add(mix[1], u32(key));
        add(mix[2], u32(key >> 32));
        add(mix[3], version);
        add(mix[4], clock);
        u32 limbs[8];
        memcpy(limbs, v.data(), 32);
        for (int i = 0; i < 8; i++)
            add(mix[5 + i], limbs[i]);
        return {reduce(a), reduce(b), reduce(c)};
    }
    void pair(u32 tag, u64 k, u32 prev, const Digest &a, const Digest &b, u32 clock = 0) {
        left = left * factor(tag, k, prev, a, clock);
        right = right * factor(tag, k, prev, b, clock);
        pairs++;
    }
    void merge(const Bus &other) {
        left = left * other.left;
        right = right * other.right;
        pairs += other.pairs;
    }
    bool ok() const { return left == right && left != F{}; }
};
struct Cell {
    u32 stamp = 0;
    Digest val{};
};
struct PairArg {
    u32 tag;
    u64 key;
    u32 prev;
    Digest a, b;
    u32 clock;
};
// Partition keys into 16 independent shards by mixing the 64-bit key, so all 12 cores
// run lock-free hash maps AND F_{q^3} multiplications concurrently!
static bool memoryBus(Bus &bus) {
    auto steps = rows<Step>(1);
    auto ports = rows<Port>(2);
    constexpr int SHARDS = 16;
    auto shardOf = [](u64 key) -> int {
        u64 h = key ^ (key >> 17) ^ (key >> 33);
        return int((h * 0x9e3779b97f4a7c15ULL) >> 60);
    };
    // Use each port's original index plus one as its version. Stable bucketing
    // preserves the per-key order, and multiplication combines the shard products.
    vector<Bus> sub;
    sub.reserve(SHARDS);
    for (int s = 0; s < SHARDS; s++)
        sub.emplace_back(bus, Bus::BlankTag{});
    vector<size_t> stCnt(SHARDS, 0), ramCnt(SHARDS, 0), keyCnt(SHARDS, 0);
    // Pre-bucket port indices into 16 shards in parallel chunks to avoid scanning 16x
    constexpr int CHUNK = 32768;
    int nChunks = int((ports.size() + CHUNK - 1) / CHUNK);
    vector<array<vector<u32>, SHARDS>> buckets(nChunks);
    par(nChunks, [&](int c) {
        size_t beg = size_t(c) * CHUNK, end = std::min(ports.size(), beg + CHUNK);
        for (int s = 0; s < SHARDS; s++)
            buckets[c][s].reserve((end - beg) / SHARDS + 64);
        for (size_t idx = beg; idx < end; idx++) {
            const auto &p = ports[idx];
            buckets[c][shardOf(p.key)].push_back(u32(idx));
        }
    });
    par(SHARDS, [&](int s) {
        std::unordered_map<u64, Cell> live;
        live.reserve(16384);
        size_t st = 0, ram = 0;
        Bus &b = sub[s];
        for (int c = 0; c < nChunks; c++) {
            for (u32 idx : buckets[c][s]) {
                const auto &p = ports[idx];
                auto &cell = live[p.key];
                u32 tag = p.key >> 56;
                CHECK(p.clk && p.clk <= steps.size() &&
                      steps[p.clk - 1].frame == ((p.key >> 32) & 0xffffff));
                Digest read = p.v;
                if (tag == 1) {
                    st++;
                    if (!(p.mode & 1))
                        CHECK(cell.stamp);
                    if (p.mode & 1)
                        read = cell.val;
                } else {
                    CHECK(tag == 2);
                    ram++;
                    int lo = (p.mode >> 8) & 255, hi = p.mode >> 16;
                    CHECK(lo < hi && hi <= 32);
                    if (p.mode & 1)
                        std::copy_n(cell.val.begin() + lo, hi - lo, read.begin() + lo);
                }
                b.pair(tag, p.key, cell.stamp, cell.val, read, p.clk);
                cell = {idx + 1, p.v};
            }
        }
        stCnt[s] = st;
        ramCnt[s] = ram;
        keyCnt[s] = live.size();
    });
    size_t st = 0, ram = 0, keys = 0;
    for (int s = 0; s < SHARDS; s++) {
        bus.merge(sub[s]);
        st += stCnt[s];
        ram += ramCnt[s];
        keys += keyCnt[s];
    }
    printf("RAM stack=%zu word_fragments=%zu keys=%zu\n", st, ram, keys);
    return bus.ok();
}
static bool worldBus(Bus &bus, std::span<const Change> journal) {
    auto keys = rows<Account>(5);
    auto native = rows<Change>(6);
    vector<Cell> cells(keys.size());
    size_t omitted = 0;
    for (size_t i = 0; i < journal.size(); i++) {
        auto &w = journal[i], &ref = native[i];
        if (w.key != ref.key || w.frame != ref.frame || w.clk != ref.clk || w.mode != ref.mode)
            return false;
        if (w.mode != 2 && memcmp(&w, &ref, sizeof(w)))
            return false;
        auto &cell = cells[w.key];
        if (w.mode == 3) {
            if (cell.stamp)
                return false;
            cell = {u32(i + 1), w.val};
            continue;
        }
        if (!cell.stamp)
            return false;
        u32 tag = 10 + keys[w.key].kind;
        bus.pair(tag, w.key, cell.stamp, cell.val, w.old, w.clk);
        if (w.mode == 2) {
            bus.pair(tag + 10, w.key, w.frame, ref.val, w.val, w.clk);
            if (w.val != ref.val)
                omitted++;
        }
        cell = {u32(i + 1), w.val};
    }
    if (omitted)
        printf("UNDO mismatched_inverse=%zu\n", omitted);
    return bus.ok();
}
static bool romBus(Bus &bus) {
    auto calls = rows<Call>(4);
    vector<std::span<const u8>> rom(calls.size() + 1);
    struct RomItem {
        u32 id;
        std::span<const u8> b;
    };
    vector<RomItem> romItems;
    Cursor cur{dataSet[9]};
    while (!cur.s.empty()) {
        u32 id = cur.get<u32>();
        auto b = cur.take(cur.get<u32>());
        rom.at(id) = b;
        romItems.push_back({id, b});
    }
    struct CallIoItem {
        u32 id;
        std::span<const u8> inBytes, outBytes;
    };
    vector<CallIoItem> ioItems;
    Cursor c{dataSet[10]};
    while (!c.s.empty()) {
        u32 id = c.get<u32>();
        auto inB = c.take(c.get<u32>());
        auto outB = c.take(c.get<u32>());
        ioItems.push_back({id, inB, outB});
    }
    // Parallelize ROM code sponges, 955k step fetches, and call I/O sponges!
    Bus bRom(bus, Bus::BlankTag{}), bStep(bus, Bus::BlankTag{}), bIo(bus, Bus::BlankTag{});
    {
        int nR = int(romItems.size());
        int tasks = std::min(16, std::max(1, nR));
        vector<Bus> parts;
        for (int t = 0; t < tasks; t++)
            parts.emplace_back(bus, Bus::BlankTag{});
        par(tasks, [&](int t) {
            int beg = (t * nR) / tasks, end = ((t + 1) * nR) / tasks;
            for (int i = beg; i < end; i++) {
                u32 id = romItems[i].id;
                parts[t].pair(31, id, 0, calls[id - 1].code, sponge(romItems[i].b));
            }
        });
        for (auto &p : parts)
            bRom.merge(p);
    }
    {
        auto steps = rows<Step>(1);
        constexpr int STEP_CHUNK = 16384;
        int tasks = int((steps.size() + STEP_CHUNK - 1) / STEP_CHUNK);
        vector<Bus> parts;
        for (int t = 0; t < tasks; t++)
            parts.emplace_back(bus, Bus::BlankTag{});
        par(tasks, [&](int t) {
            size_t beg = size_t(t) * STEP_CHUNK, end = std::min(steps.size(), beg + STEP_CHUNK);
            for (size_t i = beg; i < end; i++) {
                const auto &s = steps[i];
                auto b = rom.at(s.frame);
                Digest x{}, y{};
                x[0] = s.op;
                y[0] = s.pc >= b.size() ? 0 : b[s.pc];
                parts[t].pair(32, u64(s.frame) << 32 | s.pc, u32(i + 1), x, y);
            }
        });
        for (auto &p : parts)
            bStep.merge(p);
    }
    {
        int nIo = int(ioItems.size());
        int tasks = std::min(16, std::max(1, nIo));
        vector<Bus> parts;
        for (int t = 0; t < tasks; t++)
            parts.emplace_back(bus, Bus::BlankTag{});
        par(tasks, [&](int t) {
            int beg = (t * nIo) / tasks, end = ((t + 1) * nIo) / tasks;
            for (int i = beg; i < end; i++) {
                u32 id = ioItems[i].id;
                auto &call = calls[id - 1];
                parts[t].pair(33, id, call.in, call.input, sponge(ioItems[i].inBytes));
                parts[t].pair(34, id, call.out, call.output, sponge(ioItems[i].outBytes));
            }
        });
        for (auto &p : parts)
            bIo.merge(p);
    }
    bus.merge(bRom);
    bus.merge(bStep);
    bus.merge(bIo);
    return bus.ok();
}
static bool hashBus(Bus &bus, vector<Perm> &perms) {
    struct HashTask {
        u32 l, n, count;
        Digest expected;
        std::span<const u8> raw;
    };
    vector<HashTask> items;
    items.reserve(40000);
    Cursor c{dataSet[7]};
    u32 count = 0;
    while (!c.s.empty()) {
        u32 l = c.get<u32>(), n = c.get<u32>();
        auto expected = c.get<Digest>();
        auto raw = c.take(n);
        items.push_back({l, n, ++count, expected, raw});
    }
    constexpr int CHUNK = 512;
    int nChunks = int((items.size() + CHUNK - 1) / CHUNK);
    vector<Bus> parts;
    for (int t = 0; t < nChunks; t++)
        parts.emplace_back(bus, Bus::BlankTag{});
    vector<vector<Perm>> subPerms(nChunks);
    vector<vector<Digest>> subEvm(nChunks);
    par(nChunks, [&](int t) {
        size_t beg = size_t(t) * CHUNK, end = std::min(items.size(), beg + CHUNK);
        subPerms[t].reserve((end - beg) * 4);
        for (size_t i = beg; i < end; i++) {
            const auto &it = items[i];
            Digest out = sponge(it.raw, &subPerms[t]);
            if (it.l == 11)
                subEvm[t].push_back(out);
            parts[t].pair(50 + it.l, it.count, it.n, it.expected, out);
        }
    });
    size_t totalPerms = 0, totalEvm = 0;
    for (int t = 0; t < nChunks; t++) {
        bus.merge(parts[t]);
        totalPerms += subPerms[t].size();
        totalEvm += subEvm[t].size();
    }
    perms.clear();
    perms.reserve(totalPerms);
    vector<Digest> evm;
    evm.reserve(totalEvm);
    for (int t = 0; t < nChunks; t++) {
        perms.insert(perms.end(), subPerms[t].begin(), subPerms[t].end());
        evm.insert(evm.end(), subEvm[t].begin(), subEvm[t].end());
    }
    size_t j = 0;
    auto steps = rows<Step>(1);
    for (auto &p : rows<Port>(2)) {
        if (p.key >> 56 == 1 && p.mode == 1 && steps[p.clk - 1].op == 0x20) {
            CHECK(j < evm.size());
            bus.pair(70, p.key, p.clk, evm[j++], p.v);
        }
    }
    CHECK(j == evm.size());
    printf("HASH messages=%zu permutations=%zu opcode_outputs=%zu\n", size_t(count), perms.size(), j);
    return bus.ok();
}
// Pair the per-op arithmetic endpoints with stack ports by instruction clock.
static bool aluBus(Bus &b) {
    auto steps = rows<Step>(1);
    auto ops = rows<ALU>(3);
    auto ports = rows<Port>(2);
    vector<u32> index(steps.size() + 1);
    for (size_t i = 0; i < ops.size(); i++) {
        u32 clk = ops[i].clock;
        CHECK(clk && clk <= steps.size() && !index[clk] && steps[clk - 1].op == ops[i].op);
        index[clk] = u32(i + 1);
    }
    // Ports for the same clk are adjacent or ordered; to preserve exact input index j = inputs[i]++,
    // scan ports sequentially to assign the exact (tag, port_idx, op_idx) tuples, then multiply F_{q^3} in parallel!
    vector<u8> inputs(ops.size()), outputs(ops.size());
    struct AluPair {
        u32 portIdx;
        u32 opIdx;
        u8 tag; // 80 for output, 81..83 for input 0..2
    };
    vector<AluPair> work;
    work.reserve(ops.size() * 3);
    for (size_t pIdx = 0; pIdx < ports.size(); pIdx++) {
        const auto &port = ports[pIdx];
        if (port.key >> 56 != 1 || !index[port.clk])
            continue;
        u32 i = index[port.clk] - 1;
        if (port.mode) {
            work.push_back({u32(pIdx), i, 80});
            outputs[i]++;
        } else {
            int j = inputs[i]++;
            CHECK(j < 3);
            work.push_back({u32(pIdx), i, u8(81 + j)});
        }
    }
    for (size_t i = 0; i < ops.size(); i++) {
        auto op = ops[i].op;
        int n = op == 8 || op == 9 ? 3 : op == 0x15 || op == 0x19 || op == 0x1e ? 1 : 2;
        CHECK(outputs[i] == 1 && inputs[i] == n);
    }
    constexpr int CHUNK = 16384;
    int nChunks = int((work.size() + CHUNK - 1) / CHUNK);
    vector<Bus> parts;
    for (int t = 0; t < nChunks; t++)
        parts.emplace_back(b, Bus::BlankTag{});
    par(nChunks, [&](int t) {
        size_t beg = size_t(t) * CHUNK, end = std::min(work.size(), beg + CHUNK);
        for (size_t k = beg; k < end; k++) {
            const auto &w = work[k];
            const auto &port = ports[w.portIdx];
            const auto &op = ops[w.opIdx];
            const Digest &rhs = w.tag == 80 ? op.z : w.tag == 81 ? op.a : w.tag == 82 ? op.b : op.c;
            parts[t].pair(w.tag, port.key, port.clk, port.v, rhs);
        }
    });
    for (auto &p : parts)
        b.merge(p);
    return b.ok();
}
