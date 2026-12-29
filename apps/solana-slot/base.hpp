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
#include <iomanip>
#include <limits>
struct File {
    std::fstream f;
    bool read;
    u64 bytes = 0;
    u8 *dst = nullptr;
    size_t cap = 0;
    File(u8 *dst, size_t cap) : read(false), dst(dst), cap(cap) {}
    File(string path, bool r)
        : f(path, std::ios::binary | (r ? std::ios::in : std::ios::out | std::ios::trunc)), read(r) {
        require(f.good(), "file open");
    }
    void io(void *p, size_t n) {
        if (!n)
            return;
        if (dst) {
            require(bytes + n <= cap, "receipt capacity");
            if (n >= 1 << 20)
                par((n + 262143) / 262144, [&](int k) {
                    size_t off = size_t(k) * 262144;
                    memcpy(dst + bytes + off, (u8 *)p + off, std::min(n - off, size_t(262144)));
                });
            else
                memcpy(dst + bytes, p, n);
            bytes += n;
            return;
        }
        if (read)
            f.read((char *)p, n);
        else
            f.write((char *)p, n);
        require(bool(f), "receipt I/O");
        bytes += n;
    }
    template <class A> void item(A &x) {
        static_assert(std::is_trivially_copyable_v<A>);
        io(&x, sizeof(x));
    }
    template <class A> void vec(vector<A> &x) { io(x.data(), x.size() * sizeof(A)); }
    void end() {
        if (dst)
            return;
        if (read)
            require(f.peek() == EOF, "trailing bytes");
        f.close();
        require(!f.bad() && (read || !f.fail()), "file close");
    }
};
struct Timers {
    std::map<string, double> times;
    double prev = ms(), prevGpu = 0;
    void split(string label) {
        double t = ms();
        times[label] += t - prev;
        prev = t;
        if (gpuMS != prevGpu) {
            times["device_" + label] += gpuMS - prevGpu;
            prevGpu = gpuMS;
        }
    }
};
#include "sim_abi.hpp"
#include "sysids.h"
#include <sodium.h>
#include <set>
#include <iostream>
using Bytes = vector<u8>;
using PK = Digest;
template <class A> static A get(const void *p) {
    A x;
    memcpy(&x, p, sizeof(A));
    return x;
}
static Digest sha(const u8 *p, size_t n) {
    Digest d;
    crypto_hash_sha256(d.data(), p, n);
    return d;
}
template <class... A> static Digest shas(const A &...a) {
    crypto_hash_sha256_state s;
    crypto_hash_sha256_init(&s);
    (crypto_hash_sha256_update(&s, (const u8 *)&a, sizeof(a)), ...);
    Digest d;
    crypto_hash_sha256_final(&s, d.data());
    return d;
}
static Bytes readFile(const string &path) {
    File f(path, true);
    f.f.seekg(0, std::ios::end);
    auto n = f.f.tellg();
    require(n > 0 && n < 268435456, "slot size");
    Bytes v(n);
    f.f.seekg(0);
    f.vec(v);
    f.end();
    return v;
}
struct Reader {
    const Bytes &b;
    size_t p = 0;
    const u8 *take(size_t n) {
        require(n <= b.size() - p, "truncated input");
        const u8 *s = b.data() + p;
        p += n;
        return s;
    }
    template <class A> A num() { return get<A>(take(sizeof(A))); }
    u8 small() {
        u8 x = num<u8>();
        require(x < 128, "legacy short length");
        return x;
    }
    unsigned shortlen() {
        u8 x = num<u8>();
        if (x < 128)
            return x;
        auto y = small();
        require(y > 0, "shortvec");
        return (x & 127) + 128 * y;
    }
    Bytes blob(size_t max) {
        u32 n = num<u32>();
        require(n <= max, "blob size");
        auto s = take(n);
        return Bytes(s, s + n);
    }
    void end() { require(p == b.size(), "input trailing bytes"); }
};
struct Public {
    vector<Digest> elfs;
    Digest pre, root, post;
    u64 cus = 0;
    void io(File &f) {
        u32 n = elfs.size();
        f.item(n);
        require(n > 0 && n <= 64, "program count");
        elfs.resize(n);
        f.vec(elfs);
        f.item(pre);
        f.item(root);
        f.item(post);
        f.item(cus);
        f.end();
    }
    bool operator==(const Public &) const = default;
};
struct Tx {
    TrjittSimTx x{};
    vector<TrjittSimCompiledIx> ix;
    Tx(const Bytes &wire) {
        Reader r{wire};
        x.signatures_len = r.small();
        require(x.signatures_len > 0, "missing signature");
        x.signatures = (const u8(*)[64])r.take(64 * x.signatures_len);
        x.message_bytes = wire.data() + r.p;
        x.message_bytes_len = wire.size() - r.p;
        x.num_required_signatures = r.small();
        x.num_readonly_signed = r.small();
        x.num_readonly_unsigned = r.small();
        x.static_accounts_len = r.small();
        x.static_accounts = (const u8(*)[32])r.take(32 * x.static_accounts_len);
        require(x.signatures_len == x.num_required_signatures && x.num_readonly_signed < x.signatures_len &&
                    x.signatures_len + x.num_readonly_unsigned <= x.static_accounts_len,
                "header");
        memcpy(x.recent_blockhash, r.take(32), 32);
        ix.resize(r.small());
        require(!ix.empty(), "no instructions");
        for (auto &a : ix) {
            a.program_id_index = r.small();
            require(a.program_id_index < x.static_accounts_len, "program index");
            a.accounts_len = r.small();
            a.accounts = r.take(a.accounts_len);
            for (unsigned i = 0; i < a.accounts_len; i++)
                require(a.accounts[i] < x.static_accounts_len, "account index");
            a.data_len = r.shortlen();
            a.data = r.take(a.data_len);
        }
        x.instructions = ix.data();
        x.instructions_len = ix.size();
        r.end();
    }
};
using Lattice = array<u16, 1024>;
static Lattice operator+(Lattice x, const Lattice &y) {
    for (size_t i = 0; i < x.size(); i++)
        x[i] += y[i];
    return x;
}
static Lattice operator-(Lattice x, const Lattice &y) {
    for (size_t i = 0; i < x.size(); i++)
        x[i] -= y[i];
    return x;
}
struct Account {
    PK owner{};
    u64 lam = 0;
    u8 exec = 0;
    Bytes data;
    bool operator==(const Account &) const = default;
    Lattice lt(const PK &k) const {
        Lattice d{};
        if (!lam)
            return d;
        blake3_hasher s;
        blake3_hasher_init(&s);
        blake3_hasher_update(&s, &lam, 8);
        if (!data.empty())
            blake3_hasher_update(&s, data.data(), data.size());
        blake3_hasher_update(&s, &exec, 1);
        blake3_hasher_update(&s, owner.data(), 32);
        blake3_hasher_update(&s, k.data(), 32);
        blake3_hasher_finalize(&s, (u8 *)&d, sizeof(d));
        return d;
    }
};
static Digest merkle(const vector<Bytes> &txs) {
    vector<Digest> v;
    for (auto &b : txs)
        v.push_back(shas(u8(0), u32(b.size()), sha(b.data(), b.size())));
    while (v.size() > 1) {
        vector<Digest> w;
        for (size_t i = 0; i < v.size(); i += 2)
            w.push_back(shas(u8(1), v[i], v[std::min(i + 1, v.size() - 1)]));
        v.swap(w);
    }
    return shas(u8(2), u32(txs.size()), v.at(0));
}
struct Bank {
    vector<PK> programs;
    PK bh{}, leader{};
    std::map<PK, Account> accounts;
    vector<Bytes> txs;
    TrjittSimSnapshot *snap = nullptr;
    TrjittSimWorker *worker = nullptr;
    Lattice state{}, initial{};
    std::map<PK, Account> dirty;
    Public claim;
    u64 sigs = 0, fees = 0, rolled = 0, failed = 0, lines = 0;
    static constexpr u64 slot = 483840001;
    Lattice recompute() const {
        Lattice t{};
        for (auto &[k, a] : accounts)
            t = t + a.lt(k);
        return t;
    }
    size_t prefix = 0;
    explicit Bank(const Bytes &raw, const Public *expected = nullptr) {
        Reader r{raw};
        require(!memcmp(r.take(8), "SBPFGEN2", 8), "fixture format");
        u32 n = r.num<u32>();
        require(n && n <= 64, "elf count");
        for (u32 i = 0; i < n; i++)
            programs.push_back(r.num<PK>());
        if (expected)
            require(expected->elfs.size() == programs.size(), "program count");
        bh = r.num<PK>();
        leader = r.num<PK>();
        const char *label = "whole-slot/test/leader";
        require(leader == sha((const u8 *)label, strlen(label)), "leader");
        snap = trjitt_sim_snapshot_new(slot, slot + 150);
        require(snap, "snapshot");
        TrjittSimClock clock{slot, 1800000000, 1120, 1121, 1800000001};
        require(!trjitt_sim_snapshot_set_clock(snap, &clock) &&
                    !trjitt_sim_snapshot_add_blockhash(snap, bh.data()),
                "sysvars");
        u32 count = r.num<u32>();
        require(count && count <= 10000, "accounts");
        for (u32 i = 0; i < count; i++) {
            PK k = r.num<PK>();
            require(!accounts.contains(k), "duplicate account");
            auto &a = accounts[k];
            a.owner = r.num<PK>();
            a.lam = r.num<u64>();
            a.exec = r.num<u8>();
            a.data = r.blob(10 << 20);
            require(a.exec <= 1 && a.lam > 0 &&
                        !trjitt_sim_snapshot_add_account(snap, k.data(), a.owner.data(), a.lam, a.data.data(),
                                                         a.data.size(), a.exec, UINT64_MAX),
                    "add account");
        }
        for (auto &pk : programs) {
            auto &a = accounts.at(pk);
            require(a.exec && a.data.size() == 36 && get<u32>(a.data.data()) == 2, "program state");
            auto &pd = accounts.at(get<PK>(&a.data[4]));
            require(pd.owner == a.owner && pd.data.size() > 45 && get<u32>(pd.data.data()) == 3,
                    "program data");
            auto elf = &pd.data[45];
            size_t size = pd.data.size() - 45;
            auto id = sha(elf, size);
            if (expected)
                require(id == expected->elfs.at(claim.elfs.size()), "program manifest");
            claim.elfs.push_back(id);
            require(!trjitt_sim_snapshot_add_program(snap, pk.data(), elf, size, TRJITT_SIM_MODE_INTERPRET),
                    "ELF decode");
            require(get<Digest>(trjitt_sim_snapshot_program_sha256(snap, pk.data())) == id, "ELF SHA");
        }
        require(!trjitt_sim_snapshot_seal(snap), "seal");
        worker = trjitt_sim_worker_new(snap);
        require(worker, "worker");
        prefix = r.p;
        parseBatch(r);
        initial = state = recompute();
        claim.pre = shas(shas(Digest{}, u64(0), bh), state);
    }
    void reset(const Bytes &prev, const Bytes &raw) {
        require(raw.size() >= prefix && memcmp(raw.data(), prev.data(), prefix) == 0, "changed initial bank");
        for (auto &[k, old] : dirty)
            accounts.at(k) = std::move(old);
        dirty.clear();
        txs.clear();
        state = initial;
        sigs = fees = rolled = failed = lines = claim.cus = 0;
        Reader r{raw, prefix};
        parseBatch(r);
    }
    void parseBatch(Reader &r) {
        u32 count = r.num<u32>();
        require(count && count <= 2048, "transactions");
        std::set<Digest> unique;
        for (u32 i = 0; i < count; i++) {
            auto b = r.blob(1232);
            require(unique.insert(sha(b.data(), b.size())).second, "duplicate transaction");
            txs.push_back(std::move(b));
        }
        r.end();
        claim.root = merkle(txs);
    }
    ~Bank() {
        trjitt_sim_worker_free(worker);
        trjitt_sim_snapshot_free(snap);
    }
    void replace(PK k, Account a) {
        auto &old = accounts[k];
        dirty.try_emplace(k, old);
        state = state - old.lt(k) + a.lt(k);
        old = std::move(a);
    }
    void freeze(bool full = true) {
        auto a = accounts.at(leader);
        a.lam += fees - (fees / 2);
        replace(leader, std::move(a));
        if (full)
            require(state == recompute(), "lattice vs full state");
        auto last = shas(bh, claim.root, slot);
        claim.post = shas(shas(claim.pre, sigs, last), state);
    }
};
static void recordResult(Hash &h, const TrjittSimResult &r) {
    h.put(r.err);
    h.put(r.units_consumed);
    h.put(r.fee_lamports);
    h.put(r.inner_ix_count);
    for (u32 i = 0; i < r.inner_ix_count; i++) {
        auto &x = r.inner_ixs[i];
        h.put(x.stack_height);
        h.put(x.outer_ix_index);
        h.bytes(x.program_id, 32);
        h.put(x.accounts_len);
        h.bytes(x.accounts, x.accounts_len);
        h.put(x.data_len);
        h.bytes(x.data, x.data_len);
    }
    h.put(r.post_account_count);
    for (u32 i = 0; i < r.post_account_count; i++) {
        auto &a = r.post_accounts[i];
        h.bytes(a.pubkey, 32);
        h.put(a.exists);
        if (!a.exists)
            continue;
        h.bytes(a.owner, 32);
        h.put(a.lamports);
        h.put(a.rent_epoch);
        h.put(a.executable);
        h.put(a.data_len);
        if (a.data_len)
            h.bytes(a.data, a.data_len);
    }
}
