#pragma once
#include "../ablation/circuit.hpp"
#include "../ablation/field.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <stdexcept>
#include <string_view>
#include <span>
#include <type_traits>

constexpr int Tile = 32768; // 128 rings, eight J1 blocks
constexpr int Slice = 64;
constexpr int Chunk = 65536;
constexpr int RowBytes = T * sizeof(i16);
constexpr size_t MiB = 1 << 20;
static_assert(std::endian::native == std::endian::little);
static void require(bool test, const char *msg) {
    if (!test)
        throw std::runtime_error(msg);
}

struct Dimensions : Shape {
    Dimensions(bool sim, int count) : Shape(sim) {
        require(sim ? count == 65536 : count == 16384 || count == 65536 || count == 262144,
                "unsupported dimensions");
        lanes = count / K;
        words = lanes / Slice;
        m = lanes * n;
        bits = std::bit_width(unsigned(m - 1));
        CHECK(m % Tile == 0 && (Slice * n) % (Tile / 2) == 0);
    }
    size_t opening() const { return size_t(m) * RowBytes; }
    size_t header() const { return (2048 + 2 * K) * K * sizeof(u32); }
    size_t wire() const { return header() + opening() + bits * 72 + sizeof(Pair); }
    int colBytes() const { return (inputs + outputs) * words * 8; }
};

static u64 peakMetal, sampledPhys;
static void sampleMemory() {
    task_vm_info_data_t v = {};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    CHECK(task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &count) == KERN_SUCCESS);
    sampledPhys = std::max(sampledPhys, u64(v.phys_footprint));
    if (gpu)
        peakMetal = std::max(peakMetal, u64(gpu.currentAllocatedSize));
}
static void reportMemory() {
    sampleMemory();
    rusage u{};
    task_vm_info_data_t v{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    CHECK(task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &count) == KERN_SUCCESS);
    CHECK(getrusage(RUSAGE_SELF, &u) == 0);
    printf("MEM rss=%ld resident=%llu footprint=%llu phys_sample=%llu metal=%llu\n", u.ru_maxrss,
           u64(v.resident_size_peak), u64(v.ledger_phys_footprint_peak), sampledPhys, peakMetal);
}

static void checkpoint(const char *where) {
    if (!getenv("PROFILE"))
        return;
    printf("%s ", where);
    reportMemory();
}
struct SHA256 {
    CC_SHA256_CTX ctx;
    SHA256() { CC_SHA256_Init(&ctx); }
    void add(const void *p, size_t n) {
        CHECK(n <= UINT32_MAX);
        CC_SHA256_Update(&ctx, p, CC_LONG(n));
    }
    string hex() const {
        u8 digest[32];
        auto c = ctx;
        CC_SHA256_Final(digest, &c);
        char buf[65];
        for (int i = 0; i < 32; i++)
            snprintf(buf + 2 * i, 3, "%02x", digest[i]);
        return buf;
    }
};

// An output path is always new, relative to the working directory. A supplied
// pipe descriptor carries the canonical proof followed by the opening replay.
struct Channel {
    int fd = -1;
    bool pipe = false;
    SHA256 sha;
    size_t bytes = 0;
    Channel(string path, bool writeMode) {
        if (path == "null" && writeMode)
            return;
        if (path == "pipe") {
            pipe = true;
            fd = STDIN_FILENO;
            if (writeMode) {
                auto value = getenv("REPLAY_FD");
                require(value, "missing REPLAY_FD");
                fd = std::stoi(value);
            }
            struct stat st{};
            require(!fstat(fd, &st) && S_ISFIFO(st.st_mode), "expected pipe");
            return;
        }
        if (writeMode) {
            require(path.starts_with("tmp/") && path.find('/', 4) == string::npos, "use tmp/filename");
            fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        } else
            fd = open(path.c_str(), O_RDONLY);
        require(fd >= 0, "open failed");
    }
    Channel(const Channel &) = delete;
    ~Channel() {
        if (fd >= 0 && !pipe)
            close(fd);
    }
    void send(const void *src, size_t n, bool canonical = true) {
        if (canonical) {
            sha.add(src, n);
            bytes += n;
        }
        if (fd < 0)
            return;
        auto p = (const char *)src;
        while (n) {
            auto k = write(fd, p, n);
            if (k < 0 && errno == EINTR)
                continue;
            require(k > 0, "write failed");
            n -= k;
            p += k;
        }
    }
    void get(void *dst, size_t n, bool canonical = true, off_t pos = -1) {
        auto p = (char *)dst;
        size_t left = n;
        while (left) {
            auto k = pos < 0 ? read(fd, p, left) : pread(fd, p, left, pos);
            if (k < 0 && errno == EINTR)
                continue;
            require(k > 0, "short read");
            left -= k;
            p += k;
            if (pos >= 0)
                pos += k;
        }
        if (canonical) {
            sha.add(dst, n);
            bytes += n;
        }
    }
    void eof() {
        char x;
        require(read(fd, &x, 1) == 0, "trailing bytes");
    }
};

// Chunk boundaries belong to the wire. Neither tile nor lane boundaries
// implicitly terminate an indexed BLAKE3 leaf.
struct Blob {
    Hash &dst;
    size_t left;
    int index = 0;
    Hash part{PC_WIRE_PREFIX "/blob/v1"};
    int used = 0;
    Blob(Hash &dst, size_t n) : dst(dst), left(n) { dst.put(u64(n)); }
    void feed(const void *src, size_t n) {
        CHECK(n <= left);
        const u8 *p = (const u8 *)src;
        left -= n;
        while (n) {
            if (!used && n >= Chunk) {
                array<array<u8, 32>, 64> digest;
                int count = std::min<size_t>(64, n / Chunk);
                par(count, [&](int j) {
                    Hash h(PC_WIRE_PREFIX "/blob/v1");
                    h.put(index + j);
                    h.bytes(p + j * Chunk, Chunk);
                    digest[j] = h.digest();
                });
                dst.bytes(digest.data(), count * 32);
                p += count * Chunk;
                n -= count * Chunk;
                index += count;
                continue;
            }
            if (!used) {
                part = Hash(PC_WIRE_PREFIX "/blob/v1");
                part.put(index);
            }
            int z = std::min<size_t>(Chunk - used, n);
            part.bytes(p, z);
            p += z;
            used += z;
            n -= z;
            if (used == Chunk || (!n && !left)) {
                dst.put(part.digest());
                ++index;
                used = 0;
            }
        }
    }
    void finish() const { CHECK(!left && !used); }
};
static void bindBlob(Hash &h, const void *p, size_t n) {
    Blob b(h, n);
    b.feed(p, n);
    b.finish();
}

struct Fold {
    i8 alpha[K * T];
    void sample(const Hash &h) {
        u8 x[8192];
        h.get(x, sizeof x);
        int n = 0;
        for (auto v : x)
            if (v != 255) {
                alpha[n++] = int(v) - 127;
                if (n == K * T)
                    return;
            }
        CHECK(false);
    }
};
// Wire algebra from ../apple-metal/leaf.hpp. W-prime lives in the stream.
struct Round {
    F at0, at1, leading;
    F eval(F r) const { return at0 + r * (at1 - at0 + (r - ONE) * leading); }
    bool valid() const { return at0.valid() && at1.valid() && leading.valid(); }
};
static_assert(sizeof(Round) == 72);
struct Proof {
    Shared<u32> c{2048 * K}, g{K * K};
    Shared<i32> y{K * K};
    vector<Round> rounds;
    Pair end{};
    explicit Proof(const Dimensions &s) : rounds(s.bits) {}
    template <class Fn> void head(Fn fn) {
        fn(c.p, c.size());
        fn(y.p, y.size());
        fn(g.p, g.size());
    }
    template <class Fn> void tail(Fn fn) {
        fn(rounds.data(), rounds.size() * sizeof(Round));
        fn(&end, sizeof(end));
    }
};
struct Transcript {
    Hash h{PC_WIRE_PREFIX "/B4/coeff/v1/positive-cone/v1"};
    Transcript(const Dimensions &s) {
        h.put(s.n);
        h.put(s.lanes);
        h.put(s.bits);
        h.put(P);
        h.put(K);
        h.put(T);
    }
    Hash bindC(Proof &p) {
        bindBlob(h, p.c.p, p.c.size());
        h.put(1u);
        Hash j(PC_WIRE_PREFIX "/Bin1sq/v1");
        j.put(h.digest());
        return j;
    }
    void bindYG(Proof &p, Fold &f) {
        bindBlob(h, p.y.p, p.y.size());
        bindBlob(h, p.g.p, p.g.size());
        h.put(2u);
        f.sample(h);
    }
    Mixer afterZ() {
        h.put(3u);
        return Sample(h).mixer();
    }
    F challenge(int i, const Round &r) {
        h.put(i);
        h.put(r);
        return Sample(h).field();
    }
};
struct Target {
    i64 gram[T][T] = {}, linear[T] = {}, sigma[T] = {};
    Target(const Proof &p, const Fold &f) {
        i64 t[K][T] = {};
        for (int i = 0; i < K; i++)
            for (int k = 0; k < K; k++)
                for (int j = 0; j < T; j++)
                    t[i][j] += i64(p.g[i * K + k]) * f.alpha[k * T + j];
        for (int i = 0; i < K; i++)
            for (int j = 0; j < T; j++) {
                i64 v = f.alpha[i * T + j];
                sigma[j] += v;
                linear[j] += v * p.g[i * K + i];
                for (int k = 0; k < T; k++)
                    gram[j][k] += t[i][k] * v;
            }
    }
    F contract(const Mixer &mix) const {
        F x = {};
        for (int i = 0; i < T; i++)
            x = x + mix.a[i] * mix.dot(gram[i]).y;
        return x;
    }
};
static bool verifyRounds(const Proof &p, Transcript &tr, const Mixer &mix, const Target &goal, F *r) {
    F claim = goal.contract(mix);
    for (int i = 0; i < int(p.rounds.size()); i++) {
        auto q = p.rounds[i];
        if (!q.valid() || q.at0 + q.at1 != claim)
            return false;
        r[i] = tr.challenge(i, q);
        claim = q.eval(r[i]);
    }
    return p.end.x.valid() && p.end.y.valid() && claim == p.end.prod();
}
