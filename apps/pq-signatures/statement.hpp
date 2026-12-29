#pragma once
#include "fixture.hpp"
#include <fcntl.h>

// The public input is supplied separately. No counts, DAG, key, row
// selectors or offsets are taken from an untrusted proof.
namespace wire {
using namespace pq_circuits;
constexpr array<u8, 8> PublicMagic{'P', 'Q', 'S', 'T', 'M', 'T', 3, 0};
static_assert(std::endian::native == std::endian::little);

struct Output {
    int fd;
    explicit Output(const string &path) : fd(open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600)) {
        if (fd == -1)
            throw std::runtime_error("cannot create " + path);
    }
    Output(const Output &) = delete;
    ~Output() {
        if (fd >= 0)
            close(fd);
    }
    void bytes(const void *data, size_t n) {
        auto p = static_cast<const u8 *>(data);
        while (n) {
            auto count = write(fd, p, std::min(n, size_t(1 << 24)));
            if (count < 0 && errno == EINTR)
                continue;
            if (count <= 0)
                throw std::runtime_error("write failed");
            p += count;
            n -= count;
        }
    }
    template <class T> void put(const T &v) { bytes(&v, sizeof(v)); }
    size_t finish() {
        struct stat st{};
        if (fstat(fd, &st))
            throw std::runtime_error("fstat failed");
        int rc = close(fd);
        fd = -1;
        if (rc)
            throw std::runtime_error("close failed");
        return size_t(st.st_size);
    }
};

inline void saveStatement(const string &path, const Statement &s) {
    s.validate();
    Output pub(path + ".public");
    pub.put(PublicMagic);
    pub.put(s.kind);
    pub.put(u32(s.records.size()));
    pub.put(u8(s.context.size()));
    pub.bytes(s.context.data(), s.context.size());
    for (const auto &rec : s.records) {
        pub.put(rec.seed);
        pub.put(rec.root);
        pub.put(rec.msg);
        pub.put(rec.slot);
    }
    pub.finish();
}

struct Input {
    std::ifstream stream;
    explicit Input(const string &path, const array<u8, 8> &magic) : stream(path, std::ios::binary) {
        if (!stream)
            throw std::runtime_error("cannot read " + path);
        if (get<array<u8, 8>>() != magic)
            throw std::runtime_error("bad magic or version");
    }
    void bytes(void *p, size_t n) {
        if (n && !stream.read(static_cast<char *>(p), n))
            throw std::runtime_error("truncated input");
    }
    template <class T> T get() {
        T v;
        bytes(&v, sizeof(v));
        return v;
    }
    void end() {
        if (stream.peek() != EOF || stream.bad())
            throw std::runtime_error("trailing bytes or read failure");
    }
};

inline Statement readStatement(const string &path) {
    Input pub(path, PublicMagic);
    Statement s{};
    s.kind = pub.get<CircuitKind>();
    u32 n = pub.get<u32>();
    if (n > 1408)
        throw std::invalid_argument("signature count");
    s.context.resize(pub.get<u8>());
    pub.bytes(s.context.data(), s.context.size());
    s.records.resize(n);
    for (auto &rec : s.records) {
        rec.seed = pub.get<decltype(rec.seed)>();
        rec.root = pub.get<decltype(rec.root)>();
        rec.msg = pub.get<decltype(rec.msg)>();
        rec.slot = pub.get<u32>();
    }
    pub.end();
    s.validate();
    return s;
}

} // namespace wire
