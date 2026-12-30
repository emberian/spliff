#pragma once
struct Workload {
    const char *name;
    int records, slots, inputs, outputs, ties = 0;
    const char *stem = nullptr, *key = nullptr, *sha256 = nullptr;
};
constexpr Workload workloads[] = {
#include "workloads.inc"
};
constexpr int workCount = std::size(workloads);
constexpr size_t digestWords = 4 * workCount;
static_assert(int(BLAKE) == 3 && digestWords % 8 == 0);

struct Shape {
    Kind kind;
    Workload work;
    bool sim, blake, rv;
    int n, lanes, inputs, outputs, m, bits, words;
    explicit Shape(Kind k)
        : kind(k), work(workloads[k]), sim(work.outputs == 128),
          blake(k == BLAKE || (work.stem && !strncmp(work.stem, "blake3", 6))),
          rv(work.outputs == 64), n(work.slots), lanes(work.records / K),
          inputs(work.inputs), outputs(work.outputs), m(n * lanes),
          bits(std::bit_width(unsigned(m - 1))), words(lanes / 16) {
        CHECK(m % L == 0 && count() == work.records && bits >= 16);
    }
    int blocks() const { return (m + H - 1) / H; }
    size_t stride() const { return size_t(blocks()) * H / 32; }
    int count() const { return lanes * K; }
    const char *name() const { return work.name; }
    int iosize() const { return (inputs + outputs) * words * K; }
    int recordBytes() const { return rv ? 8 : 32; }
    bool weighted() const { return work.stem && strstr(work.stem, "_compact"); }
    // Lean compression descriptors expose the complete input block. Bind
    // the IV and padding separately from the private message positions.
    int fixedBits() const { return inputs == 768 ? (blake ? 256 : 512) : 0; }
    static int fixedSlot(int j) { return j < 256 ? j : j + 256; }
    static bool fixedValue(int j) {
        constexpr u32 iv[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                              0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        return j < 256 ? (iv[j / 32] >> (j % 32)) & 1 : j == 287 || j == 488;
    }
    using PublicWord = u16;
};

struct Statement : Shape {
    vector<PublicWord> pub;
    PublicRecords records;
    explicit Statement(Kind k) : Shape(k), records(size_t(count()) * recordBytes()) {}
#if !defined(VERIFIER_ONLY) || defined(CONE_TEST)
    int secretBytes() const { return sim ? (inputs - 128) / 8 : rv ? 24 : blake ? 64 : 32; }
    void prepare(const vector<u8> &secret, bool generate) {
        require(secret.size() == size_t(count()) * secretBytes(), "witness length");
        pub.assign(iosize(), 0);
        array<bool, K> valid{};
        par(K, [&](int c) {
            auto p = pub.data() + size_t(c) * (inputs + outputs) * words;
            for (int j = 0; j < fixedBits(); j++)
                if (fixedValue(j))
                    std::fill_n(p + fixedSlot(j) * words, words, u16(0xffff));
            for (int lane = 0; lane < lanes; lane++) {
                size_t id = c * lanes + lane;
                auto record = records.data() + id * recordBytes();
                auto msg = secret.empty() ? nullptr : secret.data() + id * secretBytes();
                u8 io[128] = {};
                int start = fixedBits() ? 256 : 0;
                auto out = io + inputs / 8;
                if (sim) {
                    u64 pt[2], key[2], ct[2];
                    memcpy(pt, record, 16);
                    memcpy(io, pt, 16);
                    if (msg) {
                        memcpy(key, msg, 16);
                        memcpy(io + 16, msg, 16);
                        simon(pt, ct, schedule(key[0], key[1]));
                    } else {
                        simon(pt, ct);
                    }
                    memcpy(out, ct, 16);
                } else if (rv) {
                    u64 r[3];
                    memcpy(r, msg, 24);
                    memcpy(io, msg, 24);
                    u64 value = (r[0] * r[1] + r[2]) ^ r[1];
                    memcpy(out, &value, 8);
                } else if (blake) {
                    memcpy(io + start / 8, msg, 64);
                    blake3_hasher bh;
                    blake3_hasher_init(&bh);
                    blake3_hasher_update(&bh, msg, 64);
                    blake3_hasher_finalize(&bh, out, 32);
                } else {
                    memcpy(io + start / 8, msg, 32);
                    if (!SHA256(msg, 32, out))
                        return;
                }
                auto expected = record + (sim ? 16 : 0);
                if (generate)
                    memcpy(expected, out, outputs / 8);
                if (memcmp(expected, out, outputs / 8))
                    return;
                for (int i = start; i < inputs + outputs; i++) {
                    int j = sim || blake || rv ? i / 8 : ((i / 8) ^ 3);
                    p[i * words + lane / 16] |= u16((io[j] >> (i % 8)) & 1) << (lane % 16);
                }
            }
            valid[c] = true;
        });
        require(std::all_of(valid.begin(), valid.end(), [](bool ok) { return ok; }),
                "witness does not match statement");
    }
    ~Statement() {
        if (!pub.empty())
            OPENSSL_cleanse(pub.data(), pub.size() * sizeof(u16));
    }
#endif
};
