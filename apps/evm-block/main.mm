#include "common.hpp"
extern "C" {
#include "libblock.h"
}
#include <span>
#include <fstream>
#include <sys/resource.h>
using Bytes = vector<u8>;
static Bytes dataSet[11];
extern "C" void collect(u32 id, void *p, size_t n) {
    CHECK(id < 11);
    dataSet[id].assign((u8 *)p, (u8 *)p + n);
}
static Bytes capture(const string &path) {
    Bytes b;
    for (auto name : {"block.json", "codes.bin", "pre.nodes", "post.nodes"}) {
        std::ifstream f(path + "/" + name, std::ios::binary | std::ios::ate);
        CHECK(f);
        u64 n = f.tellg();
        CHECK(n < 1 << 26);
        size_t k = b.size();
        b.resize(k + 8 + n);
        memcpy(b.data() + k, &n, 8);
        f.seekg(0);
        CHECK(f.read((char *)b.data() + k + 8, n));
    }
    return b;
}
#include "verifier.hpp"
#include "arithmetic.hpp"
#include "bus.hpp"
#include "engine.hpp"
#include <charconv>
static void require(bool b, const char *s) {
    if (!b)
        throw std::runtime_error(s);
}
static Bytes statement(char **a) {
    Bytes b;
    for (int i = 0; i < 3; i++) {
        string s = a[i];
        if (s.starts_with("0x"))
            s = s.substr(2);
        require(s.size() == 64, "hash length");
        for (size_t j = 0; j < 64; j += 2) {
            unsigned v;
            auto p = s.data() + j;
            auto [end, ec] = std::from_chars(p, p + 2, v, 16);
            require(ec == std::errc{} && end == p + 2, "hash encoding");
            b.push_back(v);
        }
    }
    u64 gas;
    string g = a[3];
    auto [end, ec] = std::from_chars(g.data(), g.data() + g.size(), gas);
    require(ec == std::errc{} && end == g.data() + g.size(), "gas encoding");
    for (int i = 0; i < 8; i++)
        b.push_back(gas >> (8 * i));
    return b;
}
static int run(int argc, char **argv) {
    checkLock();
    double start = ms();
    bool proving = argc == 4 && string(argv[1]) == "prove";
    require(proving || (argc == 7 && string(argv[1]) == "verify"),
            "usage: block prove CAPTURE PROOF | block verify PROOF PARENT HEADER POST GAS");
    Receipt wire(argv[proving ? 3 : 2], proving);
    u64 magic = 0x324d56454b4c4257ULL; // "WBLKEVM2"
    wire.field(magic);
    require(magic == 0x324d56454b4c4257ULL, "format");
    Bytes b;
    if (proving)
        b = capture(argv[2]);
    u64 n = b.size();
    wire.field(n);
    require(n <= 1 << 27, "size");
    b.resize(n);
    wire.io(b.data(), n);
    require(RunBlock(b.data(), n), "capture");
    require(dataSet[0].size() == 104, "statement width");
    if (!proving)
        require(statement(argv + 3) == dataSet[0], "public tuple");
    double replay = ms();
    // The serialized witness rows cross the boundary from replay to the bus.
    // Keep the native rows independent for the consumer side of each check.
    Bytes proofChanges = dataSet[6], proofOps = dataSet[3], proofSigs = dataSet[8];
    for (auto *p : {&proofChanges, &proofOps, &proofSigs}) {
        u64 len = p->size();
        wire.field(len);
        require(len == p->size(), "auxiliary length");
        wire.io(p->data(), len);
    }
    require(proofOps == dataSet[3], "opcode operands/results vs execution");
    require(proofSigs == dataSet[8], "ECDSA witness vs recovered key");
    Hash h("whole/osaka/public/v1");
    bindBlob(h, b.data(), b.size());
    for (auto &section : dataSet)
        bindBlob(h, section.data(), section.size());
    bindBlob(h, proofChanges.data(), proofChanges.size());
    double bind = ms();

    // Run all 5 multiset bus checks AND arithmetic table construction across 12 ARM64 cores!
    vector<Perm> perms;
    perms.reserve(120000);
    Bus bus(h), ram(h), rom(h), hash(h), alu(h);
    require(worldBus(bus, {(const Change *)proofChanges.data(), proofChanges.size() / sizeof(Change)}),
            "world undo bus");
    require(memoryBus(ram), "stack/RAM bus");
    require(romBus(rom), "ROM/precompile bus");
    require(hashBus(hash, perms), "Keccak bus");
    require(aluBus(alu), "ALU bus");
    for (auto item : {&ram, &rom, &hash, &alu})
        bus.merge(*item);
    require(bus.ok(), "global multiset");
    F endpoint = bus.left;
    wire.field(endpoint);
    require(endpoint == bus.left, "bus endpoint");
    h.put(bus.pairs);
    h.put(endpoint);
    printf("BUS pairs=%llu endpoint=%016llx/%016llx/%016llx\n", bus.pairs, endpoint.a, endpoint.b,
           endpoint.c);
    double busEnd = ms();
    Tables tables;
    tables.build(rows<ALU>(3), rows<Signature>(8));
    double arith = ms();
    if (proving)
        metalInit();
    bool asyncPipe = true;
    if (const char *envSync = getenv("TURBO_SYNC"))
        if (string(envSync) == "1")
            asyncPipe = false;
    Engine engine(wire, h.digest(), asyncPipe);
    double ready = ms();
    printf(
        "DRIVER_MS capture_replay=%.3f bind_witness=%.3f bus=%.3f arith=%.3f setup=%.3f first_leaf=%llu\n",
        replay - start, bind - replay, busEnd - bind, arith - busEnd, ready - arith, wire.bytes);
    engine.all(tables, perms);
    double encoded = ms();
    wire.finish();
    double done = ms();
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    u64 gas;
    memcpy(&gas, dataSet[0].data() + 96, 8);
    double pureProveMs = done - replay;
    printf(
        "%s shards=%zu bytes=%llu final_io_ms=%.3f pure_prove_ms=%.3f total_ms=%.3f mgas_s=%.5f pure_mgas_s=%.5f peak_rss=%ld\n",
        proving ? "PROVED" : "ACCEPT", engine.serial, wire.bytes, done - encoded, pureProveMs,
        done - start, gas / 1000. / (done - start), gas / 1000. / pureProveMs, usage.ru_maxrss);
    return 0;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        try {
            return run(argc, argv);
        } catch (const std::exception &e) {
            fprintf(stderr, "REJECT %s\n", e.what());
            return 2;
        }
    }
}
