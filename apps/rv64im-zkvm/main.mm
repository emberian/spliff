#include <iostream>
#include "receipt.hpp"
static void fault(string name, Log &l, State &st) {
    if (name == "alu") {
        auto &s = l.rows.back();
        Dec d = decode(s.word);
        require(!d.mem() && !d.mul() && !d.branch() && d.rd, "fault requires last ALU write");
        s.z ^= 1;
        st.reg[d.rd] = s.z;
    } else if (name == "fetch")
        l.rows[0].word ^= 6 << 12;
    else if (name == "ld") {
        for (auto &s : l.rows)
            if (decode(s.word).op == LD) {
                s.before ^= 1;
                return;
            }
        throw std::runtime_error("no LD");
    } else if (name == "div") {
        auto &s = l.rows.back();
        auto op = decode(s.word);
        require(op.op == DIVU && op.rd && s.y && s.z && s.x % s.y == 0, "fault requires exact final DIVU");
        // Keep A=B*Q+R and the claimed destination consistent. Only R<B fails.
        s.z--;
        l.m.front().z = s.z;
        st.reg[op.rd] = s.z;
    } else
        require(name.empty(), "unknown fault");
}
static void run(bool read, bool metal, const string &path, const string &statement, const string &receipt,
                u32 count, string inject) {
    double start = ms();
    Timers tm;
    if (metal && !gpu)
        metalInit();
    Circuit i = makeI(), m = makeM();
    Image im(path);
    tm.split("setup");
    State st;
    Log l;
    if (!read) {
        st = execute(im, count, l);
        fault(inject, l, st);
    }
    double traced = ms();
    tm.split("execute");
    Digest id = im.id;
    {
        File pub(statement, read);
        pub.item(id);
        pub.item(st);
        pub.end();
    }
    require(id == im.id && st.count && st.count <= (1 << 20), "statement image or cycles");
    Hash h("rv64/gram-v1/B4-256-18");
    h.put(id);
    h.put(st);
    File f(receipt, read);
    u64 magic = 0x52473634494d0001ull, nm = l.m.size();
    f.item(magic);
    f.item(nm);
    require(magic == 0x52473634494d0001ull && nm <= st.count, "receipt header");
    h.put(nm);
    if (read) {
        l.rows.resize(st.count);
        l.m.resize(nm);
    }
    f.vec(l.rows);
    f.vec(l.m);
    h.put(tree(l.rows.data(), st.count * sizeof(Step)));
    h.put(tree(l.m.data(), nm * sizeof(MRow)));
    tm.split("ports");
    Bus b = memcheck(im, st, l, h, read);
    Acc a = b.lhs, d = b.rhs;
    f.item(a);
    f.item(d);
    require(!memcmp(&a, &b.lhs, sizeof(a)) && !memcmp(&d, &b.rhs, sizeof(d)), "prefix commitment");
    h.put(a);
    h.put(d);
    tm.split("bus");
    Shape si(i, false, st.count), sm(m, true, nm);
    table(si, l, h, f, tm, false);
    if (nm)
        table(sm, l, h, f, tm, inject == "div");
    f.end();
    tm.split("finish");
    double end = ms();
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"job\":\""
      << (read    ? "verify"
          : metal ? "metal"
                  : "cpu")
      << "\",\"retired\":" << st.count << ",\"m\":" << nm << ",\"div\":" << b.divs << ",\"load\":" << b.loads
      << ",\"store\":" << b.stores << ",\"branch\":" << b.br << ",\"taken\":" << b.taken
      << ",\"ram_cells\":" << b.ramcells << ",\"fetch_cells\":" << b.fetchcells << ",\"factors\":" << b.pairs
      << ",\"ipads\":" << si.h * K - st.count << ",\"mpads\":" << sm.h * K - nm << ",\"iw\":" << si.m
      << ",\"iv\":" << si.n << ",\"mw\":" << sm.m << ",\"mv\":" << sm.n << ",\"bytes\":" << f.bytes
      << ",\"rss\":" << peak() << ",\"device_ms\":" << gpuMS << ",\"longest_device_ms\":" << maxGPU
      << ",\"wall_ms\":" << end - start << ",\"trace_ms\":" << end - traced << ",\"image\":\"" << hexstr(id)
      << "\",\"pc\":" << st.pc << ",\"a0\":" << st.reg[10] << ",\"halt\":" << st.halt << ",\"memory\":\""
      << hexstr(st.mem) << "\",\"transcript\":\"" << hexstr(h.digest()) << "\",\"ms\":{";
    bool first = true;
    for (auto &[k, v] : tm.times) {
        if (!first)
            o << ",";
        o << "\"" << k << "\":" << v;
        first = false;
    }
    std::cout << o.str() << "}}" << std::endl;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            checkLock();
#ifdef WARM_RUN
            require(argc == 6, "usage: python3 ../../scripts/locked.py build/warm cpu|metal guest claim receipt N");
            bool metal = string(argv[1]) == "metal";
            require(metal || string(argv[1]) == "cpu", "backend");
            u64 n = std::stoull(argv[5]);
            require(n && n <= (1 << 20), "cycle limit");
            for (int i = 0; i <= 10; i++) {
                @autoreleasepool {
                    maxGPU = gpuMS = 0;
                    run(false, metal, argv[2], argv[3], argv[4], n, "");
                    fprintf(stderr, "sample=%d thermal=%ld\n", i,
                            long(NSProcessInfo.processInfo.thermalState));
                    // Wait for the harness to check this receipt in a fresh process.
                    require(getchar() == 'Y', "warm verifier failed");
                }
            }
#elif defined(CHECK_ONLY)
            require(argc == 4, "usage: python3 ../../scripts/locked.py build/check guest claim receipt");
            run(true, false, argv[1], argv[2], argv[3], 0, "");
#else
            require(
                argc >= 5,
                "usage: python3 ../../scripts/locked.py build/rv cpu|metal|verify guest.bin statement receipt [N] [fault]");
            string mode = argv[1];
            bool read = mode == "verify";
            require((read && argc == 5) || ((mode == "cpu" || mode == "metal") && (argc == 6 || argc == 7)),
                    "mode or args");
            u64 count = read ? 1 : std::stoull(argv[5]);
            require(count && count <= (1 << 20), "cycle limit");
            run(read, mode == "metal", argv[2], argv[3], argv[4], count, argc == 7 ? argv[6] : "");
#endif
        } catch (const std::exception &e) {
            fprintf(stderr, "REJECT %s\n", e.what());
            return 1;
        }
    }
}
