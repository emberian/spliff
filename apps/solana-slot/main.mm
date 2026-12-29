#include "receipt.hpp"
static void start(const string &mode, const string &input, const string &statement, const string &proof,
                  const string &fault) {
    checkLock();
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    require(sodium_init() >= 0, "sodium");
    Timers tm;
    double start = tm.prev;
    bool read = mode == "verify", metal = mode == "metal";
    double initTime = 0;
    auto prepare = std::async(metal ? std::launch::async : std::launch::deferred, [&] {
        @autoreleasepool {
            double time = ms();
            metalInit();
            auto ws = std::make_unique<SlotProverWorkspace>(nullptr, false);
            initTime = ms() - time;
            return ws;
        }
    });
    tm.split("setup");
    std::unique_ptr<SlotProverWorkspace> workspace;
    std::unique_ptr<Bank> loaded;
    Bytes last;
    Trace log;
    Schedule plan;
    Tables reuse;
    std::unique_ptr<u8[]> receipt;
    static constexpr size_t cap = 512ull << 20;
    if (!read)
        receipt.reset(new u8[cap]);
    int warm = (!read && getenv("WARM")) ? std::stoi(getenv("WARM")) : 0;
    require(warm >= 0 && warm < INT_MAX, "warm run count");
    int runs = warm + 1;
    for (int trial = 0; trial < runs; trial++) {
        @autoreleasepool {
            if (trial) {
                gpuMS = maxGPU = 0;
                tm = Timers{};
                start = tm.prev;
                log.outs.clear();
                log.step.clear();
                log.rules.clear();
            }
            File f = read ? File(proof, true) : File(receipt.get(), cap);
            u64 magic = 0x53425046534c5404ull;
            f.item(magic);
            require(magic == 0x53425046534c5404ull, "version");
            Bytes data;
            Public pub{};
            if (read) {
                File p(statement, true);
                pub.io(p);
            } else
                data = readFile(input);
            u64 len = data.size();
            f.item(len);
            require(len && len < 268435456, "slot length");
            data.resize(len);
            f.vec(data);
            if (read)
                log.io(f);
            tm.split("input");
            if (!loaded)
                loaded = std::make_unique<Bank>(data, read ? &pub : nullptr);
            else
                loaded->reset(last, data);
            auto &bank = *loaded;
            if (read) {
                require(pub.elfs == bank.claim.elfs, "program manifest");
                require(pub.pre == bank.claim.pre, "pre bank");
                require(pub.root == bank.claim.root, "tx root");
            }
            tm.split("load");
            Execution a(bank, log);
#ifdef CHECK_ONLY
            execute(a);
#else
            std::swap(a.t, reuse);
            parallelExecution(a, plan, tm);
#endif
            tm.split("execute");
            bank.freeze(false);
            bankTables(bank, a.t);
            tm.split("bank");
            if (read) {
                require(pub.post == bank.claim.post, "post bank");
                require(pub.cus == bank.claim.cus, "CU total");
            } else {
                pub = bank.claim;
                log.io(f);
            }
            tm.split("trace_io");
            Hash h("sbpf/turbo/B4-256-18/v4");
            h.put(magic);
            h.put(K);
            h.put(T);
            h.put(P);
            h.put(u64(pub.elfs.size()));
            for (auto d : pub.elfs)
                h.put(d);
            h.put(pub.pre);
            h.put(pub.root);
            h.put(pub.post);
            h.put(pub.cus);
            auto bindTrace = [&]() {
#ifndef CHECK_ONLY
                connectPorts(a.t, plan, bank.programs.size());
#endif
                require(bank.state == bank.recompute(), "lattice vs full state");
                h.put(tree(data.data(), data.size()));
                h.put(a.events.digest());
                h.put(a.outcomes.digest());
                auto absorb = [&](const auto &v) { h.put(tree(v.data(), v.size() * sizeof(v.front()))); };
                absorb(log.outs);
                absorb(log.rules);
                absorb(log.step);
            };

            u64 busOffset = f.bytes;
            Products wire{};
            f.item(wire);
            size_t nchannels = a.t.sends.size();

            double proved = ms();
            std::ostringstream out;
            out << std::fixed << std::setprecision(4);
            out << "{\"job\":\"" << mode << "\",\"tx\":" << bank.txs.size() << ",\"retired\":" << a.i
                << ",\"failed\":" << bank.failed << ",\"rollback\":" << bank.rolled << ",\"cpi\":" << a.cpi
                << ",\"cus\":" << pub.cus << ",\"signatures\":" << bank.sigs << ",\"fees\":" << bank.fees
                << ",\"lines\":" << bank.lines << ",\"channels\":" << nchannels << ",\"regions\":[";
            for (int i = 0; i < 7; i++)
                out << (i ? "," : "") << a.t.counts[i];
            out << "],\"programs\":[";
            for (size_t i = 0; i < a.stats.size(); i++) {
                auto &s = a.stats[i];
                out << (i ? "," : "") << "{\"hash\":\"" << hexstr(pub.elfs[i]) << "\",\"ver\":" << s.version
                    << ",\"calls\":" << s.calls << ",\"success\":" << s.success << ",\"ret\":" << s.ret
                    << ",\"sys\":" << s.sys << ",\"nested\":" << s.cpis << "}";
            }
            out << "],\"links\":[";
            bool comma = false;
            for (auto &[pair, n] : a.links) {
                out << (comma ? "," : "") << "[" << pair.first << "," << pair.second << "," << n << "]";
                comma = true;
            }
            out << "],\"syscalls\":{";
            comma = false;
            for (auto &[sys, n] : a.syscalls) {
                out << (comma ? "," : "") << "\"" << std::hex << sys << std::dec << "\":" << n;
                comma = true;
            }
            out << "},\"tables\":{";
            comma = false;
            if (!workspace) {
                if (metal) {
                    workspace = prepare.get();
                    tm.times["overlap_init"] = initTime;
                } else
                    workspace = std::make_unique<SlotProverWorkspace>(&a.t, read);
            }
            tm.split("workspace");
            auto &slab = workspace->slab;
            u64 offset = f.bytes;
            workspace->run(a.t, h, f, tm, fault == "carry", wire, busOffset, bindTrace);
            for (auto &s : slab.shapes) {
                out << (comma ? "," : "") << "\"" << names[s.tag] << "\":{\"rows\":" << a.t.rows[s.tag].size()
                    << ",\"width\":" << s.c.w << ",\"cone\":" << s.c.cone.size() << ",\"h\":" << s.h
                    << ",\"woff\":" << s.woff << ",\"voff\":" << s.voff << ",\"offset\":" << offset << "}";
                comma = true;
            }
            f.end();
            tm.split("finish");
            auto transcript = h.digest();
            double end = ms();
            out << "},\"ports\":" << a.t.ports.size() << ",\"m\":" << slab.m
                << ",\"rings\":" << workspace->key.used << ",\"n\":" << slab.n << ",\"trial\":" << trial
                << ",\"allocations\":" << allocations << ",\"outcomes\":\"" << hexstr(a.outcomes.digest())
                << "\",\"pre\":\"" << hexstr(pub.pre) << "\",\"root\":\"" << hexstr(pub.root)
                << "\",\"post\":\"" << hexstr(pub.post) << "\",\"transcript\":\"" << hexstr(transcript)
                << "\",\"bytes\":" << f.bytes << ",\"rss\":" << peak() << ",\"wall_ms\":" << end - start
                << ",\"tables_ms\":" << end - proved << ",\"device_ms\":" << gpuMS
                << ",\"longest_ms\":" << maxGPU << ",\"ms\":{";
            comma = false;
            for (auto &[k, v] : tm.times) {
                out << (comma ? "," : "") << "\"" << k << "\":" << v;
                comma = true;
            }
            out << "}}";
            std::cout << out.str() << std::endl;
            if (read)
                fprintf(stderr, "ACCEPT\n");
            if (!read && trial == runs - 1 && proof != "-") {
                double exportStart = ms();
                File p(statement, false);
                pub.io(p);
                File save(proof, false);
                save.io(receipt.get(), f.bytes);
                save.end();
                fprintf(stderr, "export_ms=%.4f\n", ms() - exportStart);
            }
            std::swap(a.t, reuse);
            reuse.counts = {};
            last = std::move(data);
        }
    }
}
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
#ifdef CHECK_ONLY
            require(argc == 3, "verify PUBLIC RECEIPT");
            start("verify", "", argv[1], argv[2], "");
#else
            require((argc == 5 || argc == 6) && (string(argv[1]) == "metal" || string(argv[1]) == "cpu"),
                    "prove metal|cpu SLOT PUBLIC RECEIPT [carry]");
            start(argv[1], argv[2], argv[3], argv[4], argc == 6 ? argv[5] : "");
#endif
        } catch (const std::exception &e) {
            fprintf(stderr, "REJECT %s\n", e.what());
            return 1;
        }
    }
}
