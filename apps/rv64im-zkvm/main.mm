#include <iostream>
#include "receipt.hpp"
#ifndef CHECK_ONLY
static void fault(string name, Log &l, State &st) {
    if (name == "alu") {
        auto &s = l.rows.back();
        Dec d = l.decoded.at(s.rom);
        require(!d.mem() && !d.mul() && !d.branch() && d.rd, "fault requires last ALU write");
        s.z ^= 1;
        st.reg[d.rd] = s.z;
    } else if (name == "ld") {
        for (auto &s : l.rows)
            if (l.decoded.at(s.rom).op == LD) {
                // Keep the LD, its output register and the writeback
                // locally consistent. The consumed cell alone is false.
                auto rd = l.decoded.at(s.rom).rd;
                require(rd && !(l.memory[s.access].addr & 7), "LD control");
                l.memory[s.access].before ^= 1;
                s.z = st.reg[rd] = l.memory[s.access].before;
                return;
            }
        throw std::runtime_error("no LD");
    } else if (name == "div") {
        auto &s = l.rows.back();
        auto op = l.decoded.at(s.rom);
        require(op.op == DIVU && op.rd && s.y && s.z && s.x % s.y == 0, "fault requires exact final DIVU");
        // Keep A=B*Q+R and the claimed destination consistent. Only R<B fails.
        s.z--;
        st.reg[op.rd] = s.z;
    } else
        require(name.empty() || name == "activity" || name == "cap" || name == "byte" || name == "fetch" || name == "opcode" ||
                    name == "immediate" || name == "mop" || name == "pc" || name == "clock" ||
                    name == "stamp" || name == "address" || name == "factor" || name == "round" ||
                    name == "eval" || name == "join" || name == "mport",
                "unknown fault");
}
#endif
static void run(bool read, bool metal, const string &path, const string &statement, const string &proof,
                u32 count, string inject) {
    double start = ms();
    Timers tm;
    File f(proof, read);
    // ELF receipts take an explicit public program on both sides. Keep
    // the existing self-contained flat-image format for small controls.
    File pub(statement, read);
    vector<u8> rom;
    if (!path.empty())
        rom = Image::readImage(path);
    const bool external = read ? !path.empty() :
        rom.size() >= 4 && !memcmp(rom.data(), "\177ELF", 4);
#ifdef RV_PM60
    require(external, "PM60 requires public ELF");
    const u64 expected = 0x52473634494d000cull;
#else
    const u64 expected = external ? 0x52473634494d000bull : 0x52473634494d000aull;
#endif
    u64 magic = expected;
    f.item(magic);
    require(magic == expected, "receipt header");
    if (!external) {
        u64 size = rom.size();
        f.item(size);
        require(size && size <= 1 << 26, "ROM length");
        if (read)
            rom.resize(size);
        (size <= 4096 ? f : pub).vec(rom);
    } else
        require(rom.size() >= 4 && !memcmp(rom.data(), "\177ELF", 4), "public ELF required");
    Image im(std::move(rom));
    Digest id = im.id;
    State st;
    u64 nm = 0, divs = 0, loads = 0, stores = 0, br = 0, taken = 0, ramcells = 0, fetchcells = 0;
#ifndef CHECK_ONLY
    Log log;
    if (!read) {
        if (metal && !gpu) {
#ifdef RV_DISCRETE
            metalInit(count);
#else
            metalInit();
#endif
        }
        // Negative controls execute and prove an internally consistent
        // alternate ROM while the original public image remains bound.
        if (inject == "fetch")
            im.code.at(1) = im.code.at(0);
        if (inject == "opcode")
            im.code.at(1) ^= 6u << 12; // ADDI -> ORI
        if (inject == "immediate")
            im.code.at(1) ^= 2u << 20;
        if (inject == "mop")
            im.code.at(2) ^= 3u << 12; // MUL -> MULHU
        const char *mode = getenv("RV_REPLAY");
        bool compact = metal && inject.empty() && (!mode || (strcmp(mode, "host") && strcmp(mode, "check")));
        if (compact) {
            st = execute_cuts_only(im, count, log);
            // The variable-shift table still counts byte pairs from host steps.
            if (std::any_of(log.decoded.begin(), log.decoded.end(), [](auto d) { return shiftOp(d.op); })) {
                log = {};
                compact = false;
            }
        }
        if (!compact)
            st = execute(im, count, log);
        Span::mark("execute.rows", log.rows.size());
        Span::mark("execute.snapshots", log.snapCount);
        Span::mark("execute.cuts", log.cuts.size());
        fault(inject, log, st);
        nm = log.mCount;
    }
#else
    require(read, "checker only");
    (void)count;
    (void)metal;
    (void)path;
#endif
    double traced = ms();
    tm.split("execute");
    pub.item(id);
    pub.item(st);
    pub.end();
    require(id == im.id && st.count && st.count <= maxCycles && st.halt <= 2 && !st.reg[0],
            "statement image or state");
    Layout layout(im, st);
#ifndef CHECK_ONLY
    Trace trace;
    {
        Span lap("setup.collect");
        trace.collect(layout, log);
    }
    if (inject == "byte")
        trace.freq.at(0)[0]++;
    divs = log.divs;
    loads = log.loads;
    stores = log.memoryCount() - loads;
    br = log.branches;
    taken = log.taken;
    ramcells = trace.ramcells;
    fetchcells = log.fetched;
#endif
    if (inject == "pc")
        im.entry += 4;
    u32 groups = layout.runs.size();
    f.item(groups);
    f.item(layout.extra);
    require(groups && groups <= im.code.size() + 1 && groups <= st.count, "run histogram");
    if (read)
        layout.runs.resize(groups);
    static_assert(sizeof(Run) == 12);
    f.vec(layout.runs);
    layout.validate();
#ifdef RV_PM60
    Hash h("rv64/public-elf/pm60/v12");
#else
    Hash h(external ? "rv64/public-elf/v11" : "rv64/rom-runs/v10");
#endif
    h.put(magic);
    h.put(id);
    h.put(st);
    h.put(groups);
    h.put(layout.extra);
    for (auto &r : layout.runs)
        h.put(r);
    std::optional<Span> lap;
    lap.emplace("setup.plan");
#ifdef RV_DISCRETE
    // Reuse only the public circuit. Its key includes the image, final
    // state, capacities and extra cell count. Re-execute every guest.
    static std::optional<execution::Plan> compiled;
    static Digest statementKey{};
    auto key = h.digest();
    if (!compiled || key != statementKey || !inject.empty()) {
        compiled.emplace(layout);
        compiled->frozen = compiled->digest();
        statementKey = key;
    }
    const auto &si = *compiled;
#else
    execution::Plan si(layout);
#endif
    lap.emplace("setup.planes");
    execution::Planes first(si, read);
    lap.reset();
    tm.split("setup");
#ifndef CHECK_ONLY
    first.pack(layout, trace, log, inject);
    log = {};
    trace = {};
    tm.split("pack");
#endif
    receipt(f, h, layout, first, tm, inject);
    require(f.bytes < paired::maxWire, "receipt size");
    f.end();
    tm.split("finish");
    double end = ms();
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"job\":\"" << (read ? "verify" : metal ? "metal" : "cpu") << "\",\"retired\":" << st.count;
    if (!read)
        o << ",\"m\":" << nm << ",\"div\":" << divs << ",\"load\":" << loads << ",\"store\":" << stores
          << ",\"branch\":" << br << ",\"taken\":" << taken << ",\"ram_cells\":" << ramcells
          << ",\"fetch_cells\":" << fetchcells;
    if (!read)
        o << ",\"attempts\":" << paired::tucked::attempts << ",\"MHz\":" << std::setprecision(9) << st.count / (1000 * (end - start)) << std::setprecision(4);
    o << ",\"factors\":" << si.events << ",\"bus_leaves\":" << si.bus * K << ",\"runs\":" << groups
      << ",\"ram_rows\":" << (read ? layout.mem : loads + stores) << ",\"boundary_rows\":" << layout.fixed() + layout.extra
      << ",\"byte_rows\":" << (layout.byteTable ? 65536 : 0) << ",\"mul_rows\":" << (read ? layout.m : nm)
      << ",\"raw_bits\":" << si.raw << ",\"committed_bits\":" << u64(si.m) * K
      << ",\"bits_per_cycle\":" << double(si.m) * K / st.count << ",\"iw\":" << si.m << ",\"iv\":" << si.n
      << ",\"bytes\":" << f.bytes << ",\"rss\":" << peak() << ",\"device_ms\":" << gpuMS
      << ",\"longest_device_ms\":" << maxGPU << ",\"wall_ms\":" << end - start
      << ",\"trace_ms\":" << end - traced << ",\"image\":\"" << hexstr(id) << "\",\"pc\":" << st.pc
      << ",\"a0\":" << st.reg[10] << ",\"halt\":" << st.halt << ",\"io\":\"" << hexstr(st.io)
      << "\",\"transcript\":\"" << hexstr(h.digest()) << "\",\"ms\":{";
    bool comma = false;
    for (auto &[k, v] : tm.times) {
        if (comma)
            o << ",";
        o << "\"" << k << "\":" << v;
        comma = true;
    }
    o << "}";
    if (Span::on) {
        o << ",\"spans\":{";
        comma = false;
        for (auto &[k, v] : Span::total) {
            o << (comma ? "," : "") << "\"" << k << "\":" << v;
            comma = true;
        }
        o << "},\"marks\":[";
        comma = false;
        for (auto &[k, v] : Span::marks) {
            o << (comma ? "," : "") << "[\"" << k << "\"," << v << "]";
            comma = true;
        }
        o << "]";
        Span::marks.clear();
        Span::total.clear();
    }
    std::cout << o.str() << "}" << std::endl;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            checkLock();
#ifdef WARM_RUN
            require(argc == 6 || argc == 7, "usage: build/warm cpu|metal guest claim receipt N [samples]");
            bool metal = string(argv[1]) == "metal";
            require(metal || string(argv[1]) == "cpu", "backend");
            u64 n = std::stoull(argv[5]);
            require(n && n <= maxCycles, "cycle limit");
            int samples = argc == 7 ? std::stoi(argv[6]) : 10;
            require(samples > 0 && samples <= 30, "samples");
            for (int i = 0; i <= samples; i++) {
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
            require(argc == 3 || argc == 4, "usage: build/check [program.elf] claim receipt");
            run(true, false, argc == 4 ? argv[1] : "", argv[argc - 2], argv[argc - 1], 0, "");
#else
            require(argc == 6 || argc == 7, "usage: build/rv cpu|metal program claim receipt N [fault]");
            string mode = argv[1];
            require(mode == "cpu" || mode == "metal", "engine");
            u64 count = std::stoull(argv[5]);
            require(count && count <= maxCycles, "cycle limit");
            run(false, mode == "metal", argv[2], argv[3], argv[4], count, argc == 7 ? argv[6] : "");
#endif
        } catch (const std::exception &e) {
            fprintf(stderr, "REJECT %s\n", e.what());
            return 1;
        }
    }
}
