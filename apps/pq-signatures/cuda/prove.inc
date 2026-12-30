static void save(const string &name, const vector<u8> &buf) {
    auto f = fopen(name.c_str(), "wbx");
    require(f, "fresh output required");
    auto n = fwrite(buf.data(), 1, buf.size(), f);
    require(!fclose(f) && n == buf.size(), "write failed");
}
struct Job {
    pq::Program p;
    Statement s;
    pcs::Engine engine;
    std::unique_ptr<Gpu> gpu;
    vector<u8> batch;
    Job(Kind kind, const char *path) : p(kind), s(kind), batch(p.l.count*p.l.rawBytes) {
        readFile(path,batch);
        p.configure(s);
        gpu = std::make_unique<Gpu>(p,s,engine.keys);
        engine.device = gpu.get();
    }
    void run(const string &profile, string stem, int trial, double start) {
        for (int i = 0; i < p.l.count; ++i)
            memcpy(s.records.data()+68*i,batch.data()+p.l.rawBytes*i,p.l.slh ? 64 : 68);
        Tape tape(true);
        Coins coins(bindStatement(tape,s,p),false);
        pcs::Cascade outer(tape,engine,&coins);
        pcs::Bridge bridge(s,p,outer,false);
        Projection proj;
        Fold fold(s.m);
        Libra mask(bridge.rounds);
        mask.sample(coins);
        Sample sm(coins.next());
        Pair dummy{sm.field(),sm.field()};
        auto &g = *gpu;
        vector<double> stages;
        double prev = start, device = 0;
        auto mark = [&] {
            auto t = g.elapsed();
            device += t;
            double now = ms();
            stages.push_back(now - prev);
            stages.push_back(t);
            prev = now;
        };
        g.beginBatch();
        g.traceBatch(batch);
        mark();
        auto seed = bridge.first(nullptr);
        mark();
        g.project(seed);
        mark();
        g.gram(K,nullptr,false);
        bridge.second(nullptr,nullptr,mask,dummy);
        mark();
        fold.sample(tape.h);
        tape.h.put(0x4d495834u);
        auto mix = Sample(tape.h).mixer();
        auto target = g.target(fold,mix);
        Sum sc(tape,mask,target,dummy);
        g.fold(fold,true);
        g.beginLeaf();
        g.contract(mix,mix.gamma);
        auto end = sc.finish(g.rounds(1<<s.bits,[&](Round q){return sc.consume(q);}));
        mark();
        g.fold(fold,false);
        g.beginBridge();
        auto carry = bridge.open(proj, fold, mix, sc, end, [](int,int) -> int {
            throw std::logic_error("unexpected host witness read");
        });
        mark();
        int tries = outer.finish(std::move(carry),&fold,s.blocks(),nullptr);
        mark();
        save(stem+".public",s.records);
        save(stem+".proof",tape.buf);
        double elapsed = ms()-start;
        PROCESS_MEMORY_COUNTERS mem{};
        require(GetProcessMemoryInfo(GetCurrentProcess(), &mem, sizeof(mem)), "process accounting");
        printf("RUN,%s,%d,%.6f,%.6f,%zu,%zu,%zu,%zu,%d",profile.c_str(),trial,elapsed,device,
               tape.buf.size(),size_t(mem.PeakWorkingSetSize),g.deviceBytes(),batch.size(),tries);
        for (double x : stages) printf(",%.6f",x);
        puts("");
    }
};
int main(int argc, char **argv) try {
    double start = ms();
    setbuf(stdout,nullptr);
    require(argc == 5,"pq_cuda_prove PROFILE BATCH PREFIX WARM_TRIALS");
    int n = std::stoi(argv[4]);
    require(n >= 0 && n <= 5, "trial count");
    Job job(pq::parse(argv[1]),argv[2]);
    for (int i = 0; i <= n; ++i)
        job.run(argv[1],string(argv[3])+"-"+std::to_string(i),i,i ? ms() : start);
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"REJECT %s\n",e.what());
    return 1;
}
