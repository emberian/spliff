    pq::Layout layout;
    Buffer code, calls, indices, wids, vids;
    struct Level { int op, n, call, m; };
    vector<Level> levels;
    int rawBits;
    void schedule(const pq::Program &p) {
        auto &r = p.r;
        rawBits = r.raw;
        vector<int> depth(r.wires);
        vector<vector<pq::Op>> work;
        vector<vector<int>> jobs;
        auto extend = [&](int d) {
            if (int(work.size()) <= d) {
                work.resize(d+1);
                jobs.resize(d+1);
            }
        };
        int next = 0;
        auto issue = [&] {
            const auto &c = r.calls.at(next);
            int d = 0;
            for (int j : c.src) d = std::max(d, depth[j]);
            extend(d);
            jobs[d].push_back(next++);
            std::fill_n(depth.begin() + c.dst, 256, d + 1);
        };
        for (auto &o : r.ops) {
            while (next < layout.calls && (r.calls[next].dst < o.dst || o.kind == pq::Link))
                issue();
            int d = std::max({depth[o.a],depth[o.b],depth[o.c]});
            extend(d);
            work[d].push_back(o);
            depth[o.dst] = d+1;
            if (o.kind == pq::Add || o.kind == pq::Check) depth[o.dst+1] = d+1;
        }
        while (next < layout.calls) issue();
        vector<pq::Op> flat;
        vector<int> order;
        for (size_t i = 0; i < work.size(); ++i) {
            levels.push_back({int(flat.size()), int(work[i].size()), int(order.size()), int(jobs[i].size())});
            flat.insert(flat.end(), work[i].begin(), work[i].end());
            order.insert(order.end(), jobs[i].begin(), jobs[i].end());
        }
        auto install = [&](Buffer &b, auto &v) {
            b.alloc(*this, v.size()*sizeof(v[0]));
            b.upload(v);
        };
        install(code, flat);
        install(indices, order);
        install(calls, r.calls);
        install(wids, r.w);
        install(vids, r.v);
        sync();
    }
    void traceBatch(const vector<u8> &batch) {
        auto s = layout;
        io.upload(batch);
        bad.clear(0, 4);
        timed([&] {
            w.clear(0,w.bytes);
            v.clear(0,v.bytes);
            auto x = a.at(0, size_t(s.copies)*s.wires*K/8);
            int n = K / s.segments;
            for (int seg = 0; seg < s.segments; ++seg) {
                run("unpackPQ", {pcs::ceildiv(n*(2+s.inputs+rawBits),128),s.copies}, 128,
                    io.p, wids.p, x, s, seg, rawBits);
                for (auto level : levels) {
                    if (level.n) run("routePQ", {pcs::ceildiv(level.n*(n/32),128),s.copies},128,
                        x, code.p+level.op*sizeof(pq::Op), level.n, s.wires, n/32, seg, bad.p);
                    if (level.m) run("digestPQ",{pcs::ceildiv(level.m*n,128),s.copies},128,
                        x,calls.p,indices.p+4*level.call,level.m,s,seg);
                }
            }
            auto route = [&](int cone, Buffer &idx, Buffer &dst, int rows) {
                run("writeRoutePQ",{pcs::ceildiv(rows,256),s.copies,K/32},256,x,idx.p,dst.p,s,cone);
            };
            route(0,wids,w,s.wp);
            route(1,vids,v,s.vp);
            constexpr int tile = 64;
            size_t off = size_t(s.copies)*s.wires*K/8;
            auto take = [&](size_t n) {
                auto ptr = a.at(off,n);
                off += n;
                return ptr;
            };
            auto u = take(tile*s.gates*(K/8)), t = take(tile*s.gates*(K/8));
            auto in = take(tile*832*(K/8)), expected = take(tile*256*(K/8)), got = take(tile*256*(K/8));
            for (int base = 0; base < s.calls*s.copies; base += tile) {
                int count = std::min(tile,s.calls*s.copies-base);
                run("portsPQ",{832*(K/32)/128,count},128,x,calls.p,in,expected,s,base);
                run("traceBits",count*K/1024,32,in,u,t,bad.p,got,
                    int(s.blake ? BLAKE : SHA64),832,256,K,s.gates);
                run("traceCheck",count*K/32,256,got,expected,bad.p);
                Grid dims(pcs::ceildiv(s.gates,256),count,K/32);
                run("writeHashPQ",dims,256,u,w.p,s,base,0);
                run("writeHashPQ",dims,256,t,v.p,s,base,1);
            }
        });
        u32 flag;
        bad.get(&flag,4);
#ifdef PQ_NEGATIVE_CONTROL
        // Test build only. It proceeds exactly when a row is violated, so
        // that the standalone verifier can be shown to reject the result.
        require(flag, "negative control requires an invalid batch");
#else
        require(!flag, "signature relation");
#endif
    }
