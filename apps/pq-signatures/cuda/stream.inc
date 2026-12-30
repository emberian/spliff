    Buffer arena;
    size_t auxPos;
    void setViews(size_t p, size_t n, size_t q, size_t m) {
        a.p = arena.at(p,n); a.bytes = n; a.owner = this;
        b.p = arena.at(q,m); b.bytes = m; b.owner = this;
    }
    void beginBatch() {
        auto work = size_t(vf.p-arena.p);
        setViews(work,auxPos-work,0,0);
    }
    void beginLeaf() {
        size_t len = (size_t(1)<<shape.bits)*sizeof(Pair);
        setViews(w.bytes,len,vf.p-arena.p,len/2);
    }
    void beginBridge() {
        size_t len = size_t(pitch)*sizeof(Pair);
        CHECK(len <= w.bytes);
        setViews(w.bytes,len,layer[1].bytes+z.bytes,len/2);
        size_t bytes = y.bytes + 8*K*K + H*4;
        driver(cuMemcpyDtoDAsync(layer[1].at(2*w.bytes,bytes),arena.at(auxPos,bytes),bytes,stream));
    }
    // A tile is an integral number of both B4 images and Q36 columns.
    void b4(int first, int count, CUdeviceptr dst) {
        int n = count*(H/CW);
        auto bits = a.at(0,size_t(n)*H/8);
        auto freq = a.at(size_t(n)*H/8,size_t(n)*CW*4);
        auto in = w.at(size_t(first)*(H/CW)*H/8,size_t(n)*H/8);
        run("b4Pack",n*1024/256,256,in,bits);
        run("b4Product",{n/16,16,2},512,bits,b4Tile.p,b4Lut.p,freq);
        run("inverseB4",n*CW/256,128,freq,inverse.p,dst);
    }
    void expandImages() {
        int cols = K*blocks*CW/H;
        size_t off = layer[1].bytes;
        setViews(off,arena.bytes-off,0,0);
        timed([&] {
            while (cols) {
                int n = std::min(256,cols);
                cols -= n;
                b4(cols,n,layer[1].at(size_t(cols)*H*4,size_t(n)*H*4));
            }
        });
    }
    void images(int step, int off, int n, int dst, vector<pcs::Image> &) override {
        using namespace pcs;
        if (!step) {
            CHECK(!off && !dst && n == K*blocks && n*CW%H == 0);
            return; // The recursive bind immediately consumes the tiles below.
        }
        timed([&] {
            for (int i = 0; i < n;) {
                int k = step == 1 ? std::min(n-i,256) : n;
                auto src = layer[step].at(size_t(off+i*height[step])*4,size_t(k)*height[step]*4);
                if (step == 1 && !off) {
                    src = a.at(128<<20,size_t(k)*H*4);
                    b4(i,k,src);
                } else if (step == 1 && off == K*blocks*CW) {
                    src = arena.at(auxPos+size_t(i)*H*4,size_t(k)*H*4);
                }
                qImages(step,src,k);
                int nd = imageDigits(step+1);
                decompose(step+1,dst+i*width*nd,k*width,nd);
                size_t bytes = k*sizeof(Image);
                auto p = saved[step].at(size_t(off/height[step]+i)*sizeof(Image),bytes);
                driver(cuMemcpyDtoDAsync(p,imagesBuf.p,bytes,stream));
                i += k;
            }
        });
    }
    void bridge(const vector<F> &wj, const vector<F> &block, const vector<F> &calls,
                const F *gate, const vector<F> &col, const vector<F> &router) override {
        vector<F> weights(block);
        weights.insert(weights.end(),calls.begin(),calls.end());
        weights.insert(weights.end(),gate,gate+layout.gates);
        weights.insert(weights.end(),col.begin(),col.end());
        params.upload(weights);
        row.upload(wj);
        values.upload(router);
        timed([&] {
            run("signs",H/128,128,raw.p,row.p,signs.p);
            run("endpointsPQ",pitch/512,128,z.p,signs.p,params.p,values.p,a.p,layout);
        });
    }
    void auxiliary(int dst, int ng, const pcs::Table &tail) override {
        CHECK(dst == K*blocks*CW);
        size_t start = auxPos+y.bytes;
        arena.clear(start+ng*8,H*4);
        arena.upload(tail,start+ng*8);
        timed([&] {run("auxGram",ng/128,128,g.p,arena.at(start,ng*8));});
    }
    // The first six sumcheck messages use the same tensor ordering as
    // digitRound. Only the auxiliary suffix has persistent coefficients.
    void earlyRounds(int &len, int &count, const std::function<F(Round)> &consume) {
        int prefix = K*blocks*CW, tail = len-prefix;
        size_t start = layer[1].bytes, wt = size_t(tail)*sizeof(F);
        size_t end = start+wt, shortTail = size_t(tail/64)*sizeof(Pair);
        auto tmp = arena.at(end, size_t(1024)*CW*sizeof(F));
        auto suffix = arena.at(end+(96ull<<20),shortTail);
        auto key = values.at(0,CW*64*3*8);
        vector<F> r;
        for (int bit = 0; bit <= 6; ++bit) {
            auto e = eq(r.data(),bit);
            row.upload(e);
            int parts = 0;
            auto visit = [&](int offset,int n,CUdeviceptr q,CUdeviceptr output) {
                auto x = layer[1].at(size_t(offset)*4,size_t(n)*4);
                if (bit == 6) {
                    run("collapsePQ",n/64/512,128,x,q,row.p,output);
                } else {
                    int groups = std::min(4096,pcs::ceildiv(n>>bit,1024));
                    auto out = accum.at(size_t(parts)*sizeof(Round),groups*sizeof(Round));
                    run("prefixPQ",groups,128,x,q,row.p,out,n,1<<bit);
                    parts += groups;
                }
            };
            timed([&] {
                visit(prefix,tail,b.p,suffix);
                for (int i = 0; i < K*blocks; i += 1024) {
                    int n = std::min(1024,K*blocks-i);
                    run("adjointB4",{n/16,CW/8},256,poly.p+size_t(i)*64*4,key,tmp,CW);
                    visit(i*CW,n*CW,tmp,arena.p+start+size_t(i)*CW/64*sizeof(Pair));
                }
                if (bit == 6) {
                    driver(cuMemcpyDtoDAsync(arena.at(start+size_t(prefix/64)*sizeof(Pair),shortTail),
                                             suffix,shortTail,stream));
                } else {
                    int chunks = pcs::ceildiv(parts,512);
                    run("aggregate",chunks,128,accum.p,partial.p,parts);
                    run("aggregate",pcs::ceildiv(chunks,512),128,partial.p,mapped,chunks);
                }
            });
            if (bit < 6) {
                sync();
                Round msg{};
                for (int j = 0; j < pcs::ceildiv(parts,512*512); ++j) msg = msg+messages[j];
                r.push_back(consume(msg));
            }
        }
        len >>= 6;
        count -= 6;
        size_t size = size_t(len)*sizeof(Pair);
        setViews(start,size,start+size,size/2);
    }
