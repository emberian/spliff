        // The arena has three successive layouts. W is deliberately at
        // offset zero so that reverse-order expansion into B4 is safe.
        // trace: W | V or leaf pairs | router / folded V | auxiliary copy
        // bridge: W | linear pairs | spare | auxiliary | folded W
        // cascade: B4 | auxiliary and reset | reusable weight scratch
        size_t packed = size_t(K)*pitch/8, cone = size_t(K)*layout.cone/8;
        size_t leaf = (size_t(1)<<s.bits)*sizeof(Pair);
        size_t work = packed + std::max(cone,leaf);
        size_t traceBytes = size_t(layout.copies)*layout.wires*K/8 +
                            size_t(64)*(2*layout.gates+832+512)*K/8;
        size_t vfBytes = size_t(layout.cone)*T*4;
        size_t auxBytes = size_t(K)*blocks*R*4 + 8*K*K + H*4;
        size_t traceEnd = work + std::max({traceBytes,vfBytes,leaf/2,size_t(768)<<20});
        size_t entries = size_t(K)*blocks*(CW+R) + 2*K*K + size_t(T)*blocks*D*12 + 9*H;
        int cols = ceildiv(entries,H);
        size_t firstBytes = size_t(cols)*H*4;
        int suffix = cols*H - K*blocks*CW;
        size_t scratch = size_t(suffix)*sizeof(F) + size_t(256<<20);
        scratch = std::max({scratch,size_t(T)*pitch*4+size_t(pitch)*24,size_t(1152)<<20});
        arena.alloc(*this,std::max(traceEnd+auxBytes,firstBytes+scratch));
        w.view(arena,0,packed);
        v.view(arena,packed,cone);
        vf.view(arena,work,vfBytes);
        z.view(arena,firstBytes,size_t(T)*pitch*4);
        layer[1].view(arena,0,firstBytes);
        auxPos = traceEnd;
        y.view(arena,auxPos,size_t(K)*blocks*R*4);
        setViews(work, traceEnd-work, 0, 0);
        io.alloc(*this,size_t(layout.rawBytes)*layout.count);
        for (int step = 1; step < last; ++step) {
            int h = height[step];
            cols = ceildiv(entries,h);
            if (step != 1) layer[step].alloc(*this,size_t(cols)*h*4);
            entries = cols*(width*imageDigits(step+1)+D*3*digits(step+1)) +
                      liftLength(step+1)+(2*step+6)*height[step+1];
        }
