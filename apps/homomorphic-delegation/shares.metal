
// Each SIMD group owns a 32-ring tile of a single column. The lowest
// five coefficient bits are lane numbers. Same eight DIF layers as NTT::ntt.
kernel void residue_ntt(device const uint *a [[buffer(0)]], device const uint *b [[buffer(1)]],
                        device const uint2 *key [[buffer(2)]], constant uint2 *tw [[buffer(3)]],
                        device const uint2 *tile [[buffer(4)]], device uint *out [[buffer(5)]],
                        PARAM, IDS) {
    uint id = 4*g.x + t/32, lane = t%32;
    if (id >= cfg.z) return;
    uint pi = cfg.y + g.y, p = pi ? 2147478017u : 2147483137u;
    uint2 job = tile[id];
    uint sums[8][4] = {};
    for (uint r=job.y; r<job.y+32; ++r) {
        uint w[8];
#pragma unroll
        for (uint j=0; j<8; ++j) {
            uint ix = (job.x*cfg.x+r)*256 + j*32+lane;
            if (cfg.w) { // packed new minus packed old
                uint x = (a[ix/32] >> lane)&1u, y = (b[ix/32] >> lane)&1u;
                w[j] = red(x+p-y,p);
            } else w[j] = a[ix];
        }
#pragma unroll
        for (uint d=4; d; d>>=1) {
#pragma unroll
            for (uint j=0;j<8;j++) if (!(j&d)) {
                uint2 z = tw[pi*256 + (8+j)/(2*d)];
                uint x=w[j], y=mulp(w[j+d],z,p);
                w[j]=red(x+y,p);
                w[j+d]=red(x+p-y,p);
            }
        }
#pragma unroll
        for (uint d=16; d; d>>=1) {
#pragma unroll
            for (uint j=0;j<8;j++) {
                uint2 z=tw[pi*256+(256+j*32+lane)/(2*d)];
                uint x=w[j], y=simd_shuffle_xor(x,ushort(d));
                uint hi=mulp((lane&d)?x:y,z,p);
                w[j]=red((lane&d)? y+p-hi : x+hi,p);
            }
        }
#pragma unroll
        for (uint j=0;j<8;j++) {
            uint f=j*32+lane;
            uint ix=((pi*32+f/8)*cfg.x+r)*32+(f%8)*4;
#pragma unroll
            for (uint h=0;h<4;h++)
                sums[j][h]=red(sums[j][h]+mulp(w[j],key[ix+h],p),p);
        }
    }
    for(uint j=0;j<8;j++)
        for(uint h=0;h<4;h++)
            out[(id*2+pi)*1024+h*256+j*32+lane]=sums[j][h];
}
kernel void residue_reduce(device const uint *partial [[buffer(0)]], device const uint *off [[buffer(1)]],
                           device uint *out [[buffer(2)]], PARAM, IDS) {
    uint pi=cfg.y+g.y, p=pi?2147478017u:2147483137u, col=g.z, f=g.x*256+t;
    uint ix=col*2048+pi*1024+f;
    if (off[col]==off[col+1]) return;
    uint s=cfg.w ? out[ix] : 0;
    for(uint k=off[col];k<off[col+1];++k) s=red(s+partial[(k*2+pi)*1024+f],p);
    out[ix]=s;
}
kernel void dirty_gram(device const uint4 *v [[buffer(0)]], device const uint2 *pairs [[buffer(1)]],
                       device uint *out [[buffer(2)]], PARAM, IDS) {
    uint2 ab=pairs[g.x];
    uint n=0;
    for(uint k=t;k<cfg.x;k+=256) {
        uint4 c=popcount(v[ab.x*cfg.x+k]&v[ab.y*cfg.x+k]);
        n+=c.x+c.y+c.z+c.w;
    }
    threadgroup uint parts[8];
    uint u=simd_sum(n);
    if(simd_is_first()) parts[t/32]=u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!t) {
        uint s=0;
        for(uint j=0;j<8;j++) s+=parts[j];
        out[ab.x*256+ab.y]=s;
        out[ab.y*256+ab.x]=s;
    }
}

// Shoup factor for D=X+2Y. X^T D plus its transpose, divided by two,
// is the replicated quadratic response. Split long dispatches by row.
kernel void cross_gram(device const uint *x [[buffer(0)]], device const uint2 *d [[buffer(1)]],
                       device uint *part [[buffer(2)]], PARAM, IDS) {
    constexpr uint p=2147483137u;
    uint seg=cfg.y+g.z;
    uint sums[4][4]={};
    for(uint r=seg*8192+t;r<min(cfg.x,(seg+1)*8192);r+=32) {
        uint2 b[4];
        for(uint j=0;j<4;j++) b[j]=d[(4*g.y+j)*cfg.x+r];
        for(uint i=0;i<4;i++) {
            uint a=x[(4*g.x+i)*cfg.x+r];
            for(uint j=0;j<4;j++) sums[i][j]=red(sums[i][j]+mulp(a,b[j],p),p);
        }
    }
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) {
        uint v=sums[i][j];
        ulong s=ulong(simd_sum(v&65535u))+(ulong(simd_sum(v>>16))<<16);
        if(!t) part[seg*65536+(g.x*4+i)*256+g.y*4+j]=uint(s%ulong(p));
    }
}
kernel void residue_fold(device const uint *w [[buffer(0)]], constant char *alpha [[buffer(1)]],
                         device uint *out [[buffer(2)]], PARAM, uint r [[thread_position_in_grid]]) {
    long sums[18]={};
    for(uint c=0;c<256;c++) {
        long x=long(w[c*cfg.x+r]);
        for(uint j=0;j<18;j++) sums[j]+=x*long(alpha[c*18+j]);
    }
    for(uint j=0;j<18;j++) out[r*18+j]=uint((sums[j]+32512L*2147483137L)%2147483137L);
}
