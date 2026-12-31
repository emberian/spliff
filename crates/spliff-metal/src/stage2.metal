// W0 uses the logical ushort codes, before complete zero blocks are
// coalesced for the radix-four commitment. Logical zero has code 0xc000.
struct W0Pair { F a,b; };
inline int w0_value(ushort x) { return int(x)-0xc000; }

// Up to 1024 narrow signed coefficients times 32-bit halves. Each
// accumulator fits in 57 signed bits, including the negative endpoint.
struct SignedDot {
    long lo[4]={},hi[4]={};
    inline void add(int d,F x) {
        #pragma unroll
        for(uint k=0;k<4;k++) {
            lo[k]+=long(d)*uint(x.v[k]);
            hi[k]+=long(d)*uint(x.v[k]>>32);
        }
    }
    inline F finish() {
        F x;
        #pragma unroll
        for(uint k=0;k<4;k++) {
            long v=long(PM)+lo[k]+((hi[k]&0xfffffff)<<32)+(hi[k]>>28)*399;
            x.v[k]=pm_canon(pm_canon(ulong(v)));
        }
        return x;
    }
};

// Retained sources are the very same signed shorts used by pm60_forward.
// Check the narrower W0 bound before publishing any radix-four digits.
kernel void w0_codes(device const short* src [[buffer(0)]],device ushort* codes [[buffer(1)]],
        device uint* flags [[buffer(2)]],constant uint& start [[buffer(3)]],
        uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    int2 v=int2(src[64*r+lane],src[64*r+lane+32]);
    uint i=64*(start+r)+lane;
    codes[i]=ushort(v.x+0xc000);
    codes[i+32]=ushort(v.y+0xc000);
    bool bad=simd_any(any(uint2(v+16384)>=32768u));
    bool live=simd_any((v.x|v.y)!=0);
    if(!lane) flags[start+r]=bad ? 2u:uint(live);
}

// One SIMD group contracts one ring, either a signed PM60 tree stripe or
// a narrow W0 code. The latter initializes the right member of a pair.
inline F w0_dot(int a,int b,constant F* weights,uint lane) {
    if(!simd_any((a|b)!=0)) return F{};
    SignedDot d;
    d.add(a,weights[lane]);
    d.add(b,weights[lane+32]);
    return total(d.finish());
}
kernel void w0_signed(device const short* src [[buffer(0)]],constant F* weights [[buffer(1)]],
        device F* out [[buffer(2)]],
        uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    F v=w0_dot(src[64*r+lane],src[64*r+lane+32],weights,lane);
    if(!lane) out[r]=v;
}
kernel void w0_contract(device const ushort* codes [[buffer(0)]],constant F* weights [[buffer(1)]],
        device W0Pair* out [[buffer(2)]],uint r [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    F v=w0_dot(w0_value(codes[64*r+lane]),w0_value(codes[64*r+lane+32]),weights,lane);
    if(!lane) out[r]=W0Pair{F{},v};
}

// Each group has its own implicit zero suffix. Compact odd widths only
// after reading their last left member, never pairing across panels.
struct W0Round { uint groups,width,count; };
inline void w0_pair(device const W0Pair* src,constant W0Round& s,uint i,
                    thread W0Pair& a,thread W0Pair& b) {
    uint stride=(s.width+1)/2;
    uint j=2*i-((s.width&1) ? i/stride:0);
    a=src[j];
    b=(s.width&1) && i%stride==stride-1 ? W0Pair{}:src[j+1];
}
inline bool w0_zero(F x) {
    return !(x.v[0]|x.v[1]|x.v[2]|x.v[3]);
}
kernel void w0_grid(device const W0Pair* src [[buffer(0)]],constant W0Round& s [[buffer(1)]],
        device F* partial [[buffer(2)]],uint id [[thread_position_in_grid]],
        uint n [[threads_per_grid]]) {
    F zero={},two={};
    for(uint i=id;i<s.count;i+=n) {
        W0Pair a,b;
        w0_pair(src,s,i,a,b);
        // A zero factor throughout this line contributes nothing at
        // either evaluation. Both endpoints still participate in binding.
        if((w0_zero(a.a) && w0_zero(b.a)) || (w0_zero(a.b) && w0_zero(b.b))) continue;
        zero=zero+a.a*a.b;
        two=two+(b.a+b.a-a.a)*(b.b+b.b-a.b);
    }
    zero=total(zero);
    two=total(two);
    if(!(id%32)) {
        partial[id/32]=zero;
        partial[s.groups+id/32]=two;
    }
}
kernel void w0_bind(device const W0Pair* src [[buffer(0)]],constant W0Round& s [[buffer(1)]],
        constant F& x [[buffer(2)]],device W0Pair* dst [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if(i>=s.count) return;
    W0Pair a,b;
    w0_pair(src,s,i,a,b);
    if(w0_zero(a.a) && w0_zero(a.b) && w0_zero(b.a) && w0_zero(b.b)) {
        dst[i]=W0Pair{};
        return;
    }
    dst[i]=W0Pair{lerp4(a.a,b.a,x),lerp4(a.b,b.b,x)};
}

struct GramShape { uint start,panel,plane,wires,rows; };
kernel void gram_wires(device const ushort* codes [[buffer(0)]],constant GramShape& s [[buffer(1)]],
        constant F* w [[buffer(2)]],device W0Pair* out [[buffer(3)]],
        uint2 pos [[thread_position_in_grid]]) {
    if(pos.x>=s.wires) return;
    uint first=s.start+pos.y*s.panel+pos.x;
    SignedDot a,b;
    #pragma clang loop unroll_count(2)
    for(uint t=0;t<FOLD_TAU;t++) {
        int d=w0_value(codes[first+t*s.plane]);
        if(d) {
            a.add(d,w[t]);
            b.add(d,w[FOLD_TAU+t]);
        }
    }
    out[pos.y*s.rows+pos.x]=W0Pair{a.finish(),b.finish()-w[2*FOLD_TAU]};
}
kernel void gram_forms(device const uint* offsets [[buffer(0)]],constant GramShape& s [[buffer(1)]],
        constant F* w [[buffer(2)]],device W0Pair* out [[buffer(3)]],
        uint2 pos [[thread_position_in_grid]]) {
    if(pos.x>=s.rows-s.wires) return;
    device const uint* terms=offsets+s.rows-s.wires+1;
    out+=pos.y*s.rows;
    F diag=w[2*FOLD_TAU],a={},b={};
    for(uint j=offsets[pos.x];j<offsets[pos.x+1];j++) {
        uint op=terms[j];
        W0Pair v=out[op>>4];
        // Apply the diagonal correction once per form, even for zero wires.
        v.b=v.b+diag;
        for(uint k=(op>>1)&7;k;k--) { v.a=v.a+v.a; v.b=v.b+v.b; }
        if(op&1) { a=a-v.a; b=b-v.b; }
        else { a=a+v.a; b=b+v.b; }
    }
    out[s.wires+pos.x]=W0Pair{a,b-diag};
}

// The negacyclic adjoint wraps after four 64-coefficient pieces.
// Split in two to keep each Dot60 within its 128-product bound.
kernel void b4_adjoint(device const F* shifted [[buffer(0)]],constant F* u [[buffer(1)]],
        device F* dst [[buffer(2)]],uint id [[thread_position_in_grid]]) {
    uint i=id%256;
    shifted+=id-i;
    F sum={};
    #pragma clang loop unroll(disable)
    for(uint part=0;part<64;part+=32) {
        Dot60 d[7];
        #pragma clang loop unroll(disable)
        for(uint j=part;j<part+32;j++) {
            uint s=(i+j)/64;
            F a=shifted[(s%4)*64+j],b=u[(i+j)%64];
            if(s==4) a=F{}-a;
            #pragma unroll
            for(uint k=0;k<4;k++)
                #pragma unroll
                for(uint l=0;l<4;l++) d[k+l].add(as_type<uint2>(a.v[k]),as_type<uint2>(b.v[l]));
        }
        #pragma unroll
        for(uint j=0;j<3;j++)
            d[j].add(as_type<uint2>(d[4+j].finish()),as_type<uint2>(155081206635847819ul));
        sum=sum+F{d[0].finish(),d[1].finish(),d[2].finish(),d[3].finish()};
    }
    dst[id]=sum;
}

struct W0Block { ulong first; F weight; };
struct W0Matrix { uint first,cols,count,batch; };
kernel void w0_matrix(device const ushort* codes [[buffer(0)]],device const F* basis [[buffer(1)]],
        device const W0Block* blocks [[buffer(2)]],constant W0Matrix& m [[buffer(3)]],
        device W0Pair* out [[buffer(4)]],uint2 pos [[thread_position_in_grid]]) {
    if(pos.x>=64*m.cols) return;
    uint first=pos.y*m.batch;
    SignedDot dot;
    for(uint j=first;j<min(m.count,first+m.batch);j++) {
        int d=w0_value(codes[64*uint(blocks[j].first)+pos.x]);
        if(d) dot.add(d,blocks[j].weight);
    }
    out[64*(m.first+pos.y*m.cols)+pos.x]=W0Pair{basis[pos.x],dot.finish()};
}
kernel void w0_scatter(device W0Pair* rings [[buffer(0)]],device const W0Pair* terms [[buffer(1)]],
        device const W0Block* blocks [[buffer(2)]],constant W0Matrix& m [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if(i>=m.cols*m.count) return;
    W0Block block=blocks[i/m.cols];
    uint j=uint(block.first)+i%m.cols;
    rings[j].a=rings[j].a+terms[m.first+i%m.cols].a*block.weight;
}

struct W0Projection { uint start,plane,first,n1,n2,n3; };
kernel void w0_z(device const ushort* codes [[buffer(0)]],constant W0Projection& s [[buffer(1)]],
        constant F* beta [[buffer(2)]],device F* values [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if(i>=s.plane*64) return;
    SignedDot dot;
    #pragma clang loop unroll_count(2)
    for(uint t=0;t<FOLD_TAU;t++) {
        int d=w0_value(codes[(s.start+t*s.plane)*64+i]);
        if(d) dot.add(d,beta[t]);
    }
    values[i]=dot.finish();
}

// Compress all outer tensor signs into the right factors before binding
// the coefficient bits. The 64 inner signs remain in the left factors.
kernel void w0_projection(constant W0Projection& s [[buffer(0)]],device const char* s1 [[buffer(1)]],
        device const char* s2 [[buffer(2)]],device const char* b3 [[buffer(3)]],
        device const F* eta [[buffer(4)]],device const F* values [[buffer(5)]],
        device W0Pair* terms [[buffer(6)]],uint i [[thread_position_in_grid]]) {
    uint k=i/64%BIN1_R, lo=i/(64*BIN1_R)*64+i%64;
    int sign=b3[k*s.n3+lo];
    F left=sign>0 ? eta[k]:sign<0 ? F{}-eta[k]:F{};
    F sum={};
    for(uint a=0;a<s.n1;a++) {
        int x=s1[k*s.n1+a];
        if(!x) continue;
        device const F* panel=values+a*s.n2*s.n3+lo;
        for(uint b=0;b<s.n2;b++) {
            int y=x*s2[k*s.n2+b];
            if(y) sum=y>0 ? sum+panel[b*s.n3]:sum-panel[b*s.n3];
        }
    }
    terms[64*s.first+i]=W0Pair{left,sum};
}
kernel void w0_complete(constant W0Projection& s [[buffer(0)]],device const char* s1 [[buffer(1)]],
        device const char* s2 [[buffer(2)]],constant F* beta [[buffer(3)]],
        device const W0Pair* terms [[buffer(4)]],device W0Pair* rings [[buffer(5)]],
        uint i [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint lo=i%(s.n3/64),r=i/(s.n3/64);
    F sum={};
    for(uint k=lane;k<BIN1_R;k+=32) {
        int sign=s1[k*s.n1+r/s.n2]*s2[k*s.n2+r%s.n2];
        if(sign) {
            F x=terms[s.first+lo*BIN1_R+k].a;
            sum=sign>0 ? sum+x:sum-x;
        }
    }
    sum=total(sum);
    if(lane<FOLD_TAU) {
        uint j=s.start+lane*s.plane+i;
        rings[j].a=rings[j].a+sum*beta[lane];
    }
}
