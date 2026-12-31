// Quartic extension over PM60. Use the same split-limb multiply as the
// frequency dot. Twist high convolution coefficients by T^4 = ZETA16.
struct F { ulong v[4]; };
struct Pair { F l,eq; };
struct Row { F l,w,eq; };
struct Layer {
    uint data, physical, rings, active, zero, pads, pitch;
    uint highWidth, tauOffset, tauWidth;
};
struct Round { uint stride, pairs; };

inline F operator+(F x,F y) {
    #pragma unroll
    for(uint j=0;j<4;j++) x.v[j]=pm_canon(x.v[j]+y.v[j]);
    return x;
}
inline F operator-(F x,F y) {
    #pragma unroll
    for(uint j=0;j<4;j++) x.v[j]=pm_canon(x.v[j]+PM-y.v[j]);
    return x;
}
inline F operator*(F x,F y) {
    Dot60 d[7];
    #pragma unroll
    for(uint i=0;i<4;i++) {
        #pragma unroll
        for(uint j=0;j<4;j++) d[i+j].add(as_type<uint2>(x.v[i]),as_type<uint2>(y.v[j]));
    }
    #pragma unroll
    for(uint j=0;j<3;j++)
        d[j].add(as_type<uint2>(d[4+j].finish()),as_type<uint2>(155081206635847819ul));
    return F{d[0].finish(),d[1].finish(),d[2].finish(),d[3].finish()};
}
inline F lerp4(F a,F b,F x) { return a+(b-a)*x; }
inline F eval(Row x,F a,F b) {
    F one={1,0,0,0};
    F p=x.w*(x.w-one), step=x.w+x.w+one;
    return x.l*x.w+x.eq*(p*(a*(p+step+step)+b));
}

// Sum 32 lanes without relying on 64-bit SIMD intrinsics. Even after
// carries the high 20-bit piece times 32 fits in a uint.
inline F total(F x) {
    #pragma unroll
    for(uint j=0;j<4;j++) {
        ulong v=x.v[j];
        uint3 pieces=simd_sum(uint3(uint(v)&0xfffff,uint(v>>20)&0xfffff,uint(v>>40)));
        ulong lo=pieces.x+(ulong(pieces.y)<<20)+(ulong(pieces.z&0xfffff)<<40);
        x.v[j]=pm_canon(lo+(pieces.z>>20)*399);
    }
    return x;
}

// Recover the resident 16-bit codes directly from eight signed planes.
// Distinguish the biased code of a logical zero from literal zero digits.
kernel void range_pack(device const char* digits [[buffer(0)]],device ushort* codes [[buffer(1)]],
        device uint* flags [[buffer(2)]],constant uint2& info [[buffer(3)]],
        uint r [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    bool live=false, bad=false;
    for(uint k=lane;k<64;k+=32) {
        uint i=r*64+k, id=0;
        #pragma unroll
        for(uint j=0;j<8;j++) {
            uint v=r<info.x ? uint(int(digits[8ul*i+j])+2):2;
            bad|=v>3;
            id|=v<<(2*j);
        }
        codes[i]=ushort(id);
        live|=id!=info.y;
    }
    uint flag=simd_any(bad) ? 2u:uint(simd_any(live));
    if(!lane) flags[r]=flag;
}

kernel void range_scale(constant Layer& s [[buffer(0)]],device F* hi [[buffer(1)]],
        device const F* factors [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    F scale=factors[0];
    if(!s.highWidth) {
        if(i<s.data) hi[i]=hi[i]*scale;
        return;
    }
    // Variables are least significant first. Padding can add a tau bit.
    device const F* h=factors+1;
    device const F* t=h+s.tauOffset;
    if(i<s.data) hi[i]=(h[i%s.highWidth]*h[s.highWidth+i/s.highWidth])*scale;
    hi[s.rings+i]=t[i%s.tauWidth]*t[s.tauWidth+i/s.tauWidth];
}

// Slots 0 and 1 stand for logical zeros and literal padding respectively.
// The two contributions remain separate until all coefficient bits bind.
kernel void range_missing(constant Layer& s [[buffer(0)]],device const F* hi [[buffer(1)]],
        device const uint* slots [[buffer(2)]],device F* partial [[buffer(3)]],
        uint2 pos [[thread_position_in_grid]],uint2 grid [[threads_per_grid]]) {
    F v={};
    for(uint i=pos.x;i<s.rings;i+=grid.x)
        if(slots[i]==pos.y/2 && (pos.y&1 || i<s.data))
            v=v+hi[(pos.y&1)*s.rings+i];
    v=total(v);
    if(!(pos.x%32)) partial[(pos.y*grid.x+pos.x)/32]=v;
}

kernel void range_reduce(device const F* partial [[buffer(0)]],device F* out [[buffer(1)]],
        constant uint& n [[buffer(2)]],uint2 pos [[thread_position_in_grid]]) {
    F v={};
    for(uint i=pos.x;i<n;i+=32) v=v+partial[pos.y*n+i];
    v=total(v);
    if(!pos.x) out[pos.y]=v;
}

inline uint code(constant Layer& s,device const ushort* codes,uint r,uint k) {
    return r<s.rings ? codes[r*64+k] : (r==s.rings ? s.zero:0xaaaa);
}
inline Pair weight(constant Layer& s,device const F* hi,device const F* low,
                   device const Pair* extra,uint r,uint k) {
    if(r>=s.rings) {
        Pair v=extra[r-s.rings];
        return Pair{v.l*low[k],v.eq*low[64+k]};
    }
    F l=r<s.data ? hi[r]*low[k]:(r<s.physical ? low[128+(r-s.data)*64+k]:F{});
    return Pair{l,hi[s.rings+r]*low[64+k]};
}

// Exact 96-bit counters. Carry propagation uses the old value returned
// by each atomic, so interleaving additions does not lose carries.
inline void accumulate(device atomic_uint* dst,ulong v) {
    uint a=uint(v);
    uint b=uint(v>>32)+(atomic_fetch_add_explicit(dst,a,memory_order_relaxed)>~a);
    if(atomic_fetch_add_explicit(dst+1,b,memory_order_relaxed)>~b)
        atomic_fetch_add_explicit(dst+2,1u,memory_order_relaxed);
}
inline uint bucket(uint id,uint shard) {
    uint near=(id+16)&0x3fff;
    return near<32 ? 65536+((id>>14)*32+near)*128+shard : id;
}
kernel void range_hist(constant Layer& s [[buffer(0)]],device const ushort* codes [[buffer(1)]],
        device const uint* indices [[buffer(2)]],device const F* hi [[buffer(3)]],
        device const F* low [[buffer(4)]],device const Pair* extra [[buffer(5)]],
        device atomic_uint* hist [[buffer(6)]],constant uint2& window [[buffer(7)]],
        uint i [[thread_position_in_grid]]) {
    // Each histogram window covers four grid windows of codes,
    // with 64 codes per source ring.
    uint slot=window.x/16+i/64,k=i%64;
    if(slot>=s.active) return;
    uint r=indices[slot];
    uint id=bucket(code(s,codes,r,k),slot%128);
    Pair p=weight(s,hi,low,extra,r,k);
    #pragma unroll
    for(uint j=0;j<4;j++) {
        accumulate(hist+24*id+3*j,p.l.v[j]);
        accumulate(hist+24*id+3*j+12,p.eq.v[j]);
    }
}

kernel void range_bins(device const uint* hist [[buffer(0)]],device ulong* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
    uint id=i/8,first=bucket(id,0);
    ulong sum=0;
    for(uint j=0;j<(first==id ? 1u:128u);j++) {
        uint p=24*(first+j)+3*(i%8);
        ulong x=hist[p]+(ulong(hist[p+1])<<32);
        ulong v=(x&((1ul<<60)-1))+(x>>60)*399+ulong(hist[p+2])*6384;
        sum=pm_canon(sum+pm_canon(v));
    }
    out[i]=sum;
}
kernel void range_quads(device const F* bins [[buffer(0)]],device F* quads [[buffer(1)]],
        uint i [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    F v={};
    uint id=i/2;
    for(uint j=lane;j<256;j+=32) {
        uint p=id<256 ? id+256*j:(id-256)*256+j;
        v=v+bins[2*p+i%2];
    }
    v=total(v);
    if(!lane) quads[i]=v;
}

kernel void range_third(device const Pair* bins [[buffer(0)]],device const F* params [[buffer(1)]],
        device F* partial [[buffer(2)]],uint2 pos [[thread_position_in_grid]]) {
    uint i=pos.x,t=pos.y;
    Pair p=bins[i];
    F v={};
    if(p.l.v[0] || p.l.v[1] || p.l.v[2] || p.l.v[3]
            || p.eq.v[0] || p.eq.v[1] || p.eq.v[2] || p.eq.v[3]) {
        device const F* f=params+256+3*t;
        F a=params[i&255],step=params[i>>8]-a;
        for(uint j=0;j<t;j++) a=a+step;
        v=eval(Row{p.l*f[0],a,p.eq},f[1],f[2]);
    }
    v=total(v);
    if(!(i%32)) partial[t*2048+i/32]=v;
}

// After the third plane challenge a code maps directly to one E4.
// Bind the factored low weights in place, including the linear pad bank.
kernel void range_low(constant Layer& s [[buffer(0)]],device const F* params [[buffer(1)]],
        device const F* fixed [[buffer(2)]],device F* low [[buffer(3)]],
        device F* lut [[buffer(4)]],constant Round& rnd [[buffer(5)]],
        uint i [[thread_position_in_grid]]) {
    uint step=rnd.stride;
    if(!step) {
        lut[i]=lerp4(params[i&255],params[i>>8],fixed[0]);
        if(i<64 || (i>=128 && i<(s.pads+2)*64)) low[i]=low[i]*fixed[1];
    } else if(i<(s.pads+2)*(32/step)) {
        uint k=i*2*step;
        low[k]=lerp4(low[k],low[k+step],fixed[4]);
    }
}

inline F digit(constant Layer& s,device const ushort* codes,device const F* lut,
               device const F* w,device const F* fixed,uint slot,uint r,uint k,uint step) {
    if(step==1) return lut[code(s,codes,r,k)];
    if(step*s.pitch>=64) return w[slot*s.pitch+(k*s.pitch)/64];
    // The preceding bind did not fit. Replay its subtree in coefficient
    // order, including the two synthetic slots handled by code().
    F a=lerp4(lut[code(s,codes,r,k)],lut[code(s,codes,r,k+1)],fixed[5]);
    if(step==2) return a;
    F b=lerp4(lut[code(s,codes,r,k+2)],lut[code(s,codes,r,k+3)],fixed[5]);
    return lerp4(a,b,fixed[6]);
}

// In coefficient rounds keep just W, with 8, 16 or 32 E4s per live ring.
// After restore, hi holds L and equality at their original ring offsets.
kernel void range_grid(constant Layer& s [[buffer(0)]],device const ushort* codes [[buffer(1)]],
        device const uint* indices [[buffer(2)]],device const F* hi [[buffer(3)]],
        device const F* low [[buffer(4)]],device const Pair* extra [[buffer(5)]],
        device const F* lut [[buffer(6)]],device const F* w [[buffer(7)]],
        device const F* ringW [[buffer(8)]],device const F* fixed [[buffer(9)]],
        constant Round& rnd [[buffer(10)]],device F* partial [[buffer(11)]],
        constant uint2& window [[buffer(12)]],
        uint id [[thread_position_in_grid]],uint n [[threads_per_grid]]) {
    F sums[6]={};
    uint step=rnd.stride;
    for(uint i=window.x+id;i<min(window.y,rnd.pairs);i+=n) {
        Row x,y;
        if(step<64) {
            uint slot=i/(32/step),k=(2*i*step)%64,r=indices[slot];
            Pair a=weight(s,hi,low,extra,r,k),b=weight(s,hi,low,extra,r,k+step);
            x=Row{a.l,digit(s,codes,lut,w,fixed,slot,r,k,step),a.eq};
            y=Row{b.l,digit(s,codes,lut,w,fixed,slot,r,k+step,step),b.eq};
        } else {
            uint j=i*2*(step/64),k=j+step/64;
            x=Row{hi[j],ringW[j],hi[s.rings+j]};
            y=Row{hi[k],ringW[k],hi[s.rings+k]};
        }
        // L*W, P=W(W-1) and Q=a(W+1)(W+2)+b are quadratic.
        // Advance all three by finite differences. Only eq*P*Q needs
        // two fresh extension products at each grid point.
        F one={1,0,0,0}, a=fixed[2], b=fixed[3];
        F dw=y.w-x.w, dl=y.l-x.l, de=y.eq-x.eq;
        F l=x.l*x.w, ld=y.l*y.w-l, ldd=dl*dw;
        ldd=ldd+ldd;
        F p=x.w*(x.w-one), pd=y.w*(y.w-one)-p, pdd=dw*dw;
        pdd=pdd+pdd;
        F v=x.w+x.w+one;
        F q=a*(p+v+v)+b, qd=a*(pd+dw+dw+dw+dw), qdd=a*pdd;
        #pragma clang loop unroll(disable)
        for(uint t=0;t<6;t++) {
            sums[t]=sums[t]+l+x.eq*(p*q);
            l=l+ld; ld=ld+ldd;
            p=p+pd; pd=pd+pdd;
            q=q+qd; qd=qd+qdd;
            x.eq=x.eq+de;
        }
    }
    for(uint t=0;t<6;t++) {
        F v=total(sums[t]);
        if(!(id%32)) {
            uint p=(t*n+id)/32;
            partial[p]=window.x ? partial[p]+v:v;
        }
    }
}

kernel void range_bind(constant Layer& s [[buffer(0)]],device const ushort* codes [[buffer(1)]],
        device const uint* indices [[buffer(2)]],device const F* lut [[buffer(3)]],
        device F* w [[buffer(4)]],device F* hi [[buffer(5)]],device F* ringW [[buffer(6)]],
        device const F* fixed [[buffer(7)]],constant Round& rnd [[buffer(8)]],
        constant uint2& window [[buffer(9)]],uint tid [[thread_position_in_grid]]) {
    uint i=window.x+tid;
    if(i>=rnd.pairs) return;
    uint step=rnd.stride;
    F x=fixed[4];
    if(step<64) {
        uint slot=i/(32/step),k=(2*i*step)%64,r=indices[slot];
        F a=digit(s,codes,lut,w,fixed,slot,r,k,step),b=digit(s,codes,lut,w,fixed,slot,r,k+step,step);
        w[slot*s.pitch+(k*s.pitch)/64]=lerp4(a,b,x);
    } else {
        uint j=i*2*(step/64),k=j+step/64;
        hi[j]=lerp4(hi[j],hi[k],x);
        ringW[j]=lerp4(ringW[j],ringW[k],x);
        hi[s.rings+j]=lerp4(hi[s.rings+j],hi[s.rings+k],x);
    }
}

kernel void range_restore(constant Layer& s [[buffer(0)]],device const uint* slots [[buffer(1)]],
        device F* hi [[buffer(2)]],device const F* low [[buffer(3)]],
        device const F* w [[buffer(4)]],device F* ringW [[buffer(5)]],
        uint i [[thread_position_in_grid]]) {
    if(i>=s.rings) return;
    hi[i]=i<s.data ? hi[i]*low[0]:(i<s.physical ? low[128+64*(i-s.data)]:F{});
    hi[s.rings+i]=hi[s.rings+i]*low[64];
    ringW[i]=w[slots[i]*s.pitch];
}
