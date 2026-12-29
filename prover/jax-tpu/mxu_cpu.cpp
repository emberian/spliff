// SPDX-License-Identifier: AGPL-3.0-or-later
// Exact contractions on contiguous NumPy buffers. No proof parsing or challenge
// scheduling here. The Python protocol owns those in both implementations.
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>
#include <openssl/evp.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

using U = uint64_t;
using I = int64_t;
using Wide = __uint128_t;
using Signed = __int128_t;
constexpr U p = (U(1) << 61) - 1;
constexpr int D = 32;
inline U reduce(U v) {
    U r = (v & p) + (v >> 61);
    return r >= p ? r-p : r;
}
inline U red(Wide v) {
    return reduce((U(v)&p) + (U(v>>61)&p) + U(v>>122));
}
inline U signred(Signed v) {
    // Arithmetic shifts retain the sign of the high limb.
    return reduce((U(v)&p) + (U(v>>61)&p) + p + I(v>>122));
}
struct F {
    U x,y,z;
    F operator+(F b) const { return {reduce(x+b.x),reduce(y+b.y),reduce(z+b.z)}; }
    F operator-(F b) const { return {reduce(x+p-b.x),reduce(y+p-b.y),reduce(z+p-b.z)}; }
    F operator*(F b) const {
        Wide a=x,c=y,d=z;
        return {red(a*b.x+5*(c*b.z+d*b.y)), red(a*b.y+c*b.x+5*d*b.z), red(a*b.z+c*b.y+d*b.x)};
    }
    F scale(I k) const {
        return {signred(Signed(k)*x),signred(Signed(k)*y),signred(Signed(k)*z)};
    }
};
struct Acc {
    Signed x,y,z;
    void add(F a,I k) {
        x+=Signed(k)*a.x; y+=Signed(k)*a.y; z+=Signed(k)*a.z;
    }
    F result() const { return {signred(x),signred(y),signred(z)}; }
};
template<class Fn> void parallel(int n,Fn f) {
    constexpr int workers=6;
    if(n<64) { f(0,n); return; }
#ifdef __APPLE__
    // Share the system worker pool with other short CPU contractions.
    // The calling thread also processes work, including under contention.
    struct Job { int count; Fn* fn; } job{n, &f};
    dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &job, [](void* ptr,size_t i) {
        Job& j=*static_cast<Job*>(ptr);
        (*j.fn)(i*j.count/workers,(i+1)*j.count/workers);
    });
#else
    std::array<std::thread,workers-1> th;
    for(int i=1;i<workers;i++) th[i-1]=std::thread(f,i*n/workers,(i+1)*n/workers);
    f(0,n/workers);
    for(auto& t:th) t.join();
#endif
}
extern "C" void eq(int bits,const F* point,F* out) {
    out[0]={1,0,0};
    for(int j=0;j<bits;j++) {
        int n=1<<j;
        for(int i=0;i<n;i++){
            out[n+i]=out[i]*point[j];
            out[i]=out[i]-out[n+i];
        }
    }
}
// Four cubic products before reduction. The largest accumulator
// is below 4 * 11 * p^2 < 2^128, including the non-residue factor.
struct Products {
    Wide x=0,y=0,z=0;
    void add(F a,F b) {
        Wide u=a.x,v=a.y,w=a.z;
        x+=u*b.x+5*(v*b.z+w*b.y);
        y+=u*b.y+v*b.x+5*w*b.z;
        z+=u*b.z+v*b.y+w*b.x;
    }
    F result() const {return {red(x),red(y),red(z)};}
};
static F inner(int n,const F* a,const F* b) {
    F sum{};
    int i=0;
    for(;i+4<=n;i+=4) {
        Products s;
        for(int j=0;j<4;j++) s.add(a[i+j],b[i+j]);
        sum=sum+s.result();
    }
    for(;i<n;i++) sum=sum+a[i]*b[i];
    return sum;
}
extern "C" void dot(int n,const F* a,const F* b,F* out) {
    *out=inner(n,a,b);
}
extern "C" void mle_eval(int bits,const F* vec,const F* point,F* out) {
    // Two small equality tables suffice even for a large padded wire vector.
    int lo=bits/2,hi=bits-lo;
    std::vector<F> left(1<<lo),right(1<<hi);
    eq(lo,point,left.data());
    eq(hi,point+lo,right.data());
    F sum{};
    for(int i=0;i<(1<<hi);i++)
        sum=sum+right[i]*inner(1<<lo,vec+(i<<lo),left.data());
    *out=sum;
}
// Products of at most 32 full residues fit in signed 128 bits.
extern "C" void idot(int rows,int n,int cols,const I* a,const F* b,F* out) {
    for(int i=0;i<rows;i++) for(int j=0;j<cols;j++) {
        F sum{};
        for(int k=0;k<n;k+=8) {
            Acc s{};
            for(int l=k;l<std::min(k+8,n);l++) s.add(b[l*cols+j],a[i*n+l]);
            sum=sum+s.result();
        }
        out[i*cols+j]=sum;
    }
}
// Edges in reverse topological order. Source slot zero is the affine unit.
extern "C" void pull(int n,const int32_t* edges,F* adj) {
    for(int i=0;i<n;i++,edges+=3) {
        F a=adj[edges[0]], &b=adj[edges[1]];
        switch(edges[2]) {
            case  1: b=b+a; break;
            case -1: b=b-a; break;
            case -2: b=b-(a+a); break;
            default: b=b+a.scale(edges[2]);
        }
    }
}
extern "C" void io(int lanes,int k,const uint8_t* records,const F* pw,
                   const F* el,const F* orig,F* out) {
    F lut[32][256]{};
    for(int i=0;i<32;i++) for(int v=1;v<256;v++)
        lut[i][v]=lut[i][v&(v-1)]+pw[8*i+__builtin_ctz(v)];
    std::vector<F> partial(lanes);
    parallel(lanes,[&](int start,int end){
        for(int l=start;l<end;l++) {
            F total{};
            for(int j=0;j<k;j++) {
                const auto* rec=records+32*(k*l+j);
                F val{};
                for(int i=0;i<32;i+=8) {
                    U x=0,y=0,z=0;
                    for(int a=i;a<i+8;a++) {
                        F v=lut[a][rec[a]];
                        x+=v.x; y+=v.y; z+=v.z;
                    }
                    val=val+F{reduce(x),reduce(y),reduce(z)};
                }
                total=total+val*orig[j];
            }
            partial[l]=total*el[l];
        }
    });
    F sum{};
    for(auto v:partial) sum=sum+v;
    *out=sum;
}
// Contract the position axis first, then one small negacyclic convolution.
// For a key each rank has a different polynomial. For a ring challenge the
// polynomial is shared, so first collapse the rank weights against er.
static F convolution(const F* a,const F* b,const F* v) {
    F sum{};
    for(int j=0;j<D;j++) {
        F t{};
        for(int i=0;i<=j;i++) t=t+a[j-i]*b[i];
        for(int i=j+1;i<D;i++) t=t-a[D+j-i]*b[i];
        sum=sum+t*v[j];
    }
    return sum;
}
extern "C" void ring(int n,int rank_bits,int col_bits,const I* c,const F* point,
                     const F* v,F* out) {
    int rank=1<<rank_bits;
    F a[D]{}, w[D]{}, ek[D];
    std::vector<F> er(rank),ej(1<<col_bits);
    eq(5,point,ek);
    eq(rank_bits,point+5,er.data());
    eq(col_bits,point+5+rank_bits,ej.data());
    idot(D,n,1,c,ej.data(),a); // transposed challenges
    for(int r=0;r<rank;r++) for(int i=0;i<D;i++) w[i]=w[i]+er[r]*v[r*D+i];
    *out=convolution(a,ek,w);
}
extern "C" void key_eval(int bits,const U* key,const F* point,const F* w,F* out) {
    int n=1<<bits;
    std::vector<F> ep(n);
    F total{},ek[D],a[4][D]{};
    eq(5,point,ek);
    eq(bits,point+5,ep.data());
    // Tile the coefficient axis so each 128-bit partial stays in a
    // register across position blocks. Each tile has one writer.
    for(int r=0;r<4;r++) {
        for(int k=0;k<D;k+=4) {
            for(int j=0;j<n;j+=32) {
                Acc s[4]{};
                for(int l=j;l<std::min(j+32,n);l++) {
                    const U* v=key+(r*n+l)*D+k;
                    for(int i=0;i<4;i++) s[i].add(ep[l],v[i]);
                }
                for(int i=0;i<4;i++) a[r][k+i]=a[r][k+i]+s[i].result();
            }
        }
        total=total+convolution(a[r],ek,w+r*D);
    }
    *out=total;
}
// Terminal z is int32, so even 8192 terms need at most 106 bits.
extern "C" void image(int n,const U* key,const I* z,U* out) {
    for(int r=0;r<4;r++){
        Signed s[2*D]{};
        for(int l=0;l<n;l++) for(int i=0;i<D;i++) {
            Signed a=z[l*D+i];
            for(int j=0;j<D;j++) s[i+j]+=a*key[(r*n+l)*D+j];
        }
        for(int j=0;j<D;j++) out[r*D+j]=signred(s[j]-s[D+j]);
    }
}
extern "C" int shake(int len,const uint8_t* msg,int n,uint8_t* buf) {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    return ctx && EVP_DigestInit_ex(ctx.get(),EVP_shake256(),nullptr)==1 &&
        EVP_DigestUpdate(ctx.get(),msg,len)==1 && EVP_DigestFinalXOF(ctx.get(),buf,n)==1;
}
// Split eq(row) at 64 bits. Eight preweighted byte lookups add without
// overflow. No dense ternary matrix or field product per bit is needed.
extern "C" void projection(int blocks,const uint8_t* planes,const F* low,
                           const F* high,const F* wj,F* out) {
    F lut[8][256]{}, rows[256]{};
    for(int i=0;i<8;i++) for(int v=1;v<256;v++)
        lut[i][v]=lut[i][v&(v-1)]+low[i*8+__builtin_ctz(v)];
    parallel(256,[&](int start,int end){
        for(int r=start;r<end;r++) {
            const auto* a=planes+r*blocks*8;
            const auto* b=a+256*blocks*8;
            F sum{};
            for(int j=0;j<blocks;j++,a+=8,b+=8) {
                U ax=0,ay=0,az=0,bx=0,by=0,bz=0;
                for(int i=0;i<8;i++){
                    F u=lut[i][a[i]], v=lut[i][b[i]];
                    ax+=u.x; ay+=u.y; az+=u.z;
                    bx+=v.x; by+=v.y; bz+=v.z;
                }
                F u{reduce(ax),reduce(ay),reduce(az)}, v{reduce(bx),reduce(by),reduce(bz)};
                sum=sum+(u-v)*high[j];
            }
            rows[r]=sum;
        }
    });
    dot(256,rows,wj,out);
}
// For each public polynomial a, evaluate the transpose of its negacyclic
// multiplication matrix on (1,r,...,r^(n-1)). A shift wraps with a minus sign.
extern "C" void geometric(int rows,int n,const I* a,const F* powers,F* out) {
    F r=powers[1], wrap=powers[n]+F{1,0,0};
    parallel(rows,[&](int start,int end) {
        for(int j=start;j<end;j++) {
            const I* row=a+j*n;
            Acc s{};
            for(int i=0;i<n;i++) s.add(powers[i],row[i]);
            F c=s.result();
            for(int i=0;i<n;i++) {
                out[j*n+i]=c;
                c=r*c-wrap.scale(row[n-i-1]);
            }
        }
    });
}
