// Logarithmic derivative tree. A node stores numerator and denominator
// separately. Only the host draws challenges or interpolates messages.
namespace range_tree {
struct __align__(16) F { L c[4]; };
struct Node { F n, d; };
static_assert(sizeof(Node)==64, "range node layout");

D F plus4(F a,F b) {
#pragma unroll
    for (int j=0;j<4;++j) a.c[j]=add60(a.c[j],b.c[j]);
    return a;
}
D F minus4(F a,F b) {
#pragma unroll
    for (int j=0;j<4;++j) {
        L x=a.c[j],y=b.c[j];
        a.c[j]=x-y+(x<y ? MOD:0);
    }
    return a;
}

// Each convolution coefficient sums at most four products below 2^120.
// Fold at 64 bits, preserving the carry of both the multiply and add.
struct Wide {
    L lo,hi;
    D void mac(L a,L b) {
        L p=a*b;
        lo+=p;
        hi+=__umul64hi(a,b)+(lo<p);
    }
    D L reduce() const {
        L v=lo+6384*hi, carry=__umul64hi(hi,6384ull)+(v<lo);
        return splf_reduce((v&((1ull<<60)-1))+((v>>60)+(carry<<4))*399);
    }
};
D F times4(F a,F b) {
    F out;
#pragma unroll
    for (int j=0;j<4;++j) {
        Wide v={};
#pragma unroll
        for (int i=j+1;i<4;++i) v.mac(a.c[i],b.c[4+j-i]);
        if (j<3) {
            L high=v.reduce();
            v={};
            v.mac(high,155081206635847819ull); // T^4 = ZETA16
        }
#pragma unroll
        for (int i=0;i<=j;++i) v.mac(a.c[i],b.c[j-i]);
        out.c[j]=v.reduce();
    }
    return out;
}
// Up to two differences of signed 16-bit digits give |s| < 2^32.
// The high part above bit 60 times 399 is still below MOD.
D F small(F x,long long s) {
    L magnitude=s<0 ? -s:s;
#pragma unroll
    for (int j=0;j<4;++j) {
        L a=x.c[j],lo=a*magnitude,hi=__umul64hi(a,magnitude);
        L v=add60(lo&((1ull<<60)-1),((hi<<4)|(lo>>60))*399);
        x.c[j]=s<0 && v ? MOD-v:v;
    }
    return x;
}
// Four nodes cover a contiguous set of leaves. Only groups intersecting
// the public multiplicity interval can have non-unit numerators.
D bool ordinary(U i,U step,U start) {
    return step && ((i+4)*step<=start || i*step>=start+32768);
}
D Node leaf(const short *digits,const int *counts,U start,F pole,U i) {
    U j=i-start;
    int digit=j<32768 ? int(j)-16384 : int(digits[i]);
    int num=j<32768 ? -counts[j]:1;
    pole.c[0]=add60(pole.c[0],digit<0 ? MOD+digit:L(digit));
    return { { {num<0 ? MOD+num:L(num),0,0,0} },pole };
}
D Node join(Node a,Node b) {
    return {plus4(times4(a.n,b.d),times4(a.d,b.n)),times4(a.d,b.d)};
}
D F product(Node a,Node b,F m) {
    return plus4(times4(a.n,b.d),times4(a.d,plus4(b.n,times4(m,b.d))));
}
D Node diff(Node a,Node b) {
    return {minus4(a.n,b.n),minus4(a.d,b.d)};
}
D Node add(Node a,Node b) {
    return {plus4(a.n,b.n),plus4(a.d,b.d)};
}

// The public table is aligned to 32768 leaves. A group of eight
// therefore lies entirely inside or entirely outside it.
struct Digits {
    const short *data;
    const int *counts;
    U start;
    F pole, square;
    D Node pair(U i) const {
        if (i-start<32768)
            return join(leaf(data,counts,start,pole,i),leaf(data,counts,start,pole,i+1));
        int a=data[i],b=data[i+1];
        F num=plus4(pole,pole), den=plus4(square,small(pole,a+b));
        num.c[0]=add60(num.c[0],a+b<0 ? MOD+(a+b):L(a+b));
        den.c[0]=add60(den.c[0],a*b<0 ? MOD+a*b:L(a*b));
        return {num,den};
    }
    D Node four(U i) const { return join(pair(i),pair(i+2)); }
};
extern "C" __global__ void range_parents(const Node *src,Node *dst,U n,
        const short *digits,const int *counts,U start,F pole,F square) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (src) dst[i]=join(src[2*i],src[2*i+1]);
    else {
        Digits in={digits,counts,start,pole,square};
        dst[i]=join(in.four(8*i),in.four(8*i+4));
    }
}

D Node interpolate(Node a,Node b,F x) {
    Node d=diff(b,a);
    return {plus4(a.n,times4(x,d.n)),plus4(a.d,times4(x,d.d))};
}
// The parameter is the first challenge for leaves, pole squared otherwise.
struct Layer {
    const Node *src;
    Digits in;
    U step, width;
    D F denominator(U i) const {
        if (src) return src[i].d;
        U j=2*(i&~1u)+(i&1);
        int a=in.data[j],b=in.data[j+2];
        F d=plus4(in.pole,small(in.square,b-a));
        d.c[0]=add60(d.c[0],a<0 ? MOD+a:L(a));
        return d;
    }
    D Node get(U i) const {
        if (src) return src[i];
        if (!step) return width==2 ? in.pair(2*i):in.four(4*i);
        if (step==1) return leaf(in.data,in.counts,in.start,in.pole,i);
        U j=2*(i&~1u)+(i&1);
        return interpolate(leaf(in.data,in.counts,in.start,in.pole,j),
                           leaf(in.data,in.counts,in.start,in.pole,j+2),in.square);
    }
};
extern "C" __global__ void range_bind(const Node *src,Node *dst,U n,
        const short *digits,const int *counts,U start,F pole,F x,U step,F param,U base,U width) {
    U i=base+blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    U j=2*(i&~1u)+(i&1);
    Layer layer={src,{digits,counts,start,pole,param},step,width};
    if (ordinary(j&~3u,step,start)) {
        F a=layer.denominator(j),b=layer.denominator(j+2);
        dst[i]={{{1,0,0,0}},plus4(a,times4(x,minus4(b,a)))};
    } else {
        dst[i]=interpolate(layer.get(j),layer.get(j+2),x);
    }
}

D F warp_sum(F a) {
#pragma unroll
    for (int d=16;d;d/=2) {
#pragma unroll
        for (int j=0;j<4;++j)
            a.c[j]=add60(a.c[j],__shfl_down_sync(FULL,a.c[j],d));
    }
    return a;
}
D void reduce_pair(Node sum,Node *out,const F *factor=nullptr) {
    __shared__ Node part[8];
    U tid=threadIdx.x,lane=tid&31;
    Node v={warp_sum(sum.n),warp_sum(sum.d)};
    if (!lane) part[tid/32]=v;
    __syncthreads();
    if (tid<32) {
        Node row={};
        if (tid<blockDim.x/32) row=part[tid];
        Node total={warp_sum(row.n),warp_sum(row.d)};
        if (!tid) {
            if (factor) total={times4(total.n,*factor),times4(total.d,*factor)};
            out[blockIdx.x]=total;
        }
    }
}
extern "C" __global__ void range_quadratic(const Node *src,Node *out,U n,
        const short *digits,const int *counts,U start,F pole,F m,U swap,
        const F *eq,U low,U step,F constant,F slope,F param,U width) {
    Layer layer={src,{digits,counts,start,pole,param},step,width};
    Node sums={};
    // Factor the high equality coordinate out of the entire block.
    // Consecutive blocks partition the low coordinates of one row.
    U high=n/low, blocks=gridDim.x/high;
    U row=blockIdx.x/blocks;
    for (U col=(blockIdx.x%blocks)*blockDim.x+threadIdx.x;col<low;col+=blockDim.x*blocks) {
        U i=row*low+col, j=4*i+2*swap;
        F w=eq[col];
        F end,lead;
        if (ordinary(4*i,step,start)) {
            if (step==1) {
                // 2r + a+b + m(r+a)(r+b). The leading coefficient
                // depends only on the product of two scalar differences.
                int a=digits[j], b=digits[j+1], c=digits[j^2], d=digits[(j^2)+1];
                end=plus4(constant,plus4(small(slope,a+b),small(m,a*b)));
                lead=small(m,(long long)(c-a)*(d-b));
            } else {
                F a=layer.denominator(j),b=layer.denominator(j+1);
                F c=layer.denominator(j^2),d=layer.denominator((j^2)+1);
                end=plus4(plus4(a,b),times4(m,times4(a,b)));
                lead=times4(m,times4(minus4(c,a),minus4(d,b)));
            }
        } else {
            Node a=layer.get(j);
            Node b=layer.get(j+1);
            Node c=layer.get(j^2);
            Node d=layer.get((j^2)+1);
            end=product(a,b,m);
            lead=product(diff(c,a),diff(d,b),m);
        }
        sums=add(sums,{times4(end,w),times4(lead,w)});
    }
    reduce_pair(sums,out,eq+low+row);
}
extern "C" __global__ void range_sum(const Node *src,Node *dst,U n) {
    Node sum={};
    for (U i=threadIdx.x;i<n;i+=blockDim.x) sum=add(sum,src[i]);
    reduce_pair(sum,dst);
}
} // namespace range_tree
