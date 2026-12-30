// Logarithmic derivative tree. A node stores numerator and denominator
// separately. Only the host draws challenges or interpolates messages.
namespace range_tree {
struct F { L c[4]; };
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

// A null source denotes the implicit layer of signed digits.
D Node get(const Node *src,const short *digits,const int *counts,U start,F pole,U i) {
    return src ? src[i] : leaf(digits,counts,start,pole,i);
}
extern "C" __global__ void range_parents(const Node *src,Node *dst,U n,
        const short *digits,const int *counts,U start,F pole) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Node a=get(src,digits,counts,start,pole,2*i);
    Node b=get(src,digits,counts,start,pole,2*i+1);
    if (!src && 2*i-start>=32768) {
        dst[i]={plus4(a.d,b.d),times4(a.d,b.d)};
    } else dst[i]=join(a,b);
}
extern "C" __global__ void range_bind(const Node *src,Node *dst,U n,
        const short *digits,const int *counts,U start,F pole,F x) {
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    U j=2*(i&~1u)+(i&1);
    Node a=get(src,digits,counts,start,pole,j);
    Node b=get(src,digits,counts,start,pole,j+2);
    Node d=diff(b,a);
    if (src || j-start<32768) a.n=plus4(a.n,times4(x,d.n));
    a.d=plus4(a.d,times4(x,d.d));
    dst[i]=a;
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
D void reduce_pair(Node sum,Node *out) {
    __shared__ Node part[8];
    U tid=threadIdx.x,lane=tid&31;
    Node v={warp_sum(sum.n),warp_sum(sum.d)};
    if (!lane) part[tid/32]=v;
    __syncthreads();
    if (tid<32) {
        Node row={};
        if (tid<blockDim.x/32) row=part[tid];
        Node total={warp_sum(row.n),warp_sum(row.d)};
        if (!tid) out[blockIdx.x]=total;
    }
}
extern "C" __global__ void range_quadratic(const Node *src,Node *out,U n,
        const short *digits,const int *counts,U start,F pole,F m,U swap,
        const F *eq,U low) {
    Node sums={};
    for (U i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
        U j=4*i+2*swap;
        Node a=get(src,digits,counts,start,pole,j);
        Node b=get(src,digits,counts,start,pole,j+1);
        Node c=get(src,digits,counts,start,pole,j^2);
        Node d=get(src,digits,counts,start,pole,(j^2)+1);
        F w=times4(eq[i&(low-1)],eq[low+i/low]);
        F end,lead;
        if (!src && 4*i-start>=32768) {
            end=plus4(plus4(a.d,b.d),times4(m,times4(a.d,b.d)));
            lead=times4(m,times4(minus4(c.d,a.d),minus4(d.d,b.d)));
        } else {
            end=product(a,b,m);
            lead=product(diff(c,a),diff(d,b),m);
        }
        sums=add(sums,{times4(end,w),times4(lead,w)});
    }
    reduce_pair(sums,out);
}
extern "C" __global__ void range_sum(const Node *src,Node *dst,U n) {
    Node sum={};
    for (U i=threadIdx.x;i<n;i+=blockDim.x) sum=add(sum,src[i]);
    reduce_pair(sum,dst);
}
} // namespace range_tree
