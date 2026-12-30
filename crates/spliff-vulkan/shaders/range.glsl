#extension GL_ARB_gpu_shader_int64 : require
#include "field.glsl"
#define F u64vec4
const F ZERO=F(0ul), ONE=F(1ul,0ul,0ul,0ul);
F add4(F a,F b) { return min(a+b,a+b-P); }
F sub4(F a,F b) { return min(a-b,a-b+P); }
// Convolution in F[T]/(T^4-ZETA), with one reduction per coefficient.
F mul4(F a,F b) {
    Wide h0=Wide(0ul,0ul),h1=h0,h2=h0,h3=h0;
    mac(h0,a.y,b.w); mac(h0,a.z,b.z); mac(h0,a.w,b.y);
    mac(h1,a.z,b.w); mac(h1,a.w,b.z);
    mac(h2,a.w,b.w);
    F v=F(finish60(h0),finish60(h1),finish60(h2),0ul);
    h0=Wide(0ul,0ul); h1=h0; h2=h0;
    mac(h0,v.x,ZETA); mac(h1,v.y,ZETA); mac(h2,v.z,ZETA);
    mac(h0,a.x,b.x);
    mac(h1,a.x,b.y); mac(h1,a.y,b.x);
    mac(h2,a.x,b.z); mac(h2,a.y,b.y); mac(h2,a.z,b.x);
    mac(h3,a.x,b.w); mac(h3,a.y,b.z); mac(h3,a.z,b.y); mac(h3,a.w,b.x);
    return F(finish60(h0),finish60(h1),finish60(h2),finish60(h3));
}
F small4(F a,int64_t x) {
    F result;
    for(int i=0;i<4;i++) result[i]=mul60(a[i],uint64_t(abs(x)));
    return x<0?sub4(ZERO,result):result;
}
struct Node { F n,d; };
Node plusNode(Node a,Node b) { return Node(add4(a.n,b.n),add4(a.d,b.d)); }
Node diff(Node a,Node b) { return Node(sub4(a.n,b.n),sub4(a.d,b.d)); }
Node joinNodes(Node a,Node b) {
    return Node(add4(mul4(a.n,b.d),mul4(a.d,b.n)),mul4(a.d,b.d));
}
layout(local_size_x=128) in;
layout(std430,binding=0) buffer Data { F f[]; };
layout(std430,binding=1) buffer Bank0 { Node b0[]; };
layout(std430,binding=2) buffer Bank1 { Node b1[]; };
layout(std430,binding=3) buffer Bank2 { Node b2[]; };
layout(std430,binding=4) buffer Bank3 { Node b3[]; };
layout(std430,binding=5) readonly buffer Leaves { uint data[]; };
layout(push_constant) uniform Params {
    uint bank,src,dst,count,start,hist,step,low,swapEnds,blocks;
} p;
int digit(uint i) { return bitfieldExtract(int(data[i/2]),int(i&1)*16,16); }
Node getNode(uint i) {
    if(p.src==0) {
        uint j=i-p.start;
        int d=j<p.hist ? int(j)-int(p.hist/2) : digit(i);
        int n=j<p.hist ? -int(data[2*p.bank+j]):1;
        F den=f[0];
        den.x=add60(den.x,signed60(d));
        return Node(F(signed60(n),0ul,0ul,0ul),den);
    }
    i+=p.src;
    if(i<p.bank) return b0[i];
    if(i<2*p.bank) return b1[i-p.bank];
    if(i<3*p.bank) return b2[i-2*p.bank];
    return b3[i-3*p.bank];
}
void putNode(uint i,Node v) {
    i+=p.dst;
    if(i<p.bank) b0[i]=v;
    else if(i<2*p.bank) b1[i-p.bank]=v;
    else if(i<3*p.bank) b2[i-2*p.bank]=v;
    else b3[i-3*p.bank]=v;
}
bool ordinary(uint i) {
    return p.step!=0 && ((i+4)*p.step<=p.start || i*p.step>=p.start+p.hist);
}
uint globalIndex() {
    return gl_GlobalInvocationID.x+gl_WorkGroupID.y*(128*gl_NumWorkGroups.x);
}
