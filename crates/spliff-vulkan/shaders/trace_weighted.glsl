// One invocation emits an entire column. The only SSBO accesses are the
// transposed public/hint words and one store per completed 32 witness bits.
#include "trace.glsl"
layout(local_size_x=32) in;
layout(std430,binding=0) buffer Arena { uint arena[]; };
struct Writer { uint pos, pending, shift; };

void word(inout Writer w,uint x) {
    arena[w.pos++]=w.pending|(x<<w.shift);
    w.pending=w.shift==0 ? 0 : x>>((32-w.shift)&31);
}
// Short fields have zero high bits and are strictly narrower than a word.
void bits(inout Writer w,uint x,uint n) {
    w.pending|=x<<w.shift;
    w.shift+=n;
    if(w.shift>=32) {
        arena[w.pos++]=w.pending;
        w.shift-=32;
        w.pending=x>>(n-w.shift);
    }
}
uint ror(uint x,uint k) { return (x>>k)|(x<<(32-k)); }

// Track the small overflow digit without requiring shaderInt64.
void plus(inout uvec2 x,uint value) {
    uint carry;
    x.x=uaddCarry(x.x,value,carry);
    x.y+=carry;
}

uvec4 read4(inout Writer w,uint base,uint pitch,uint i) {
    uvec4 v=uvec4(arena[base+i*pitch],arena[base+(i+1)*pitch],
                  arena[base+(i+2)*pitch],arena[base+(i+3)*pitch]);
    word(w,v.x); word(w,v.y); word(w,v.z); word(w,v.w);
    return v;
}
void render(inout Writer w,uvec4 h0,uvec4 h1,uvec4 m0,uvec4 m1,uvec4 m2,uvec4 m3);

void main() {
    uint panel=gl_WorkGroupID.y,col=gl_GlobalInvocationID.x;
    uint stride=columnWords(), pitch=p.columns*p.pack;
    uint start=p.packedW+(panel*p.columns+col)*stride;
    Writer w=Writer(start,0,0);
    for(uint j=0;j<p.pack;j++) {
        uint row=col*p.pack+j;
        if(panel*p.columns*p.pack+row>=p.count) break;
        uint base=p.planes+panel*p.hintWords+row;
        bits(w,2,2);
        for(uint i=0;i<8;i++) word(w,arena[base+pitch*i]);
        uvec4 h0=read4(w,base,pitch,8);
        uvec4 h1=read4(w,base,pitch,12);
        uvec4 m0=read4(w,base,pitch,16);
        uvec4 m1=read4(w,base,pitch,20);
        uvec4 m2=read4(w,base,pitch,24);
        uvec4 m3=read4(w,base,pitch,28);
        // Reused scratch wires are cleared before the final projection.
        arena[w.pos++]=w.pending;
        w.pending=0;
        for(uint i=1;i<SCRATCH_WORDS;i++) arena[w.pos++]=0;
        bits(w,0,SCRATCH_TAIL);
        render(w,h0,h1,m0,m1,m2,m3);
    }
    if(w.shift!=0) arena[w.pos++]=w.pending;
    while(w.pos<start+stride) arena[w.pos++]=0;
}
