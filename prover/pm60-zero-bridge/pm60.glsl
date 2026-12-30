#version 460
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x=64) in;
layout(binding=0, std430) readonly buffer Inputs { uvec2 w[]; };
layout(binding=1, std430) readonly buffer Key { int key[]; };
layout(binding=2, std430) writeonly buffer Result { int outData[]; };
layout(push_constant) uniform Shape { uint width; uint gram; } pc;

#ifdef COMMIT
// The key uses signed balanced bytes. A subgroup reads the same key
// word across adjacent columns. The four shifts share the same key.
uint expand4(uint y){return ((y&15)*0x00204081u)&0x01010101u;}
void main(){
    uint col=gl_WorkGroupID.x*64+gl_LocalInvocationID.x;
    uint d=gl_WorkGroupID.y*4,rank=gl_WorkGroupID.z;
    int acc[4][8];
    [[unroll]] for(int i=0;i<4;i++)
        [[unroll]] for(int j=0;j<8;j++)acc[i][j]=0;
    [[dont_unroll]] for(uint r=0;r<1024;r++){
        uvec2 pair=w[r*256+col];
        uint64_t rev=packUint2x32(bitfieldReverse(pair.yx));
        uint64_t x=(rev<<(d+1))|(rev>>(63-d));
        uint64_t neg=(~uint64_t(1))<<d;
        [[unroll]] for(int t=0;t<16;t++){
            int a[4];
            [[unroll]] for(int i=0;i<4;i++){
                uint b=expand4(uint(((x<<i)|(x>>((64-i)&63)))>>(4*t)));
                uint m=expand4(uint((neg<<i)>>(4*t)));
                a[i]=int(b|((b&m)*254));
            }
            [[unroll]] for(int j=0;j<8;j++){
                int k=key[((rank*1024+r)*8+j)*16+t];
                [[unroll]] for(int i=0;i<4;i++)acc[i][j]+=dotPacked4x8EXT(a[i],k);
            }
        }
    }
    [[unroll]] for(int i=0;i<4;i++)
        [[unroll]] for(int j=0;j<8;j++)outData[(((col*20+rank)*64+d+i)*8+j)]=acc[i][j];
}
#else
void main(){
    uint row=gl_WorkGroupID.x*16+gl_LocalInvocationID.x/4;
    uint col=gl_WorkGroupID.y*16+4*(gl_LocalInvocationID.x%4);
    ivec4 a=ivec4(0);
    for(uint j=0;j<1024;j++){
        uvec2 x=w[row*1024+j];
        [[unroll]] for(uint i=0;i<4;i++){
            uint k=(col+i)*1024+j;
            uvec2 y=pc.gram!=0?w[k]:uvec2(key[2621440+2*k],key[2621440+2*k+1]);
            ivec2 z=bitCount(x&y);a[i]+=z.x+z.y;
        }
    }
    for(uint i=0;i<4;i++)outData[row*pc.width+col+i]=a[i];
}
#endif
