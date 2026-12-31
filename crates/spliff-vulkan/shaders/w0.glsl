#include "e4.glsl"
layout(local_size_x=128) in;
struct Pair { F left,right; };
layout(std430,binding=0) buffer Arena { F a[]; };
layout(std430,binding=0) readonly buffer Words { uint words[]; };
layout(std430,binding=1) buffer Pairs { Pair pairs[]; };
layout(std430,binding=1) buffer Values { F values[]; };
const uint TAU=18, R=768;
uint index2D() { return gl_GlobalInvocationID.x+gl_WorkGroupID.y*gl_NumWorkGroups.x*128; }
