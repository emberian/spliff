
// Address spaces and word layout for the shared direct trace.
using U = uint;
using L = ulong;
#define D inline
inline uint xor3(uint a,uint b,uint c) { return a^b^c; }
inline uint choose(uint a,uint b,uint c) { return c^((b^c)&a); }
inline uint ror(uint x,uint n) { return rotate(x,(32u-n)&31u); }
inline uint index32(uint col,uint i,uint stride) { return col*stride+i; }
