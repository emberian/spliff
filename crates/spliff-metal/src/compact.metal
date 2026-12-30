
// Address spaces and word layout for the shared direct trace.
using U = uint;
using L = ulong;
#define D inline
inline uint xor3(uint a,uint b,uint c) { return a^b^c; }
inline uint choose(uint a,uint b,uint c) { return c^((b^c)&a); }
inline uint ror(uint x,uint n) { return rotate(x,(-n)&31u); }

// Each lane owns a packed column. Only the merge needs a wide temporary.
// After each write the carry contains at most 31 bits.
struct Writer {
    device uint *buf;
    uint col, stride, i=0, shift=0, pending=0;

    inline void bits(uint x,uint n=32) {
        ulong acc=pending|(ulong(x&(0xffffffffu>>(32-n)))<<shift);
        shift+=n;
        if (shift>=32) {
            buf[col*stride+i++]=uint(acc);
            shift-=32;
            acc>>=32;
        }
        pending=uint(acc);
    }
    inline void end() {
        if (shift) buf[col*stride+i++]=pending;
        while (i<stride) buf[col*stride+i++]=0;
    }
};
