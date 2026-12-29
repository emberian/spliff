// Straight-line run replay, shared by the host, Metal and CUDA.
// A slice restarts guest execution from a checkpoint and writes the raw
// input stream of every run instance it passes. Only the checkpoints and
// the pre-value and gap of each memory access cross to the device.
// The operation enumerators of ops.inc must be visible.
#ifdef RV_HOST
typedef unsigned int uint;
typedef unsigned long long RvU;
typedef long long RvS;
struct RvQuad {
    uint x, y, z, w;
};
#define RV_U4 RvQuad
#define RV_INLINE static inline
#define RV_DEVICE
#elif defined(__METAL_VERSION__)
typedef ulong RvU;
typedef long RvS;
#define RV_U4 uint4
#else
typedef U RvU;
typedef S RvS;
#define RV_U4 uint4
#endif
// Input kinds, equal to the Source enumerators of tables.hpp.
#define RV_SRC_ACTIVE 0
#define RV_SRC_CLOCK 1
#define RV_SRC_REGISTER 2
#define RV_SRC_RESULT 3
#define RV_SRC_BYTECARRY 4
#define RV_SRC_BEFORE 5
#define RV_SRC_GAP 6
#define RV_SRC_QUOTIENT 7
#define RV_SRC_REMAINDER 8
#define RV_SRC_LOW 9
#define RV_SRC_HIGH 10
#define RV_SRC_COLUMN 11
#define RV_SRC_SHIFTPARTS 22
#define RV_SRC_ANDPARTS 23
#define RV_RUN 64

RV_INLINE RvU rv_sx(RvU x,uint b){
    return RvU(RvS(x<<(64-b))>>(64-b));
}
RV_INLINE RvU rv_mulhu(RvU a,RvU b){
    RvU al=a&0xffffffffu,ah=a>>32,bl=b&0xffffffffu,bh=b>>32;
    RvU t=al*bl,m=ah*bl+(t>>32),n=al*bh+(m&0xffffffffu);
    return ah*bh+(m>>32)+(n>>32);
}
// Full-width M operations. Division follows the RISC-V rules for a zero
// divisor and for the one signed overflow.
RV_INLINE RvU rv_m64(uint op,RvU x,RvU y){
    if(op==MUL) return x*y;
    if(op==MULHU) return rv_mulhu(x,y);
    if(op==MULH) return rv_mulhu(x,y)-(RvS(x)<0?y:0)-(RvS(y)<0?x:0);
    if(op==MULHSU) return rv_mulhu(x,y)-(RvS(x)<0?y:0);
    if(op==DIVU) return y?x/y:~RvU(0);
    if(op==REMU) return y?x%y:x;
    bool nx=RvS(x)<0,ny=RvS(y)<0;
    RvU ax=nx?0-x:x,ay=ny?0-y:y;
    if(op==DIV){
        if(!y) return ~RvU(0);
        RvU q=ax/ay;
        return nx!=ny?0-q:q;
    }
    if(!y) return x;
    RvU r=ax%ay;
    return nx?0-r:r;
}
RV_INLINE RvU rv_m(uint op,RvU x,RvU y){
    if(op<MULW) return rv_m64(op,x,y);
    bool s=op==DIVW||op==REMW;
    RvU a=s?rv_sx(x,32):(x&0xffffffffu),b=s?rv_sx(y,32):(y&0xffffffffu);
    return rv_sx(rv_m64(op==MULW?uint(MUL):uint(DIV)+op-uint(DIVW),a,b),32);
}
// Register-to-register and immediate operations without control flow.
RV_INLINE RvU rv_alu(uint op,RvU x,RvU y,RvU b,RvU pc){
    switch(op){
    case ADD: return x+y;
    case ADDI: return x+b;
    case SUB: return x-y;
    case ADDW: return rv_sx(x+y,32);
    case ADDIW: return rv_sx(x+b,32);
    case SUBW: return rv_sx(x-y,32);
    case XOR: return x^y;
    case XORI: return x^b;
    case AND: return x&y;
    case ANDI: return x&b;
    case OR: return x|y;
    case ORI: return x|b;
    case SLT: return RvS(x)<RvS(y)?1:0;
    case SLTI: return RvS(x)<RvS(b)?1:0;
    case SLTU: return x<y?1:0;
    case SLTIU: return x<b?1:0;
    case SLL: return x<<(y&63);
    case SLLI: return x<<(b&63);
    case SRL: return x>>(y&63);
    case SRLI: return x>>(b&63);
    case SRA: return RvU(RvS(x)>>(y&63));
    case SRAI: return RvU(RvS(x)>>(b&63));
    case SLLW: return rv_sx(x<<(y&31),32);
    case SLLIW: return rv_sx(x<<(b&31),32);
    case SRLW: return rv_sx((x&0xffffffffu)>>(y&31),32);
    case SRLIW: return rv_sx((x&0xffffffffu)>>(b&31),32);
    case SRAW: return RvU(RvS(rv_sx(x,32))>>(y&31));
    case SRAIW: return RvU(RvS(rv_sx(x,32))>>(b&31));
    case LUI: return b;
    case AUIPC: return pc+b;
    case JAL: return pc+4;
    case JALR: return pc+4;
    default: return 0;
    }
}
RV_INLINE bool rv_taken(uint op,RvU x,RvU y){
    if(op==BEQ) return x==y;
    if(op==BNE) return x!=y;
    if(op==BLT) return RvS(x)<RvS(y);
    if(op==BGE) return RvS(x)>=RvS(y);
    if(op==BLTU) return x<y;
    return x>=y;
}
// A left shift stores the current byte below the spill. A right shift
// stores it above the spill. Mode bit 4 extends a signed top byte.
RV_INLINE uint rv_shiftpair(uint a,uint b){
    uint n=b&7;
    if(!(b&8)) return (a<<n)&0xffffu;
    uint value=a<<8;
    if((b&16)&&(a&128)) value|=0xff0000u;
    return (value>>n)&0xffffu;
}
RV_INLINE uint rv_shiftmode(uint op,uint byte){
    uint high=op==SRAW?3:7;
    return (op==SLL||op==SLLW?0:8)|(((op==SRA||op==SRAW)&&byte==high)?16:0);
}
// The advice of one instruction for an input of the given kind.
RV_INLINE RvU rv_advice(uint kind,uint arg,uint op,RvU imm,RvU x,RvU y,RvU z,RvU before,uint gap){
    if(kind==RV_SRC_RESULT) return z;
    if(kind==RV_SRC_BEFORE) return before;
    if(kind==RV_SRC_GAP) return gap;
    if(kind==RV_SRC_SHIFTPARTS)
        return rv_shiftpair(uint(x>>(arg*8))&255,uint(y&7)|rv_shiftmode(op,arg));
    if(kind==RV_SRC_ANDPARTS) return x&(op>=ADDI?imm:y);
    if(kind==RV_SRC_BYTECARRY){
        bool sub=op==SUB||op==SUBW;
        RvU b=sub?~y:(op==ADDI||op==ADDIW)?imm:y;
        RvU carries=(x&b)|((x|b)&~(x+b+(sub?1:0))),v=0;
        for(uint k=0;k<8;k++) v|=((carries>>(8*k+7))&1)<<k;
        return v;
    }
    bool div=op>=DIV&&op!=MULW;
    bool sign=op==DIV||op==REM||op==DIVW||op==REMW;
    RvU a=x,b=y;
    if(op>=MULW){
        a=sign?rv_sx(a,32):(a&0xffffffffu);
        b=sign?rv_sx(b,32):(b&0xffffffffu);
    }
    if(sign&&RvS(a)<0) a=0-a;
    if(sign&&RvS(b)<0) b=0-b;
    RvU k=div?(b?a/b:~RvU(0)):a,r=div?(b?a%b:a):0;
    if(kind==RV_SRC_QUOTIENT) return k;
    if(kind==RV_SRC_REMAINDER) return r;
    if(kind==RV_SRC_LOW) return k*b;
    if(kind==RV_SRC_HIGH) return rv_mulhu(k,b);
    RvU carry=0;
    for(uint j=0;j<=arg;j++){
        if(j<4) carry+=(r>>(j*16))&0xffffu;
        for(uint t=j>3?j-3:0;t<=(j<3?j:3);t++)
            carry+=((k>>(16*t))&0xffffu)*((b>>(16*(j-t)))&0xffffu);
        carry>>=16;
    }
    return carry;
}
// plan[0] = {group records, table records, input records, first code index}.
// Group g: plan[groups+2g] = {length, first input, inputs, first table},
// plan[groups+2g+1].x = tables. Table: {base, rows used, stream offset, rows}.
// Input: {kind, instruction or register, argument, width}.
// code[i] = {op | rd<<8 | rs1<<16 | rs2<<24, imm low, imm high, group}.
// slices[2s] = {first cycle, end cycle, code index, memory record},
// state holds 32 registers per slice and then the image origin.
// cfg = {slices, groups, cycle of the short last instance, its group}.
RV_INLINE void rv_slice(uint s,RV_DEVICE const RV_U4 *code,RV_DEVICE const RV_U4 *plan,
                        RV_DEVICE const RV_U4 *slices,RV_DEVICE uint *counts,RV_DEVICE const RvU *state,
                        RV_DEVICE const uint *memlog,RV_DEVICE uint *raw,RV_DEVICE uint *error,RV_U4 cfg){
    RV_U4 head=plan[0],slice=slices[2*s];
    RvU reg[32],entry[32],sx[RV_RUN],sy[RV_RUN],sz[RV_RUN],sb[RV_RUN];
    uint sg[RV_RUN];
    for(uint j=0;j<32;j++) reg[j]=state[s*32+j];
    RvU origin=state[cfg.x*32];
    uint time=slice.x,rom=slice.z,mem=slice.w;
    while(time<slice.y){
        uint g=code[rom-head.w].w;
        if(time==cfg.z) g=cfg.w;
        if(g>=cfg.y){
            error[0]=1;
            return;
        }
        RV_U4 group=plan[head.x+2*g];
        uint tables=plan[head.x+2*g+1].x,index=counts[s*cfg.y+g];
        counts[s*cfg.y+g]=index+1;
        for(uint j=0;j<32;j++) entry[j]=reg[j];
        uint start=time,first=rom;
        bool stop=false;
        for(uint j=0;j<group.x&&!stop;j++){
            RV_U4 d=code[rom-head.w];
            uint op=d.x&255,rd=(d.x>>8)&255;
            RvU imm=RvU(d.y)|(RvU(d.z)<<32);
            RvU x=reg[(d.x>>16)&255],y=reg[d.x>>24],pc=origin+4*RvU(rom),next=pc+4,z=0,before=0;
            uint gap=0;
            if(op>=MUL) z=rv_m(op,x,y);
            else if(op>=LB&&op<=SD){
                before=RvU(memlog[3*mem])|(RvU(memlog[3*mem+1])<<32);
                gap=memlog[3*mem+2];
                mem++;
                if(op<SB){
                    uint n=1u<<((op-LB)&3),sh=uint((x+imm)&7)*8;
                    z=n==8?before:(before>>sh)&((RvU(1)<<(8*n))-1);
                    if(op<=LD&&n<8) z=rv_sx(z,n*8);
                }
            } else if(op>=BEQ&&op<=BGEU){
                if(rv_taken(op,x,y)) next=pc+imm;
            } else {
                z=rv_alu(op,x,y,imm,pc);
                if(op==JAL) next=pc+imm;
                if(op==JALR) next=(x+imm)&~RvU(1);
                if(op==ECALL||op==EBREAK) stop=true;
            }
            sx[j]=x;
            sy[j]=y;
            sz[j]=z;
            sb[j]=before;
            sg[j]=gap;
            if(rd) reg[rd]=z;
            rom=uint((next-origin)>>2);
            time++;
        }
        // The instance belongs to at most one listed table of its run.
        for(uint t=0;t<tables;t++){
            RV_U4 table=plan[head.y+group.w+t];
            if(index<table.x||index-table.x>=table.y) continue;
            uint row=index-table.x,word=0,fill=0;
            RvU acc=0;
            for(uint e=0;e<group.z;e++){
                RV_U4 in=plan[head.z+group.y+e];
                RvU v;
                if(in.x==RV_SRC_ACTIVE) v=1;
                else if(in.x==RV_SRC_CLOCK) v=start;
                else if(in.x==RV_SRC_REGISTER) v=entry[in.y];
                else {
                    RV_U4 d=code[first+in.y-head.w];
                    v=rv_advice(in.x,in.z,d.x&255,RvU(d.y)|(RvU(d.z)<<32),sx[in.y],sy[in.y],sz[in.y],sb[in.y],sg[in.y]);
                }
                uint width=in.w;
                for(uint part=0;part<2&&width;part++){
                    uint take=width>32?32:width;
                    acc|=(v&((RvU(1)<<take)-1))<<fill;
                    fill+=take;
                    v>>=take;
                    width-=take;
                    if(fill>=32){
                        raw[table.z+word*table.w+row]=uint(acc&0xffffffffu);
                        word++;
                        acc>>=32;
                        fill-=32;
                    }
                }
            }
            if(fill) raw[table.z+word*table.w+row]=uint(acc);
        }
        if(stop) return;
    }
}
#ifndef RV_HOST
#ifndef __METAL_VERSION__
#define id IDX
#endif
RV_ENTRY rv_replay(RV_ARG(const uint4,code,0),RV_ARG(const uint4,plan,1),RV_ARG(const uint4,slices,2),
                   RV_ARG(uint,counts,3),RV_ARG(const RvU,state,4),RV_ARG(const uint,memlog,5),
                   RV_ARG(uint,raw,6),RV_ARG(uint,error,7),RV_CFG){
    if(uint(id)<cfg.x) rv_slice(uint(id),code,plan,slices,counts,state,memlog,raw,error,cfg);
}
// Rows past the last live instance repeat it with the activity bit clear.
// cfg = {rows, stream offset, first padding row, words}. The source table
// is described by source[0] = {stream offset, rows, row, activity word},
// source[1].x = activity mask.
RV_ENTRY rv_padrows(RV_ARG(const uint4,source,0),RV_ARG(uint,raw,1),RV_CFG){
    uint row=uint(id)%cfg.x,word=uint(id)/cfg.x;
    if(word>=cfg.w||row<cfg.z) return;
    uint4 from=source[0];
    uint v=raw[from.x+word*from.y+from.z];
    if(word==from.w) v&=~source[1].x;
    raw[cfg.y+word*cfg.x+row]=v;
}
#ifndef __METAL_VERSION__
#undef id
#endif
#endif
