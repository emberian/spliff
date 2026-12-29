"""Generate local instrumented C from the read-only engine. Refuse source drift at insertion points."""

from pathlib import Path
import sys

root = Path(sys.argv[1])
out = Path("build")


def once(src, a, b):
    assert src.count(a) == 1, (a, src.count(a))
    return src.replace(a, b)


s = (root / "ffi/trjitt_simd_batch.c").read_text()
head, sep, body = s.partition("static void simd_run_chunk_portable(")
assert sep
head += """
extern uint64_t witness_begin(uint64_t pc,uint64_t cu,const uint64_t *r, uint64_t *hint);
extern void witness_end(uint64_t id,uint64_t pc,uint64_t cu,const uint64_t *r,uint64_t previous);
"""
p = "        switch ((TrjittSimdKind)ins->kind) {"
body = once(
    body,
    p,
    """        uint64_t prev=0, hint=0;
        uint64_t idx=witness_begin(exec_pc,cu[0]+1,&r[0][0],&hint);
        if (ins->kind==SIMD_OP_STX || ins->kind==SIMD_OP_ST_IMM) {
            uint8_t fk=0;
            simd_guest_load(prog,lanes[0],r[dst][0]+(int64_t)ins->off,ins->subop,&prev,&fk);
        }
#ifdef CHECK_ONLY
        // The checker sources all ALU, shift, endian and PQR outputs from the
        // supplied trace. Their correctness is a cone obligation.
        if(ins->kind>=SIMD_OP_ALU64_IMM && ins->kind<=SIMD_OP_ENDIAN) {
            r[dst][0]=hint;
            pc[0]=exec_pc+1;
        } else
#endif
"""
    + p,
)
p = """        }
    }

    for (uint32_t i = 0; i < n_lanes; i++) {
        for (uint32_t reg = 0U; reg < 11U; reg++) lanes"""
body = once(
    body,
    p,
    p.replace(
        "        }\n    }",
        """        }
        witness_end(idx,pc[0],cu[0],&r[0][0],prev);
    }""",
    ),
)
(out / "interp.c").write_text(head + sep + body)
s = (root / "sim/trjitt_sim_engine.c").read_text()
pos = s.index("static int sim_vm_read(")
s = (
    s[:pos]
    + """
extern void sysmem(unsigned depth,uint64_t va,const uint8_t *pre,const uint8_t *post,size_t n);
extern void checked_account(unsigned depth,unsigned index,unsigned writable,unsigned owned,
        unsigned changed,uint64_t before,uint64_t after);
extern void pda_check(const uint8_t *bytes,size_t n,const uint8_t *digest,int off_curve);
"""
    + s[pos:]
)
s = once(s, "static int sim_vm_read(", "static int raw_read(")
p = "static int sim_vm_check_readable("
s = once(
    s,
    p,
    """static int sim_vm_read(TrjittSimWorker *w,SimCallFrame *f,uint64_t va,uint8_t *dst,size_t n){
    int ok=raw_read(w,f,va,dst,n);
    if(ok && n) sysmem(f->depth,va,dst,dst,n);
    return ok;
}
int frame_read(TrjittNativeCtx *c, unsigned depth, uint64_t va, uint8_t *dst,size_t len){
    TrjittSimWorker *w=(TrjittSimWorker *)trjitt_host_ctx_data(c);
    return raw_read(w,&w->frames[depth-1],va,dst,len);
}
"""
    + p,
)
s = once(s, "static int sim_vm_write(", "static int raw_write(")
pos = s.index("\n}", s.index("static int raw_write(")) + 2
s = (
    s[:pos]
    + """
static int sim_vm_write(TrjittSimWorker *w,SimCallFrame *f,const uint8_t *src,uint64_t va,size_t n,int *mut){
    if(!src || !n) return raw_write(w,f,src,va,n,mut);
    uint8_t small[1024], *old=n<=sizeof small?small:malloc(n);
    if(!old) abort();
    int had=raw_read(w,f,va,old,n);
    int ok=raw_write(w,f,src,va,n,mut);
    if(ok){if(!had)abort(); sysmem(f->depth,va,old,src,n);}
    if(old!=small)free(old);
    return ok;
}
"""
    + s[pos:]
)
# Use the checked slow paths to see each syscall access, including bulk copies.
pos = s.index("static int64_t sim_syscall_dispatch(TrjittNativeCtx *c) {")
for expr in [
    "sim_vm_span(f, dst, (size_t)n, 1)",
    "sim_vm_span(f, src, (size_t)n, 0)",
    "sim_vm_span(f, s1 + done, chunk, 0)",
    "sim_vm_span(f, s2 + done, chunk, 0)",
]:
    assert expr in s
    s = s.replace(expr, "NULL")
# Separate direct writes from child writeback reflected in the caller's buffer.
s = once(s, "    uint8_t  data_changed;", "    uint8_t authored;\n    uint8_t  data_changed;")
s = s.replace(" s->data_changed = 1U;", " s->data_changed = s->authored = 1U;")
s = once(
    s,
    "        if (before != after) {",
    """        checked_account(f->depth,i,writable,mine,s->authored||reassigned,before,after);
        if (before != after) {""",
)
s = s.replace("keyed ? sim_pda_memo_find(w, &key) : NULL", "NULL")
k = s.index("    if (w->pda_cache_val[slot] != 0U")
j = s.index("    memcpy(w->pda_cache_key[slot]", k)
s = (
    s[:k]
    + """    int off_curve = sim_ed25519_is_off_curve(out_pda);
    uint8_t msg[600]; size_t n=0;
    for(size_t i=0;i<seeds_cnt;i++){
        memcpy(msg+n,seed_bufs[i],seed_lens[i]); n+=seed_lens[i];
    }
    if(opt_bump) msg[n++]=*opt_bump;
    memcpy(msg+n,prog_id,32); memcpy(msg+n+32,PDA_MARKER,21);
    pda_check(msg,n+53,out_pda,off_curve);
"""
    + s[j:]
)
(out / "engine.c").write_text(s + '\n#include "../pda_witness.h"\n')
(out / "sysids.h").write_text(
    "\n".join(x for x in s.splitlines() if x.startswith("#define SIM_SYS_")) + "\n"
)
