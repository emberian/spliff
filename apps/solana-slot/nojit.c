// INTERPRET mode only. Fail closed on any unexpected attempt to compile or run native code.
#include "trjitt_sim_engine.h"
#include <stdlib.h>
int64_t lean_svm_jit_compile_program_with_mode(const uint8_t *p, uint64_t n, uint32_t m,
                                               LeanSvmCompiledProgram **a) {
    abort();
}
void lean_svm_jit_free_program(LeanSvmCompiledProgram *p) {
    abort();
}
int64_t trjitt_host_exec_program(const LeanSvmCompiledProgram *p, TrjittNativeCtx *c) {
    abort();
}
int trjitt_host_enable_inline_mem_ctx(TrjittHostCtx *h) {
    return 0;
}
int trjitt_host_simd8_available(void) {
    return 0;
}
int64_t trjitt_host_compile_simd8_elf(const uint8_t *p, uint64_t n, TrjittSimd8Program **q) {
    abort();
}
int64_t trjitt_host_exec_simd8(const TrjittSimd8Program *p, TrjittNativeCtx *const *c, size_t n,
                               TrjittSimd8Stats *s) {
    abort();
}
void trjitt_host_free_simd8(TrjittSimd8Program *p) {
    abort();
}
