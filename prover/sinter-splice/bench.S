// SPDX-License-Identifier: AGPL-3.0-only
// One dependent chain, 128 two-lane additions per loop trip.
.text
.p2align 5
#ifdef __APPLE__
.globl _chain
_chain:
#else
.globl chain
chain:
#endif
#if defined(__x86_64__)
    movdqu (%rdi), %xmm0
    movdqu (%rsi), %xmm1
1:
    .rept 128
    .incbin "bytes/x64.bin"
    .endr
    dec %edx
    jnz 1b
    movdqu %xmm1, (%rsi)
    ret
.section .note.GNU-stack,"",@progbits
#elif defined(__aarch64__)
    ldr q0, [x0]
    ldr q1, [x1]
1:
    .rept 128
    .incbin "bytes/arm64.bin"
    .endr
    subs w2, w2, #1
    b.ne 1b
    str q1, [x1]
    ret
#else
#error Unsupported architecture
#endif
