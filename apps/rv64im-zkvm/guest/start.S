.section .text.start,"ax"
.globl _start
_start:
 li sp,0x200000
 call guest
 ecall
