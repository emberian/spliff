.globl _start
_start:
 # A full period LCG over 2^13 nodes. Stride 2^51, offset 0x8000.
 li a0,0
 li t0,8192
 li t1,32768
 li t2,8191
 mv t3,t1
1:
 slli t4,a0,2
 add a0,a0,t4
 addi a0,a0,1
 and a0,a0,t2
 slli a1,a0,51
 or a1,a1,t1
 sd a1,0(t3)
 mv t3,a1
 addi t0,t0,-1
 bnez t0,1b
 li t0,3000000
2:
 ld a1,0(a1)
 ld a2,8(a1)
 addi a2,a2,1
 sd a2,8(a1)
 addi t0,t0,-1
 bnez t0,2b
 ecall
