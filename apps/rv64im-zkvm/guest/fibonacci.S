.globl _start
_start:
 li a0,0
 li a1,1
 li t0,1000000
1:
 add t1,a0,a1
 mv a0,a1
 mv a1,t1
 addi t0,t0,-1
 bnez t0,1b
 ecall
