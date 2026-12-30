.globl _start
_start:
 li a0,0x531ffbf5716bad
 li a1,0x7f48bdeadadd1123
 li a2,11
 li a3,-13
1:
 mul a0,a0,a1
 mulhu a0,a0,a3
 xor a0,a0,a1
 divu a0,a0,a2
 mul a0,a0,a1
 add a0,a0,a3
 srli a0,a0,7
 j 1b
