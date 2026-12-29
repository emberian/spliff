// Link the setup as read-only data, so proof files never supply indices
// or pointers to the compiled kernels.
#ifdef __APPLE__
.section __TEXT,__const
.balign 64
.globl _mxu_tables
_mxu_tables:
#else
.section .rodata
.balign 64
.globl mxu_tables
mxu_tables:
#endif
.incbin "mxu_tables.bin"
#ifndef __APPLE__
.section .note.GNU-stack,"",@progbits
#endif
