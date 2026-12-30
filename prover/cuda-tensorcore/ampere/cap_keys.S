#ifdef __APPLE__
.const
.balign 64
.global _cap_directory
_cap_directory:
.incbin "cap_keys.bin", 0, 3072
.global _cap_rows
_cap_rows:
.incbin "cap_keys.bin", 3072
#else
.section .rdata,"dr"
.balign 64
.global cap_directory
cap_directory:
.incbin "cap_keys.bin", 0, 3072
.global cap_rows
cap_rows:
.incbin "cap_keys.bin", 3072
#ifdef RV_RUNS
.balign 64
.global p61_rows
p61_rows:
.incbin "p61_keys.bin"
#endif
#endif
