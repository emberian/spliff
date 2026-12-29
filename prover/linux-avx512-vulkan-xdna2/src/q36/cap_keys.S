.section .rodata
.balign 64
.global cap_directory
cap_directory:
.incbin "build/cap_keys.bin", 0, 3072
.global cap_rows
cap_rows:
.incbin "build/cap_keys.bin", 3072
.section .note.GNU-stack,"",@progbits
