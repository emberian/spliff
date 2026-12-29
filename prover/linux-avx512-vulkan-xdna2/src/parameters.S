.section .rodata
.balign 64
.global public_parameters
public_parameters:
.incbin "build/parameters.bin"
.section .note.GNU-stack,"",@progbits
