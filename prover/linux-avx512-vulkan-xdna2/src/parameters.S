.section .rodata
.balign 64
.global public_parameters
public_parameters:
.incbin PARAMETERS
.section .note.GNU-stack,"",@progbits
